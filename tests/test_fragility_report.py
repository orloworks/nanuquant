"""Check the strategy report against an independent dollar ledger."""

import json
import math
from pathlib import Path

import polars as pl
import pytest

import nanuquant as nq

CASE = json.loads((Path(__file__).parent / "fixtures/strategy_fragility_v1.json").read_text())


def matrix(rows):
    return pl.DataFrame(rows, orient="row", strict=False)


def ledger(case, delay):
    nav = 1000.0
    prior = [0.0, 0.0]
    net, flow = [], []
    for i, moves in enumerate(case["assetReturns"]):
        weights = case["weights"][i - delay] if i >= delay else [0, 0]
        target = [w * nav for w in weights]
        fills = sum(abs(a - b) for a, b in zip(target, prior))
        fee = fills * case["costBps"] / 10000
        borrow = sum(max(-x, 0) for x in target) * case["shortBorrowBpsPerBar"] / 10000
        cash = nav - sum(target) - fee - borrow
        prior = [x * (1 + move) for x, move in zip(target, moves)]
        end = cash + sum(prior)
        net.append(end / nav - 1)
        flow.append(fills / nav)
        nav = end
    return net, flow, nav / 1000 - 1


def test_rebalancing_market_neutral_book():
    c, opts = CASE["positions"], CASE["options"]
    book = nq.StrategyPositions(
        matrix(c["weights"]), matrix(c["assetReturns"]), c["costBps"], c["shortBorrowBpsPerBar"]
    )
    stress = pl.Series(opts["stressReturns"])
    options = {
        "horizons": opts["horizons"],
        "confidence": opts["confidence"],
        "extra_cost_bps": opts["extraCostBps"],
        "stress_returns": stress,
        "loss_budget": opts["lossBudget"],
    }
    report = nq.strategy_fragility_report(book, **options)
    assert nq.strategy_fragility_report(book, **options) == report
    net, flow, total = ledger(c, 0)
    assert report.net_returns == pytest.approx(net)
    assert report.trading.traded_notional == pytest.approx(flow)
    assert report.trading.trading_bars == 6
    assert report.trading.total_traded_notional == pytest.approx(sum(flow))
    assert report.positions == pytest.approx(
        (4, 4, 2, 1, 2, 0, 0.5, 0.045, -0.035, sum(flow) * 0.0005, 0.0003)
    )
    assert report.baseline.total_return == pytest.approx(total)
    assert report.best_bars == (3,)
    assert report.without_best.total_return == pytest.approx((1 + total) / (1 + net[3]) - 1)
    assert report.delayed.total_return == pytest.approx(ledger(c, 1)[2])
    shocked = math.prod(1 + r - t / 1000 for r, t in zip(net, flow)) - 1
    assert report.trading.at_extra_cost.total_return == pytest.approx(shocked)
    assert shocked < 0 < total
    rate = report.trading.break_even_extra_bps / 10000
    assert 0 < rate < 0.001
    assert math.prod(1 + r - t * rate for r, t in zip(net, flow)) == pytest.approx(1.0, abs=1e-13)
    for row, mixture in zip(report.baseline.horizons, report.reverse_stress):
        assert row.expected_shortfall == pytest.approx(mixture.baseline_es)
        assert mixture == nq.reverse_stress_test(
            pl.Series(report.net_returns),
            stress,
            horizon=row.horizon,
            confidence=0.8,
            loss_budget=0.04,
        )
    assert book.weights.equals(matrix(c["weights"]))
    book.weights[0, 0] = 0
    assert nq.strategy_fragility_report(book, **options).net_returns != report.net_returns


def test_net_fills_count_round_trips_and_preserve_bar_indices():
    c = CASE["fills"]
    net = pl.Series(c["netReturns"])
    flow = pl.Series(c["tradedNotional"])
    r = nq.strategy_fragility_report(
        net, horizons=[1, 2], traded_notional=flow, extra_cost_bps=c["extraCostBps"]
    )
    assert r.best_bars == (0,)
    assert r.without_best.horizons[1].valid_windows == 4
    assert r.trading.trading_bars == 4
    assert r.trading.total_traded_notional == 10
    assert r.trading.at_extra_cost.total_return == pytest.approx(
        math.prod(1 + x for x in c["stressedReturns"]) - 1
    )
    assert r.trading.at_extra_cost.horizons[1].worst_start == 3
    assert r.positions is r.delayed is r.daily_search is None
    assert not r.reverse_stress
    assert net.to_list() == c["netReturns"] and flow.to_list() == c["tradedNotional"]
    assert nq.strategy_fragility_report(net, horizons=[1], remove_best=10).best_bars == (0, 2)


def test_short_only_and_hypothetical_ruin():
    book = nq.StrategyPositions(matrix([[-2], [0]]), matrix([[-0.1], [0.6]]))
    r = nq.strategy_fragility_report(book, horizons=[1])
    assert r.net_returns == (0.2, 0)
    assert r.positions.mean_net == -1
    assert r.delayed == nq.FragilityScenario(None, None, None, (), 1)
    assert r.trading.extra_cost_bps == 1
    s = nq.strategy_fragility_report(
        pl.Series([0.0]), horizons=[1], traded_notional=pl.Series([100]), extra_cost_bps=100
    )
    assert s.trading.at_extra_cost.ruin_bar == 0
    assert s.without_best == s.baseline


def test_no_implicit_exit_or_rescaling_and_no_fabricated_activity():
    r = nq.strategy_fragility_report(
        nq.StrategyPositions(matrix([[1], [1]]), matrix([[0.1], [-0.1]])), horizons=[2]
    )
    assert r.trading.traded_notional == (1, 0)
    assert r.delayed.total_return == pytest.approx(-0.1)
    losses = nq.strategy_fragility_report(pl.Series([-0.1, 0.0, -0.1]), horizons=[2])
    assert losses.baseline.deepest.open
    assert losses.baseline.longest_underwater == 3
    assert losses.trading is None and losses.best_bars == ()
    assert losses.without_best == losses.baseline


def test_daily_search_prefers_first_longest_recovery_and_falls_back_to_gain():
    net = pl.Series([-0.01, 0.02, 0.01, -0.005, 0.01, -0.01, 0.03, -0.02])
    report = nq.strategy_fragility_report(net, horizons=[1], daily_search_budget=3)
    assert report.daily_search.move == (1, 3)
    assert not report.daily_search.comparison.changed_metrics
    assert (
        report.daily_search.comparison.after.longest_underwater > report.baseline.longest_underwater
    )
    assert (
        nq.strategy_fragility_report(
            net, horizons=[1], daily_search_budget=8
        ).daily_search.move_index
        == 6
    )


@pytest.mark.parametrize(
    "options",
    [
        {"remove_best": 0},
        {"remove_best": True},
        {"daily_search_budget": 0},
        {"traded_notional": pl.Series([1])},
        {"traded_notional": pl.Series([0, -1])},
        {"extra_cost_bps": 1},
        {"traded_notional": pl.Series([1, 1]), "extra_cost_bps": float("inf")},
        {"stress_returns": pl.Series([-0.1])},
        {"loss_budget": 0.1},
        {"stress_returns": pl.Series([None]), "loss_budget": 0.1},
    ],
)
def test_invalid_options(options):
    with pytest.raises(nq.MetricsError):
        nq.strategy_fragility_report(pl.Series([0.0, -0.1]), horizons=[1], **options)


@pytest.mark.parametrize(
    "data",
    [
        pl.Series([0.0, None]),
        pl.Series([float("nan")]),
        pl.Series([-1.0]),
        nq.StrategyPositions(matrix([[1], [2]]), matrix([[0.0]])),
        nq.StrategyPositions(matrix([[1]]), pl.DataFrame({"B": [0.0]})),
        nq.StrategyPositions(matrix([[1]]), matrix([[-1.1]])),
        nq.StrategyPositions(matrix([[2]]), matrix([[-0.5]])),
        nq.StrategyPositions(matrix([[float("inf")]]), matrix([[0.0]])),
        nq.StrategyPositions(matrix([[1]]), matrix([[0.0]]), -1),
    ],
)
def test_invalid_bars(data):
    with pytest.raises(nq.MetricsError):
        nq.strategy_fragility_report(data, horizons=[1])


def test_no_duplicate_turnover_input():
    with pytest.raises(nq.MetricsError):
        nq.strategy_fragility_report(
            nq.StrategyPositions(matrix([[1]]), matrix([[0.0]])),
            horizons=[1],
            traded_notional=pl.Series([1]),
        )


def test_compounded_break_even_includes_untraded_gains():
    def threshold(net, flow):
        return nq.strategy_fragility_report(
            pl.Series(net), traded_notional=pl.Series(flow), horizons=[1]
        ).trading.break_even_extra_bps

    assert threshold([0.1, 0.1], [1, 0]) == pytest.approx(10000 * (1.1 - 1 / 1.1))
    assert threshold([0.01, -0.01], [1, 1]) == 0
    assert threshold([0.1], [0]) is None
