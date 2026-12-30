"""Execution feedback and causality checks for signed strategy replay."""

import json
import math
from pathlib import Path

import numpy as np
import polars as pl
import pytest

import nanuquant as nq

CASE = json.loads((Path(__file__).parent / "fixtures/strategy_replay_v1.json").read_text())


def frame(rows):
    return pl.DataFrame(rows, orient="row", strict=False)


def stop_factory():
    stopped = False

    def decide(state):
        nonlocal stopped
        stopped |= state.drawdown <= CASE["stopDrawdown"]
        return [0, 0] if stopped else CASE["target"]

    return decide


def test_stop_reacts_to_each_account_and_compares_equal_execution():
    def spec(c):
        fill = c.get("fillFraction", 1)
        return nq.ExecutionScenario(
            c["name"],
            c.get("delayBars", 0),
            c.get("extraCostBps", 0),
            frame(fill) if isinstance(fill, list) else fill,
        )

    def run(cases):
        return nq.strategy_replay(
            frame(CASE["assetReturns"]),
            stop_factory,
            horizons=CASE["horizons"],
            initial_equity=CASE["initialEquity"],
            scenarios=[spec(c) for c in cases],
            trace=True,
        )

    result = run(CASE["scenarios"])
    assert run(CASE["scenarios"][::-1]).scenarios[::-1] == result.scenarios
    assert result.baseline.net_returns == pytest.approx(CASE["baselineNet"])
    assert result.baseline.bars[0].equity == 950
    delay, miss, half, closed = result.scenarios
    assert delay.replayed.net_returns == pytest.approx(CASE["adaptiveDelayNet"])
    assert (delay.changed_decisions, delay.first_changed_bar) == (4, 1)
    fixed = math.prod(1 + r for r in CASE["fixedDelayNet"]) - 1
    adaptive = math.prod(1 + r for r in CASE["adaptiveDelayNet"]) - 1
    assert delay.fixed.total_return == pytest.approx(fixed)
    assert delay.feedback_return_delta == pytest.approx(adaptive - fixed)
    assert delay.replayed.risk.horizons == nq.horizon_risk(
        pl.Series(delay.replayed.net_returns), horizons=[1, 2]
    )
    assert miss.replayed.net_returns == pytest.approx(CASE["adaptiveMissedShortNet"])
    assert miss.replayed.bars[0].fills == (0.5, 0)
    assert miss.fixed.total_return == pytest.approx(-0.03)
    assert half.replayed.bars[0].held == (0.25, -0.25)
    assert half.replayed.bars[0].execution_cost == pytest.approx(0.00025)
    assert closed.replayed.total_traded_notional == closed.feedback_return_delta == 0


def test_no_order_preserves_drift_and_callback_sees_only_completed_bars():
    seen = []

    def factory():
        def decide(state):
            seen.append(state)
            if state.bar == 0:
                return np.array([0.5])
            if state.bar == 1:
                return None
            return pl.Series([0])

        return decide

    run = nq.strategy_replay(
        frame([[0.2], [-0.1], [0.3]]),
        factory,
        horizons=[1],
        initial_equity=100,
        scenarios=[],
        trace=True,
    ).baseline
    assert seen[0] == nq.ReplayState(0, 100, 100, 0, (0,), None)
    assert seen[1].previous == run.bars[0]
    assert seen[1].weights == pytest.approx((60 / 110,))
    assert seen[2].peak_equity == pytest.approx(110)
    assert seen[2].equity == pytest.approx(104)
    assert seen[2].drawdown == pytest.approx(104 / 110 - 1)
    assert run.traded_notional == pytest.approx((0.5, 0, 54 / 104))
    assert run.bars[1].source_bar is None
    assert run.bars[2].fills == pytest.approx((-54 / 104,))
    assert run.risk.total_return == pytest.approx(0.04)


def test_missed_hedge_changes_next_decision_with_no_price_move():
    def factory():
        def decide(s):
            if s.previous and s.previous.fills[1] == 0:
                return [0, 0]
            return [1, -1]

        return decide

    miss = nq.ExecutionScenario("reject", fill_fraction=frame([[1, 0], [1, 1]]))
    r = nq.strategy_replay(
        frame([[0, 0], [-0.2, 0.1]]), factory, horizons=[1], scenarios=[miss], trace=True
    ).scenarios[0]
    assert r.first_changed_bar == 1
    assert r.replayed.bars[1].fills == (-1, 0)
    assert r.fixed.total_return == pytest.approx(-0.3)
    assert r.feedback_return_delta == pytest.approx(0.3)


def test_partial_fills_with_delay_use_execution_bar_and_fresh_nav():
    # Borrow and fees on the actual opening short. A later reversal fills halfway.
    targets = [[-1], [1], None, [0]]
    spec = nq.ExecutionScenario("lag", 1, 10, frame([[0.0], [1.0], [0.5], [1.0]]))
    path = nq.strategy_replay(
        frame([[0.01], [0.1], [0.0], [0.0]]),
        lambda: lambda s: targets[s.bar],
        horizons=[1],
        scenarios=[spec],
        initial_equity=1000,
        cost_bps=10,
        short_borrow_bps_per_bar=5,
        trace=True,
    ).scenarios[0]
    assert path.changed_decisions == 0 and path.first_changed_bar is None
    first, short, flip, last = path.replayed.bars
    assert first.source_bar is None and first.held == (0,)
    assert short.due_target == (-1,) and short.target == (1,) and short.source_bar == 0
    assert short.execution_cost == 0.002 and short.borrow_cost == 0.0005
    assert short.equity == pytest.approx(897.5)
    dollars = (897.5 + 1100) / 2
    assert flip.fills[0] == pytest.approx(dollars / 897.5)
    assert flip.held[0] == pytest.approx((dollars - 1100) / 897.5)
    assert flip.equity == pytest.approx(897.5 - dollars * 0.002 - (1100 - dollars) * 0.0005)
    assert last.due_target is None and last.fills == (0,)
    assert last.target == (0,) and last.held[0] < 0


def test_callback_cannot_rewrite_inputs_or_queued_targets():
    market = frame([[0.1], [0.2], [-0.2]])
    target = [0.0]

    def factory():
        def decide(s):
            market[1, 0] = 0.9
            target[0] = 1 if s.bar == 0 else -1
            return target

        return decide

    r = nq.strategy_replay(market, factory, horizons=[1], trace=True)
    target[0] = 0
    assert r.scenarios[0].replayed.net_returns == pytest.approx((0, 0.2, 0.2))
    assert r.baseline.bars[0].target == (1,)
    assert r.baseline.bars[1].asset_returns == (0.2,)


def test_fixed_schedule_matches_report_even_for_frequent_reversals():
    n = 2520
    targets = [[x, -x] for x in [1.0, -1.0] * (n // 2)]
    moves = frame([[0.0002, -0.0001], [0.0001, -0.0002]] * (n // 2))
    old = nq.strategy_fragility_report(
        nq.StrategyPositions(frame(targets), moves, 0.1, 0.01), horizons=[1, 12]
    )
    new = nq.strategy_replay(
        moves,
        lambda: lambda s: targets[s.bar],
        cost_bps=0.1,
        short_borrow_bps_per_bar=0.01,
        horizons=[1, 12],
    )
    assert new.baseline.net_returns == old.net_returns
    assert new.baseline.risk == old.baseline
    assert new.baseline.positions == old.positions
    assert new.baseline.positions.side_flips == 2 * (n - 1)
    assert new.scenarios[0].fixed == new.scenarios[0].replayed.risk == old.delayed
    assert not new.baseline.bars


def test_ruin_stops_only_the_failed_run():
    r = nq.strategy_replay(
        frame([[0.0], [0.6], [0.1]]),
        lambda: lambda s: [-2] if s.bar == 0 else [0],
        horizons=[1, 3],
        trace=True,
        scenarios=[nq.ExecutionScenario("late", 1), nq.ExecutionScenario("control")],
    )
    failed, control = r.scenarios
    assert failed.replayed.risk.ruin_bar == 1
    assert failed.feedback_return_delta is None
    assert len(failed.replayed.bars) == 2 and failed.replayed.bars[-1].equity < 0
    assert control.replayed == r.baseline
    with pytest.raises(nq.MetricsError, match="Baseline insolvent at bar 1"):
        nq.strategy_replay(frame([[0.0], [0.6]]), lambda: lambda s: [-2], horizons=[1])


@pytest.mark.parametrize(
    "specs",
    [
        [nq.ExecutionScenario("")],
        [nq.ExecutionScenario("X")] * 2,
        [nq.ExecutionScenario("X", -1)],
        [nq.ExecutionScenario("X", True)],
        [nq.ExecutionScenario("X", extra_cost_bps=-5)],
        [nq.ExecutionScenario("X", fill_fraction=1.1)],
        [nq.ExecutionScenario("X", fill_fraction=frame([[0.1, 0.2]]))],
        [nq.ExecutionScenario("X", fill_fraction=frame([[float("nan")]]))],
    ],
)
def test_validate_all_scenarios_before_callbacks(specs):
    with pytest.raises(nq.MetricsError):
        nq.strategy_replay(
            frame([[0.1]]), lambda: pytest.fail("unexpected factory"), horizons=[1], scenarios=specs
        )


@pytest.mark.parametrize("value", [[1, 2], [float("nan")], [True], [], [[1]], np.array([[1]])])
def test_bad_decisions(value):
    with pytest.raises(nq.MetricsError, match="bar 0"):
        nq.strategy_replay(frame([[0.0]]), lambda: lambda s: value, horizons=[1])


def test_invalid_market_options_and_user_errors():
    for data in [[[-1.1]], [[float("inf")]], [[0.0], [None]]]:
        with pytest.raises(nq.MetricsError):
            nq.strategy_replay(frame(data), stop_factory, horizons=[1])
    with pytest.raises(nq.MetricsError):
        nq.strategy_replay(frame([[0.0]]), stop_factory, initial_equity=0, horizons=[1])
    with pytest.raises(TypeError):
        nq.strategy_replay(frame([[0.0]]), lambda: None, horizons=[1])
    with pytest.raises(RuntimeError, match="strategy failed"):

        def fail(s):
            raise RuntimeError("strategy failed")

        nq.strategy_replay(frame([[0.0]]), lambda: fail, horizons=[1])


def test_extra_fees_trigger_equity_limit_and_avert_fixed_path_ruin():
    def factory():
        def decide(s):
            if s.bar == 0:
                return [1]
            return [0] if s.equity < 100 else [-2]

        return decide

    result = nq.strategy_replay(
        frame([[0.0], [0.49]]),
        factory,
        horizons=[1],
        initial_equity=100,
        scenarios=[nq.ExecutionScenario("fees", extra_cost_bps=100)],
        trace=True,
    )
    row = result.scenarios[0]
    assert result.baseline.risk.total_return == pytest.approx(-0.98)
    assert row.fixed.ruin_bar == row.first_changed_bar == 1
    assert row.replayed.bars[0].equity == 99
    assert row.replayed.bars[1].target == (0,)
    assert row.replayed.risk.total_return == pytest.approx(-0.02)
    assert row.feedback_return_delta is None
