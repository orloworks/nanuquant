"""Bar-based strategy diagnostics for realized P&L and signed target paths."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import NamedTuple

import numpy as np
import polars as pl

from nanuquant.advanced.horizon import HorizonRisk, horizon_risk
from nanuquant.advanced.paths import PathEpisode, _recovery
from nanuquant.advanced.search import CounterexampleResult, counterexample_search
from nanuquant.advanced.stress import ReverseStressResult, reverse_stress_test
from nanuquant.core.risk import to_drawdown_series
from nanuquant.core.validation import validate_returns
from nanuquant.exceptions import MetricsError


class StrategyPositions(NamedTuple):
    """Signed start-of-bar weights and same-bar simple returns in identical asset order."""

    weights: pl.DataFrame
    asset_returns: pl.DataFrame
    cost_bps: float = 0
    short_borrow_bps_per_bar: float = 0


class PositionSummary(NamedTuple):
    """Exposure per bar and additive contributions in starting-NAV units of each bar."""

    active_bars: int
    long_short_bars: int
    side_flips: int
    mean_gross: float
    peak_gross: float
    mean_net: float
    mean_short: float
    long_contribution: float
    short_contribution: float
    execution_cost: float
    borrow_cost: float


class FragilityScenario(NamedTuple):
    """Compounded performance. Stop a hypothetical path at its first insolvent bar."""

    total_return: float | None
    deepest: PathEpisode | None
    longest_underwater: int | None
    horizons: tuple[HorizonRisk, ...]
    ruin_bar: int | None


class TradingActivity(NamedTuple):
    """Absolute fills divided by opening NAV, counting both sides of a round trip."""

    traded_notional: tuple[float, ...]
    total_traded_notional: float
    trading_bars: int
    break_even_extra_bps: float | None
    extra_cost_bps: float
    at_extra_cost: FragilityScenario


class StrategyFragilityReport(NamedTuple):
    """Comparable bar-based scenarios for one chronological strategy path."""

    net_returns: tuple[float, ...]
    baseline: FragilityScenario
    best_bars: tuple[int, ...]
    without_best: FragilityScenario
    trading: TradingActivity | None
    positions: PositionSummary | None
    delayed: FragilityScenario | None
    reverse_stress: tuple[ReverseStressResult, ...]
    daily_search: CounterexampleResult | None


def _nonnegative(value: float) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (float, int))
        or not math.isfinite(value)
        or value < 0
    ):
        raise MetricsError("Costs must be finite and nonnegative")
    return float(value)


def _bars(series: pl.Series) -> list[float]:
    if not isinstance(series, pl.Series):
        raise TypeError("Expected a Polars Series")
    data = validate_returns(series, drop_nulls=False).cast(pl.Float64)
    if data.null_count() or not data.is_finite().all():
        raise MetricsError("Expected complete, finite bars")
    return data.to_list()


class _PositionBook:
    """Settle actual post-fill weights using opening NAV for the whole bar."""

    def __init__(self, width: int, cost_bps: float, borrow_bps: float) -> None:
        self.rate = _nonnegative(cost_bps) / 10000
        self.borrow = _nonnegative(borrow_bps) / 10000
        self.drift = (0.0,) * width
        self.net: list[float] = []
        self.traded: list[float] = []
        self.active = self.both = self.flips = 0
        self.gross_sum = self.peak = self.net_sum = self.short_sum = 0.0
        self.longs = self.shorts = self.fees = self.carry = 0.0

    def settle(self, held: Sequence[float], moves: Sequence[float]) -> tuple[float, float, float]:
        buy = sell = long_pnl = short_pnl = flow = 0.0
        for weight, move, start in zip(held, moves, self.drift, strict=True):
            if (
                weight is None
                or move is None
                or not math.isfinite(weight)
                or not math.isfinite(move)
                or move < -1
            ):
                raise MetricsError("Expected finite weights and asset returns at or above -1")
            flow += abs(weight - start)
            if start < 0 < weight or weight < 0 < start:
                self.flips += 1
            if weight > 0:
                buy += weight
                long_pnl += weight * move
            elif weight < 0:
                sell -= weight
                short_pnl += weight * move
        gross = buy + sell
        fee, funding = flow * self.rate, sell * self.borrow
        result = long_pnl + short_pnl - fee - funding
        if not all(map(math.isfinite, (flow, gross, result))):
            raise MetricsError("Nonfinite position calculation")
        self.net.append(result)
        self.traded.append(flow)
        if result > -1:
            self.drift = tuple(w * (1 + r) / (1 + result) for w, r in zip(held, moves, strict=True))
            if not all(map(math.isfinite, self.drift)):
                raise MetricsError("Nonfinite drifted position")
        self.active += gross > 0
        self.both += buy > 0 and sell > 0
        self.gross_sum += gross
        self.peak = max(self.peak, gross)
        self.net_sum += buy - sell
        self.short_sum += sell
        self.longs += long_pnl
        self.shorts += short_pnl
        self.fees += fee
        self.carry += funding
        return result, fee, funding

    def summary(self) -> PositionSummary:
        n = len(self.net)
        summary = PositionSummary(
            self.active,
            self.both,
            self.flips,
            self.gross_sum / n,
            self.peak,
            self.net_sum / n,
            self.short_sum / n,
            self.longs,
            self.shorts,
            self.fees,
            self.carry,
        )
        if not all(map(math.isfinite, summary)):
            raise MetricsError("Nonfinite position summary")
        return summary


def _model(book: StrategyPositions, lag: bool) -> tuple[list[float], list[float], PositionSummary]:
    w, r = book.weights, book.asset_returns
    if not isinstance(w, pl.DataFrame) or not isinstance(r, pl.DataFrame):
        raise TypeError("Expected Polars DataFrames")
    if not w.width or not w.height or w.shape != r.shape or w.columns != r.columns:
        raise MetricsError("Expected aligned nonempty bar-by-asset frames with identical columns")
    if any(not dtype.is_numeric() for dtype in w.dtypes + r.dtypes):
        raise TypeError("Expected numeric weights and returns")
    ledger = _PositionBook(w.width, book.cost_bps, book.short_borrow_bps_per_bar)
    previous = ledger.drift
    for target, moves in zip(
        w.cast(pl.Float64).iter_rows(), r.cast(pl.Float64).iter_rows(), strict=True
    ):
        result, _, _ = ledger.settle(previous if lag else target, moves)
        if result <= -1:
            if lag:
                break
            raise MetricsError(f"Baseline insolvent at bar {len(ledger.net) - 1}")
        previous = target
    return ledger.net, ledger.traded, ledger.summary()


def _scenario(net: list[float], horizons: Sequence[int], confidence: float) -> FragilityScenario:
    wealth = 1.0
    for i, value in enumerate(net):
        if not math.isfinite(value):
            raise MetricsError("Nonfinite scenario return")
        if value <= -1:
            return FragilityScenario(None, None, None, (), i)
        wealth *= 1 + value
        if not math.isfinite(wealth) or wealth == 0:
            raise MetricsError("Cannot resolve wealth at this scale")
    bars = pl.Series(net)
    rows = horizon_risk(bars, horizons=horizons, confidence=confidence)
    deepest, longest = _recovery(bars)
    return FragilityScenario(wealth - 1, deepest, longest, rows, None)


def _break_even(net: list[float], flow: list[float], gain: float) -> float | None:
    """First added fill cost erasing compounded profit, holding turnover fixed."""
    if not any(flow):
        return None
    if gain <= 0:
        return 0.0
    # The wealth multiplier for an extra rate c is product(1 - c * q).
    # log(1 - x) <= -x bounds the root. Stop before any factor goes negative.
    with np.errstate(over="ignore", divide="ignore"):
        q = np.asarray(flow) / (1 + np.asarray(net))
        q = q[q > 0]
        if not len(q) or not math.isfinite(float(q.sum())):
            raise MetricsError("Cannot resolve break-even cost at this scale")
        profit = math.log1p(gain)
        lo, hi = 0.0, min(profit / float(q.sum()), 1 / float(q.max()))
        if not math.isfinite(hi * 10000):
            raise MetricsError("Cannot resolve break-even cost at this scale")
        for _ in range(44):
            mid = (lo + hi) / 2
            if profit + np.log1p(-mid * q).sum() > 0:
                lo = mid
            else:
                hi = mid
    return hi * 10000


def _recovery_source(bars: pl.Series, longest: int, budget: int) -> int | None:
    """Prefer the first recovery of a longest run if the full delay budget fits."""
    run = 0
    for i, depth in enumerate(to_drawdown_series(bars)):
        if depth < 0:
            run += 1
        else:
            if run == longest and run and i + budget < len(bars):
                return i
            run = 0
    return None  # use the search's largest-gain rule


def strategy_fragility_report(
    strategy: pl.Series | StrategyPositions,
    *,
    horizons: Sequence[int],
    confidence: float = 0.95,
    remove_best: int = 1,
    traded_notional: pl.Series | None = None,
    extra_cost_bps: float | None = None,
    stress_returns: pl.Series | None = None,
    loss_budget: float | None = None,
    daily_search_budget: int | None = None,
) -> StrategyFragilityReport:
    """Diagnose a net strategy series or replay a signed target path from flat.

    Each observation is one bar at the caller's frequency. For realized net
    returns, supply absolute fills / opening NAV to test incremental cost.
    For positions, charge full drift-adjusted trades and short carry, then
    separately delay targets by one bar and recompute trades and costs.
    Extra friction defaults to 1 bp at fixed turnover when available.

    Zero up to remove_best positive bars in place. Optional stress history
    uses the same frequency and a common ES loss budget across horizons.
    Only request daily_search_budget for eligible default daily profiles.
    This reorders realized returns independently of the target delay.
    """
    if isinstance(remove_best, bool) or not isinstance(remove_best, int) or remove_best < 1:
        raise MetricsError("Expected a positive integer number of best bars")
    if (stress_returns is None) != (loss_budget is None):
        raise MetricsError("Provide stress returns and loss budget together")
    summary = delayed = trading = search = None
    flow = None
    if isinstance(strategy, StrategyPositions):
        if traded_notional is not None:
            raise MetricsError("Provide observed turnover only with net returns")
        net, flow, summary = _model(strategy, False)
        delayed = _scenario(_model(strategy, True)[0], horizons, confidence)
    else:
        net = _bars(strategy)
        if traded_notional is not None:
            flow = _bars(traded_notional)
            if len(flow) != len(net) or min(flow) < 0:
                raise MetricsError("Expected one nonnegative traded notional per bar")
        elif extra_cost_bps is not None:
            raise MetricsError("Extra costs require traded notional or positions")
    baseline = _scenario(net, horizons, confidence)
    if baseline.ruin_bar is not None:
        raise MetricsError(f"Baseline insolvent at bar {baseline.ruin_bar}")
    if flow is not None:
        bps = _nonnegative(1.0 if extra_cost_bps is None else extra_cost_bps)
        total = sum(flow)
        if not math.isfinite(total):
            raise MetricsError("Nonfinite total traded notional")
        stressed = [x - t * (bps / 10000) for x, t in zip(net, flow, strict=True)]
        trading = TradingActivity(
            tuple(flow),
            total,
            sum(t > 0 for t in flow),
            _break_even(net, flow, baseline.total_return or 0.0),
            bps,
            _scenario(stressed, horizons, confidence),
        )
    gains = [i for i, x in enumerate(net) if x > 0]
    best = tuple(sorted(gains, key=net.__getitem__, reverse=True)[:remove_best])
    trimmed = net.copy()
    for i in best:
        trimmed[i] = 0.0
    without = _scenario(trimmed, horizons, confidence) if best else baseline
    bars = pl.Series(net)
    stress: tuple[ReverseStressResult, ...] = ()
    if stress_returns is not None and loss_budget is not None:
        other = pl.Series(_bars(stress_returns))
        stress = tuple(
            reverse_stress_test(
                bars, other, horizon=h, confidence=confidence, loss_budget=loss_budget
            )
            for h in horizons
        )
    if daily_search_budget is not None:
        if (
            isinstance(daily_search_budget, bool)
            or not isinstance(daily_search_budget, int)
            or daily_search_budget < 1
        ):
            raise MetricsError("Expected a positive integer daily search budget")
        source = _recovery_source(bars, baseline.longest_underwater or 0, daily_search_budget)
        search = counterexample_search(
            bars,
            horizons=horizons,
            confidence=confidence,
            move_index=source,
            max_candidates=daily_search_budget,
        )
    return StrategyFragilityReport(
        tuple(net), baseline, best, without, trading, summary, delayed, stress, search
    )
