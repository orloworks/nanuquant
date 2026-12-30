"""Re-evaluate a trading strategy under changed execution and account state."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from numbers import Real
from typing import Any, NamedTuple

import numpy as np
import polars as pl
from numpy.typing import NDArray

from nanuquant.advanced.fragility_report import (
    FragilityScenario,
    PositionSummary,
    _nonnegative,
    _PositionBook,
    _scenario,
)
from nanuquant.advanced.horizon import _horizon_inputs
from nanuquant.exceptions import MetricsError

_Vector = tuple[float, ...]
_Target = _Vector | None


class ExecutionScenario(NamedTuple):
    """Stress a baseline with delay, extra cost and scalar or bar-by-asset fills."""

    name: str
    delay_bars: int = 0
    extra_cost_bps: float = 0
    fill_fraction: float | pl.DataFrame = 1


class ReplayBar(NamedTuple):
    """One completed bar. Signed fills and holdings use this bar's opening equity."""

    bar: int
    asset_returns: _Vector
    target: _Target
    source_bar: int | None
    due_target: _Target
    fills: _Vector
    held: _Vector
    execution_cost: float
    borrow_cost: float
    net_return: float
    equity: float


class ReplayState(NamedTuple):
    """Information available before deciding and executing trades at this open."""

    bar: int
    equity: float
    peak_equity: float
    drawdown: float
    weights: _Vector
    previous: ReplayBar | None


class ReplayRun(NamedTuple):
    """One strategy path, including the first insolvent bar if any."""

    risk: FragilityScenario
    positions: PositionSummary
    net_returns: _Vector
    traded_notional: _Vector
    total_traded_notional: float
    bars: tuple[ReplayBar, ...]


class ReplayComparison(NamedTuple):
    """Compare changed decisions with the original decisions under identical execution."""

    name: str
    fixed: FragilityScenario
    replayed: ReplayRun
    changed_decisions: int
    first_changed_bar: int | None
    feedback_return_delta: float | None


class StrategyReplay(NamedTuple):
    """The immediate baseline and each requested independent stress run."""

    baseline: ReplayRun
    scenarios: tuple[ReplayComparison, ...]


class _Execution(NamedTuple):
    name: str
    delay: int
    cost: float
    fractions: float | tuple[_Vector, ...]


_Decision = Sequence[float] | NDArray[np.number[Any]] | pl.Series | None
_Decide = Callable[[ReplayState], _Decision]


def _matrix(frame: pl.DataFrame, *, fills: bool) -> tuple[_Vector, ...]:
    if not isinstance(frame, pl.DataFrame) or not frame.width or not frame.height:
        raise MetricsError("Expected a nonempty bar-by-asset frame")
    if any(not dtype.is_numeric() for dtype in frame.dtypes):
        raise TypeError("Expected numeric asset returns and fill fractions")
    rows = tuple(frame.cast(pl.Float64).iter_rows())
    for row in rows:
        for x in row:
            if x is None or not math.isfinite(x):
                raise MetricsError("Expected complete, finite bars")
            if fills and not 0 <= x <= 1:
                raise MetricsError("Expected fill fractions in [0, 1]")
            if not fills and x < -1:
                raise MetricsError("Expected asset returns at or above -1")
    return rows


def _execution(spec: ExecutionScenario, market: pl.DataFrame, cost: float) -> _Execution:
    if (
        not isinstance(spec, ExecutionScenario)
        or not isinstance(spec.name, str)
        or not spec.name.strip()
    ):
        raise MetricsError("Each execution scenario requires a name")
    delay = spec.delay_bars
    if isinstance(delay, bool) or not isinstance(delay, int) or not 0 <= delay < 2**53:
        raise MetricsError("Expected a nonnegative integer delay")
    fill = spec.fill_fraction
    fractions: float | tuple[_Vector, ...]
    if isinstance(fill, pl.DataFrame):
        if market.columns != fill.columns or market.shape != fill.shape:
            raise MetricsError("Align fill fractions to the asset return columns and bars")
        fractions = _matrix(fill, fills=True)
    elif isinstance(fill, bool) or not isinstance(fill, Real) or not 0 <= fill <= 1:
        raise MetricsError("Expected a fill fraction in [0, 1]")
    else:
        fractions = float(fill)
    return _Execution(
        spec.name, delay, _nonnegative(cost + _nonnegative(spec.extra_cost_bps)), fractions
    )


def _target(value: _Decision, width: int, bar: int) -> _Target:
    if value is None:
        return None
    if isinstance(value, pl.Series):
        value = value.to_list()
    if isinstance(value, np.ndarray):
        if value.ndim != 1:
            raise MetricsError(f"Expected a one-dimensional target at bar {bar}")
        value = value.tolist()
    if (
        not isinstance(value, Sequence)
        or len(value) != width
        or any(
            isinstance(x, bool) or not isinstance(x, Real) or not math.isfinite(x) for x in value
        )
    ):
        raise MetricsError(f"Expected one finite target per asset or None at bar {bar}")
    return tuple(float(x) for x in value)


def _fill(start: _Vector, target: _Target, fractions: float | _Vector) -> _Vector:
    if target is None:
        return start
    if isinstance(fractions, float):
        if fractions == 1:
            return target
        if fractions == 0:
            return start
        fractions = (fractions,) * len(start)
    return tuple(
        b if f == 1 else a if f == 0 else a + f * (b - a)
        for a, b, f in zip(start, target, fractions, strict=True)
    )


def strategy_replay(
    asset_returns: pl.DataFrame,
    strategy_factory: Callable[[], _Decide],
    *,
    horizons: Sequence[int],
    scenarios: Sequence[ExecutionScenario] = (ExecutionScenario("delayed", delay_bars=1),),
    confidence: float = 0.95,
    initial_equity: float = 1,
    cost_bps: float = 0,
    short_borrow_bps_per_bar: float = 0,
    trace: bool = False,
) -> StrategyReplay:
    """Run a fresh strategy for the baseline and every execution scenario.

    The factory returns a synchronous decision function. At each opening it
    receives the drifted account and the last completed bar. Return signed
    target weights or None to submit nothing. A target due now executes after
    the decision against current equity. Unfilled amounts expire. A zero
    vector requests liquidation. No terminal trade is implied.

    Compare each rerun with the original decisions under the same fills,
    delay and charges. The default stress delays by one bar. Request trace
    to keep the complete decision and fill records.
    """
    market = _matrix(asset_returns, fills=False)
    _, periods = _horizon_inputs(asset_returns.to_series(0), horizons, confidence)
    if not callable(strategy_factory) or not isinstance(trace, bool):
        raise TypeError("Expected a strategy factory and a boolean trace flag")
    if (
        isinstance(initial_equity, bool)
        or not isinstance(initial_equity, Real)
        or not math.isfinite(initial_equity)
        or initial_equity <= 0
    ):
        raise MetricsError("Expected finite positive initial equity")
    initial = float(initial_equity)
    cost = _nonnegative(cost_bps)
    borrow = _nonnegative(short_borrow_bps_per_bar)
    specs = tuple(_execution(spec, asset_returns, cost) for spec in scenarios)
    if len({s.name for s in specs}) != len(specs):
        raise MetricsError("Execution scenario names must be distinct")
    width = len(market[0])

    def simulate(
        spec: _Execution, frozen: list[_Target] | None = None
    ) -> tuple[ReplayRun, list[_Target]]:
        ledger = _PositionBook(width, spec.cost, borrow)
        equity = peak = initial
        previous: ReplayBar | None = None
        history: list[ReplayBar] = []
        decisions: list[_Target] = [] if frozen is None else frozen
        decide = strategy_factory() if frozen is None else None
        if frozen is None and not callable(decide):
            raise TypeError("Strategy factory must return a decision function")
        for t, moves in enumerate(market):
            start = ledger.drift
            if decide is not None:
                state = ReplayState(t, equity, peak, equity / peak - 1, start, previous)
                decisions.append(_target(decide(state), width, t))
            source = t - spec.delay
            due = decisions[source] if source >= 0 else None
            fraction = spec.fractions if isinstance(spec.fractions, float) else spec.fractions[t]
            held = _fill(start, due, fraction)
            net, fee, funding = ledger.settle(held, moves)
            equity *= 1 + net
            if not math.isfinite(equity) or (equity <= 0 and net > -1):
                raise MetricsError(f"Cannot resolve account equity at bar {t}")
            peak = max(peak, equity)
            if decide is not None:
                previous = ReplayBar(
                    t,
                    moves,
                    decisions[t],
                    source if due is not None else None,
                    due,
                    tuple(b - a for a, b in zip(start, held, strict=True)),
                    held,
                    fee,
                    funding,
                    net,
                    equity,
                )
                if trace:
                    history.append(previous)
            if net <= -1:
                break
        risk = _scenario(ledger.net, periods, confidence)
        total = sum(ledger.traded)
        if not math.isfinite(total):
            raise MetricsError("Nonfinite total traded notional")
        return ReplayRun(
            risk, ledger.summary(), tuple(ledger.net), tuple(ledger.traded), total, tuple(history)
        ), decisions

    baseline, original = simulate(_Execution("baseline", 0, cost, 1.0))
    if baseline.risk.ruin_bar is not None:
        raise MetricsError(f"Baseline insolvent at bar {baseline.risk.ruin_bar}")
    comparisons = []
    for spec in specs:
        replayed, decisions = simulate(spec)
        changed = 0
        first = None
        for t, decision in enumerate(decisions):
            if decision != original[t]:
                changed += 1
                if first is None:
                    first = t
        # Identical decisions through the end or ruin imply identical execution.
        fixed = simulate(spec, original)[0].risk if changed else replayed.risk
        a, b = replayed.risk.total_return, fixed.total_return
        delta = a - b if a is not None and b is not None else None
        comparisons.append(ReplayComparison(spec.name, fixed, replayed, changed, first, delta))
    return StrategyReplay(baseline, tuple(comparisons))
