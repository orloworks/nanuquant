"""Reverse stress testing on mixtures of historical holding-period windows."""

from __future__ import annotations

from typing import NamedTuple

import numpy as np
import polars as pl

from nanuquant.advanced._exact import stress_interval
from nanuquant.advanced.horizon import _horizon_inputs, _Vector, _weighted_tail, _window_losses
from nanuquant.exceptions import InsufficientDataError, MetricsError


class StressOffset(NamedTuple):
    """One non-overlapping subset indexed by original start modulo horizon."""

    offset: int
    baseline_windows: int
    stress_windows: int
    baseline_skipped: int
    stress_skipped: int
    baseline_es: float | None
    stress_es: float | None
    interval: tuple[float, float] | None
    first_weight: float | None
    reason: str | None


class ReverseStressResult(NamedTuple):
    """Closed set of stress weights meeting or exceeding a loss budget."""

    horizon: int
    loss_budget: float
    confidence: float
    baseline_windows: int
    stress_windows: int
    baseline_skipped: int
    stress_skipped: int
    baseline_es: float
    stress_es: float
    interval: tuple[float, float] | None
    first_weight: float | None
    offsets: tuple[StressOffset, ...]
    offset_range: tuple[float, float] | None


def _interval(
    base: _Vector, stress: _Vector, budget: float, confidence: float
) -> tuple[float, float] | None:
    return stress_interval(np.sort(base).tolist(), np.sort(stress).tolist(), budget, confidence)


def _sample(x: _Vector, y: _Vector, budget: float, confidence: float, offset: int) -> StressOffset:
    base = x[~np.isnan(x)]
    stress = y[~np.isnan(y)]
    m, n = len(base), len(stress)
    counts = (m, n, len(x) - m, len(y) - n)
    if not m or not n:
        return StressOffset(offset, *counts, None, None, None, None, "no_complete_windows")
    interval = _interval(base, stress, budget, confidence)
    return StressOffset(
        offset,
        *counts,
        _weighted_tail(base, None, confidence)[0],
        _weighted_tail(stress, None, confidence)[0],
        interval,
        interval[0] if interval is not None else None,
        None,
    )


def reverse_stress_test(
    baseline: pl.Series,
    stress: pl.Series,
    *,
    horizon: int,
    loss_budget: float,
    confidence: float = 0.95,
    offsets: bool = False,
) -> ReverseStressResult:
    """Find every stress weight w with mixture ES at least loss_budget.

    Form overlapping windows within each history. Allocate mass 1-w to the
    baseline and w to stress, uniformly over complete windows within each.
    The interval is closed or None. A weight is a hypothetical mixture share.

    With offsets=True, also sample every horizon-th original start at each
    offset. offset_range spans the first qualifying weights that exist.
    """
    if (
        isinstance(loss_budget, bool)
        or not isinstance(loss_budget, (int, float, np.floating))
        or not 0 <= loss_budget <= np.finfo(float).max
    ):
        raise MetricsError("Loss budget must be finite and nonnegative")
    if not isinstance(offsets, bool):
        raise MetricsError("Offsets must be boolean")
    base, (h,) = _horizon_inputs(baseline, [horizon], confidence)
    crisis, _ = _horizon_inputs(stress, [horizon], confidence)
    budget, c = float(loss_budget), float(confidence)
    x, y = _window_losses(base, h), _window_losses(crisis, h)
    row = _sample(x, y, budget, c, 0)
    if row.baseline_es is None or row.stress_es is None:
        group = "baseline" if not row.baseline_windows else "stress"
        raise InsufficientDataError(1, 0, f"complete {group} windows of length {h}")
    rows = tuple(_sample(x[i::h], y[i::h], budget, c, i) for i in range(h)) if offsets else ()
    first = [r.first_weight for r in rows if r.first_weight is not None]
    return ReverseStressResult(
        h,
        budget,
        c,
        row.baseline_windows,
        row.stress_windows,
        row.baseline_skipped,
        row.stress_skipped,
        row.baseline_es,
        row.stress_es,
        row.interval,
        row.first_weight,
        rows,
        (min(first), max(first)) if first else None,
    )
