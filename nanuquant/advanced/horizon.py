"""Historical expected shortfall on overlapping, compounded holding periods."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import NamedTuple

import numpy as np
import polars as pl
from numpy.typing import NDArray

from nanuquant.core.validation import validate_returns
from nanuquant.exceptions import InsufficientDataError, MetricsError

_Vector = NDArray[np.float64]


class HorizonRisk(NamedTuple):
    """One horizon in observation units. Positive losses and half-open window bounds."""

    horizon: int
    confidence: float
    valid_windows: int
    skipped_windows: int
    expected_shortfall: float
    cutoff_loss: float
    tail_mass: float
    tail_count: float
    worst_loss: float
    worst_start: int
    worst_end: int


def _tail_count(total: float, confidence: float) -> float:
    # e.g. 20 * (1 - 0.95) rounds above 1. Check the implied probability
    # before snapping so a distinct adjacent confidence stays distinct.
    count = total * (1 - confidence)
    nearest = round(count)
    if nearest > 0 and (total - nearest) / total == confidence:
        return float(nearest)
    return count


def _weighted_tail(
    losses: _Vector, weights: _Vector | None, confidence: float
) -> tuple[float, float, _Vector]:
    """Consume the worst mass, sharing the boundary pro rata in original order."""
    if weights is None:
        target = _tail_count(len(losses), confidence)
        rank = len(losses) - math.ceil(target)
        cutoff = float(np.partition(losses, rank)[rank])
        above = losses > cutoff
        tied = losses == cutoff
        shares = above.astype(np.float64)
        shares[tied] = (target - np.count_nonzero(above)) / np.count_nonzero(tied)
    else:
        if (
            weights.shape != losses.shape
            or not np.isfinite(weights).all()
            or (weights < 0).any()
            or not (weights > 0).any()
        ):
            raise MetricsError("Expected nonnegative weights with positive total mass")
        # Weights need not be probabilities. Scale them to keep their sum finite.
        weights = weights / weights.max()
        order = np.argsort(-losses, kind="stable")
        order = order[weights[order] > 0]
        cumulative = weights[order].cumsum()
        total = float(cumulative[-1])
        target = total * (1 - confidence)
        boundary = int(cumulative.searchsorted(target))
        # A normalized weight of 0.05 fills the 95% tail exactly. Subtracting
        # the confidence first can otherwise select the next distinct loss.
        if boundary and 1 - cumulative[boundary - 1] / total == confidence:
            boundary -= 1
            target = float(cumulative[boundary])
        cutoff = float(losses[order[boundary]])
        tied = losses == cutoff
        shares = np.where(losses > cutoff, weights, 0.0)
        shares[tied] = weights[tied] * ((target - shares.sum()) / weights[tied].sum())
    shares /= target
    # Scale the selected observations so the sum cannot overflow even when
    # the weighted average is finite. Ignore zero-mass outliers.
    selected = shares > 0
    values = losses[selected]
    scale = float(np.abs(values).max())
    mean = float(np.sum((values / scale) * shares[selected])) if scale else 0.0
    return min(1.0, max(-1.0, mean)) * scale, cutoff, shares


def _window_losses(values: _Vector, h: int) -> _Vector:
    """One loss per original start index. NaN marks a window crossing a gap."""
    if h == 1:
        return -values
    n = len(values) - h + 1
    gross = 1 + values
    wealth = np.ones(n)
    unsafe = np.zeros(n, dtype=bool)
    # Multiply left to right across all starts without materializing an n-by-h matrix.
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        for offset in range(h):
            wealth *= gross[offset : offset + n]
            unsafe |= (wealth < np.finfo(float).tiny) | np.isinf(wealth)
    if unsafe.any():
        # A genuine zero factor dominates overflow. A missing row always takes
        # precedence, including in a window containing a complete loss.
        zeros = np.concatenate(([0], np.cumsum(gross == 0)))
        ruin = zeros[h:] != zeros[:-h]
        gaps = np.concatenate(([0], np.cumsum(np.isnan(values))))
        missing = gaps[h:] != gaps[:-h]
        if (unsafe & ~ruin & ~missing).any():
            raise MetricsError("Holding-period product overflow or underflow")
        wealth[ruin] = 0
        wealth[missing] = np.nan
    return 1 - wealth


def _horizon_row(values: _Vector, h: int, confidence: float) -> HorizonRisk:
    losses = _window_losses(values, h)
    valid = losses[~np.isnan(losses)]
    if not len(valid):
        raise InsufficientDataError(1, 0, f"complete windows of length {h}")
    start = int(np.nanargmax(losses))
    es, cutoff, _ = _weighted_tail(valid, None, confidence)
    return HorizonRisk(
        h,
        confidence,
        len(valid),
        len(losses) - len(valid),
        es,
        cutoff,
        1 - confidence,
        _tail_count(len(valid), confidence),
        float(losses[start]),
        start,
        start + h,
    )


def _horizon_inputs(
    returns: pl.Series, horizons: Sequence[int], confidence: float
) -> tuple[_Vector, tuple[int, ...]]:
    if not isinstance(returns, pl.Series):
        raise TypeError("Expected a Polars Series")
    data = validate_returns(returns, drop_nulls=False).cast(pl.Float64)
    if not isinstance(confidence, (float, int, np.floating)) or not 0 < confidence < 1:
        raise MetricsError("Confidence must be strictly between 0 and 1")
    if not isinstance(horizons, Sequence) or not horizons or isinstance(horizons, (str, bytes)):
        raise MetricsError("Expected a nonempty sequence of horizons")
    if any(isinstance(h, bool) or not isinstance(h, (int, np.integer)) or h <= 0 for h in horizons):
        raise MetricsError("Horizons must be positive integers")
    periods = tuple(int(h) for h in horizons)
    if len(set(periods)) != len(periods):
        raise MetricsError("Horizons must be distinct")
    for h in periods:
        if h > len(data):
            raise InsufficientDataError(h, len(data), "horizon_risk")
    values = data.to_numpy()
    if np.isinf(values).any() or (values < -1).any():
        raise MetricsError("Expected finite simple returns at or above -1, or gaps")
    return values, periods


def horizon_risk(
    returns: pl.Series, *, horizons: Sequence[int], confidence: float = 0.95
) -> tuple[HorizonRisk, ...]:
    """Calculate empirical loss and ES for each requested holding period.

    Compound overlapping windows of decimal simple returns. Skip windows
    containing null or NaN without moving their neighbors. A return of -1
    gives a complete loss. Require finite inputs otherwise and at least one
    valid window per distinct positive horizon. Retain caller order.

    Tail mass is 1 - confidence. Only the necessary fraction of the cutoff
    group contributes. Worst bounds are zero-based, end-exclusive and select
    the earliest tie. Overlapping observations are not independent scenarios.
    """
    values, periods = _horizon_inputs(returns, horizons, confidence)
    return tuple(_horizon_row(values, h, float(confidence)) for h in periods)
