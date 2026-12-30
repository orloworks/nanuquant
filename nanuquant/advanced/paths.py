"""Replay a supplied ordering of daily returns."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any, NamedTuple

import numpy as np
import polars as pl
from numpy.typing import NDArray

from nanuquant.advanced._daily import daily_metrics
from nanuquant.advanced.horizon import HorizonRisk, horizon_risk
from nanuquant.config import get_config
from nanuquant.core.risk import to_drawdown_series
from nanuquant.core.validation import validate_min_length, validate_returns
from nanuquant.exceptions import MetricsError


class PathEpisode(NamedTuple):
    """Deepest drawdown. A null peak denotes starting capital."""

    peak_index: int | None
    trough_index: int
    recovery_index: int | None
    recovery_periods: int | None
    open: bool
    depth: float


class PathSummary(NamedTuple):
    """Daily metrics and recovery statistics for one ordering."""

    metrics: dict[str, float]
    deepest: PathEpisode | None
    longest_underwater: int
    horizons: tuple[HorizonRisk, ...] = ()


class PathSensitivity(NamedTuple):
    """Both paths with after-minus-before differences in daily profile order."""

    before: PathSummary
    after: PathSummary
    deltas: dict[str, float]
    changed_metrics: tuple[str, ...]


def _recovery(data: pl.Series) -> tuple[PathEpisode | None, int]:
    dd = to_drawdown_series(data).to_numpy()
    if not np.isfinite(dd).all() or dd.min() <= -1:
        raise MetricsError("Cannot resolve drawdown at this wealth scale")
    trough = int(dd.argmin())  # first occurrence breaks ties
    if dd[trough] == 0:
        return None, 0

    # Consecutive peaks delimit underwater runs. The end sentinel includes
    # the last observation of an open run without treating it as a recovery.
    peaks = np.flatnonzero(dd == 0)
    bounds = np.concatenate(([-1], peaks, [len(dd)]))
    longest = int(np.diff(bounds).max()) - 1
    right = int(bounds.searchsorted(trough))
    peak, end = int(bounds[right - 1]), int(bounds[right])
    recovered = end < len(dd)
    episode = PathEpisode(
        peak if peak >= 0 else None,
        trough,
        end if recovered else None,
        end - trough if recovered else None,
        not recovered,
        float(dd[trough]),
    )
    return episode, longest


def _path_data(returns: pl.Series) -> pl.Series:
    if not isinstance(returns, pl.Series):
        raise TypeError("Expected a Polars Series")
    data = validate_returns(returns, drop_nulls=False).cast(pl.Float64)
    validate_min_length(data, 4, "path_sensitivity")
    if data.null_count() or not data.is_finite().all() or (data <= -1).any():
        raise MetricsError("Replay requires finite simple returns above -1")
    config = get_config()
    if (
        config.periods_per_year != 252
        or config.risk_free_rate != 0
        or config.ddof != 1
        or config.var_confidence != 0.95
    ):
        raise MetricsError("Replay requires default daily settings")
    return data


def _profile(data: pl.Series) -> dict[str, float]:
    try:
        metrics = daily_metrics(data)
    except ArithmeticError as error:
        raise MetricsError("Cannot compute finite daily metrics") from error
    for name, value in metrics.items():
        if not math.isfinite(value):
            raise MetricsError(f"Nonfinite daily metric: {name}")
    return metrics


def _outside(value: float, reference: float) -> bool:
    return abs(value - reference) > 1e-12 + 1e-9 * abs(reference)


def _summary(data: pl.Series, horizons: Sequence[int] | None, confidence: float) -> PathSummary:
    rows = () if horizons is None else horizon_risk(data, horizons=horizons, confidence=confidence)
    deepest, longest = _recovery(data)
    metrics = _profile(data)
    return PathSummary(metrics, deepest, longest, rows)


def path_sensitivity(
    returns: pl.Series,
    order: Sequence[int] | NDArray[np.integer[Any]],
    *,
    horizons: Sequence[int] | None = None,
    confidence: float = 0.95,
) -> PathSensitivity:
    """Compare daily returns with a supplied zero-based permutation.

    Position j in the replay takes returns[order[j]]. Require at least four
    complete simple returns above -1, default daily settings and finite reports.
    Durations count observations. Recovery is the first return to the peak or
    higher. An unrecovered trough has no recovery index or duration.

    A metric changes if its absolute delta exceeds 1e-12 + 1e-9 * abs(before).
    Optional horizons add holding-period risk to each summary. Confidence
    applies only to those rows. The original series and order are left unchanged.
    """
    data = _path_data(returns)
    if not isinstance(order, (Sequence, np.ndarray)) or isinstance(order, (str, bytes)):
        raise TypeError("Expected a sequence of integer indices")
    if isinstance(order, np.ndarray) and order.ndim != 1:
        raise MetricsError("Expected a one-dimensional permutation")
    if len(order) != len(data):
        raise MetricsError("Expected one index per return")
    seen = bytearray(len(data))
    indices = []
    for i in order:
        if (
            isinstance(i, bool)
            or not isinstance(i, (int, np.integer))
            or not 0 <= i < len(data)
            or seen[i]
        ):
            raise MetricsError("Expected a zero-based permutation")
        seen[i] = 1
        indices.append(int(i))
    if horizons is None and confidence != 0.95:
        raise MetricsError("Supply horizons when setting tail confidence")
    before = _summary(data, horizons, confidence)
    after = _summary(data.gather(indices), horizons, confidence)
    deltas = {k: after.metrics[k] - v for k, v in before.metrics.items()}
    if not all(map(math.isfinite, deltas.values())):
        raise MetricsError("Nonfinite metric delta")
    changed = tuple(k for k, value in before.metrics.items() if _outside(after.metrics[k], value))
    return PathSensitivity(before, after, deltas, changed)
