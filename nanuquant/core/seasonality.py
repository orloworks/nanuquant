"""Classical seasonal decomposition, adapted from gs-quant. See NOTICE."""

from __future__ import annotations

from calendar import monthrange
from datetime import date, timedelta
from numbers import Integral
from typing import Literal

import numpy as np
import numpy.typing as npt
import polars as pl

from nanuquant.core.utils import to_float_series
from nanuquant.core.validation import _calendar_days, validate_returns

SeasonalFrequency = Literal["week", "month", "quarter", "year"]
SeasonalModel = Literal["additive", "multiplicative"]
_DAILY_PERIODS = {"week": 7, "month": 30, "quarter": 91, "year": 365}


def _infer_grid(dates: list[date], freq: SeasonalFrequency) -> tuple[int, list[date]]:
    if len(dates) < 2:
        raise ValueError("series must have two complete cycles")
    gaps = [(b - a).days for a, b in zip(dates[:-1], dates[1:], strict=True)]
    months = [d.year * 12 + d.month for d in dates]
    month_steps = {b - a for a, b in zip(months[:-1], months[1:], strict=True)}
    same_day = len({d.day for d in dates}) == 1
    month_end = all(d.day == monthrange(d.year, d.month)[1] for d in dates)
    if month_steps == {1} and (same_day or month_end):
        compatible = {"quarter": 3, "year": 12}
    elif month_steps == {3} and (same_day or month_end):
        compatible = {"year": 4}
    elif all(gap == 7 for gap in gaps):
        compatible = {"month": 4, "quarter": 13, "year": 52}
    elif max(gaps) <= 7:
        weekdays_only = (
            freq == "week"
            and (dates[-1] - dates[0]).days >= 7
            and all(d.weekday() < 5 for d in dates)
        )
        grid = [dates[0] + timedelta(days=i) for i in range(sum(gaps) + 1)]
        if weekdays_only:
            grid = [day for day in grid if day.weekday() < 5]
        return (5 if weekdays_only else _DAILY_PERIODS[freq]), grid
    else:
        raise ValueError("cannot infer a supported cadence; supply period explicitly")
    if freq not in compatible:
        raise ValueError(f"{freq} cycle is incompatible with the observation cadence")
    return compatible[freq], dates


def _decompose(
    values: pl.Series,
    period: int | None,
    dates: pl.Series | None,
    freq: SeasonalFrequency,
    method: SeasonalModel,
    *,
    adjusted: bool,
) -> pl.Series:
    if method not in ("additive", "multiplicative"):
        raise ValueError("method must be additive or multiplicative")
    if freq not in _DAILY_PERIODS:
        raise ValueError("freq must be week, month, quarter, or year")
    x: npt.NDArray[np.float64] = to_float_series(
        validate_returns(values, allow_empty=True, drop_nulls=False)
    ).to_numpy()
    if not np.isfinite(x).all() or (method == "multiplicative" and (x <= 0).any()):
        raise ValueError("values must be finite and, for the multiplicative model, positive")
    positions = None
    days = _calendar_days(dates, len(x)) if dates is not None else None
    if period is None:
        if days is None:
            raise ValueError("supply either a period or dates for period inference")
        period, grid = _infer_grid(days, freq)
        if grid != days:
            lookup = {day: i for i, day in enumerate(grid)}
            positions = [lookup[day] for day in days]
            source = np.searchsorted(positions, np.arange(len(grid)), side="right") - 1
            x = x[source]
    if isinstance(period, bool) or not isinstance(period, Integral) or period < 2:
        raise ValueError("period must be an integer of at least 2")
    if len(x) < 2 * period:
        raise ValueError("series must have two complete cycles")

    # An even period averages two adjacent moving averages to center the filter.
    half = period // 2
    weights = np.full(period + (period % 2 == 0), 1.0 / period)
    if period % 2 == 0:
        weights[[0, -1]] /= 2
    center = np.convolve(x, weights, mode="valid")
    result = np.full(len(x), np.nan)
    if adjusted:
        interior = x[half:-half]
        detrended = interior - center if method == "additive" else interior / center
        phases = (np.arange(len(center)) + half) % period
        seasonal = np.bincount(phases, weights=detrended) / np.bincount(phases)
        if method == "additive":
            result[half:-half] = interior - (seasonal[phases] - seasonal.mean())
        else:
            result[half:-half] = interior / (seasonal[phases] / seasonal.mean())
    else:
        result[half:-half] = center
    return pl.Series(values.name, result if positions is None else result[positions]).fill_nan(None)


def seasonally_adjusted(
    values: pl.Series,
    period: int | None = None,
    *,
    dates: pl.Series | None = None,
    freq: SeasonalFrequency = "year",
    method: SeasonalModel = "additive",
) -> pl.Series:
    """Remove a repeating seasonal component with classical decomposition.

    Supply a cycle length in observations or infer it from dated data and ``freq``.
    Short gaps in inferred daily grids are forward-filled for the calculation.
    The output follows the input rows, with nulls where the centered filter has
    insufficient observations. The filter uses future observations.
    """
    return _decompose(values, period, dates, freq, method, adjusted=True)


def trend(
    values: pl.Series,
    period: int | None = None,
    *,
    dates: pl.Series | None = None,
    freq: SeasonalFrequency = "year",
    method: SeasonalModel = "additive",
) -> pl.Series:
    """Return the centered moving-average trend of the seasonal decomposition."""
    return _decompose(values, period, dates, freq, method, adjusted=False)
