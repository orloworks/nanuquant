"""Timeseries analysis for nanuquant.

This module provides functions that return Series or DataFrames rather than scalars,
designed for tearsheet generation, visualization, and multi-period analysis.

All implementations use native Polars operations for optimal performance.
"""

from __future__ import annotations

import math
import numbers
from collections.abc import Sequence
from typing import Any

import numpy as np
import polars as pl

from nanuquant.core.distribution import kurtosis, skewness
from nanuquant.core.risk import to_drawdown_series
from nanuquant.core.utils import compound_returns, synthetic_dates, to_float_series
from nanuquant.core.validation import align_dates, validate_probability, validate_returns


def yearly_returns(
    returns: pl.Series,
    *,
    dates: pl.Series | None = None,
    compounded: bool = True,
) -> pl.DataFrame:
    """Calculate yearly returns for tearsheet generation.

    Parameters
    ----------
    returns : pl.Series
        Period returns.
    dates : pl.Series, optional
        Date series corresponding to returns. If None, assumes daily returns
        starting from 2020-01-01.
    compounded : bool, default True
        If True, compound returns within each year. If False, sum them.

    Returns
    -------
    pl.DataFrame
        DataFrame with columns: year, return.

    Examples
    --------
    >>> import polars as pl
    >>> from datetime import date
    >>> returns = pl.Series([0.01, -0.02, 0.015] * 365)
    >>> dates = pl.date_range(date(2020, 1, 1), date(2022, 12, 30), eager=True)[:len(returns)]
    >>> yearly_returns(returns, dates=dates)
    shape: (3, 2)
    ┌──────┬──────────┐
    │ year ┆ return   │
    │ ---  ┆ ---      │
    │ i32  ┆ f64      │
    ╞══════╪══════════╡
    │ 2020 ┆ ...      │
    │ 2021 ┆ ...      │
    │ 2022 ┆ ...      │
    └──────┴──────────┘
    """
    if dates is None:
        dates = synthetic_dates(len(returns))
    returns, dates = align_dates(returns, dates, allow_empty=True)
    if returns.is_empty():
        empty_df = pl.DataFrame({"year": [], "return": []})
        return empty_df.cast({"year": pl.Int32, "return": pl.Float64})

    returns = to_float_series(returns)

    df = pl.DataFrame(
        {
            "date": dates,
            "returns": returns,
        }
    )

    # Extract year
    df = df.with_columns(pl.col("date").dt.year().alias("year"))

    # Aggregate returns by year
    if compounded:
        yearly = df.group_by("year", maintain_order=True).agg(
            ((pl.col("returns") + 1).product() - 1).alias("return")
        )
    else:
        yearly = df.group_by("year", maintain_order=True).agg(
            pl.col("returns").sum().alias("return")
        )

    return yearly.sort("year")


def _grouped_returns(
    returns: pl.Series,
    dates: pl.Series | None,
    keys: dict[str, pl.Expr],
    compounded: bool,
) -> pl.DataFrame:
    """Aggregate returns into calendar periods named by ``keys``, oldest first."""
    if dates is None:
        dates = synthetic_dates(len(returns))
    returns, dates = align_dates(returns, dates, allow_empty=True)
    total = (pl.col("returns") + 1).product() - 1 if compounded else pl.col("returns").sum()
    return (
        pl.DataFrame({"date": dates, "returns": to_float_series(returns)})
        .with_columns(**keys)
        .group_by(list(keys), maintain_order=True)
        .agg(total.alias("return"))
        .sort(list(keys))
    )


def quarterly_returns(
    returns: pl.Series,
    *,
    dates: pl.Series | None = None,
    compounded: bool = True,
) -> pl.DataFrame:
    """Calculate calendar-quarter returns.

    Parameters
    ----------
    returns : pl.Series
        Period returns.
    dates : pl.Series, optional
        Date series corresponding to returns. If None, assumes daily returns
        starting from 2020-01-01.
    compounded : bool, default True
        If True, compound returns within each quarter. If False, sum them.

    Returns
    -------
    pl.DataFrame
        Columns year, quarter (1-4) and return, oldest first. Partial first and
        last quarters are kept.

    Examples
    --------
    >>> import polars as pl
    >>> from datetime import date
    >>> dates = pl.Series([date(2024, 3, 29), date(2024, 4, 1), date(2024, 4, 2)])
    >>> quarterly_returns(pl.Series([0.01, 0.02, -0.01]), dates=dates)["return"].round(6).to_list()
    [0.01, 0.0098]
    """
    keys = {"year": pl.col("date").dt.year(), "quarter": pl.col("date").dt.quarter()}
    return _grouped_returns(returns, dates, keys, compounded)


def weekly_returns(
    returns: pl.Series,
    *,
    dates: pl.Series | None = None,
    compounded: bool = True,
) -> pl.DataFrame:
    """Calculate ISO-week returns.

    Parameters
    ----------
    returns : pl.Series
        Period returns.
    dates : pl.Series, optional
        Date series corresponding to returns. If None, assumes daily returns
        starting from 2020-01-01.
    compounded : bool, default True
        If True, compound returns within each week. If False, sum them.

    Returns
    -------
    pl.DataFrame
        Columns year (the ISO year), week (ISO week number) and return, oldest
        first. Late-December days in week 1 belong to the next ISO year.

    Examples
    --------
    >>> import polars as pl
    >>> from datetime import date
    >>> dates = pl.Series([date(2024, 12, 27), date(2024, 12, 30), date(2024, 12, 31)])
    >>> weekly_returns(pl.Series([0.01, 0.02, -0.01]), dates=dates).rows()
    [(2024, 52, 0.01...), (2025, 1, 0.0098...)]
    """
    keys = {"year": pl.col("date").dt.iso_year(), "week": pl.col("date").dt.week()}
    return _grouped_returns(returns, dates, keys, compounded)


def drawdown_details(
    returns: pl.Series,
    *,
    top_n: int | None = None,
    dates: pl.Series | None = None,
) -> pl.DataFrame:
    """Get detailed information about every drawdown, or the top N.

    This is the "drawdown table" feature commonly found in fund fact sheets,
    showing start date, end date, depth, and duration of each drawdown period.

    Uses vectorized Polars operations for optimal performance.

    Parameters
    ----------
    returns : pl.Series
        Period returns.
    top_n : int, optional
        Number of drawdowns to return. None (the default) returns all of them.
        Either way they are sorted by depth, worst first.
    dates : pl.Series, optional
        Date series corresponding to returns. If None, returns use integer indices.

    Returns
    -------
    pl.DataFrame
        DataFrame with columns:
        - start: Date/index of the peak the drawdown fell from; null when that peak
          is the starting capital (the series lost from its first period)
        - valley: Date/index of maximum drawdown point
        - end: End date/index of drawdown (when recovered)
        - depth: Maximum drawdown depth (negative value)
        - length: Number of periods in drawdown
        - time_to_valley: Number of periods from the peak (start) to the valley
        - recovery: Number of periods to recover (None if not yet recovered)

        Positions (start/valley/end without dates) refer to the input, gaps
        included, so they line up with the caller's rows; length, time_to_valley
        and recovery count observed periods only, so a gap inside an episode
        doesn't add one.

    Examples
    --------
    >>> import polars as pl
    >>> returns = pl.Series([0.10, -0.15, -0.10, 0.05, 0.20, -0.25, 0.10])
    >>> drawdown_details(returns)
    shape: (1, 7)
    ┌───────┬────────┬─────┬───────────┬────────┬────────────────┬──────────┐
    │ start ┆ valley ┆ end ┆ depth     ┆ length ┆ time_to_valley ┆ recovery │
    │ ---   ┆ ---    ┆ --- ┆ ---       ┆ ---    ┆ ---            ┆ ---      │
    │ i64   ┆ i64    ┆ i64 ┆ f64       ┆ i64    ┆ i64            ┆ i64      │
    ╞═══════╪════════╪═════╪═══════════╪════════╪════════════════╪══════════╡
    │ 0     ┆ 5      ┆ 6   ┆ -0.277075 ┆ 7      ┆ 5              ┆ null     │
    └───────┴────────┴─────┴───────────┴────────┴────────────────┴──────────┘
    """
    # Without dates, report positions in the input series (missing returns included),
    # so the indices line up with the caller's data and with to_drawdown_series.
    if dates is None:
        dates = pl.int_range(0, len(returns), eager=True)
    returns, aligned = align_dates(returns, dates, allow_empty=True)
    dates = aligned if aligned is not None else dates
    empty = pl.DataFrame(
        {
            "start": pl.Series([], dtype=dates.dtype),
            "valley": pl.Series([], dtype=dates.dtype),
            "end": pl.Series([], dtype=dates.dtype),
            "depth": pl.Series([], dtype=pl.Float64),
            "length": pl.Series([], dtype=pl.Int64),
            "time_to_valley": pl.Series([], dtype=pl.Int64),
            "recovery": pl.Series([], dtype=pl.Int64),
        }
    )
    if returns.is_empty():
        return empty

    n = len(returns)
    drawdown = to_drawdown_series(returns)

    # Build a DataFrame for vectorized processing
    df = pl.DataFrame(
        {
            "idx": pl.arange(0, n, eager=True),
            "dd": drawdown,
        }
    )

    # Identify drawdown periods using run-length encoding
    # A new drawdown period starts when we transition from dd >= 0 to dd < 0
    df = df.with_columns(
        [
            (pl.col("dd") < 0).alias("in_dd"),
        ]
    )

    # Create group IDs for consecutive drawdown/non-drawdown periods
    df = df.with_columns(
        [
            (pl.col("in_dd") != pl.col("in_dd").shift(1))
            .fill_null(True)
            .cum_sum()
            .alias("period_id"),
        ]
    )

    # Filter to only drawdown periods (dd < 0)
    dd_periods = df.filter(pl.col("in_dd"))

    if dd_periods.is_empty():
        return empty

    # Aggregate each drawdown period to find start, valley, end, depth
    period_stats = dd_periods.group_by("period_id", maintain_order=True).agg(
        [
            pl.col("idx").min().alias("first_dd_idx"),
            pl.col("idx").max().alias("last_dd_idx"),
            pl.col("dd").min().alias("depth"),
            # Find the index where minimum drawdown occurred
            pl.col("idx").filter(pl.col("dd") == pl.col("dd").min()).first().alias("valley_idx"),
        ]
    )

    # Start is the peak, one index before the first drawdown period. For a series
    # that is in drawdown from its first period, that peak is the starting capital,
    # a virtual row at -1: its start is null ("inception") and its length counts
    # from it, as [0.0, -0.1, 0.2] does from its flat first day.
    period_stats = period_stats.with_columns(
        [
            (pl.col("first_dd_idx") - 1).alias("start_idx"),
        ]
    )

    # End is one index after last_dd_idx if recovered, otherwise last_dd_idx
    period_stats = period_stats.with_columns(
        [
            pl.when(pl.col("last_dd_idx") < n - 1)
            .then(pl.col("last_dd_idx") + 1)
            .otherwise(pl.col("last_dd_idx"))
            .alias("end_idx"),
            pl.when(pl.col("last_dd_idx") < n - 1).then(True).otherwise(False).alias("recovered"),
        ]
    )

    # Calculate length and recovery
    period_stats = period_stats.with_columns(
        [
            (pl.col("end_idx") - pl.col("start_idx") + 1).alias("length"),
            (pl.col("valley_idx") - pl.col("start_idx")).alias("time_to_valley"),
            pl.when(pl.col("recovered"))
            .then(pl.col("end_idx") - pl.col("valley_idx"))
            .otherwise(None)
            .alias("recovery"),
        ]
    )

    # Sort by depth (most negative first), then keep the top N if asked
    period_stats = period_stats.sort("depth", maintain_order=True)
    if top_n is not None:
        period_stats = period_stats.head(top_n)

    # Map indices to dates (or input positions)
    dates_list = dates.to_list()
    result = pl.DataFrame(
        {
            "start": [
                dates_list[int(i)] if i >= 0 else None for i in period_stats["start_idx"].to_list()
            ],
            "valley": [dates_list[int(i)] for i in period_stats["valley_idx"].to_list()],
            "end": [dates_list[int(i)] for i in period_stats["end_idx"].to_list()],
            "depth": period_stats["depth"].to_list(),
            "length": period_stats["length"].to_list(),
            "time_to_valley": period_stats["time_to_valley"].to_list(),
            "recovery": period_stats["recovery"].to_list(),
        },
        schema={
            "start": dates.dtype,
            "valley": dates.dtype,
            "end": dates.dtype,
            "depth": pl.Float64,
            "length": pl.Int64,
            "time_to_valley": pl.Int64,
            "recovery": pl.Int64,
        },
    )

    return result


def drawdown_stats(returns: pl.Series) -> dict[str, float]:
    """Summarise every drawdown episode: depth, duration, averages, current state.

    An episode starts at a peak in wealth (starting capital 1.0 included) and ends
    on the first period whose wealth is strictly above that peak. Its duration in
    days is the number of periods after the peak and before the recovery: the
    recovery period is not counted, and an episode still open at the end counts
    every period after its peak. Periods spent flat at the peak before the fall
    count too. Days are periods (trading days for daily data), not calendar days.

    Parameters
    ----------
    returns : pl.Series
        Period returns. Missing values are dropped.

    Returns
    -------
    dict[str, float]
        - max_dd: depth of the deepest episode (<= 0), 0 when there is none
        - max_dd_days: duration of that episode (the first one on a tie)
        - longest_dd_days: longest duration of any episode
        - avg_dd: mean depth over all episodes, the open one included
        - avg_dd_days: mean duration over all episodes, the open one included
        - current_dd: final wealth over its running peak, minus 1
        - current_dd_days: duration of the open episode, 0 when there is none
        - episodes: number of episodes, the open one included
        - time_underwater: share of periods whose wealth is strictly under its running
          peak (drawdown < 0), 0.0 for an empty series
        - avg_underwater: mean drawdown over all periods (<= 0), the periods at a peak
          included, 0.0 for an empty series

    Notes
    -----
    ``time_underwater`` is not ``sum(episode durations) / n``: an episode's duration
    also counts the periods spent flat at the peak before the fall, which are not
    under water.

    Examples
    --------
    >>> import polars as pl
    >>> stats = drawdown_stats(pl.Series([0.10, -0.15, -0.10, 0.05, 0.30, -0.05]))
    >>> stats["max_dd_days"], stats["current_dd_days"], stats["episodes"]
    (3, 1, 2)
    """
    values = validate_returns(returns, allow_empty=True).to_list()

    wealth = peak = 1.0
    trough = 0.0  # deepest drawdown since the current peak
    days = 0
    underwater = 0  # periods with a drawdown strictly below 0
    dd_sum = 0.0
    episodes: list[tuple[float, int]] = []
    for r in values:
        wealth = max(wealth * (1.0 + r), 0.0)  # wealth at or below zero is ruin
        if wealth > peak:
            if trough < 0:
                episodes.append((trough, days))
            peak, trough, days = wealth, 0.0, 0
        else:
            days += 1
            dd = wealth / peak - 1.0
            trough = min(trough, dd)
            if dd < 0:
                underwater += 1
                dd_sum += dd
    current_dd = wealth / peak - 1.0
    open_days = days if current_dd < 0 else 0
    if trough < 0:
        episodes.append((trough, days))
    n = len(values)
    time_underwater = underwater / n if n else 0.0
    avg_underwater = dd_sum / n if n else 0.0

    if not episodes:
        return {
            "max_dd": 0.0,
            "max_dd_days": 0,
            "longest_dd_days": 0,
            "avg_dd": 0.0,
            "avg_dd_days": 0.0,
            "current_dd": current_dd,
            "current_dd_days": 0,
            "episodes": 0,
            "time_underwater": time_underwater,
            "avg_underwater": avg_underwater,
        }
    depths = [d for d, _ in episodes]
    durations = [n for _, n in episodes]
    deepest = min(range(len(episodes)), key=depths.__getitem__)  # first on a tie
    return {
        "max_dd": depths[deepest],
        "max_dd_days": durations[deepest],
        "longest_dd_days": max(durations),
        "avg_dd": sum(depths) / len(depths),
        "avg_dd_days": sum(durations) / len(durations),
        "current_dd": current_dd,
        "current_dd_days": open_days,
        "episodes": len(episodes),
        "time_underwater": time_underwater,
        "avg_underwater": avg_underwater,
    }


def _check_bins(bins: int | None) -> None:
    """Raise unless ``bins`` is None or a positive integer."""
    if bins is not None and (
        isinstance(bins, bool) or not isinstance(bins, numbers.Integral) or bins < 1
    ):
        raise ValueError(f"bins must be >= 1, got {bins}")


def summary_stats(
    values: pl.Series | Sequence[float | None],
    *,
    bins: int | None = None,
) -> dict[str, Any]:
    """Summarise a sample: count, moments, extremes and percentiles.

    Parameters
    ----------
    values : pl.Series or sequence of float
        The sample. Missing values (None or NaN) are dropped first.
    bins : int, optional
        When given, the result also carries ``'histogram'``: ``histogram(values,
        bins=bins)`` of the cleaned values (an empty histogram when there are none).
        Must be a positive integer.

    Returns
    -------
    dict
        - 'mean'
        - 'std': sample standard deviation (ddof=1); 0.0 below 2 values
        - 'min', 'max'
        - 'count': number of values
        - 'median', 'p5', 'p95': 50th, 5th and 95th percentiles (linear interpolation,
          numpy's default method)
        - 'pct_positive': share of values strictly above 0 (a zero counts in the
          denominator)
        - 'skew', 'kurtosis': :func:`nanuquant.skewness` and :func:`nanuquant.kurtosis`
          (bias-corrected, excess kurtosis); 0.0 below 3 and 4 values and when all
          values are equal
        - 'histogram': only when ``bins`` is given, a ``pl.DataFrame``

        With no values, count is 0 and every other number is 0.0.

    Examples
    --------
    >>> stats = summary_stats([0.01, -0.02, None, 0.03, 0.0])
    >>> stats["count"], stats["median"], stats["pct_positive"]
    (4, 0.005, 0.5)
    """
    _check_bins(bins)
    if not isinstance(values, pl.Series):
        values = pl.Series(values, dtype=pl.Float64)
    series = to_float_series(validate_returns(values, allow_empty=True))
    count = len(series)

    def pct(q: float) -> float:
        value = series.quantile(q, interpolation="linear")
        return float(value) if value is not None else 0.0

    flat = count == 0 or series.min() == series.max()  # no spread: moments undefined, report 0
    stats: dict[str, Any] = {
        "mean": float(series.mean()) if count else 0.0,  # type: ignore[arg-type]
        "std": float(series.std()) if count > 1 else 0.0,  # type: ignore[arg-type]
        "min": float(series.min()) if count else 0.0,  # type: ignore[arg-type]
        "max": float(series.max()) if count else 0.0,  # type: ignore[arg-type]
        "count": count,
        "median": pct(0.5),
        "p5": pct(0.05),
        "p95": pct(0.95),
        "pct_positive": float((series > 0).sum()) / count if count else 0.0,
        "skew": 0.0 if flat else skewness(series),
        "kurtosis": 0.0 if flat else kurtosis(series),
    }
    if bins is not None:
        stats["histogram"] = histogram(series, bins=bins)
    return stats


def drawdown_distribution(
    returns: pl.Series,
    *,
    min_depth: float = 0.0,
    bins: int | None = None,
) -> dict[str, Any]:
    """Distributions of drawdown-episode depths and durations.

    Episodes are those of :func:`drawdown_details`: one starts when the drawdown
    falls below 0 and ends on the first period the drawdown is back to >= 0. The
    starting capital 1.0 counts as a peak, and wealth at or below zero is ruin (a
    drawdown of -1 that never recovers).

    Durations count observed periods (missing returns are dropped first). With the
    peak at observed period ``p`` (``-1`` for the starting capital), the first
    deepest point at ``v`` and the recovery at ``e``:

    - time to valley = ``v - p`` (``drawdown_details``' ``time_to_valley``)
    - recovery time = ``e - v`` (``drawdown_details``' ``recovery``)
    - duration = ``e - p``

    Parameters
    ----------
    returns : pl.Series
        Period returns. Missing values are dropped.
    min_depth : float, default 0.0
        Keep only episodes at least this deep, ``depth <= -min_depth`` (with 1e-12 of
        slack for float rounding, so a -10% fall passes ``min_depth=0.1``). 0 keeps all.
        Must be between 0 and 1.
    bins : int, optional
        Passed to every :func:`summary_stats` call, adding a ``'histogram'``.

    Returns
    -------
    dict
        - 'episodes': number of kept episodes
        - 'unrecovered': how many of them are still open at the end (0 or 1)
        - 'depth': :func:`summary_stats` of the kept episodes' depths (<= 0)
        - 'time_to_valley': :func:`summary_stats` of the time to valley, every kept
          episode (the open one included)
        - 'recovery_time': :func:`summary_stats` of the recovery time, recovered
          episodes only
        - 'duration': :func:`summary_stats` of the duration, recovered episodes only

        With no episodes, the four statistics are the empty summary (count 0).

    Examples
    --------
    >>> import polars as pl
    >>> dist = drawdown_distribution(pl.Series([0.10, -0.15, -0.10, 0.05, 0.30, -0.05]))
    >>> dist["episodes"], dist["unrecovered"], dist["time_to_valley"]["mean"]
    (2, 1, 1.5)
    >>> dist["duration"]["count"], dist["duration"]["max"]
    (1, 4.0)
    """
    validate_probability(min_depth, "min_depth")
    _check_bins(bins)
    drawdown = to_drawdown_series(validate_returns(returns, allow_empty=True)).to_list()

    episodes: list[tuple[float, int, int | None]] = []  # (depth, time to valley, recovery)
    in_dd = False
    peak = valley = 0
    depth = 0.0
    for k, dd in enumerate(drawdown):
        if dd < 0:
            if not in_dd:
                in_dd, peak, valley, depth = True, k - 1, k, dd
            elif dd < depth:  # strictly deeper: the first deepest point is the valley
                valley, depth = k, dd
        elif in_dd:
            episodes.append((depth, valley - peak, k - valley))
            in_dd = False
    if in_dd:
        episodes.append((depth, valley - peak, None))

    # 1e-12 slack: a -10% fall computes as -0.09999999999999998 and must pass min_depth=0.1
    kept = [e for e in episodes if e[0] <= -min_depth + 1e-12]
    recovered = [(d, ttv, rec) for d, ttv, rec in kept if rec is not None]
    return {
        "episodes": len(kept),
        "unrecovered": len(kept) - len(recovered),
        "depth": summary_stats([d for d, _, _ in kept], bins=bins),
        "time_to_valley": summary_stats([ttv for _, ttv, _ in kept], bins=bins),
        "recovery_time": summary_stats([rec for _, _, rec in recovered], bins=bins),
        "duration": summary_stats([ttv + rec for _, ttv, rec in recovered], bins=bins),
    }


def histogram(
    returns: pl.Series,
    *,
    bins: int = 50,
    density: bool = False,
    range: tuple[float, float] | None = None,
) -> pl.DataFrame:
    """Calculate histogram of returns for distribution visualization.

    Uses Polars' native histogram implementation for optimal performance.

    Parameters
    ----------
    returns : pl.Series
        Period returns.
    bins : int, default 50
        Number of bins.
    density : bool, default False
        If True, normalize to density (area sums to 1).
    range : tuple of float, optional
        ``(lo, hi)`` edges to bin over instead of the data's own min and max, e.g. to
        share bins across several series. Bin ``i`` spans ``lo + i*width`` to
        ``lo + (i+1)*width`` with ``width = (hi - lo) / bins`` (1.0 when ``hi == lo``);
        a value outside the range is counted in the nearest end bin,
        ``clamp(floor((v - lo) / width), 0, bins - 1)``. Non-finite values are skipped.

    Returns
    -------
    pl.DataFrame
        DataFrame with columns:
        - bin_start: Left edge of bin
        - bin_end: Right edge of bin
        - bin_center: Center of bin (useful for plotting)
        - count: Number of values in bin
        - frequency: Relative frequency (count / total)
        - density: Probability density (if density=True)

    Examples
    --------
    >>> import polars as pl
    >>> returns = pl.Series([0.01, -0.02, 0.015, -0.01, 0.02] * 100)
    >>> hist = histogram(returns, bins=20)
    >>> hist.select("bin_center", "count")
    shape: (20, 2)
    ...
    """
    returns = validate_returns(returns, allow_empty=True)
    if range is not None:
        if bins < 1:
            raise ValueError(f"bins must be >= 1, got {bins}")
        lo, hi = float(range[0]), float(range[1])
        if not (math.isfinite(lo) and math.isfinite(hi) and hi >= lo):
            raise ValueError(f"range must be finite (lo, hi) with lo <= hi, got {range!r}")
        values = returns.cast(pl.Float64).to_numpy()
        values = values[np.isfinite(values)]
        width = (hi - lo) / bins if hi > lo else 1.0
        idx = np.clip(np.floor((values - lo) / width), 0, bins - 1).astype(np.int64)
        counts = np.bincount(idx, minlength=bins)
        start = lo + width * np.arange(bins)
        in_range = pl.DataFrame(
            {
                "bin_start": start,
                "bin_end": lo + width * np.arange(1, bins + 1),
                "bin_center": start + width / 2,
                "count": pl.Series(counts, dtype=pl.UInt32),
                "frequency": counts / max(values.shape[0], 1),
            }
        )
        if density:
            in_range = in_range.with_columns((pl.col("frequency") / width).alias("density"))
        return in_range
    if returns.is_empty():
        return pl.DataFrame(
            {
                "bin_start": pl.Series([], dtype=pl.Float64),
                "bin_end": pl.Series([], dtype=pl.Float64),
                "bin_center": pl.Series([], dtype=pl.Float64),
                "count": pl.Series([], dtype=pl.UInt32),
                "frequency": pl.Series([], dtype=pl.Float64),
            }
        )

    returns = to_float_series(returns)

    # Get min/max for bin edges
    min_val = returns.min()
    max_val = returns.max()

    if min_val is None or max_val is None:
        return pl.DataFrame(
            {
                "bin_start": pl.Series([], dtype=pl.Float64),
                "bin_end": pl.Series([], dtype=pl.Float64),
                "bin_center": pl.Series([], dtype=pl.Float64),
                "count": pl.Series([], dtype=pl.UInt32),
                "frequency": pl.Series([], dtype=pl.Float64),
            }
        )

    # Handle edge case where all values are the same
    if min_val == max_val:
        return pl.DataFrame(
            {
                "bin_start": [min_val - 0.5],
                "bin_end": [max_val + 0.5],
                "bin_center": [min_val],
                "count": [len(returns)],
                "frequency": [1.0],
            }
        ).cast({"count": pl.UInt32})

    # Use Polars native hist() for optimal performance
    # hist() returns columns: breakpoint (right edge), category, count
    hist_df = returns.hist(bin_count=bins, include_breakpoint=True)

    total = len(returns)
    bin_width = (max_val - min_val) / bins

    # Build result with proper column names
    # breakpoint is the right edge of each bin
    result = hist_df.select(
        [
            (pl.col("breakpoint") - bin_width).alias("bin_start"),
            pl.col("breakpoint").alias("bin_end"),
            (pl.col("breakpoint") - bin_width / 2).alias("bin_center"),
            pl.col("count").cast(pl.UInt32),
            (pl.col("count") / total).alias("frequency"),
        ]
    )

    if density:
        # Density = frequency / bin_width (so area sums to 1)
        result = result.with_columns((pl.col("frequency") / bin_width).alias("density"))

    return result


# Aliases for compound_returns for better discoverability
def cumulative_returns(returns: pl.Series) -> pl.Series:
    """Calculate cumulative compounded returns (equity curve).

    This is an alias for `compound_returns`, named for consistency with
    common financial library conventions.

    Parameters
    ----------
    returns : pl.Series
        Period returns (not prices).

    Returns
    -------
    pl.Series
        Cumulative compounded return, prod(1 + r) - 1, at each period.

    Examples
    --------
    >>> import polars as pl
    >>> returns = pl.Series([0.01, 0.02, -0.01, 0.03])
    >>> cumulative_returns(returns)
    shape: (4,)
    Series: '' [f64]
    [
        0.01
        0.0302
        0.019898
        0.050495
    ]
    """
    return compound_returns(returns)


def equity_curve(returns: pl.Series) -> pl.Series:
    """Calculate the cumulative return at each period (wealth minus 1).

    This is an alias for `compound_returns`, named for institutional
    reporting conventions. It is not the wealth factor: a 1% gain gives 0.01,
    not 1.01.

    Parameters
    ----------
    returns : pl.Series
        Period returns (not prices).

    Returns
    -------
    pl.Series
        Cumulative return, prod(1 + r) - 1, at each period.

    Notes
    -----
    For the value of an investment, add 1 and multiply by the amount invested:
    ``(1 + equity_curve(returns)) * initial_investment``

    Examples
    --------
    >>> import polars as pl
    >>> returns = pl.Series([0.01, 0.02, -0.01, 0.03])
    >>> equity_curve(returns)
    shape: (4,)
    Series: '' [f64]
    [
        0.01
        0.0302
        0.019898
        0.050495
    ]
    """
    return compound_returns(returns)
