"""Period analysis for nanuquant.

This module provides period-based analysis functions that match QuantStats output,
including monthly returns tables and distribution analysis across timeframes.
"""

from __future__ import annotations

import calendar
import math
from datetime import date, timedelta
from typing import Any

import numpy as np
import polars as pl
from scipy import stats as scipy_stats

from nanuquant.core.distribution import geometric_mean, kurtosis, skewness
from nanuquant.core.timeseries import (
    _grouped_returns,
    histogram,
    quarterly_returns,
    yearly_returns,
)
from nanuquant.core.utils import synthetic_dates, to_float_series
from nanuquant.core.validation import (
    align_dates,
    align_pair,
    normalize_missing,
    validate_benchmark_match,
)


def monthly_returns(
    returns: pl.Series,
    *,
    dates: pl.Series | None = None,
    compounded: bool = True,
) -> pl.DataFrame:
    """Create a month-by-year matrix of returns.

    Matches QuantStats monthly_returns implementation.

    Parameters
    ----------
    returns : pl.Series
        Period returns.
    dates : pl.Series, optional
        Date series corresponding to returns. If None, assumes daily returns
        starting from 2020-01-01.
    compounded : bool, default True
        If True, compound returns within each month. If False, sum them.

    Returns
    -------
    pl.DataFrame
        DataFrame with months as rows (1-12) and years as columns.
        Values are the monthly returns for each month/year combination.

    Examples
    --------
    >>> import polars as pl
    >>> from datetime import date
    >>> returns = pl.Series([0.01, -0.02, 0.015] * 100)
    >>> dates = pl.date_range(date(2020, 1, 1), date(2020, 10, 26), eager=True)
    >>> monthly_returns(returns, dates=dates)
    shape: (10, 2)
    ...
    """
    if dates is None:
        dates = synthetic_dates(len(returns))
    returns, dates = align_dates(returns, dates, allow_empty=True)
    if returns.is_empty():
        return pl.DataFrame()

    returns = to_float_series(returns)

    # Create DataFrame with returns and dates, in date order so that the grouped
    # periods (and the pivoted year columns) come out chronologically
    df = pl.DataFrame(
        {
            "date": dates,
            "returns": returns,
        }
    ).sort("date", maintain_order=True)

    # Extract year and month
    df = df.with_columns(
        [
            pl.col("date").dt.year().alias("year"),
            pl.col("date").dt.month().alias("month"),
        ]
    )

    # Aggregate returns by month/year
    if compounded:
        # Compound: (1 + r1) * (1 + r2) * ... - 1
        monthly = df.group_by(["year", "month"], maintain_order=True).agg(
            ((pl.col("returns") + 1).product() - 1).alias("monthly_return")
        )
    else:
        # Simple sum
        monthly = df.group_by(["year", "month"], maintain_order=True).agg(
            pl.col("returns").sum().alias("monthly_return")
        )

    # Pivot to create month-by-year matrix
    result = monthly.pivot(
        on="year",
        index="month",
        values="monthly_return",
    ).sort("month")

    return result


def distribution(
    returns: pl.Series,
    *,
    dates: pl.Series | None = None,
    compounded: bool = True,
    bins: int | None = None,
) -> dict[str, dict[str, Any]]:
    """Analyze return distribution across multiple time periods.

    Matches QuantStats distribution implementation using IQR method
    for outlier detection.

    Parameters
    ----------
    returns : pl.Series
        Period returns (assumed daily).
    dates : pl.Series, optional
        Date series corresponding to returns. If None, assumes daily returns
        starting from 2020-01-01.
    compounded : bool, default True
        If True, compound returns within each period. If False, sum them.
    bins : int, optional
        When given, every period also carries ``'histogram'``: ``histogram(values,
        bins=bins)`` of that period's values. Must be >= 1.

    Returns
    -------
    dict
        Dictionary with keys for each period (Daily, Weekly, Monthly, Quarterly, Yearly).
        Each period contains:
        - 'values': list of aggregated period returns
        - 'outliers': list of outlier returns (using IQR method)
        - 'mean': mean return for the period
        - 'std': standard deviation of returns
        - 'min': minimum return
        - 'max': maximum return
        - 'count': number of periods
        - 'median', 'p5', 'p95': 50th, 5th and 95th percentiles (linear interpolation,
          numpy's default method)
        - 'pct_positive': share of periods with a return strictly above 0 (a zero
          return counts in the denominator)
        - 'skew', 'kurtosis': :func:`nanuquant.skewness` and :func:`nanuquant.kurtosis`
          (bias-corrected, excess kurtosis) of the values; 0.0 below 3 and 4 values
          and for a period whose values are all equal
        - 'histogram': only when ``bins`` is given, a ``pl.DataFrame``
        A field with no values to compute it from is 0.0.

    Notes
    -----
    Outliers are identified using the IQR method:
    - Values below Q1 - 1.5*IQR or above Q3 + 1.5*IQR are considered outliers.

    Examples
    --------
    >>> import polars as pl
    >>> returns = pl.Series([0.01, -0.02, 0.015, -0.01, 0.02] * 100)
    >>> dist = distribution(returns)
    >>> dist.keys()
    dict_keys(['Daily', 'Weekly', 'Monthly', 'Quarterly', 'Yearly'])

    To compare two series on the same bins, histogram both over a shared range:

    >>> other = distribution(returns * 2)
    >>> a, b = pl.Series(dist["Weekly"]["values"]), pl.Series(other["Weekly"]["values"])
    >>> lo, hi = min(a.min(), b.min()), max(a.max(), b.max())
    >>> hist_a = histogram(a, bins=20, range=(lo, hi))
    >>> hist_b = histogram(b, bins=20, range=(lo, hi))
    """
    if bins is not None and bins < 1:
        raise ValueError(f"bins must be >= 1, got {bins}")
    if dates is None:
        dates = synthetic_dates(len(returns))
    returns, dates = align_dates(returns, dates, allow_empty=True)
    if returns.is_empty():
        return {}

    returns = to_float_series(returns)

    # In date order, so every period list below is chronological
    df = pl.DataFrame(
        {
            "date": dates,
            "returns": returns,
        }
    ).sort("date", maintain_order=True)

    def aggregate_period(
        data: pl.DataFrame,
        period_col: str,
    ) -> pl.Series:
        """Aggregate returns by period."""
        if compounded:
            agg = data.group_by(period_col, maintain_order=True).agg(
                ((pl.col("returns") + 1).product() - 1).alias("period_return")
            )
        else:
            agg = data.group_by(period_col, maintain_order=True).agg(
                pl.col("returns").sum().alias("period_return")
            )
        return agg["period_return"]

    def identify_outliers_iqr(series: pl.Series) -> pl.Series:
        """Identify outliers using IQR method."""
        q1 = series.quantile(0.25)
        q3 = series.quantile(0.75)
        if q1 is None or q3 is None:
            return pl.Series([], dtype=pl.Float64)
        iqr = q3 - q1
        lower_bound = q1 - 1.5 * iqr
        upper_bound = q3 + 1.5 * iqr
        return series.filter((series < lower_bound) | (series > upper_bound))

    def compute_stats(series: pl.Series) -> dict[str, Any]:
        """Compute statistics for a series."""
        outliers = identify_outliers_iqr(series)

        def pct(q: float) -> float:
            value = series.quantile(q, interpolation="linear")
            return float(value) if value is not None else 0.0

        empty = series.is_empty()
        flat = empty or series.min() == series.max()  # no spread: moments undefined, report 0
        stats = {
            "values": series.to_list(),
            "outliers": outliers.to_list(),
            "mean": float(series.mean()) if series.mean() is not None else 0.0,
            "std": float(series.std()) if series.std() is not None else 0.0,
            "min": float(series.min()) if series.min() is not None else 0.0,
            "max": float(series.max()) if series.max() is not None else 0.0,
            "count": len(series),
            "median": pct(0.5),
            "p5": pct(0.05),
            "p95": pct(0.95),
            "pct_positive": 0.0 if empty else float((series > 0).sum()) / len(series),
            "skew": 0.0 if flat else skewness(series),
            "kurtosis": 0.0 if flat else kurtosis(series),
        }
        if bins is not None:
            stats["histogram"] = histogram(series, bins=bins)
        return stats

    result: dict[str, dict[str, Any]] = {}

    # Daily - just the raw returns
    result["Daily"] = compute_stats(df["returns"])

    # Weekly - aggregate by ISO week, keyed by ISO year so that late-December days in
    # week 1 of the next year are not merged with the first week of their own year
    df_weekly = df.with_columns(
        (
            pl.col("date").dt.iso_year().cast(pl.Utf8)
            + "-"
            + pl.col("date").dt.week().cast(pl.Utf8)
        ).alias("week")
    )
    weekly_returns = aggregate_period(df_weekly, "week")
    result["Weekly"] = compute_stats(weekly_returns)

    # Monthly
    df_monthly = df.with_columns(
        (
            pl.col("date").dt.year().cast(pl.Utf8) + "-" + pl.col("date").dt.month().cast(pl.Utf8)
        ).alias("month")
    )
    monthly_rets = aggregate_period(df_monthly, "month")
    result["Monthly"] = compute_stats(monthly_rets)

    # Quarterly
    df_quarterly = df.with_columns(
        (
            pl.col("date").dt.year().cast(pl.Utf8)
            + "-Q"
            + ((pl.col("date").dt.month() - 1) // 3 + 1).cast(pl.Utf8)
        ).alias("quarter")
    )
    quarterly_returns = aggregate_period(df_quarterly, "quarter")
    result["Quarterly"] = compute_stats(quarterly_returns)

    # Yearly
    df_yearly = df.with_columns(pl.col("date").dt.year().alias("year"))
    yearly_returns = aggregate_period(df_yearly, "year")
    result["Yearly"] = compute_stats(yearly_returns)

    return result


def compare(
    returns: pl.Series,
    benchmark: pl.Series,
    *,
    dates: pl.Series | None = None,
) -> pl.DataFrame:
    """Compare strategy returns against benchmark across periods.

    Parameters
    ----------
    returns : pl.Series
        Strategy returns.
    benchmark : pl.Series
        Benchmark returns.
    dates : pl.Series, optional
        Date series corresponding to returns. If None, assumes daily returns
        starting from 2020-01-01.

    Returns
    -------
    pl.DataFrame
        DataFrame with period-by-period comparison showing:
        - Strategy return
        - Benchmark return
        - Excess return (strategy - benchmark)
        - Win indicator (1 if strategy > benchmark, 0 otherwise)

    Examples
    --------
    >>> import polars as pl
    >>> strategy = pl.Series([0.01, -0.02, 0.03])
    >>> benchmark = pl.Series([0.005, -0.01, 0.02])
    >>> compare(strategy, benchmark)
    shape: (3, 5)
    ...
    """
    validate_benchmark_match(returns, benchmark)
    if dates is None:
        dates = synthetic_dates(len(returns))
    elif len(dates) != len(returns):
        raise ValueError(f"dates length ({len(dates)}) must match returns length ({len(returns)})")
    keep = normalize_missing(returns).is_not_null() & normalize_missing(benchmark).is_not_null()
    returns, benchmark = align_pair(returns, benchmark, allow_empty=True)
    dates = dates.filter(keep)

    if returns.is_empty():
        return pl.DataFrame()

    returns = to_float_series(returns)
    benchmark = to_float_series(benchmark)

    return pl.DataFrame(
        {
            "date": dates,
            "strategy": returns,
            "benchmark": benchmark,
            "excess": returns - benchmark,
            "win": (returns > benchmark).cast(pl.Int32),
        }
    )


def period_stats(returns: pl.Series, dates: pl.Series) -> dict[str, float]:
    """Summarise calendar-month, quarter and year returns.

    Each return is compounded into the calendar month, quarter and year of its
    date. Partial first and last periods are kept.

    Parameters
    ----------
    returns : pl.Series
        Period returns. Missing values are dropped with their dates.
    dates : pl.Series
        The date of each return.

    Returns
    -------
    dict[str, float]
        - expected_month, expected_year: geometric mean of the monthly / yearly
          returns, (prod(1 + r)) ** (1 / n) - 1
        - best_month, worst_month, best_year, worst_year
        - avg_up_month, avg_down_month: mean of the rising / falling months
        - month_win_rate: rising months over months with a non-zero return
        - quarter_win_rate, year_win_rate: rising periods over all periods
        - month_skew: sample skewness of the monthly returns (adjusted
          Fisher-Pearson); NaN below 3 months or with no dispersion
        - month_kurtosis: sample excess kurtosis of the monthly returns; NaN below
          4 months or with no dispersion

        Statistics over no periods are 0.

    Examples
    --------
    >>> import polars as pl
    >>> from datetime import date
    >>> dates = pl.Series([date(2024, 1, 31), date(2024, 2, 29), date(2024, 3, 29)])
    >>> stats = period_stats(pl.Series([0.02, -0.01, 0.0]), dates)
    >>> round(stats["best_month"], 6), stats["month_win_rate"], stats["quarter_win_rate"]
    (0.02, 0.5, 1.0)
    """
    month_keys = {"year": pl.col("date").dt.year(), "month": pl.col("date").dt.month()}
    months = _grouped_returns(returns, dates, month_keys, compounded=True)["return"]
    quarters = quarterly_returns(returns, dates=dates)["return"].to_numpy()
    years = yearly_returns(returns, dates=dates)["return"]
    m = months.to_numpy()

    def mean_or_zero(x: np.ndarray) -> float:
        return float(x.mean()) if len(x) else 0.0

    def share_up(x: np.ndarray) -> float:
        return float((x > 0).sum() / len(x)) if len(x) else 0.0

    dispersed = len(m) > 1 and float(m.std(ddof=1)) > 0
    return {
        "expected_month": geometric_mean(months) if len(m) else 0.0,
        "expected_year": geometric_mean(years) if len(years) else 0.0,
        "best_month": float(m.max()) if len(m) else 0.0,
        "worst_month": float(m.min()) if len(m) else 0.0,
        "best_year": float(years.max()) if len(years) else 0.0,  # type: ignore[arg-type]
        "worst_year": float(years.min()) if len(years) else 0.0,  # type: ignore[arg-type]
        "avg_up_month": mean_or_zero(m[m > 0]),
        "avg_down_month": mean_or_zero(m[m < 0]),
        "month_win_rate": share_up(m[m != 0]),
        "quarter_win_rate": share_up(quarters),
        "year_win_rate": share_up(years.to_numpy()),
        "month_skew": (
            float(scipy_stats.skew(m, bias=False)) if len(m) >= 3 and dispersed else math.nan
        ),
        "month_kurtosis": (
            float(scipy_stats.kurtosis(m, bias=False)) if len(m) >= 4 and dispersed else math.nan
        ),
    }


def _minus_months(day: date, months: int) -> date:
    """Shift back by calendar months, clamping to the month's last day (Mar 31 -> Feb 28)."""
    year, month0 = divmod(day.year * 12 + day.month - 1 - months, 12)
    last = calendar.monthrange(year, month0 + 1)[1]
    return day.replace(year=year, month=month0 + 1, day=min(day.day, last))


def trailing_returns(
    returns: pl.Series,
    dates: pl.Series,
    *,
    as_of: date | None = None,
) -> dict[str, float]:
    """Compounded returns over trailing calendar windows ending on the last date.

    Each window compounds the returns dated strictly after its base date, up to
    and including the last date. With ``end`` the last date, the base dates are:
    mtd, the last day of the previous month; ytd, December 31 of the previous
    year; m3 / m6, ``end`` minus 3 / 6 calendar months; y1 / y3 / y5 / y10,
    ``end`` minus 1 / 3 / 5 / 10 years. Shifting by months or years clamps to
    the month's last day: May 31 minus 3 months is February 29 in a leap year,
    and February 29 minus 1 year is February 28.

    Parameters
    ----------
    returns : pl.Series
        Period returns. Missing values are dropped with their dates.
    dates : pl.Series
        The date of each return (``pl.Date``; datetimes are truncated to dates).
    as_of : date, optional
        Use only returns dated on or before this day. The windows end on the last
        of those dates.

    Returns
    -------
    dict[str, float]
        Keys mtd, ytd, m3, m6, y1, y3, y5, y10. y3, y5 and y10 are annualised,
        (1 + r) ** (1 / years) - 1. A fixed window (m3 to y10) is NaN when the
        history starts after its base date; mtd and ytd are never NaN (0 with no
        returns in the window). All are NaN when there are no returns.

    Examples
    --------
    >>> import polars as pl
    >>> from datetime import date
    >>> dates = pl.Series([date(2023, 12, 29), date(2024, 1, 2), date(2024, 2, 1)])
    >>> result = trailing_returns(pl.Series([0.05, 0.01, 0.02]), dates)
    >>> round(result["mtd"], 6), round(result["ytd"], 6), result["m3"]
    (0.02, 0.0302, nan)
    """
    returns, aligned = align_dates(returns, dates, allow_empty=True)
    dates = aligned if aligned is not None else dates
    df = (
        pl.DataFrame({"date": dates.cast(pl.Date), "r": to_float_series(returns)})
        .sort("date", maintain_order=True)
        .filter(pl.col("date") <= as_of if as_of is not None else pl.lit(True))
    )
    keys = ["mtd", "ytd", "m3", "m6", "y1", "y3", "y5", "y10"]
    if df.is_empty():
        return dict.fromkeys(keys, math.nan)

    start: date = df["date"][0]
    end: date = df["date"][-1]
    bases = {
        "mtd": end.replace(day=1) - timedelta(days=1),
        "ytd": date(end.year - 1, 12, 31),
        "m3": _minus_months(end, 3),
        "m6": _minus_months(end, 6),
        "y1": _minus_months(end, 12),
        "y3": _minus_months(end, 36),
        "y5": _minus_months(end, 60),
        "y10": _minus_months(end, 120),
    }
    years = {"y3": 3, "y5": 5, "y10": 10}

    result: dict[str, float] = {}
    for key, base in bases.items():
        if key not in ("mtd", "ytd") and start > base:
            result[key] = math.nan
            continue
        growth = math.prod(1.0 + r for r in df.filter(pl.col("date") > base)["r"])
        if key in years:
            # a negative wealth has no real annualised rate
            result[key] = growth ** (1 / years[key]) - 1 if growth >= 0 else math.nan
        else:
            result[key] = growth - 1
    return result
