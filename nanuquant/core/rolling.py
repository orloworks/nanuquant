"""Rolling metrics for nanuquant.

This module provides rolling (window-based) metrics with QuantStats' formulas.

Annualization
-------------
Rolling metrics annualize with ``periods_per_year`` from the global config (252 by
default), the same as the core metrics such as :func:`nanuquant.sharpe`, so a rolling
Sharpe ratio and the full-sample one are on the same scale. QuantStats' rolling
functions default to 365; pass ``periods_per_year=365`` to reproduce them exactly.

Missing values keep their position: any window that contains a missing return is null.
"""

from __future__ import annotations

import math
import numbers

import numpy as np
import polars as pl
from numpy.lib.stride_tricks import sliding_window_view

from nanuquant.config import get_config
from nanuquant.core.returns import excess_returns
from nanuquant.core.utils import (
    get_annualization_factor,
    to_float_series,
)
from nanuquant.core.validation import validate_benchmark_match, validate_returns
from nanuquant.types import RiskFree


def _mask_pair(returns: pl.Series, benchmark: pl.Series) -> tuple[pl.Series, pl.Series]:
    """Null both series wherever either is missing, keeping every position."""
    validate_benchmark_match(returns, benchmark)
    returns = validate_returns(returns, allow_empty=True, drop_nulls=False)
    benchmark = validate_returns(benchmark, allow_empty=True, drop_nulls=False)
    both = returns.is_not_null() & benchmark.is_not_null()
    frame = pl.DataFrame({"r": returns, "b": benchmark, "keep": both})
    masked = frame.select(
        pl.when(pl.col("keep")).then(pl.col("r")).alias("r"),
        pl.when(pl.col("keep")).then(pl.col("b")).alias("b"),
    )
    return masked["r"].alias(returns.name), masked["b"].alias(benchmark.name)


def rolling_volatility(
    returns: pl.Series,
    *,
    rolling_period: int | None = None,
    periods_per_year: int | None = None,
    annualize: bool = True,
) -> pl.Series:
    """Calculate rolling volatility.

    Matches QuantStats rolling_volatility implementation.

    Parameters
    ----------
    returns : pl.Series
        Period returns.
    rolling_period : int, optional
        Window size. If None, uses the config's ``rolling_window`` (126 by default).
    periods_per_year : int, optional
        Periods per year for annualization. Defaults to the global config (252).
        Pass ``periods_per_year=365`` to match QuantStats' default.
    annualize : bool, default True
        If True, annualize the volatility.

    Returns
    -------
    pl.Series
        Rolling annualized volatility series.

    Examples
    --------
    >>> import polars as pl
    >>> returns = pl.Series([0.01, -0.02, 0.015, -0.01, 0.02] * 50)
    >>> rolling_volatility(returns, rolling_period=10)
    shape: (250,)
    ...
    """
    if rolling_period is None:
        rolling_period = get_config().rolling_window
    returns = validate_returns(returns, allow_empty=True, drop_nulls=False)
    if returns.is_empty() or len(returns) < rolling_period:
        return pl.Series("rolling_volatility", [None] * len(returns), dtype=pl.Float64)

    returns = to_float_series(returns)

    ppy = periods_per_year or get_config().periods_per_year

    ann_factor = get_annualization_factor(periods_per_year=ppy)

    # Calculate rolling std with ddof=1
    rolling_std = returns.rolling_std(window_size=rolling_period, ddof=1)

    if annualize:
        result = rolling_std * math.sqrt(ann_factor)
    else:
        result = rolling_std

    return result.alias("rolling_volatility")


def rolling_sharpe(
    returns: pl.Series,
    *,
    risk_free_rate: RiskFree = 0.0,
    rolling_period: int | None = None,
    periods_per_year: int | None = None,
    annualize: bool = True,
) -> pl.Series:
    """Calculate rolling Sharpe ratio.

    Matches QuantStats rolling_sharpe implementation.

    Parameters
    ----------
    returns : pl.Series
        Period returns.
    risk_free_rate : float or pl.Series, default 0.0
        Annualized risk-free rate, or a cash proxy's per-period returns aligned with
        ``returns`` (see :func:`nanuquant.excess_returns`); a missing value nulls every
        window that contains it.
    rolling_period : int, optional
        Window size. If None, uses the config's ``rolling_window`` (126 by default).
    periods_per_year : int, optional
        Periods per year for annualization. Defaults to the global config (252).
        Pass ``periods_per_year=365`` to match QuantStats' default.
    annualize : bool, default True
        If True, annualize the Sharpe ratio.

    Returns
    -------
    pl.Series
        Rolling Sharpe ratio series.

    Examples
    --------
    >>> import polars as pl
    >>> returns = pl.Series([0.01, -0.02, 0.015, -0.01, 0.02] * 50)
    >>> rolling_sharpe(returns, rolling_period=10)
    shape: (250,)
    ...
    """
    if rolling_period is None:
        rolling_period = get_config().rolling_window
    excess = excess_returns(returns, risk_free_rate, periods_per_year=periods_per_year)
    if excess.is_empty() or len(excess) < rolling_period:
        return pl.Series("rolling_sharpe", [None] * len(excess), dtype=pl.Float64)

    ppy = periods_per_year or get_config().periods_per_year

    ann_factor = get_annualization_factor(periods_per_year=ppy)

    # Rolling mean and std of excess returns, like QuantStats; for a constant rate the
    # std equals that of the raw returns.
    rolling_mean = excess.rolling_mean(window_size=rolling_period)
    rolling_std = excess.rolling_std(window_size=rolling_period, ddof=1)

    # Sharpe = mean_excess / std_returns
    # Annualize: multiply by sqrt(ann_factor)
    if annualize:
        result = (rolling_mean / rolling_std) * math.sqrt(ann_factor)
    else:
        result = rolling_mean / rolling_std

    return result.alias("rolling_sharpe")


def rolling_sortino(
    returns: pl.Series,
    *,
    risk_free_rate: RiskFree = 0.0,
    rolling_period: int | None = None,
    periods_per_year: int | None = None,
    annualize: bool = True,
) -> pl.Series:
    """Calculate rolling Sortino ratio.

    Matches QuantStats rolling_sortino implementation.

    This implementation uses native Polars vectorized operations for optimal
    performance on large datasets, avoiding Python loops.

    Parameters
    ----------
    returns : pl.Series
        Period returns.
    risk_free_rate : float or pl.Series, default 0.0
        Annualized risk-free rate, or a cash proxy's per-period returns aligned with
        ``returns`` (see :func:`nanuquant.excess_returns`); a missing value nulls every
        window that contains it.
    rolling_period : int, optional
        Window size. If None, uses the config's ``rolling_window`` (126 by default).
    periods_per_year : int, optional
        Periods per year for annualization. Defaults to the global config (252).
        Pass ``periods_per_year=365`` to match QuantStats' default.
    annualize : bool, default True
        If True, annualize the Sortino ratio.

    Returns
    -------
    pl.Series
        Rolling Sortino ratio series.

    Notes
    -----
    Downside deviation is calculated as sqrt(sum(negative_returns^2) / n),
    where n is the window size. This matches the QuantStats formula.

    Examples
    --------
    >>> import polars as pl
    >>> returns = pl.Series([0.01, -0.02, 0.015, -0.01, 0.02] * 50)
    >>> rolling_sortino(returns, rolling_period=10)
    shape: (250,)
    ...
    """
    if rolling_period is None:
        rolling_period = get_config().rolling_window
    adjusted = excess_returns(returns, risk_free_rate, periods_per_year=periods_per_year)
    if adjusted.is_empty() or len(adjusted) < rolling_period:
        return pl.Series("rolling_sortino", [None] * len(adjusted), dtype=pl.Float64)

    ppy = periods_per_year or get_config().periods_per_year

    ann_factor = get_annualization_factor(periods_per_year=ppy)

    # Rolling mean of adjusted returns
    rolling_mean = adjusted.rolling_mean(window_size=rolling_period)

    # Vectorized downside deviation calculation:
    # For each value: if negative, square it; otherwise 0
    # Then rolling sum / n, then sqrt
    # clip(upper_bound=0) sets positive values to 0, pow(2) squares the negatives
    negative_squared = adjusted.clip(upper_bound=0).pow(2)
    rolling_neg_sq_sum = negative_squared.rolling_sum(window_size=rolling_period)
    downside_series = (rolling_neg_sq_sum / rolling_period).sqrt()

    # Sortino = mean / downside * sqrt(ann_factor)
    if annualize:
        result = (rolling_mean / downside_series) * math.sqrt(ann_factor)
    else:
        result = rolling_mean / downside_series

    return result.alias("rolling_sortino")


def rolling_cagr(
    returns: pl.Series,
    *,
    rolling_period: int | None = None,
    periods_per_year: int | None = None,
) -> pl.Series:
    """Calculate the compound annual growth rate of each trailing window.

    Parameters
    ----------
    returns : pl.Series
        Period returns.
    rolling_period : int, optional
        Window size. If None, uses the config's ``rolling_window`` (126 by default).
    periods_per_year : int, optional
        Periods per year for annualization. Defaults to the global config (252).

    Returns
    -------
    pl.Series
        ``prod(1 + r)^(periods_per_year / rolling_period) - 1`` per window, null for the
        first ``rolling_period - 1`` positions and any window with a missing return.

    Notes
    -----
    A window containing a return of -100% or worse (wealth wiped out) is -1.

    Examples
    --------
    >>> import polars as pl
    >>> returns = pl.Series([0.01, -0.02, 0.015, -0.01, 0.02] * 50)
    >>> rolling_cagr(returns, rolling_period=10)
    shape: (250,)
    ...
    """
    if rolling_period is None:
        rolling_period = get_config().rolling_window
    returns = validate_returns(returns, allow_empty=True, drop_nulls=False)
    if returns.is_empty() or len(returns) < rolling_period:
        return pl.Series("rolling_cagr", [None] * len(returns), dtype=pl.Float64)

    returns = to_float_series(returns)
    ppy = periods_per_year or get_config().periods_per_year
    ann_factor = get_annualization_factor(periods_per_year=ppy)

    frame = pl.DataFrame({"r": returns})
    ruined = (pl.col("r") <= -1).cast(pl.Float64).rolling_sum(window_size=rolling_period) > 0
    # A log-sum keeps the window product O(1) per step; ruined windows are overwritten.
    log_growth = (
        pl.when(pl.col("r") > -1)
        .then((1 + pl.col("r")).log())
        .otherwise(pl.when(pl.col("r").is_not_null()).then(0.0))
        .rolling_sum(window_size=rolling_period)
    )
    cagr = (log_growth * (ann_factor / rolling_period)).exp() - 1
    result = frame.select(pl.when(ruined).then(-1.0).otherwise(cagr)).to_series()
    return result.alias("rolling_cagr")


def worst_periods(returns: pl.Series, window: int, k: int = 5) -> pl.DataFrame:
    """Find the ``k`` worst non-overlapping windows of ``window`` consecutive periods.

    Parameters
    ----------
    returns : pl.Series
        Period returns.
    window : int
        Number of consecutive periods in each window (>= 1).
    k : int, default 5
        Number of windows to return (>= 1).

    Returns
    -------
    pl.DataFrame
        Columns ``start`` and ``end`` (inclusive positions in the input, Int64) and
        ``return`` (``prod(1 + r) - 1`` over the window, Float64), worst first. Fewer
        than ``k`` rows when fewer non-overlapping windows exist; no rows when the
        series is shorter than ``window``.

    Notes
    -----
    Positions are those of the input as given: a window holding a missing value is
    skipped, and a window holding a return of -100% or worse (wealth wiped out) is -1.
    Windows are taken greedily, worst first (on a tie, the earlier one first), skipping
    any that shares a period with one already taken.

    For every window's return rather than the worst few (e.g. for its percentiles),
    use ``rolling_cagr(returns, rolling_period=w, periods_per_year=w)``.

    Examples
    --------
    >>> import polars as pl
    >>> returns = pl.Series([0.01, -0.02, 0.015, -0.01, 0.02] * 100)
    >>> worst_periods(returns, window=63, k=3)  # worst quarters of daily returns
    shape: (3, 3)
    ...
    """
    for name, value in (("window", window), ("k", k)):
        if isinstance(value, bool) or not isinstance(value, numbers.Integral) or value < 1:
            raise ValueError(f"{name} must be a positive integer, got {value!r}")
    returns = validate_returns(returns, allow_empty=True, drop_nulls=False)
    schema = {"start": pl.Int64, "end": pl.Int64, "return": pl.Float64}
    if len(returns) < window:
        return pl.DataFrame(schema=schema)

    values = to_float_series(returns).to_numpy()  # missing values are NaN here
    # A window holding a NaN multiplies to NaN and is skipped; a ruined one becomes -1.
    totals = np.prod(sliding_window_view(1.0 + values, int(window)), axis=1) - 1.0
    ruin_count = np.concatenate([[0], np.cumsum(values <= -1)])
    totals[(ruin_count[window:] - ruin_count[:-window] > 0) & ~np.isnan(totals)] = -1.0
    ends = np.flatnonzero(~np.isnan(totals)) + window - 1
    order = np.lexsort((ends, totals[ends - window + 1]))  # by return, then earlier end

    occupied = np.zeros(len(values), dtype=bool)
    taken: list[int] = []
    for end in ends[order].tolist():
        if not occupied[end - window + 1 : end + 1].any():
            occupied[end - window + 1 : end + 1] = True
            taken.append(end)
            if len(taken) == k:
                break
    return pl.DataFrame(
        {
            "start": [e - window + 1 for e in taken],
            "end": taken,
            "return": [float(totals[e - window + 1]) for e in taken],
        },
        schema=schema,
    )


def rolling_win_rate(
    returns: pl.Series,
    *,
    rolling_period: int | None = None,
) -> pl.Series:
    """Calculate the share of periods with a positive return in each trailing window.

    Parameters
    ----------
    returns : pl.Series
        Period returns.
    rolling_period : int, optional
        Window size. If None, uses the config's ``rolling_window`` (126 by default).

    Returns
    -------
    pl.Series
        ``count(r > 0) / rolling_period`` per window: a zero return counts as a period
        but not as a win (unlike :func:`nanuquant.win_rate`, which drops zeros). Null
        for the first ``rolling_period - 1`` positions and any window with a missing
        return.

    Examples
    --------
    >>> import polars as pl
    >>> rolling_win_rate(pl.Series([0.01, 0.0, -0.01, 0.02]), rolling_period=2).to_list()
    [None, 0.5, 0.0, 0.5]
    """
    if rolling_period is None:
        rolling_period = get_config().rolling_window
    returns = validate_returns(returns, allow_empty=True, drop_nulls=False)
    if returns.is_empty() or len(returns) < rolling_period:
        return pl.Series("rolling_win_rate", [None] * len(returns), dtype=pl.Float64)

    wins = (to_float_series(returns) > 0).cast(pl.Float64)
    return wins.rolling_mean(window_size=rolling_period).alias("rolling_win_rate")


def rolling_correlation(
    returns: pl.Series,
    benchmark: pl.Series,
    *,
    rolling_period: int | None = None,
) -> pl.Series:
    """Calculate the rolling Pearson correlation with a benchmark.

    Parameters
    ----------
    returns : pl.Series
        Strategy period returns.
    benchmark : pl.Series
        Benchmark period returns, the same length.
    rolling_period : int, optional
        Window size. If None, uses the config's ``rolling_window`` (126 by default).

    Returns
    -------
    pl.Series
        Correlation per window. Null for the first ``rolling_period - 1`` positions
        and any window where either series is missing; NaN where either series is
        constant over the window (correlation undefined).

    Examples
    --------
    >>> import polars as pl
    >>> returns = pl.Series([0.02, -0.01, 0.03, 0.01, -0.02] * 50)
    >>> benchmark = pl.Series([0.01, -0.02, 0.02, 0.01, -0.01] * 50)
    >>> rolling_correlation(returns, benchmark, rolling_period=10)
    shape: (250,)
    ...
    """
    if rolling_period is None:
        rolling_period = get_config().rolling_window
    returns, benchmark = _mask_pair(returns, benchmark)
    if returns.is_empty() or len(returns) < rolling_period:
        return pl.Series("rolling_correlation", [None] * len(returns), dtype=pl.Float64)

    w = rolling_period
    # Centered sums per window: the E[xy]-E[x]E[y] moment form loses every digit on
    # level data (prices near 1e8) and can leave |corr| above 1.
    r = to_float_series(returns).to_numpy()  # null -> NaN
    b = to_float_series(benchmark).to_numpy()
    out = np.full(len(r), np.nan)
    rows = max(1, (1 << 18) // w)  # bound the centered copies' memory
    rw_all, bw_all = sliding_window_view(r, w), sliding_window_view(b, w)
    for start in range(0, rw_all.shape[0], rows):
        rw, bw = rw_all[start : start + rows], bw_all[start : start + rows]
        rc = rw - rw.mean(axis=1, keepdims=True)
        bc = bw - bw.mean(axis=1, keepdims=True)
        with np.errstate(divide="ignore", invalid="ignore"):
            corr = (rc * bc).sum(axis=1) / np.sqrt((rc * rc).sum(axis=1) * (bc * bc).sum(axis=1))
        flat = (rw.max(axis=1) == rw.min(axis=1)) | (bw.max(axis=1) == bw.min(axis=1))
        corr[flat] = np.nan  # correlation undefined on a constant window
        out[start + w - 1 : start + w - 1 + corr.shape[0]] = corr
    has_null = returns.is_null().cast(pl.Int32).rolling_sum(window_size=w).fill_null(1) > 0
    return pl.Series("rolling_correlation", out).set(has_null, None)


def rolling_beta(
    returns: pl.Series,
    benchmark: pl.Series,
    *,
    rolling_period: int | None = None,
) -> pl.Series:
    """Calculate rolling beta relative to benchmark.

    This implementation uses native Polars vectorized operations for optimal
    performance on large datasets, avoiding Python loops.

    Parameters
    ----------
    returns : pl.Series
        Strategy period returns.
    benchmark : pl.Series
        Benchmark period returns.
    rolling_period : int, optional
        Window size. If None, uses the config's ``rolling_window`` (126 by default).

    Returns
    -------
    pl.Series
        Rolling beta series.

    Notes
    -----
    Beta is calculated as Cov(returns, benchmark) / Var(benchmark).

    Using the identity:
        Cov(X, Y) = E[XY] - E[X]E[Y]
        Var(Y) = E[Y^2] - E[Y]^2

    Examples
    --------
    >>> import polars as pl
    >>> returns = pl.Series([0.02, -0.01, 0.03, 0.01, -0.02] * 50)
    >>> benchmark = pl.Series([0.01, -0.02, 0.02, 0.01, -0.01] * 50)
    >>> rolling_beta(returns, benchmark, rolling_period=10)
    shape: (250,)
    ...
    """
    if rolling_period is None:
        rolling_period = get_config().rolling_window
    returns, benchmark = _mask_pair(returns, benchmark)

    if returns.is_empty() or len(returns) < rolling_period:
        return pl.Series("rolling_beta", [None] * len(returns), dtype=pl.Float64)

    returns = to_float_series(returns)
    benchmark = to_float_series(benchmark)

    # Vectorized rolling beta calculation using covariance formula:
    # Beta = Cov(X, Y) / Var(Y)
    # Cov(X, Y) = E[XY] - E[X]E[Y]
    # Var(Y) = E[Y^2] - E[Y]^2

    # Rolling means
    rolling_mean_ret = returns.rolling_mean(window_size=rolling_period)
    rolling_mean_bench = benchmark.rolling_mean(window_size=rolling_period)

    # Rolling mean of product (for covariance)
    rolling_mean_product = (returns * benchmark).rolling_mean(window_size=rolling_period)

    # Rolling mean of benchmark squared (for variance)
    rolling_mean_bench_sq = (benchmark**2).rolling_mean(window_size=rolling_period)

    # Covariance: E[XY] - E[X]E[Y]
    rolling_cov = rolling_mean_product - rolling_mean_ret * rolling_mean_bench

    # Variance of benchmark: E[Y^2] - E[Y]^2
    rolling_var_bench = rolling_mean_bench_sq - rolling_mean_bench**2

    # Beta = Cov / Var (will be null where var is 0 due to division)
    result = rolling_cov / rolling_var_bench

    return result.alias("rolling_beta")


def rolling_greeks(
    returns: pl.Series,
    benchmark: pl.Series,
    *,
    rolling_period: int | None = None,
    periods_per_year: int | None = None,
) -> pl.DataFrame:
    """Calculate rolling alpha and beta relative to benchmark.

    Matches QuantStats rolling_greeks implementation. Returns both alpha and beta
    as time series in a DataFrame.

    This implementation uses native Polars vectorized operations for optimal
    performance on large datasets, avoiding Python loops.

    Parameters
    ----------
    returns : pl.Series
        Strategy period returns.
    benchmark : pl.Series
        Benchmark period returns.
    rolling_period : int, optional
        Window size. If None, uses the config's ``rolling_window`` (126 by default).
    periods_per_year : int, optional
        Periods per year for annualization. Defaults to the global config (252).
        Pass ``periods_per_year=365`` to match QuantStats' default.

    Returns
    -------
    pl.DataFrame
        DataFrame with two columns:
        - 'rolling_alpha': Rolling annualized alpha
        - 'rolling_beta': Rolling beta

    Notes
    -----
    Beta is calculated as Cov(returns, benchmark) / Var(benchmark).
    Alpha is calculated as: mean(returns) - beta * mean(benchmark), annualized.

    Using the identity:
        Cov(X, Y) = E[XY] - E[X]E[Y]
        Var(Y) = E[Y^2] - E[Y]^2

    Examples
    --------
    >>> import polars as pl
    >>> returns = pl.Series([0.02, -0.01, 0.03, 0.01, -0.02] * 50)
    >>> benchmark = pl.Series([0.01, -0.02, 0.02, 0.01, -0.01] * 50)
    >>> greeks = rolling_greeks(returns, benchmark, rolling_period=10)
    >>> greeks.columns
    ['rolling_alpha', 'rolling_beta']
    """
    if rolling_period is None:
        rolling_period = get_config().rolling_window
    returns, benchmark = _mask_pair(returns, benchmark)

    if returns.is_empty() or len(returns) < rolling_period:
        return pl.DataFrame(
            {
                "rolling_alpha": pl.Series([None] * len(returns), dtype=pl.Float64),
                "rolling_beta": pl.Series([None] * len(returns), dtype=pl.Float64),
            }
        )

    returns = to_float_series(returns)
    benchmark = to_float_series(benchmark)

    ppy = periods_per_year or get_config().periods_per_year

    ann_factor = get_annualization_factor(periods_per_year=ppy)

    # Rolling means
    rolling_mean_ret = returns.rolling_mean(window_size=rolling_period)
    rolling_mean_bench = benchmark.rolling_mean(window_size=rolling_period)

    # Rolling mean of product (for covariance)
    rolling_mean_product = (returns * benchmark).rolling_mean(window_size=rolling_period)

    # Rolling mean of benchmark squared (for variance)
    rolling_mean_bench_sq = (benchmark**2).rolling_mean(window_size=rolling_period)

    # Covariance: E[XY] - E[X]E[Y]
    rolling_cov = rolling_mean_product - rolling_mean_ret * rolling_mean_bench

    # Variance of benchmark: E[Y^2] - E[Y]^2
    rolling_var_bench = rolling_mean_bench_sq - rolling_mean_bench**2

    # Beta = Cov / Var
    beta = rolling_cov / rolling_var_bench

    # Alpha = mean_returns - beta * mean_benchmark, annualized
    # Annualize by multiplying by periods_per_year
    alpha = (rolling_mean_ret - beta * rolling_mean_bench) * ann_factor

    return pl.DataFrame(
        {
            "rolling_alpha": alpha,
            "rolling_beta": beta,
        }
    )
