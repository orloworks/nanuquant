"""Risk metrics for nanuquant.

This module provides risk-based metrics that match QuantStats output, except that
drawdown is measured from the starting capital (see :func:`to_drawdown_series`).
"""

from __future__ import annotations

import math

import polars as pl
from scipy import stats as scipy_stats

from nanuquant.config import get_config
from nanuquant.core.utils import (
    get_annualization_factor,
    to_float_series,
)
from nanuquant.core.validation import validate_returns


def volatility(
    returns: pl.Series,
    *,
    periods_per_year: int | None = None,
    annualize: bool = True,
) -> float:
    """Calculate return volatility (standard deviation).

    Parameters
    ----------
    returns : pl.Series
        Period returns.
    periods_per_year : int, optional
        Number of periods per year for annualization. If None, uses config default.
    annualize : bool, default True
        If True, annualize the volatility using sqrt(periods_per_year).

    Returns
    -------
    float
        Annualized (or raw) volatility of returns.

    Notes
    -----
    Formula: std(returns) * sqrt(periods_per_year)

    Examples
    --------
    >>> import polars as pl
    >>> returns = pl.Series([0.01, -0.02, 0.015, -0.01, 0.02])
    >>> volatility(returns, periods_per_year=252)
    0.2726...
    """
    returns = validate_returns(returns)
    if returns.is_empty():
        return 0.0

    returns = to_float_series(returns)
    config = get_config()

    # Use sample std dev (ddof=1)
    std = returns.std(ddof=config.ddof)
    if std is None:
        return 0.0

    if annualize:
        ann_factor = get_annualization_factor(
            periods_per_year=periods_per_year or config.periods_per_year
        )
        return float(std * math.sqrt(ann_factor))

    return float(std)


def var(
    returns: pl.Series,
    *,
    sigma: float = 1.0,
    confidence: float = 0.95,
) -> float:
    """Calculate Value at Risk (VaR) using parametric method.

    Matches QuantStats implementation using normal distribution.

    Parameters
    ----------
    returns : pl.Series
        Period returns.
    sigma : float, default 1.0
        Sigma multiplier for standard deviation.
    confidence : float, default 0.95
        Confidence level (e.g., 0.95 for 95%).

    Returns
    -------
    float
        VaR as a negative number representing the return at the given confidence.

    Notes
    -----
    Uses parametric VaR: norm.ppf(1 - confidence, mean, sigma * std)

    Assumes normally distributed returns. Real market returns often have fat
    tails, making parametric VaR optimistic. For non-normal returns, use
    ``institutional.cornish_fisher_var()`` or ``institutional.historical_var()``.

    Examples
    --------
    >>> import polars as pl
    >>> returns = pl.Series([-0.05, -0.02, 0.01, 0.03, -0.01])
    >>> var(returns, confidence=0.95)
    -0.0578...
    """
    returns = validate_returns(returns)
    if returns.is_empty():
        return 0.0

    returns = to_float_series(returns)

    mean_ret = returns.mean()
    std_ret = returns.std()

    if mean_ret is None or std_ret is None:
        return 0.0

    if std_ret == 0:
        return float(mean_ret)  # a zero-width normal is its mean; scipy's ppf gives NaN
    # Use scipy's norm.ppf to match QuantStats exactly
    return float(scipy_stats.norm.ppf(1 - confidence, mean_ret, sigma * std_ret))


def cvar(
    returns: pl.Series,
    *,
    sigma: float = 1.0,
    confidence: float = 0.95,
    strict: bool = False,
) -> float:
    """Calculate Conditional Value at Risk (Expected Shortfall).

    CVaR is the expected loss given that loss exceeds VaR.
    Matches QuantStats implementation.

    Parameters
    ----------
    returns : pl.Series
        Period returns.
    sigma : float, default 1.0
        Sigma multiplier for VaR calculation.
    confidence : float, default 0.95
        Confidence level.
    strict : bool, default False
        False (QuantStats): the tail is ``returns <= VaR`` and an empty tail gives
        ``min(returns)``. True: the tail is ``returns < VaR`` and an empty tail
        gives the VaR itself.

    Returns
    -------
    float
        CVaR as a negative number representing expected return in tail.

    Notes
    -----
    CVaR = mean(returns[returns <= VaR]), or ``<`` when ``strict``.

    Examples
    --------
    >>> import polars as pl
    >>> returns = pl.Series([-0.10, -0.05, -0.02, 0.01, 0.03])
    >>> cvar(returns, confidence=0.95)
    -0.1
    """
    returns = validate_returns(returns)
    if returns.is_empty():
        return 0.0

    returns = to_float_series(returns)

    # Get the VaR threshold using parametric method
    var_threshold = var(returns, sigma=sigma, confidence=confidence)

    if strict:
        tail = returns.filter(returns < var_threshold)
        return float(tail.mean()) if not tail.is_empty() else var_threshold  # type: ignore[arg-type]

    # Filter observations at or below VaR to compute expected shortfall
    tail_losses = returns.filter(returns <= var_threshold)

    if tail_losses.is_empty():
        # With small samples, the parametric VaR can be more extreme than any
        # observed return. Return the worst observed return as the best
        # empirical tail estimate rather than the parametric extrapolation.
        return float(returns.min())

    expected_shortfall = tail_losses.mean()
    if expected_shortfall is None:
        return float(returns.min())

    return float(expected_shortfall)


def to_drawdown_series(returns: pl.Series) -> pl.Series:
    """Convert returns to drawdown series.

    Parameters
    ----------
    returns : pl.Series
        Period returns.

    Returns
    -------
    pl.Series
        Drawdown series (always negative or zero values).

    Notes
    -----
    Drawdown at time t = wealth[t] / peak[t] - 1, where the peak is the running
    maximum of wealth starting from the starting capital of 1.0. This deliberately
    differs from QuantStats, whose peak starts at the first period's wealth and so
    reports no drawdown for a series that has only lost since inception.

    Examples
    --------
    >>> import polars as pl
    >>> returns = pl.Series([0.10, -0.05, 0.02, -0.08])
    >>> to_drawdown_series(returns).round(5).to_list()
    [0.0, -0.05, -0.031, -0.10852]
    """
    returns = validate_returns(returns, allow_empty=True, drop_nulls=False)
    if returns.is_empty():
        return pl.Series("drawdown", [], dtype=pl.Float64)

    returns = to_float_series(returns)

    # Calculate cumulative wealth (1 + cumulative return)
    cumulative = (1 + returns).cum_prod()

    # Running peak, starting from the starting capital (1.0): a loss from day one is
    # a drawdown. (QuantStats starts the peak at the first period's wealth, so it
    # reports no drawdown for a series that has only lost since inception.) Missing
    # returns stay null (a null wealth gives a null quotient).
    drawdown = cumulative / cumulative.cum_max().clip(lower_bound=1.0) - 1.0
    # Wealth at or below zero is ruin: the drawdown is -100% from then on. Compounding
    # further returns on non-positive wealth (possible with returns below -100%)
    # would report drawdowns beyond -100% that shrink as the "losses" continue.
    # (Checked with the native min() first: the masking query costs more than the
    # rest of the function, and ruin is rare.)
    lowest = cumulative.min()
    if lowest is not None and lowest <= 0:
        ruined = (cumulative <= 0).fill_null(False).cum_max()
        drawdown = pl.select(pl.when(ruined).then(pl.lit(-1.0)).otherwise(drawdown)).to_series()

    return drawdown.alias("drawdown")


def max_drawdown(returns: pl.Series) -> float:
    """Calculate maximum drawdown.

    Parameters
    ----------
    returns : pl.Series
        Period returns.

    Returns
    -------
    float
        Maximum drawdown as a negative number (e.g., -0.30 means 30% drawdown).

    Examples
    --------
    >>> import polars as pl
    >>> returns = pl.Series([0.10, -0.05, 0.02, -0.15, 0.05])
    >>> max_drawdown(returns)
    -0.1763...
    """
    returns = validate_returns(returns)
    if returns.is_empty():
        return 0.0

    dd_series = to_drawdown_series(returns)
    result = dd_series.min()

    if result is None:
        return 0.0

    return float(result)


def ulcer_index(returns: pl.Series) -> float:
    """Calculate the Ulcer Index (drawdown severity measure).

    Matches QuantStats for series that start with a non-negative return. Drawdown is
    measured from the starting capital (see :func:`to_drawdown_series`), so a series that
    starts with a loss can differ from QuantStats.

    Parameters
    ----------
    returns : pl.Series
        Period returns.

    Returns
    -------
    float
        Ulcer Index (always positive).

    Notes
    -----
    Ulcer Index = sqrt(sum(drawdown^2) / (n - 1))
    Uses sample formula (n-1 denominator) to match QuantStats.

    Examples
    --------
    >>> import polars as pl
    >>> returns = pl.Series([0.01, -0.02, 0.015, -0.03, 0.02])
    >>> ulcer_index(returns)
    0.0218...
    """
    returns = validate_returns(returns)
    if returns.is_empty():
        return 0.0

    n = len(returns)
    if n <= 1:
        return 0.0

    dd_series = to_drawdown_series(returns)

    # Square the drawdowns and sum
    dd_squared_sum = (dd_series**2).sum()

    if dd_squared_sum is None:
        return 0.0

    # Use (n - 1) denominator to match QuantStats
    return float(math.sqrt(dd_squared_sum / (n - 1)))


def downside_deviation(
    returns: pl.Series,
    *,
    mar: float | None = None,
    periods_per_year: int | None = None,
    annualize: bool = True,
) -> float:
    """Calculate downside deviation (semi-deviation below MAR).

    Matches QuantStats Sortino calculation formula.

    Parameters
    ----------
    returns : pl.Series
        Period returns.
    mar : float, optional
        Minimum Acceptable Return (per period). If None, uses config default (0).
    periods_per_year : int, optional
        Periods per year for annualization.
    annualize : bool, default True
        Whether to annualize the result.

    Returns
    -------
    float
        Downside deviation.

    Notes
    -----
    Formula: sqrt(sum(min(returns - MAR, 0)^2) / n)

    Uses population formula (n denominator) per Red Rock Capital Sortino paper,
    not sample formula (n-1). This matches QuantStats.

    Examples
    --------
    >>> import polars as pl
    >>> returns = pl.Series([0.01, -0.02, 0.015, -0.03, 0.02])
    >>> downside_deviation(returns, mar=0.0)
    0.2559...
    """
    returns = validate_returns(returns)
    if returns.is_empty():
        return 0.0

    returns = to_float_series(returns)
    config = get_config()

    target = mar if mar is not None else config.mar
    n = len(returns)

    # Get returns below target and square them
    excess = returns - target
    negative_returns = excess.filter(excess < 0)

    if negative_returns.is_empty():
        return 0.0

    # Sum of squared negative returns divided by total count
    squared_sum = (negative_returns**2).sum()
    if squared_sum is None:
        return 0.0

    dd = math.sqrt(squared_sum / n)

    if annualize:
        ann_factor = get_annualization_factor(
            periods_per_year=periods_per_year or config.periods_per_year
        )
        return float(dd * math.sqrt(ann_factor))

    return float(dd)
