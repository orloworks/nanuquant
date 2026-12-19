"""Return metrics for nanuquant.

This module provides return-based metrics that match QuantStats output.
"""

from __future__ import annotations

import math
import numbers
from typing import Literal

import numpy as np
import polars as pl

from nanuquant.config import get_config
from nanuquant.core.utils import (
    get_annualization_factor,
    safe_divide,
    to_float_series,
)
from nanuquant.core.validation import validate_returns
from nanuquant.exceptions import MetricsError
from nanuquant.types import RiskFree


def excess_returns(
    returns: pl.Series,
    risk_free: RiskFree = 0.0,
    *,
    periods_per_year: int | None = None,
) -> pl.Series:
    """Subtract the risk-free return from each period's return.

    Parameters
    ----------
    returns : pl.Series
        Period returns.
    risk_free : float or pl.Series, default 0.0
        An annual rate, de-annualised as ``risk_free / periods_per_year``; or the
        per-period returns of a cash proxy (e.g. BIL or SGOV daily returns), the same
        length as ``returns`` and subtracted position by position.
    periods_per_year : int, optional
        Periods per year for de-annualising a rate. If None, uses config default.

    Returns
    -------
    pl.Series
        Excess returns, same length as ``returns``. A missing (null or NaN) risk-free
        value, a day the cash proxy didn't print, takes the prior period's value; leading
        gaps take the first available one. A missing return stays null, so point metrics
        drop it and rolling metrics null its windows.

    Raises
    ------
    MetricsError
        If ``risk_free`` is a series whose length differs from ``returns``, or that has
        no values at all.
    TypeError
        If ``risk_free`` is neither a real number nor a ``pl.Series`` (e.g. a numpy array).

    Examples
    --------
    >>> import polars as pl
    >>> excess_returns(pl.Series([0.01, 0.02]), 0.0252, periods_per_year=252).to_list()
    [0.0099, 0.0199]
    >>> excess_returns(pl.Series([0.01, 0.02]), pl.Series([0.0002, 0.0001])).to_list()
    [0.0098, 0.0199]
    """
    returns = to_float_series(validate_returns(returns, allow_empty=True, drop_nulls=False))
    if isinstance(risk_free, pl.Series):
        if len(risk_free) != len(returns):
            raise MetricsError(
                f"Risk-free series length ({len(risk_free)}) != returns length ({len(returns)})"
            )
        rf = to_float_series(validate_returns(risk_free, allow_empty=True, drop_nulls=False))
        rf = rf.fill_nan(None).forward_fill().backward_fill()
        if len(rf) and rf.null_count() == len(rf):
            raise MetricsError("Risk-free series has no values")
        return returns - rf
    # An array here would broadcast and be read as annual rates: only a scalar is a rate.
    if isinstance(risk_free, bool) or not isinstance(risk_free, numbers.Real):
        raise TypeError(
            f"risk_free must be a float rate or a pl.Series, got {type(risk_free).__name__}"
        )
    ppy = periods_per_year or get_config().periods_per_year
    return returns - risk_free / get_annualization_factor(periods_per_year=ppy)


def comp(returns: pl.Series) -> float:
    """Calculate total compounded return.

    Parameters
    ----------
    returns : pl.Series
        Period returns (not prices).

    Returns
    -------
    float
        Total compounded return. For example, 0.50 means 50% total return.

    Examples
    --------
    >>> import polars as pl
    >>> returns = pl.Series([0.10, 0.05, -0.02])
    >>> comp(returns)
    0.1319
    """
    returns = validate_returns(returns)
    if returns.is_empty():
        return 0.0

    returns = to_float_series(returns)
    return float((1 + returns).product() - 1)


def cagr(
    returns: pl.Series,
    *,
    periods_per_year: int | None = None,
) -> float:
    """Calculate Compound Annual Growth Rate.

    Parameters
    ----------
    returns : pl.Series
        Period returns (not prices).
    periods_per_year : int, optional
        Number of periods per year for annualization. If None, uses config default.

    Returns
    -------
    float
        Compound Annual Growth Rate. For example, 0.15 means 15% annual return.

    Notes
    -----
    Formula: (1 + total_return)^(periods_per_year / n) - 1

    Examples
    --------
    >>> import polars as pl
    >>> returns = pl.Series([0.01] * 252)  # 1% daily for a year
    >>> cagr(returns, periods_per_year=252)
    11.346...  # ~1134.6% annualized
    """
    returns = validate_returns(returns)
    if returns.is_empty():
        return 0.0

    returns = to_float_series(returns)
    n_periods = len(returns)

    if n_periods == 0:
        return 0.0

    config = get_config()
    ann_factor = get_annualization_factor(
        periods_per_year=periods_per_year or config.periods_per_year
    )

    total_return = comp(returns)
    # Handle negative total returns that would cause issues with fractional exponents
    if total_return < -1:
        return float("-inf")

    years = n_periods / ann_factor
    if years == 0:
        return 0.0

    return float((1 + total_return) ** (1 / years) - 1)


def avg_return(returns: pl.Series, *, exclude_zeros: bool = True) -> float:
    """Calculate the average (arithmetic mean) return.

    Matches QuantStats ``avg_return``: periods with exactly zero return are treated as
    periods without a position and excluded by default.

    Parameters
    ----------
    returns : pl.Series
        Period returns.
    exclude_zeros : bool, default True
        If True, average only the non-zero returns. If False, average every period.

    Returns
    -------
    float
        Mean return. 0.0 if there is nothing to average.

    Examples
    --------
    >>> import polars as pl
    >>> round(avg_return(pl.Series([0.01, 0.02, 0.0, -0.01, 0.03])), 4)
    0.0125
    """
    returns = validate_returns(returns)
    if returns.is_empty():
        return 0.0
    returns = to_float_series(returns)
    if exclude_zeros:
        returns = returns.filter(returns != 0)
        if returns.is_empty():
            return 0.0
    result = returns.mean()
    return float(result) if result is not None else 0.0


def avg_win(returns: pl.Series) -> float:
    """Calculate average winning (positive) return.

    Parameters
    ----------
    returns : pl.Series
        Period returns.

    Returns
    -------
    float
        Average of positive returns. Returns 0.0 if no positive returns.

    Examples
    --------
    >>> import polars as pl
    >>> returns = pl.Series([0.01, -0.02, 0.03, -0.01])
    >>> avg_win(returns)
    0.02
    """
    returns = validate_returns(returns)
    if returns.is_empty():
        return 0.0

    returns = to_float_series(returns)
    wins = returns.filter(returns > 0)

    if wins.is_empty():
        return 0.0

    result = wins.mean()
    return float(result) if result is not None else 0.0


def avg_loss(returns: pl.Series) -> float:
    """Calculate average losing (negative) return.

    Parameters
    ----------
    returns : pl.Series
        Period returns.

    Returns
    -------
    float
        Average of negative returns. Returns 0.0 if no negative returns.
        Note: This returns a negative value.

    Examples
    --------
    >>> import polars as pl
    >>> returns = pl.Series([0.01, -0.02, 0.03, -0.01])
    >>> avg_loss(returns)
    -0.015
    """
    returns = validate_returns(returns)
    if returns.is_empty():
        return 0.0

    returns = to_float_series(returns)
    losses = returns.filter(returns < 0)

    if losses.is_empty():
        return 0.0

    result = losses.mean()
    return float(result) if result is not None else 0.0


def best(returns: pl.Series) -> float:
    """Get the best (highest) single-period return.

    Parameters
    ----------
    returns : pl.Series
        Period returns.

    Returns
    -------
    float
        Maximum return in the series.

    Examples
    --------
    >>> import polars as pl
    >>> returns = pl.Series([0.01, -0.02, 0.05, -0.01])
    >>> best(returns)
    0.05
    """
    returns = validate_returns(returns)
    if returns.is_empty():
        return 0.0

    returns = to_float_series(returns)
    result = returns.max()
    return float(result) if result is not None else 0.0


def worst(returns: pl.Series) -> float:
    """Get the worst (lowest) single-period return.

    Parameters
    ----------
    returns : pl.Series
        Period returns.

    Returns
    -------
    float
        Minimum return in the series.

    Examples
    --------
    >>> import polars as pl
    >>> returns = pl.Series([0.01, -0.02, 0.05, -0.01])
    >>> worst(returns)
    -0.02
    """
    returns = validate_returns(returns)
    if returns.is_empty():
        return 0.0

    returns = to_float_series(returns)
    result = returns.min()
    return float(result) if result is not None else 0.0


def win_rate(returns: pl.Series, *, exclude_zeros: bool = True) -> float:
    """Calculate the fraction of periods with a positive return.

    Matches QuantStats ``win_rate``: periods with exactly zero return are treated as
    periods without a position and excluded from the denominator by default.

    Parameters
    ----------
    returns : pl.Series
        Period returns.
    exclude_zeros : bool, default True
        If True, divide by the number of non-zero periods. If False, by all periods.

    Returns
    -------
    float
        Fraction of counted periods that are positive (0 to 1). 0.0 if none are counted.

    Examples
    --------
    >>> import polars as pl
    >>> win_rate(pl.Series([0.01, -0.02, 0.0, 0.03, -0.01]))
    0.5
    """
    returns = validate_returns(returns)
    if returns.is_empty():
        return 0.0
    returns = to_float_series(returns)
    n_wins = int((returns > 0).sum())
    n_counted = int((returns != 0).sum()) if exclude_zeros else len(returns)
    return float(safe_divide(n_wins, n_counted, default=0.0))


def payoff_ratio(returns: pl.Series) -> float:
    """Calculate payoff ratio (average win / average loss).

    Parameters
    ----------
    returns : pl.Series
        Period returns.

    Returns
    -------
    float
        Ratio of average win to absolute average loss.
        Returns 0.0 if no wins or losses.

    Examples
    --------
    >>> import polars as pl
    >>> returns = pl.Series([0.02, -0.01, 0.03, -0.01])
    >>> payoff_ratio(returns)
    2.5
    """
    returns = validate_returns(returns)
    if returns.is_empty():
        return 0.0

    avg_w = avg_win(returns)
    avg_l = avg_loss(returns)

    # avg_loss returns negative, take absolute value
    if avg_l == 0:
        return float("inf") if avg_w > 0 else 0.0

    return float(safe_divide(avg_w, abs(avg_l), default=0.0))


def profit_factor(returns: pl.Series) -> float:
    """Calculate profit factor (sum of wins / sum of losses).

    Parameters
    ----------
    returns : pl.Series
        Period returns.

    Returns
    -------
    float
        Ratio of gross profits to gross losses.
        Returns inf if no losses, 0.0 if no wins.

    Examples
    --------
    >>> import polars as pl
    >>> returns = pl.Series([0.02, -0.01, 0.03, -0.01])
    >>> profit_factor(returns)
    2.5
    """
    returns = validate_returns(returns)
    if returns.is_empty():
        return 0.0

    returns = to_float_series(returns)
    wins = returns.filter(returns > 0)
    losses = returns.filter(returns < 0)

    sum_wins = wins.sum() if not wins.is_empty() else 0.0
    sum_losses = abs(losses.sum()) if not losses.is_empty() else 0.0

    if sum_losses == 0:
        return float("inf") if sum_wins > 0 else 0.0

    return float(safe_divide(sum_wins, sum_losses, default=0.0))


def consecutive_wins(returns: pl.Series, *, zeros: Literal["break", "skip"] = "break") -> int:
    """Calculate maximum consecutive winning periods.

    Matches QuantStats consecutive_wins implementation.

    Parameters
    ----------
    returns : pl.Series
        Period returns.
    zeros : {"break", "skip"}, default "break"
        How a zero return affects a streak. ``"break"`` (QuantStats) ends it;
        ``"skip"`` ignores the period, so the streak neither grows nor resets.

    Returns
    -------
    int
        Maximum number of consecutive positive returns.

    Examples
    --------
    >>> import polars as pl
    >>> returns = pl.Series([0.01, 0.02, 0.03, -0.01, 0.02, 0.01])
    >>> consecutive_wins(returns)
    3
    """
    returns = validate_returns(returns)
    if returns.is_empty():
        return 0

    returns = to_float_series(returns)
    if zeros == "skip":
        returns = returns.filter(returns != 0)
    elif zeros != "break":
        raise ValueError(f"zeros must be 'break' or 'skip', got {zeros!r}")

    # Identify wins (1 for positive, 0 otherwise)
    is_win = (returns > 0).cast(pl.Int32)

    if is_win.sum() == 0:
        return 0

    # Count consecutive wins using cumsum and reset on loss
    # When we hit a loss, we mark a new group
    group_id = (is_win == 0).cum_sum()

    # Count wins within each group
    df = pl.DataFrame({"is_win": is_win, "group": group_id})

    # Filter only win rows and count per group
    win_groups = df.filter(pl.col("is_win") == 1).group_by("group").len()

    if win_groups.is_empty():
        return 0

    return int(win_groups["len"].max())


def consecutive_losses(returns: pl.Series, *, zeros: Literal["break", "skip"] = "break") -> int:
    """Calculate maximum consecutive losing periods.

    Matches QuantStats consecutive_losses implementation.

    Parameters
    ----------
    returns : pl.Series
        Period returns.
    zeros : {"break", "skip"}, default "break"
        How a zero return affects a streak. ``"break"`` (QuantStats) ends it;
        ``"skip"`` ignores the period, so the streak neither grows nor resets.

    Returns
    -------
    int
        Maximum number of consecutive negative returns.

    Examples
    --------
    >>> import polars as pl
    >>> returns = pl.Series([0.01, -0.02, -0.03, -0.01, 0.02, 0.01])
    >>> consecutive_losses(returns)
    3
    """
    returns = validate_returns(returns)
    if returns.is_empty():
        return 0

    returns = to_float_series(returns)
    if zeros == "skip":
        returns = returns.filter(returns != 0)
    elif zeros != "break":
        raise ValueError(f"zeros must be 'break' or 'skip', got {zeros!r}")

    # Identify losses (1 for negative, 0 otherwise)
    is_loss = (returns < 0).cast(pl.Int32)

    if is_loss.sum() == 0:
        return 0

    # Count consecutive losses using cumsum and reset on win
    # When we hit a win (or zero), we mark a new group
    group_id = (is_loss == 0).cum_sum()

    # Count losses within each group
    df = pl.DataFrame({"is_loss": is_loss, "group": group_id})

    # Filter only loss rows and count per group
    loss_groups = df.filter(pl.col("is_loss") == 1).group_by("group").len()

    if loss_groups.is_empty():
        return 0

    return int(loss_groups["len"].max())


def levered_returns(
    returns: pl.Series,
    leverage: float | pl.Series,
    financing_rate: RiskFree = 0.0,
    *,
    periods_per_year: int | None = None,
) -> pl.Series:
    """Returns of holding the strategy at ``leverage`` times, net of financing.

    ``r_L = L * r - (L - 1) * f``, where ``f`` is the per-period financing rate. Above
    1x the borrowed ``L - 1`` costs ``f``; below 1x the uninvested ``1 - L`` is cash
    and earns ``f``. Rebalanced to ``L`` every period.

    Parameters
    ----------
    returns : pl.Series
        Period returns of the unlevered strategy.
    leverage : float or pl.Series
        Exposure as a multiple of equity, ``>= 0``: a constant, or a series the same
        length as ``returns`` for time-varying leverage (a missing value gives a
        missing result).
    financing_rate : float or pl.Series, default 0.0
        An annual rate, de-annualised as ``financing_rate / periods_per_year``; or the
        per-period returns of a cash proxy (e.g. BIL daily returns), position by
        position, missing values forward-filled, as ``risk_free`` in
        :func:`excess_returns`.
    periods_per_year : int, optional
        Periods per year for de-annualising a rate. If None, uses config default (252).

    Returns
    -------
    pl.Series
        Levered returns, same length as ``returns``; a missing return stays missing.
        Ruin: the first period whose levered return is -100% or worse returns exactly
        -1 and every later period returns 0, so wealth stays at 0 and the drawdown at
        -1 (equity cannot go negative; the loss beyond it is the lender's).

    Raises
    ------
    ValueError
        If a leverage is negative or not finite.
    MetricsError
        If ``leverage`` or ``financing_rate`` is a series of a different length.

    Examples
    --------
    >>> import polars as pl
    >>> r = levered_returns(pl.Series([0.01, -0.02]), 2.0, 0.0252, periods_per_year=252)
    >>> r.round(10).to_list()
    [0.0199, -0.0401]
    >>> levered_returns(pl.Series([0.1, -0.6, 0.3]), 2.0).to_list()  # ruined in period 2
    [0.2, -1.0, 0.0]
    """
    returns = to_float_series(validate_returns(returns, allow_empty=True, drop_nulls=False))
    if isinstance(leverage, pl.Series):
        if len(leverage) != len(returns):
            raise MetricsError(
                f"Leverage series length ({len(leverage)}) != returns length ({len(returns)})"
            )
        lev_series = to_float_series(validate_returns(leverage, allow_empty=True, drop_nulls=False))
        bad = ((lev_series < 0) | lev_series.is_infinite()).any()
        lev: pl.Series | float = lev_series
    else:
        lev = float(leverage)
        bad = not (math.isfinite(lev) and lev >= 0)
    if bad:
        raise ValueError("leverage must be finite and >= 0")

    # The per-period rate: 0 - f, negated, reuses excess_returns' rate handling exactly.
    zeros = pl.zeros(len(returns), dtype=pl.Float64, eager=True)
    rate = -excess_returns(zeros, financing_rate, periods_per_year=periods_per_year)
    levered = (lev * returns - (lev - 1.0) * rate).to_numpy().copy()

    ruined = np.flatnonzero(levered <= -1.0)
    if ruined.size:
        k = ruined[0]
        levered[k] = -1.0
        tail = levered[k + 1 :]
        tail[~np.isnan(tail)] = 0.0
    return pl.Series("levered_returns", levered).fill_nan(None)
