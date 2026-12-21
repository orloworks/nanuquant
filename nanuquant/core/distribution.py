"""Distribution metrics for nanuquant.

This module provides statistical distribution metrics that match QuantStats output.
"""

from __future__ import annotations

import math
import warnings
from typing import Literal, NamedTuple

import numpy as np
import numpy.typing as npt
import polars as pl
from scipy import stats as scipy_stats

from nanuquant.core.utils import to_float_series
from nanuquant.core.validation import validate_returns


def skewness(returns: pl.Series) -> float:
    """Calculate skewness of returns.

    Matches QuantStats implementation using scipy.stats.skew.

    Parameters
    ----------
    returns : pl.Series
        Period returns.

    Returns
    -------
    float
        Skewness of returns. Negative indicates left tail, positive indicates right tail.

    Notes
    -----
    Skewness measures asymmetry of the return distribution.
    - Positive: More frequent small losses, occasional large gains
    - Negative: More frequent small gains, occasional large losses

    Examples
    --------
    >>> import polars as pl
    >>> returns = pl.Series([0.01, -0.02, 0.03, -0.01, 0.05])
    >>> skewness(returns)
    0.306...
    """
    returns = validate_returns(returns)
    if returns.is_empty():
        return 0.0

    returns = to_float_series(returns)
    if len(returns) < 3:
        return 0.0

    # Use scipy with bias=False to match QuantStats (same as pandas)
    return float(scipy_stats.skew(returns.to_numpy(), bias=False))


def kurtosis(returns: pl.Series) -> float:
    """Calculate excess kurtosis of returns.

    Matches QuantStats implementation using scipy.stats.kurtosis.

    Parameters
    ----------
    returns : pl.Series
        Period returns.

    Returns
    -------
    float
        Excess kurtosis of returns. Values > 0 indicate fat tails.

    Notes
    -----
    Excess kurtosis measures tail weight relative to normal distribution.
    - Positive (leptokurtic): Fatter tails, more outliers
    - Negative (platykurtic): Thinner tails, fewer outliers
    - Zero (mesokurtic): Similar to normal distribution

    Examples
    --------
    >>> import polars as pl
    >>> returns = pl.Series([0.01, -0.02, 0.03, -0.01, 0.05])
    >>> kurtosis(returns)
    -1.543...
    """
    returns = validate_returns(returns)
    if returns.is_empty():
        return 0.0

    returns = to_float_series(returns)
    if len(returns) < 4:
        return 0.0

    # Use scipy with bias=False to match QuantStats (same as pandas)
    return float(scipy_stats.kurtosis(returns.to_numpy(), bias=False))


def jarque_bera(returns: pl.Series) -> tuple[float, float]:
    """Perform Jarque-Bera normality test.

    Parameters
    ----------
    returns : pl.Series
        Period returns.

    Returns
    -------
    Tuple[float, float]
        (test_statistic, p_value). Low p-value indicates non-normal distribution.

    Notes
    -----
    Null hypothesis: Data is normally distributed.
    P-value < 0.05 suggests rejection of normality.

    Examples
    --------
    >>> import polars as pl
    >>> returns = pl.Series([0.01, -0.02, 0.03, -0.01, 0.05] * 20)
    >>> stat, pval = jarque_bera(returns)
    """
    returns = validate_returns(returns)
    if returns.is_empty() or len(returns) < 4:
        return (0.0, 1.0)

    returns = to_float_series(returns)
    stat, pval = scipy_stats.jarque_bera(returns.to_numpy())
    return (float(stat), float(pval))


def shapiro_wilk(returns: pl.Series) -> tuple[float, float]:
    """Perform Shapiro-Wilk normality test.

    Parameters
    ----------
    returns : pl.Series
        Period returns.

    Returns
    -------
    Tuple[float, float]
        (test_statistic, p_value). Low p-value indicates non-normal distribution.

    Notes
    -----
    Null hypothesis: Data is normally distributed.
    P-value < 0.05 suggests rejection of normality.
    Limited to samples of size 3 to 5000.

    Examples
    --------
    >>> import polars as pl
    >>> returns = pl.Series([0.01, -0.02, 0.03, -0.01, 0.05])
    >>> stat, pval = shapiro_wilk(returns)
    """
    returns = validate_returns(returns)
    if returns.is_empty() or len(returns) < 3:
        return (0.0, 1.0)

    returns = to_float_series(returns)
    # Shapiro-Wilk is limited to 5000 samples
    if len(returns) > 5000:
        warnings.warn(
            f"Shapiro-Wilk limited to 5000 samples; truncating from {len(returns)}. "
            "Consider jarque_bera() for larger datasets.",
            UserWarning,
            stacklevel=2,
        )
        returns = returns.head(5000)

    stat, pval = scipy_stats.shapiro(returns.to_numpy())
    return (float(stat), float(pval))


def outlier_win_ratio(returns: pl.Series, quantile: float = 0.99) -> float:
    """Calculate the outlier win ratio.

    Matches QuantStats ``outlier_win_ratio``: the ``quantile`` return of the whole
    series divided by the mean of the non-negative returns. It measures how far the
    best periods stand above a typical up period.

    Parameters
    ----------
    returns : pl.Series
        Period returns.
    quantile : float, default 0.99
        Upper-tail quantile of all returns used as the outlier level.

    Returns
    -------
    float
        Outlier win ratio. 0.0 if there are no non-negative returns or their mean is 0.
    """
    returns = validate_returns(returns)
    if returns.is_empty():
        return 0.0
    returns = to_float_series(returns)
    level = returns.quantile(quantile, interpolation="linear")
    up = returns.filter(returns >= 0)
    mean_up = up.mean() if not up.is_empty() else None
    if level is None or mean_up is None or mean_up == 0:
        return 0.0
    return float(level / mean_up)


def outlier_loss_ratio(returns: pl.Series, quantile: float = 0.01) -> float:
    """Calculate the outlier loss ratio.

    Matches QuantStats ``outlier_loss_ratio``: the ``quantile`` return of the whole
    series divided by the mean of the negative returns. It measures how far the worst
    periods stand below a typical down period.

    Parameters
    ----------
    returns : pl.Series
        Period returns.
    quantile : float, default 0.01
        Lower-tail quantile of all returns used as the outlier level.

    Returns
    -------
    float
        Outlier loss ratio (positive when the tail quantile is a loss). 0.0 if there
        are no negative returns.
    """
    returns = validate_returns(returns)
    if returns.is_empty():
        return 0.0
    returns = to_float_series(returns)
    level = returns.quantile(quantile, interpolation="linear")
    down = returns.filter(returns < 0)
    mean_down = down.mean() if not down.is_empty() else None
    if level is None or mean_down is None or mean_down == 0:
        return 0.0
    return float(level / mean_down)


def expected_return(returns: pl.Series) -> float:
    """Calculate the expected (geometric mean) return per period.

    Matches QuantStats ``expected_return``: ``prod(1 + r) ** (1 / n) - 1``. For the
    arithmetic mean use :func:`nanuquant.avg_return` with ``exclude_zeros=False``.

    Parameters
    ----------
    returns : pl.Series
        Period returns.

    Returns
    -------
    float
        Geometric mean return per period.
    """
    return geometric_mean(returns)


def geometric_mean(returns: pl.Series) -> float:
    """Calculate geometric mean of returns.

    Matches QuantStats geometric_mean function.

    Parameters
    ----------
    returns : pl.Series
        Period returns.

    Returns
    -------
    float
        Geometric mean return per period.

    Notes
    -----
    Formula: (product(1 + returns))^(1/n) - 1

    Examples
    --------
    >>> import polars as pl
    >>> returns = pl.Series([0.01, 0.02, -0.01, 0.03])
    >>> geometric_mean(returns)
    0.0123...
    """
    returns = validate_returns(returns)
    if returns.is_empty():
        return 0.0

    growth = 1 + to_float_series(returns)

    if (growth == 0).any():
        return -1.0  # total loss
    if (growth < 0).sum() % 2 == 1:
        return float("nan")  # wealth below zero has no real geometric mean

    # Mean log growth instead of product ** (1 / n): the product of a long series
    # underflows to 0 (read as a total loss) or overflows to inf.
    log_mean = growth.abs().log().mean()
    if log_mean is None:
        return 0.0
    return float(math.expm1(float(log_mean)))


def outliers(
    returns: pl.Series,
    *,
    quantile: float = 0.95,
) -> pl.Series:
    """Identify returns that exceed the specified quantile threshold.

    Matches QuantStats outliers implementation.

    Parameters
    ----------
    returns : pl.Series
        Period returns.
    quantile : float, default 0.95
        Quantile threshold. Returns above this percentile are considered outliers.

    Returns
    -------
    pl.Series
        Series containing only the outlier returns (values above the quantile).

    Examples
    --------
    >>> import polars as pl
    >>> returns = pl.Series([0.01, -0.02, 0.10, 0.02, -0.01, 0.15, 0.03])
    >>> outliers(returns, quantile=0.90)
    shape: (1,)
    Series: '' [f64]
    [
        0.15
    ]
    """
    returns = validate_returns(returns, allow_empty=True)
    if returns.is_empty():
        return pl.Series([], dtype=pl.Float64)

    returns = to_float_series(returns)

    threshold = returns.quantile(quantile, interpolation="linear")
    if threshold is None:
        return pl.Series([], dtype=pl.Float64)

    result = returns.filter(returns > threshold)
    return result


def remove_outliers(
    returns: pl.Series,
    *,
    quantile: float = 0.95,
) -> pl.Series:
    """Remove returns that exceed the specified quantile threshold.

    Matches QuantStats remove_outliers implementation.

    Parameters
    ----------
    returns : pl.Series
        Period returns.
    quantile : float, default 0.95
        Quantile threshold. Returns above this percentile are removed.

    Returns
    -------
    pl.Series
        Series with outlier returns removed.

    Examples
    --------
    >>> import polars as pl
    >>> returns = pl.Series([0.01, -0.02, 0.10, 0.02, -0.01, 0.15, 0.03])
    >>> clean = remove_outliers(returns, quantile=0.90)
    >>> len(clean)  # One value removed
    6
    """
    returns = validate_returns(returns, allow_empty=True)
    if returns.is_empty():
        return pl.Series([], dtype=pl.Float64)

    returns = to_float_series(returns)

    threshold = returns.quantile(quantile, interpolation="linear")
    if threshold is None:
        return returns

    result = returns.filter(returns < threshold)
    return result


def outliers_iqr(
    returns: pl.Series,
) -> pl.Series:
    """Identify outliers using the IQR (Interquartile Range) method.

    Parameters
    ----------
    returns : pl.Series
        Period returns.

    Returns
    -------
    pl.Series
        Series containing only the outlier returns.

    Notes
    -----
    Outliers are values below Q1 - 1.5*IQR or above Q3 + 1.5*IQR.
    This is the method used by QuantStats' distribution() function.

    Examples
    --------
    >>> import polars as pl
    >>> returns = pl.Series([0.01, -0.02, 0.10, 0.02, -0.01, -0.15, 0.03])
    >>> outliers_iqr(returns)
    shape: (2,)
    ...
    """
    returns = validate_returns(returns, allow_empty=True)
    if returns.is_empty():
        return pl.Series([], dtype=pl.Float64)

    returns = to_float_series(returns)

    q1 = returns.quantile(0.25, interpolation="linear")
    q3 = returns.quantile(0.75, interpolation="linear")

    if q1 is None or q3 is None:
        return pl.Series([], dtype=pl.Float64)

    iqr = q3 - q1
    lower_bound = q1 - 1.5 * iqr
    upper_bound = q3 + 1.5 * iqr

    result = returns.filter((returns < lower_bound) | (returns > upper_bound))
    return result


def remove_outliers_iqr(
    returns: pl.Series,
) -> pl.Series:
    """Remove outliers using the IQR (Interquartile Range) method.

    Parameters
    ----------
    returns : pl.Series
        Period returns.

    Returns
    -------
    pl.Series
        Series with outliers removed.

    Notes
    -----
    Outliers are values below Q1 - 1.5*IQR or above Q3 + 1.5*IQR.

    Examples
    --------
    >>> import polars as pl
    >>> returns = pl.Series([0.01, -0.02, 0.10, 0.02, -0.01, -0.15, 0.03])
    >>> clean = remove_outliers_iqr(returns)
    >>> len(clean) < 7  # Some values removed
    True
    """
    returns = validate_returns(returns, allow_empty=True)
    if returns.is_empty():
        return pl.Series([], dtype=pl.Float64)

    returns = to_float_series(returns)

    q1 = returns.quantile(0.25, interpolation="linear")
    q3 = returns.quantile(0.75, interpolation="linear")

    if q1 is None or q3 is None:
        return returns

    iqr = q3 - q1
    lower_bound = q1 - 1.5 * iqr
    upper_bound = q3 + 1.5 * iqr

    result = returns.filter((returns >= lower_bound) & (returns <= upper_bound))
    return result


class LinearFit(NamedTuple):
    """Ordinary least-squares line; see :func:`linear_regression`."""

    slope: float
    intercept: float
    r_squared: float


def linear_regression(values: pl.Series) -> LinearFit:
    """Fit ``values`` against their position ``0..n-1`` by ordinary least squares.

    Parameters
    ----------
    values : pl.Series
        Any numeric series (returns, prices, equity). Missing and non-finite values are
        skipped but keep their position on the x axis.

    Returns
    -------
    LinearFit
        ``(slope, intercept, r_squared)``. With fewer than two usable points the line
        is undefined: ``(nan, nan, 0.0)``. ``r_squared`` is 0.0 for a flat series.

    Notes
    -----
    Centered form: ``slope = Sxy / Sxx`` about the means, ``intercept = mean(y) -
    slope * mean(x)``, ``r_squared = 1 - SSres / SStot``. The R² of prices against time
    is :func:`nanuquant.indicators.trend_clarity` over a whole window.

    Examples
    --------
    >>> import polars as pl
    >>> linear_regression(pl.Series([1.0, 3.0, 5.0]))
    LinearFit(slope=2.0, intercept=1.0, r_squared=1.0)
    """
    y = values.cast(pl.Float64).fill_null(float("nan")).to_numpy()
    return _ols(np.arange(y.shape[0], dtype=np.float64), y)


def _ols(x: npt.NDArray[np.float64], y: npt.NDArray[np.float64]) -> LinearFit:
    """OLS of ``y`` on ``x`` over the pairs where both are finite; see :func:`linear_regression`.

    No spread in ``x`` (``Sxx < 1e-12``) leaves the line undefined, like fewer than two pairs.
    """
    keep = np.isfinite(x) & np.isfinite(y)
    x, y = x[keep], y[keep]
    if x.shape[0] < 2:
        return LinearFit(float("nan"), float("nan"), 0.0)
    dx = x - x.mean()
    dy = y - y.mean()
    sxx = float(dx @ dx)
    if sxx < 1e-12:
        return LinearFit(float("nan"), float("nan"), 0.0)
    slope = float(dx @ dy) / sxx
    intercept = float(y.mean() - slope * x.mean())
    resid = y - (intercept + slope * x)
    ss_tot = float(dy @ dy)
    r_squared = 1.0 - float(resid @ resid) / ss_tot if ss_tot > 0 else 0.0
    return LinearFit(slope, intercept, r_squared)


def _silverman_bandwidth(values: npt.NDArray[np.float64]) -> float:
    """``0.9 * min(sd, IQR / 1.34) * n^-0.2`` (Silverman 1986); NaN when it would not be positive.

    sd is ddof=1 and the IQR uses linear percentiles. An IQR of 0 falls back to sd, so a
    sample with most values tied still gets a bandwidth.
    """
    n = values.shape[0]
    if n < 2:
        return float("nan")
    sd = float(values.std(ddof=1))
    q25, q75 = np.percentile(values, [25.0, 75.0])
    iqr = float(q75 - q25)
    spread = min(sd, iqr / 1.34) if iqr > 0 else sd
    return 0.9 * spread * n**-0.2 if spread > 0 else float("nan")


def kde(
    returns: pl.Series,
    points: npt.ArrayLike | pl.Series | None = None,
    bandwidth: Literal["silverman"] | float = "silverman",
) -> tuple[pl.Series, pl.Series]:
    """Gaussian kernel density estimate of the return distribution.

    ``density(x) = sum(phi((x - r_i) / h)) / (n * h)``, with ``phi`` the standard normal
    density.

    Parameters
    ----------
    returns : pl.Series
        Period returns. Missing and non-finite values are skipped.
    points : array-like or pl.Series, optional
        Where to evaluate the density. Default: 512 evenly spaced points from
        ``min - 3h`` to ``max + 3h``, as R's ``density()``, so the tails reach near zero
        (just ``min`` to ``max`` when ``h`` is undefined; all at 0 with no returns).
    bandwidth : "silverman" or float, default "silverman"
        ``"silverman"`` is ``h = 0.9 * min(sd, IQR / 1.34) * n^-0.2`` (Silverman 1986),
        with sd at ddof=1, linear-percentile IQR, and sd alone when the IQR is 0. A
        float is used as given and must be positive.

    Returns
    -------
    tuple of pl.Series
        ``(points, density)``. The density is NaN everywhere when the Silverman
        bandwidth is undefined: fewer than two returns, or a flat series (h would be 0).

    Examples
    --------
    >>> import polars as pl
    >>> x, y = kde(pl.Series([-0.02, -0.01, 0.0, 0.01, 0.02]))
    >>> len(x), len(y)
    (512, 512)
    """
    r = to_float_series(validate_returns(returns, allow_empty=True)).to_numpy()
    r = r[np.isfinite(r)]
    if isinstance(bandwidth, str):
        if bandwidth != "silverman":
            raise ValueError(f"unsupported bandwidth {bandwidth!r}; use 'silverman' or a float")
        h = _silverman_bandwidth(r)
    else:
        h = float(bandwidth)
        if not (math.isfinite(h) and h > 0):
            raise ValueError(f"bandwidth must be a positive number, got {bandwidth!r}")
    if points is None:
        lo, hi = (float(r.min()), float(r.max())) if r.shape[0] else (0.0, 0.0)
        cut = 3 * h if math.isfinite(h) else 0.0
        grid = np.linspace(lo - cut, hi + cut, 512)
    else:
        grid = np.asarray(points, dtype=np.float64)
    density = np.full(grid.shape[0], np.nan)
    if math.isfinite(h) and r.shape[0] > 0:
        # Blocks of grid rows keep the temporaries near 2 MB, whatever the sample size.
        rows = max(1, (1 << 18) // r.shape[0])
        total = np.empty(grid.shape[0])
        for i in range(0, grid.shape[0], rows):
            z = (grid[i : i + rows, None] - r[None, :]) / h
            total[i : i + rows] = np.exp(-0.5 * z * z).sum(axis=1)
        density = total / (r.shape[0] * h * math.sqrt(2 * math.pi))
    return pl.Series("points", grid, dtype=pl.Float64), pl.Series("density", density)


def winsorize(values: pl.Series, limit: float = 2.5) -> pl.Series:
    """Clip to the full-sample mean plus or minus ``limit`` sample standard deviations.

    Adapted from gs-quant (see NOTICE). Preserves row count, order, and missing values.
    """
    if not math.isfinite(limit) or limit < 0:
        raise ValueError("limit must be non-negative and finite")
    sample = to_float_series(validate_returns(values, allow_empty=True, drop_nulls=False))
    if sample.is_infinite().any():
        raise ValueError("values must be finite or missing")
    center, scale = sample.mean(), sample.std(ddof=1)
    if scale is None:
        return sample
    return sample.clip(center - limit * scale, center + limit * scale)
