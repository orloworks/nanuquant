"""Extended Value at Risk metrics.

Sign convention: every VaR in nanuquant (``nanuquant.var``, ``nanuquant.cvar`` and the
functions here) returns a **signed return**, so a loss is negative, as in QuantStats.

This module provides advanced VaR measures that account for non-normality
of return distributions, including Cornish-Fisher and Entropic VaR.

References
----------
- Cornish, E. A., & Fisher, R. A. (1937). "Moments and Cumulants in the
  Specification of Distributions"
- Ahmadi-Javid, A. (2012). "Entropic Value-at-Risk: A New Coherent Risk Measure"
"""

from __future__ import annotations

import math

import numpy as np
import polars as pl
from scipy import stats as scipy_stats

from nanuquant.core.utils import to_float_series
from nanuquant.core.validation import validate_min_length, validate_returns


def cornish_fisher_var(
    returns: pl.Series,
    confidence: float = 0.95,
) -> float:
    """Calculate Cornish-Fisher adjusted Value at Risk.

    The Cornish-Fisher expansion adjusts the VaR quantile to account for
    skewness and excess kurtosis in the return distribution, providing
    a more accurate estimate for non-normal returns.

    Parameters
    ----------
    returns : pl.Series
        Series of returns.
    confidence : float, default 0.95
        Confidence level (e.g., 0.95 for 95% VaR).

    Returns
    -------
    float
        Cornish-Fisher adjusted VaR as a signed return: the return not expected to be
        undercut with probability ``confidence`` (negative values are losses).

    Notes
    -----
    The Cornish-Fisher expansion modifies the normal quantile:

    z_cf = z + (z² - 1) * S/6 + (z³ - 3z) * K/24 - (2z³ - 5z) * S²/36

    Where:
    - z is the standard normal quantile
    - S is skewness
    - K is excess kurtosis

    VaR_cf = μ + z_cf * σ

    Examples
    --------
    >>> import polars as pl
    >>> import numpy as np
    >>> np.random.seed(42)
    >>> returns = pl.Series(np.random.normal(0, 0.02, 500))
    >>> cf_var = cornish_fisher_var(returns, confidence=0.95)
    >>> cf_var < 0
    True

    References
    ----------
    Cornish, E. A., & Fisher, R. A. (1937)
    """
    returns = validate_returns(returns)
    validate_min_length(returns, 4, "cornish_fisher_var")

    if not 0 < confidence < 1:
        raise ValueError("confidence must be between 0 and 1")

    returns = to_float_series(returns)

    # Calculate moments
    mu = returns.mean()
    sigma = returns.std(ddof=1)

    if mu is None or sigma is None:
        return 0.0
    if sigma == 0:
        return float(mu)  # no dispersion: every quantile is the mean

    mu = float(mu)
    sigma = float(sigma)

    # Skewness and kurtosis
    skew = float(scipy_stats.skew(returns.to_numpy(), bias=False))
    kurt = float(scipy_stats.kurtosis(returns.to_numpy(), bias=False, fisher=True))

    # Handle NaN from scipy
    if math.isnan(skew):
        skew = 0.0
    if math.isnan(kurt):
        kurt = 0.0

    # Standard normal quantile for left tail
    z = scipy_stats.norm.ppf(1 - confidence)

    # Cornish-Fisher expansion
    z2 = z * z
    z3 = z2 * z

    z_cf = z + (z2 - 1) * skew / 6 + (z3 - 3 * z) * kurt / 24 - (2 * z3 - 5 * z) * skew**2 / 36

    # VaR: the (1 - confidence) quantile of returns, as a signed return
    var = mu + z_cf * sigma

    return float(var)


def entropic_var(
    returns: pl.Series,
    confidence: float = 0.95,
) -> float:
    """Calculate Entropic Value at Risk (EVaR).

    EVaR is a coherent risk measure that provides an upper bound on both
    VaR and CVaR. It is based on the Chernoff inequality and has better
    mathematical properties than VaR.

    Parameters
    ----------
    returns : pl.Series
        Series of returns.
    confidence : float, default 0.95
        Confidence level.

    Returns
    -------
    float
        Entropic VaR as a signed return (negative values are losses). EVaR is the most
        conservative of the three: ``EVaR <= CVaR <= VaR`` in this sign convention.

    Notes
    -----
    EVaR is defined as:
        EVaR_α = inf_{z>0} { (1/z) * ln(E[exp(z * L)] / (1-α)) }

    Where L is the loss (negative return) and α is the confidence level.

    As loss magnitudes, VaR ≤ CVaR ≤ EVaR; the function returns ``-EVaR`` so that all
    nanuquant VaR functions share one sign convention.

    Examples
    --------
    >>> import polars as pl
    >>> import numpy as np
    >>> np.random.seed(42)
    >>> returns = pl.Series(np.random.normal(0, 0.02, 500))
    >>> evar = entropic_var(returns, confidence=0.95)
    >>> evar < 0
    True

    References
    ----------
    Ahmadi-Javid, A. (2012). "Entropic Value-at-Risk: A New Coherent Risk Measure"
    """
    returns = validate_returns(returns)
    validate_min_length(returns, 10, "entropic_var")

    if not 0 < confidence < 1:
        raise ValueError("confidence must be between 0 and 1")

    losses = -to_float_series(returns).to_numpy()
    return -_evar_of_losses(losses, 1 - confidence)


def _evar_of_losses(losses: np.ndarray, alpha: float) -> float:
    """Solve ``min_{z>0} (K(z) - ln(alpha)) / z`` with ``K`` the log-mean-exp of ``z*L``.

    The objective's derivative has the sign of ``g(z) = z*E_w[L] - K(z) + ln(alpha)``
    (``w`` the exponentially tilted weights), which rises from ``ln(alpha)`` at 0 to
    ``ln(alpha / p_max)``, ``p_max`` the share of observations at the largest loss. So
    the minimum is the root of ``g`` when ``p_max < alpha`` and the largest loss otherwise.
    Bisection on ``g`` needs no bounds on ``z``, whose optimum scales as 1/volatility.
    """
    lmax = float(losses.max())
    if np.mean(losses == lmax) >= alpha:
        return lmax
    centred = losses - lmax  # <= 0, so exp() never overflows
    log_alpha = math.log(alpha)

    def g(z: float) -> float:
        w = np.exp(z * centred)
        total = float(w.sum())
        k = z * lmax + math.log(total / len(losses))
        return z * float(w @ losses) / total - k + log_alpha

    lo, hi = 0.0, 1.0 / float(losses.std())
    while g(hi) < 0:
        lo, hi = hi, hi * 2
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        if g(mid) < 0:
            lo = mid
        else:
            hi = mid
    k = hi * lmax + math.log(float(np.exp(hi * centred).mean()))
    return (k - log_alpha) / hi


def modified_var(
    returns: pl.Series,
    confidence: float = 0.95,
) -> float:
    """Calculate Modified VaR using Cornish-Fisher expansion.

    This is an alias for cornish_fisher_var with a more intuitive name.

    Parameters
    ----------
    returns : pl.Series
        Series of returns.
    confidence : float, default 0.95
        Confidence level.

    Returns
    -------
    float
        Modified VaR as a signed return (negative values are losses).
    """
    return cornish_fisher_var(returns, confidence)


def historical_var(
    returns: pl.Series,
    confidence: float = 0.95,
) -> float:
    """Calculate historical (empirical) Value at Risk.

    Uses the empirical distribution of returns to estimate VaR,
    without assuming any parametric distribution.

    Parameters
    ----------
    returns : pl.Series
        Series of returns.
    confidence : float, default 0.95
        Confidence level.

    Returns
    -------
    float
        Historical VaR as a signed return: the ``1 - confidence`` quantile of the
        returns (negative values are losses).

    Examples
    --------
    >>> import polars as pl
    >>> import numpy as np
    >>> np.random.seed(42)
    >>> returns = pl.Series(np.random.normal(0, 0.02, 500))
    >>> hvar = historical_var(returns, confidence=0.95)
    >>> hvar < 0
    True
    """
    returns = validate_returns(returns)

    if not 0 < confidence < 1:
        raise ValueError("confidence must be between 0 and 1")

    returns = to_float_series(returns)

    # Quantile at (1 - confidence) level
    q = returns.quantile(1 - confidence, interpolation="linear")

    if q is None:
        return 0.0

    # Signed return: losses are negative
    return float(q)


def parametric_var(
    returns: pl.Series,
    confidence: float = 0.95,
) -> float:
    """Calculate parametric (Gaussian) Value at Risk.

    Assumes returns are normally distributed and uses the mean and
    standard deviation to calculate VaR.

    Parameters
    ----------
    returns : pl.Series
        Series of returns.
    confidence : float, default 0.95
        Confidence level.

    Returns
    -------
    float
        Parametric VaR as a signed return (negative values are losses).

    Examples
    --------
    >>> import polars as pl
    >>> import numpy as np
    >>> np.random.seed(42)
    >>> returns = pl.Series(np.random.normal(0, 0.02, 500))
    >>> pvar = parametric_var(returns, confidence=0.95)
    >>> pvar < 0
    True
    """
    returns = validate_returns(returns)

    if not 0 < confidence < 1:
        raise ValueError("confidence must be between 0 and 1")

    returns = to_float_series(returns)

    mu = returns.mean()
    sigma = returns.std(ddof=1)

    if mu is None or sigma is None:
        return 0.0
    if sigma == 0:
        return float(mu)  # no dispersion: every quantile is the mean

    # Standard normal quantile
    z = scipy_stats.norm.ppf(1 - confidence)

    # VaR
    var = float(mu) + z * float(sigma)

    return float(var)
