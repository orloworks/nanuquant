"""Covariance estimators and simple allocation rules.

Return matrices are periods (rows) by assets (columns): a ``pl.DataFrame`` with one
column per asset, or a 2-D array. Rows with any missing (null, NaN) return are
dropped, never zero-filled.

References
----------
- Ledoit, O., & Wolf, M. (2003). "Improved estimation of the covariance matrix of
  stock returns with an application to portfolio selection". *Journal of Empirical
  Finance*, 10(5), 603-621.
- Ledoit, O., & Wolf, M. (2004). "Honey, I Shrunk the Sample Covariance Matrix".
  *Journal of Portfolio Management*, 30(4), 110-119.
- J.P. Morgan/Reuters (1996). *RiskMetrics Technical Document*, 4th ed.
"""

from __future__ import annotations

import math
from typing import Literal, NamedTuple

import numpy as np
import numpy.typing as npt
import polars as pl

from nanuquant.institutional._helpers import complete_cases


class CovarianceResult(NamedTuple):
    """A covariance estimate with the correlations and volatilities it implies.

    Attributes
    ----------
    matrix : np.ndarray
        Covariance matrix, per period (not annualised).
    correlation_matrix : np.ndarray
        ``cov_ij / (vol_i vol_j)``; a zero-volatility asset has correlation 0 with
        the others and 1 with itself.
    volatilities : np.ndarray
        Annualised volatilities, ``sqrt(cov_ii * periods_per_year)``.
    shrinkage_intensity : float
        Weight on the shrinkage target (0 = sample covariance, 1 = target); 0 for EWMA.
    """

    matrix: np.ndarray
    correlation_matrix: np.ndarray
    volatilities: np.ndarray
    shrinkage_intensity: float


def _returns_matrix(returns_matrix: pl.DataFrame | npt.ArrayLike) -> npt.NDArray[np.float64]:
    if not isinstance(returns_matrix, pl.DataFrame):
        m = np.asarray(returns_matrix, dtype=np.float64)
        if m.ndim != 2:
            raise ValueError(f"returns_matrix must be two-dimensional, got shape {m.shape}")
        returns_matrix = pl.DataFrame(m)
    return complete_cases(returns_matrix)


def _result(
    cov: npt.NDArray[np.float64], shrinkage: float, periods_per_year: int
) -> CovarianceResult:
    vols = np.sqrt(np.maximum(np.diag(cov), 0.0))
    outer = np.outer(vols, vols)
    with np.errstate(divide="ignore", invalid="ignore"):
        corr = np.where(outer == 0, np.eye(len(vols)), cov / outer)
    return CovarianceResult(cov, corr, vols * math.sqrt(periods_per_year), float(shrinkage))


def sample_cov_matrix(returns_matrix: pl.DataFrame | npt.ArrayLike) -> np.ndarray:
    """Sample covariance matrix (``ddof = 1``) of the assets' returns.

    Parameters
    ----------
    returns_matrix : pl.DataFrame or 2-D array
        Periods (rows) by assets (columns).

    Returns
    -------
    np.ndarray
        ``N x N`` covariance matrix, per period.

    Raises
    ------
    ValueError
        If fewer than two rows have every asset present.

    Examples
    --------
    >>> import polars as pl
    >>> sample_cov_matrix(pl.DataFrame({"A": [0.01, 0.03], "B": [0.02, 0.0]})).round(6).tolist()
    [[0.0002, -0.0002], [-0.0002, 0.0002]]
    """
    return np.atleast_2d(np.cov(_returns_matrix(returns_matrix), rowvar=False))


def shrink_cov_matrix(
    returns_matrix: pl.DataFrame | npt.ArrayLike,
    target: Literal["diagonal", "constant_correlation"] = "diagonal",
    *,
    periods_per_year: int = 252,
) -> CovarianceResult:
    """Ledoit-Wolf shrinkage of the sample covariance toward a structured target.

    ``Sigma = delta * F + (1 - delta) * S`` with
    ``delta = clip((pi - rho) / (gamma * T), 0, 1)``, the estimator of Ledoit & Wolf
    (2003, 2004). Over the demeaned returns ``x`` and with the paper's ``1/T`` moments
    throughout (``s_ij = mean_t x_ti x_tj``):

    - ``pi = sum_ij pi_ij``, ``pi_ij = mean_t (x_ti x_tj - s_ij)^2``;
    - ``rho``, the part of ``pi`` the target's own estimation error offsets:
      ``sum_i pi_ii`` for the diagonal target; for the constant-correlation target
      ``sum_i pi_ii + sum_{i != j} (rbar / 2) (sqrt(s_jj / s_ii) theta_ii,ij
      + sqrt(s_ii / s_jj) theta_jj,ij)`` with
      ``theta_ii,ij = mean_t (x_ti^2 - s_ii)(x_ti x_tj - s_ij)`` (2004, Appendix B);
    - ``gamma = ||F - S||_F^2``.

    Parameters
    ----------
    returns_matrix : pl.DataFrame or 2-D array
        Periods (rows) by assets (columns).
    target : {"diagonal", "constant_correlation"}, default "diagonal"
        ``"diagonal"``: the sample variances with zero covariances.
        ``"constant_correlation"``: the sample variances with every correlation set to
        the average sample correlation ``rbar`` (Ledoit & Wolf 2003).
    periods_per_year : int, default 252
        Periods per year for the annualised ``volatilities``.

    Returns
    -------
    CovarianceResult
        The shrunk matrix (per period), its correlations, annualised volatilities and
        ``delta``.

    Raises
    ------
    ValueError
        If fewer than two rows have every asset present, or ``target`` is unknown.

    Notes
    -----
    ``delta`` is the paper's, computed from ``1/T`` moments. The returned matrix is the
    paper's ``1/T`` estimate scaled by ``T / (T - 1)``, so its diagonal is the
    ``ddof = 1`` variance of :func:`sample_cov_matrix`; the scaling is the same for
    ``F`` and ``S``, so ``delta`` and the correlations are unchanged by it.

    When the target is within rounding of the sample (``gamma <= 1e-20 ||S||_F^2``,
    for example the constant-correlation target of two assets, which equals ``S``),
    ``delta`` is 1: the two blends are the same matrix, and noise in ``gamma`` would
    otherwise flip ``delta`` between 0 and 1. A zero-variance asset is left out of
    ``rbar`` and has no ``theta`` terms (its demeaned returns are all 0).

    This differs from :func:`ledoit_wolf_covariance`, which shrinks toward a scaled
    identity.

    Examples
    --------
    >>> import polars as pl
    >>> r = pl.DataFrame({"A": [0.01, -0.02, 0.015, 0.0], "B": [0.02, -0.01, 0.0, 0.01]})
    >>> res = shrink_cov_matrix(r)
    >>> 0.0 <= res.shrinkage_intensity <= 1.0
    True
    """
    if target not in ("diagonal", "constant_correlation"):
        raise ValueError(f"target must be 'diagonal' or 'constant_correlation', got {target!r}")
    returns = _returns_matrix(returns_matrix)
    t, n = returns.shape
    x = returns - returns.mean(axis=0)
    s = x.T @ x / t  # the paper's 1/T sample covariance
    var = np.diag(s)
    vols = np.sqrt(np.maximum(var, 0.0))

    x2 = x * x
    pi_mat = x2.T @ x2 / t - s * s  # mean_t (x_ti x_tj - s_ij)^2
    pi = float(pi_mat.sum())
    rho = float(np.trace(pi_mat))
    if target == "diagonal":
        f = np.diag(var)
    else:
        iu = np.triu_indices(n, k=1)
        ok = (vols[iu[0]] > 0) & (vols[iu[1]] > 0)
        rhos = s[iu][ok] / (vols[iu[0]][ok] * vols[iu[1]][ok])
        rbar = float(rhos.mean()) if rhos.size else 0.0
        f = rbar * np.outer(vols, vols)
        np.fill_diagonal(f, var)
        theta = (x2 * x).T @ x / t - var[:, None] * s  # theta_ii,ij at [i, j]
        with np.errstate(divide="ignore", invalid="ignore"):
            ratio = np.where(vols[:, None] > 0, vols[None, :] / vols[:, None], 0.0)
        np.fill_diagonal(theta, 0.0)
        # Summed over ordered pairs, the paper's two symmetric halves are one term each.
        rho += rbar * float((ratio * theta).sum())
    gamma = float(((f - s) ** 2).sum())
    degenerate = gamma <= 1e-20 * float((s * s).sum())  # target is S up to rounding
    delta = 1.0 if degenerate else min(1.0, max(0.0, (pi - rho) / (gamma * t)))
    return _result((delta * f + (1.0 - delta) * s) * (t / (t - 1)), delta, periods_per_year)


def ewma_cov_matrix(
    returns_matrix: pl.DataFrame | npt.ArrayLike,
    half_life: float = 63,
    *,
    periods_per_year: int = 252,
) -> CovarianceResult:
    """Exponentially weighted (RiskMetrics-style) covariance matrix, zero mean.

    ``Sigma_ij = sum_t w_t x_ti x_tj / sum_t w_t`` with ``w_t = lambda^(T-1-t)`` and
    ``lambda = exp(-ln 2 / half_life)``: the latest period has weight 1, one
    ``half_life`` earlier weighs 1/2.

    Parameters
    ----------
    returns_matrix : pl.DataFrame or 2-D array
        Periods (rows, oldest first) by assets (columns).
    half_life : float, default 63
        Half-life of the weights, in periods.
    periods_per_year : int, default 252
        Periods per year for the annualised ``volatilities``.

    Returns
    -------
    CovarianceResult
        The EWMA matrix (per period), its correlations, annualised volatilities and a
        shrinkage intensity of 0.

    Raises
    ------
    ValueError
        If ``half_life`` is not positive or fewer than two rows have every asset
        present.

    Notes
    -----
    Returns are not demeaned (the RiskMetrics convention): on daily data the mean is
    small next to its noise, and a full-sample mean would weigh old and recent periods
    equally while the covariance does not.

    Examples
    --------
    >>> import polars as pl
    >>> r = pl.DataFrame({"A": [0.01, -0.01], "B": [0.02, 0.02]})
    >>> ewma_cov_matrix(r, half_life=1).matrix.round(8).tolist()
    [[0.0001, -6.667e-05], [-6.667e-05, 0.0004]]
    """
    if not (half_life > 0):
        raise ValueError(f"half_life must be positive, got {half_life}")
    x = _returns_matrix(returns_matrix)
    lam = math.exp(-math.log(2) / half_life)
    w = lam ** np.arange(x.shape[0] - 1, -1, -1, dtype=np.float64)
    cov = (x * w[:, None]).T @ x / w.sum()
    return _result(cov, 0.0, periods_per_year)


def equal_weight(n: int) -> list[float]:
    """Equal weights, ``1/n`` each.

    Parameters
    ----------
    n : int
        Number of assets, ``>= 0``.

    Returns
    -------
    list[float]
        ``n`` weights summing to 1 (empty for ``n = 0``).

    Raises
    ------
    ValueError
        If ``n`` is negative.

    Examples
    --------
    >>> equal_weight(4)
    [0.25, 0.25, 0.25, 0.25]
    """
    if n < 0:
        raise ValueError(f"n must be >= 0, got {n}")
    return [1.0 / n] * n if n else []


def inverse_volatility(vols: npt.ArrayLike | pl.Series) -> list[float]:
    """Inverse-volatility weights, ``w_i = (1/vol_i) / sum_j (1/vol_j)``.

    Parameters
    ----------
    vols : array-like or pl.Series
        Volatility of each asset (any consistent scale).

    Returns
    -------
    list[float]
        Weights summing to 1. An asset whose volatility is zero, negative, missing or
        NaN gets weight 0 (``+inf`` gets 0 naturally); if no asset has a positive
        finite volatility, equal weights.

    Examples
    --------
    >>> [round(w, 6) for w in inverse_volatility([0.1, 0.2, 0.4])]
    [0.571429, 0.285714, 0.142857]
    >>> inverse_volatility([0.15, 0.0, 0.3])
    [0.6666666666666667, 0.0, 0.33333333333333337]
    """
    if isinstance(vols, pl.Series):
        vols = vols.cast(pl.Float64).fill_null(float("nan")).to_numpy()
    v = np.asarray(vols, dtype=np.float64).ravel()
    inv = [1.0 / x if x > 0 else 0.0 for x in v.tolist()]
    total = sum(inv)
    if total == 0:
        return equal_weight(len(inv))
    return [x / total for x in inv]
