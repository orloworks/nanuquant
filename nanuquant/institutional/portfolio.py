"""Portfolio risk decomposition metrics.

This module provides metrics for decomposing portfolio risk into component
contributions, including marginal contribution to risk and covariance
shrinkage estimators.

References
----------
- Euler decomposition for risk attribution
- Ledoit, O., & Wolf, M. (2004). "Honey, I Shrunk the Sample Covariance Matrix"
"""

from __future__ import annotations

import math
from typing import NamedTuple

import numpy as np
import numpy.typing as npt
import polars as pl

from nanuquant.institutional._helpers import complete_cases


class MCRResult(NamedTuple):
    """Result of marginal contribution to risk calculation.

    Attributes
    ----------
    mcr : list[float]
        Marginal contribution to risk for each asset.
    pcr : list[float]
        Percentage contribution to risk for each asset (sums to 1).
    total_risk : float
        Total portfolio volatility.
    asset_names : list[str]
        Names of assets (column names from input).
    """

    mcr: list[float]
    pcr: list[float]
    total_risk: float
    asset_names: list[str]


class LedoitWolfResult(NamedTuple):
    """Result of Ledoit-Wolf covariance shrinkage.

    Attributes
    ----------
    covariance : np.ndarray
        Shrunk covariance matrix.
    shrinkage_intensity : float
        Optimal shrinkage intensity (0 = sample, 1 = target).
    sample_covariance : np.ndarray
        Original sample covariance matrix.
    """

    covariance: np.ndarray
    shrinkage_intensity: float
    sample_covariance: np.ndarray


def marginal_contribution_to_risk(
    returns_matrix: pl.DataFrame,
    weights: list[float] | np.ndarray,
) -> MCRResult:
    """Calculate marginal contribution to risk using Euler decomposition.

    Decomposes total portfolio risk into the contribution from each asset,
    which is essential for risk budgeting and portfolio construction.

    Parameters
    ----------
    returns_matrix : pl.DataFrame
        DataFrame where each column is an asset's return series.
    weights : list[float] or np.ndarray
        Portfolio weights for each asset. Must sum to 1 (or any constant).

    Returns
    -------
    MCRResult
        Named tuple containing:
        - mcr: Marginal contribution to risk for each asset
        - pcr: Percentage contribution to risk (sums to 1)
        - total_risk: Total portfolio volatility
        - asset_names: Asset names from column headers

    Notes
    -----
    The marginal contribution to risk (MCR) for asset i is:

        MCR_i = (Σw)_i / σ_p

    Where Σ is the covariance matrix, w is the weight vector, and σ_p
    is the portfolio volatility.

    The percentage contribution to risk (PCR) is:

        PCR_i = w_i * MCR_i / σ_p

    The sum of PCR equals 1 (full attribution).

    Examples
    --------
    >>> import polars as pl
    >>> import numpy as np
    >>> np.random.seed(42)
    >>> returns = pl.DataFrame({
    ...     "A": np.random.normal(0, 0.02, 100),
    ...     "B": np.random.normal(0, 0.015, 100),
    ... })
    >>> result = marginal_contribution_to_risk(returns, [0.6, 0.4])
    >>> abs(sum(result.pcr) - 1.0) < 0.01
    True
    """
    # Validate input
    if returns_matrix.is_empty():
        raise ValueError("Returns matrix is empty")

    weights = np.array(weights, dtype=float)
    n_assets = len(returns_matrix.columns)

    if len(weights) != n_assets:
        raise ValueError(f"Weight count ({len(weights)}) must match asset count ({n_assets})")

    asset_names = returns_matrix.columns

    # Rows with a missing return are dropped, never zero-filled
    returns_np = complete_cases(returns_matrix)

    # Calculate covariance matrix
    cov_matrix = np.cov(returns_np, rowvar=False)

    # Ensure 2D for single asset edge case
    if cov_matrix.ndim == 0:
        cov_matrix = np.array([[cov_matrix]])

    # Portfolio variance and volatility
    port_variance = weights @ cov_matrix @ weights
    if port_variance <= 0:
        return MCRResult(
            mcr=[0.0] * n_assets,
            pcr=[1.0 / n_assets] * n_assets,
            total_risk=0.0,
            asset_names=list(asset_names),
        )

    port_vol = math.sqrt(port_variance)

    # Marginal contribution to risk
    mcr = (cov_matrix @ weights) / port_vol

    # Percentage contribution to risk
    pcr = weights * mcr / port_vol

    # Normalize PCR to sum to 1 (numerical stability)
    pcr_sum = np.sum(pcr)
    if pcr_sum > 0:
        pcr = pcr / pcr_sum

    return MCRResult(
        mcr=mcr.tolist(),
        pcr=pcr.tolist(),
        total_risk=float(port_vol),
        asset_names=list(asset_names),
    )


def holdings_returns(
    returns_matrix: pl.DataFrame,
    weights: list[float] | np.ndarray,
) -> pl.Series:
    """Returns the current holdings would have earned over the matrix's history.

    Historical simulation of today's book: each row's portfolio return is
    ``sum(w_i * r_i)`` with the weights held constant. Pass the result to any
    return-based metric (``historical_var``, ``cvar``, ``volatility``...) to get
    that metric for what is held now rather than for what was held then.

    Parameters
    ----------
    returns_matrix : pl.DataFrame
        DataFrame where each column is an asset's return series.
    weights : list[float] or np.ndarray
        Position value / NAV for each asset, in column order. Signed (negative is
        short) and not renormalised: a sum above 1 is leverage, below 1 holds the
        remainder in cash at a zero return.

    Returns
    -------
    pl.Series
        Portfolio return per row. Rows where an asset with a non-zero weight is
        missing are dropped; assets with zero weight never drop a row.

    Notes
    -----
    Constant weights are exact for a one-period horizon and an approximation
    over longer ones (real weights drift with prices). Linear positions only:
    options need a delta or full revaluation.

    Examples
    --------
    >>> import polars as pl
    >>> returns = pl.DataFrame({"A": [0.01, -0.02, 0.03], "B": [0.02, 0.01, -0.01]})
    >>> holdings_returns(returns, [0.5, 0.25]).round(6).to_list()
    [0.01, -0.0075, 0.0125]
    """
    weights = np.array(weights, dtype=float)
    n_assets = len(returns_matrix.columns)
    if len(weights) != n_assets:
        raise ValueError(f"Weight count ({len(weights)}) must match asset count ({n_assets})")
    if not np.all(np.isfinite(weights)):
        raise ValueError("Weights must be finite")

    held = [c for c, w in zip(returns_matrix.columns, weights, strict=True) if w != 0]
    if not held:
        return pl.Series("holdings_returns", [0.0] * returns_matrix.height, dtype=pl.Float64)

    clean = returns_matrix.select(
        [pl.col(c).cast(pl.Float64).fill_nan(None) for c in held]
    ).drop_nulls()
    return pl.Series("holdings_returns", clean.to_numpy() @ weights[weights != 0])


def ledoit_wolf_covariance(
    returns_matrix: pl.DataFrame,
) -> LedoitWolfResult:
    """Calculate Ledoit-Wolf shrinkage covariance estimator.

    The Ledoit-Wolf estimator shrinks the sample covariance matrix toward
    a structured target (scaled identity matrix) to reduce estimation error,
    especially beneficial for high-dimensional or noisy data.

    Parameters
    ----------
    returns_matrix : pl.DataFrame
        DataFrame where each column is an asset's return series.

    Returns
    -------
    LedoitWolfResult
        Named tuple containing:
        - covariance: Shrunk covariance matrix
        - shrinkage_intensity: Optimal shrinkage parameter (0-1)
        - sample_covariance: Original sample covariance

    Notes
    -----
    The shrunk estimator is:
        Σ_shrunk = δ * F + (1 - δ) * S

    Where:
    - S is the sample covariance matrix
    - F is the shrinkage target (scaled identity)
    - δ is the optimal shrinkage intensity

    The shrinkage intensity is determined analytically to minimize
    expected quadratic loss.

    Examples
    --------
    >>> import polars as pl
    >>> import numpy as np
    >>> np.random.seed(42)
    >>> returns = pl.DataFrame({
    ...     "A": np.random.normal(0, 0.02, 100),
    ...     "B": np.random.normal(0, 0.015, 100),
    ...     "C": np.random.normal(0, 0.025, 100),
    ... })
    >>> result = ledoit_wolf_covariance(returns)
    >>> 0 <= result.shrinkage_intensity <= 1
    True

    References
    ----------
    Ledoit, O., & Wolf, M. (2004). "Honey, I Shrunk the Sample Covariance Matrix"
    """
    # Validate input
    if returns_matrix.is_empty():
        raise ValueError("Returns matrix is empty")

    # Rows with a missing return are dropped, never zero-filled
    X = complete_cases(returns_matrix)
    n, p = X.shape

    # Demean
    X = X - X.mean(axis=0)

    # Sample covariance
    sample_cov = (X.T @ X) / n

    # Shrinkage target: scaled identity matrix
    # Use average variance as the scaling factor
    mu = np.trace(sample_cov) / p
    F = mu * np.eye(p)

    # Compute shrinkage intensity using Ledoit-Wolf formula
    delta = _compute_shrinkage_intensity(X, sample_cov, F, n, p)

    # Shrunk covariance
    shrunk_cov = delta * F + (1 - delta) * sample_cov

    return LedoitWolfResult(
        covariance=shrunk_cov,
        shrinkage_intensity=float(delta),
        sample_covariance=sample_cov,
    )


def _compute_shrinkage_intensity(
    X: np.ndarray,
    sample_cov: np.ndarray,
    F: np.ndarray,
    n: int,
    p: int,
) -> float:
    """Compute optimal Ledoit-Wolf shrinkage intensity.

    Uses the analytical formula from Ledoit & Wolf (2004).
    """
    # Squared Frobenius norm of sample covariance minus target
    delta_sq = np.sum((sample_cov - F) ** 2)

    if delta_sq == 0:
        return 0.0

    # Compute sum of squared sample covariances
    # This is used in the numerator of the shrinkage formula

    # Vectorized calculation of the sum of squared differences
    # This replaces: sum_{i=1 to n} || x_i x_i^T - S ||_F^2
    # where x_i is a row vector of demeaned returns
    term1 = np.sum(np.sum(X**2, axis=1) ** 2)
    term2 = -2 * np.sum(np.diag(X @ sample_cov @ X.T))
    term3 = n * np.sum(sample_cov**2)
    sum_sq = term1 + term2 + term3

    # Asymptotic estimate of optimal shrinkage
    # Division by n^2: first /n for mean, second /n for proper scaling
    kappa = (sum_sq / n**2) / delta_sq

    # Bound between 0 and 1
    delta = float(min(1.0, max(0.0, kappa)))

    return delta


def correlation_from_covariance(
    covariance: np.ndarray,
) -> np.ndarray:
    """Convert a covariance matrix to correlation matrix.

    Parameters
    ----------
    covariance : np.ndarray
        Covariance matrix.

    Returns
    -------
    np.ndarray
        Correlation matrix.
    """
    std = np.sqrt(np.diag(covariance))
    outer_std = np.outer(std, std)

    # Avoid division by zero
    outer_std = np.where(outer_std == 0, 1, outer_std)

    correlation = covariance / outer_std

    # Ensure diagonal is exactly 1
    np.fill_diagonal(correlation, 1.0)

    return correlation  # type: ignore[no-any-return]


def portfolio_volatility(
    returns_matrix: pl.DataFrame,
    weights: list[float] | np.ndarray,
    *,
    use_shrinkage: bool = False,
    annualize: bool = True,
    periods_per_year: int = 252,
) -> float:
    """Calculate portfolio volatility.

    Parameters
    ----------
    returns_matrix : pl.DataFrame
        DataFrame where each column is an asset's return series.
    weights : list[float] or np.ndarray
        Portfolio weights for each asset.
    use_shrinkage : bool, default False
        If True, use Ledoit-Wolf shrinkage estimator for covariance.
    annualize : bool, default True
        If True, annualize the volatility.
    periods_per_year : int, default 252
        Periods per year for annualization.

    Returns
    -------
    float
        Portfolio volatility (annualized if annualize=True).

    Examples
    --------
    >>> import polars as pl
    >>> import numpy as np
    >>> np.random.seed(42)
    >>> returns = pl.DataFrame({
    ...     "A": np.random.normal(0, 0.02, 100),
    ...     "B": np.random.normal(0, 0.015, 100),
    ... })
    >>> vol = portfolio_volatility(returns, [0.6, 0.4])
    >>> vol > 0
    True
    """
    if returns_matrix.is_empty():
        return 0.0

    weights = np.array(weights, dtype=float)

    # Get covariance matrix (rows with a missing return are dropped, never zero-filled)
    if use_shrinkage:
        cov_matrix = ledoit_wolf_covariance(returns_matrix).covariance
    else:
        cov_matrix = np.cov(complete_cases(returns_matrix), rowvar=False)

    # Ensure 2D
    if cov_matrix.ndim == 0:
        cov_matrix = np.array([[cov_matrix]])

    # Portfolio variance
    port_var = weights @ cov_matrix @ weights

    if port_var <= 0:
        return 0.0

    vol = math.sqrt(port_var)

    if annualize:
        vol *= math.sqrt(periods_per_year)

    return float(vol)


# ===== CONCENTRATION AND TURNOVER =====


def _weight_vector(weights: npt.ArrayLike | pl.Series) -> npt.NDArray[np.float64]:
    """A 1-D float array; missing values become NaN so they propagate."""
    if isinstance(weights, pl.Series):
        weights = weights.cast(pl.Float64).fill_null(float("nan")).to_numpy()
    w = np.asarray(weights, dtype=np.float64)
    if w.ndim != 1:
        raise ValueError(f"weights must be one-dimensional, got shape {w.shape}")
    return w


def hhi(weights: npt.ArrayLike | pl.Series) -> float:
    """Herfindahl-Hirschman index of portfolio weights: ``sum(w_i^2)``.

    Parameters
    ----------
    weights : array-like or pl.Series
        Portfolio weights as fractions. Used as given: not normalised to sum to 1,
        so a half-invested book scores lower than the same book fully invested.

    Returns
    -------
    float
        ``1/n`` for ``n`` equal weights, 1.0 for a single fully-weighted holding.
        0.0 for no weights; NaN if any weight is missing.

    Examples
    --------
    >>> hhi([0.5, 0.25, 0.25])
    0.375
    """
    w = _weight_vector(weights)
    return float(w @ w)


def effective_holdings(weights: npt.ArrayLike | pl.Series) -> float:
    """Effective number of holdings: ``1 / sum(w_i^2)``, the inverse of :func:`hhi`.

    Parameters
    ----------
    weights : array-like or pl.Series
        Portfolio weights as fractions, used as given (not normalised).

    Returns
    -------
    float
        ``n`` for ``n`` equal weights summing to 1. NaN when every weight is zero, there
        are no weights, or a weight is missing.

    Examples
    --------
    >>> effective_holdings([0.25, 0.25, 0.25, 0.25])
    4.0
    """
    s2 = hhi(weights)
    return 1.0 / s2 if s2 > 0 else float("nan")


def turnover(
    new_weights: npt.ArrayLike | pl.Series, old_weights: npt.ArrayLike | pl.Series
) -> float:
    """One-way turnover between two weight vectors: ``0.5 * sum(|new_i - old_i|)``.

    Parameters
    ----------
    new_weights, old_weights : array-like or pl.Series
        Weights over the same assets in the same order, as fractions. An asset
        entering or leaving the book is a 0 on the side where it is absent.

    Returns
    -------
    float
        Fraction of the book traded one way: moving fully from one asset to another is
        1.0 (two-way turnover would be 2.0). NaN if any weight is missing.

    Raises
    ------
    ValueError
        If the vectors differ in length.

    Examples
    --------
    >>> turnover([0.6, 0.4, 0.0], [0.5, 0.3, 0.2])
    0.2
    """
    new = _weight_vector(new_weights)
    old = _weight_vector(old_weights)
    if new.shape != old.shape:
        raise ValueError(f"weight vectors differ in length: {new.shape[0]} vs {old.shape[0]}")
    return float(0.5 * np.abs(new - old).sum())


def _period_matrix(data: pl.DataFrame | npt.ArrayLike, name: str) -> npt.NDArray[np.float64]:
    """A T x N float matrix; missing values become NaN."""
    if isinstance(data, pl.DataFrame):
        return data.select(pl.all().cast(pl.Float64)).to_numpy()
    m = np.asarray(data, dtype=np.float64)
    if m.ndim != 2:
        raise ValueError(f"{name} must be two-dimensional (periods x assets), got shape {m.shape}")
    return m


def churn(
    weights: pl.DataFrame | npt.ArrayLike,
    asset_returns: pl.DataFrame | npt.ArrayLike,
) -> pl.Series:
    """Per-period one-way turnover of a rebalanced portfolio, after price drift.

    Period ``t``'s churn is the one-way turnover between the target weights ``w_t`` and
    the weights ``w_{t-1}`` have drifted to over period ``t``, cash included:
    ``0.5 * (sum_i |w_t,i - d_t,i| + |c_t - c^d_t|)`` with
    ``d_t = w_{t-1} (1 + r_t) / (1 + w_{t-1} . r_t)``, ``c_t = 1 - sum_i w_t,i`` and
    ``c^d_t = 1 - sum_i d_t,i``. A rebalance is self-financed, so this is the larger of
    the buys and the sells. A period that only lets the weights drift (``w_t = d_t``)
    trades nothing.

    Parameters
    ----------
    weights : pl.DataFrame or 2-D array
        Target weights held at the end of each period (rows) for each asset (columns),
        as fractions.
    asset_returns : pl.DataFrame or 2-D array
        Return of each asset over each period, same shape. Row ``t`` is the return
        earned between the rebalances at ``t - 1`` and ``t``. When both inputs are
        DataFrames, columns are matched by name; otherwise by position.

    Returns
    -------
    pl.Series
        Churn per period, as a fraction of the book traded one way. The first period is
        0. A period is NaN when a weight (of it or the period before) or a return in it
        is missing or not finite, or when the portfolio value ``1 + w_{t-1} . r_t`` is
        not positive. Aggregate it as needed: the mean is average churn per period, the
        median is robust to occasional full rebalances.

    Raises
    ------
    ValueError
        If the shapes differ, the DataFrames have different columns, or an input is not
        two-dimensional.

    Notes
    -----
    Weight not in an asset (``1 - sum(w)``, negative when levered) is cash at a zero
    return, so the drift denominator ``1 + w . r`` is the portfolio's growth; for
    weights summing to 1 it equals ``sum_i w_i (1 + r_i)`` and the cash term is 0.
    Moving from 0% to 50% invested churns 0.5; from 2x to 1x leverage, 1.0. Turnover
    from cash flows into or out of the account is not counted.

    Examples
    --------
    >>> import polars as pl
    >>> w = pl.DataFrame({"A": [0.5, 0.5], "B": [0.5, 0.5]})
    >>> r = pl.DataFrame({"A": [0.0, 0.10], "B": [0.0, -0.10]})
    >>> churn(w, r).round(10).to_list()  # drifted to 55/45, traded back to 50/50
    [0.0, 0.05]
    """
    if isinstance(weights, pl.DataFrame) and isinstance(asset_returns, pl.DataFrame):
        if set(weights.columns) != set(asset_returns.columns):
            raise ValueError("weights and asset_returns must have the same columns")
        asset_returns = asset_returns.select(weights.columns)
    w = _period_matrix(weights, "weights")
    r = _period_matrix(asset_returns, "asset_returns")
    if w.shape != r.shape:
        raise ValueError(f"weights shape {w.shape} differs from asset_returns shape {r.shape}")

    out = np.full(w.shape[0], np.nan)
    finite_w = np.all(np.isfinite(w), axis=1).tolist()
    finite_r = np.all(np.isfinite(r), axis=1).tolist()
    if out.size:
        out[0] = 0.0 if finite_w[0] else np.nan
    for t in range(1, w.shape[0]):
        if not (finite_w[t] and finite_w[t - 1] and finite_r[t]):
            continue
        value = 1.0 + float(w[t - 1] @ r[t])
        if value > 0:
            drifted = w[t - 1] * (1.0 + r[t]) / value
            cash_trade = (1.0 - w[t].sum()) - (1.0 - drifted.sum())
            out[t] = 0.5 * (float(np.abs(w[t] - drifted).sum()) + abs(cash_trade))
    return pl.Series("churn", out)
