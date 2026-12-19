"""Robustness metrics for institutional portfolio evaluation.

This module provides statistically rigorous metrics for evaluating the robustness
of portfolio performance, including adjustments for multiple testing and
non-normality of returns.
"""

from __future__ import annotations

import math
from typing import NamedTuple

import numpy as np
import numpy.typing as npt
import polars as pl
from scipy import stats as scipy_stats

from nanuquant.config import get_config
from nanuquant.core.distribution import kurtosis, skewness
from nanuquant.core.utils import get_annualization_factor, to_float_series
from nanuquant.core.validation import (
    align_pair,
    validate_min_length,
    validate_probability,
    validate_returns,
)

EULER_GAMMA = 0.5772156649015329


class PSRResult(NamedTuple):
    """Result of Probabilistic Sharpe Ratio calculation.

    Attributes
    ----------
    psr : float
        Probabilistic Sharpe Ratio (probability that true SR > benchmark).
    p_value : float
        p-value for the hypothesis test H0: SR <= benchmark_sr.
    """

    psr: float
    p_value: float


def probabilistic_sharpe_ratio(
    returns: pl.Series,
    benchmark_sr: float = 0.0,
    *,
    periods_per_year: int | None = None,
) -> PSRResult:
    """Calculate Probabilistic Sharpe Ratio (PSR).

    The PSR estimates the probability that the true Sharpe ratio exceeds
    a given benchmark, accounting for the estimation error and non-normality
    (skewness and kurtosis) of returns.

    Parameters
    ----------
    returns : pl.Series
        Period returns (not prices).
    benchmark_sr : float, default 0.0
        Benchmark Sharpe ratio to compare against, **annualized** (same units as
        :func:`nanuquant.sharpe`). Default is 0 (no skill).
    periods_per_year : int, optional
        Number of periods per year for annualization. If None, uses config default.

    Returns
    -------
    PSRResult
        Named tuple with:
        - psr: Probability that true Sharpe > benchmark (0 to 1)
        - p_value: p-value for hypothesis test

    Notes
    -----
    The standard error of the Sharpe ratio is adjusted for non-normality:

    SE(SR) = sqrt((1 + 0.5*SR^2 - skew*SR + (kurt-3)/4 * SR^2) / (n-1)), with SR the
    per-observation (non-annualized) Sharpe ratio and kurt the raw kurtosis.

    The PSR is then: Phi((SR - SR*) / SE(SR))

    where Phi is the standard normal CDF and SR* is the benchmark.

    References
    ----------
    Bailey, D. H., & Lopez de Prado, M. (2012). The Sharpe ratio efficient
    frontier. Journal of Risk, 15(2), 3-44.

    Examples
    --------
    >>> import polars as pl
    >>> import numpy as np
    >>> np.random.seed(42)
    >>> returns = pl.Series(np.random.normal(0.001, 0.02, 252))
    >>> result = probabilistic_sharpe_ratio(returns, benchmark_sr=0.0)
    >>> result.psr  # Probability true SR > 0
    0.77...
    >>> result.p_value
    0.22...
    """
    returns = validate_returns(returns)
    validate_min_length(returns, 3, metric="probabilistic_sharpe_ratio")

    returns = to_float_series(returns)
    n = len(returns)

    config = get_config()
    ann_factor = get_annualization_factor(
        periods_per_year=periods_per_year or config.periods_per_year
    )

    # Calculate sample statistics
    mean_ret = returns.mean()
    std_ret = returns.std()

    # Rounding can leave a tiny nonzero std for a constant series, which would give a
    # huge SR and NaN higher moments; treat it as zero volatility.
    constant = std_ret == 0 or returns.n_unique() == 1
    if mean_ret is None or std_ret is None or constant:
        if constant and mean_ret is not None:
            # For zero volatility, Sharpe Ratio is effectively infinite or -infinite.
            if mean_ret > 0:
                return PSRResult(psr=1.0, p_value=0.0)  # Infinite SR beats any finite benchmark
            if mean_ret < 0:
                return PSRResult(psr=0.0, p_value=1.0)  # -Infinite SR loses to any finite benchmark
            # mean_ret is 0, so SR is 0. Compare to benchmark.
            if benchmark_sr < 0:
                return PSRResult(psr=1.0, p_value=0.0)
            if benchmark_sr > 0:
                return PSRResult(psr=0.0, p_value=1.0)
        # Fallback for None values or if both SR and benchmark are 0
        return PSRResult(psr=0.5, p_value=0.5)

    # The standard error is defined on the per-observation Sharpe ratio; the
    # benchmark is given annualized and converted to the same unit.
    sr = float(mean_ret / std_ret)
    benchmark_sr = benchmark_sr / math.sqrt(ann_factor)

    # Get skewness and excess kurtosis
    skew = skewness(returns)
    kurt = kurtosis(returns)  # This returns excess kurtosis

    # Standard error of Sharpe ratio adjusted for non-normality
    # Formula from Bailey & Lopez de Prado (2012)
    # SE = sqrt((1 + 0.5*SR^2 - skew*SR + (kurt/4)*SR^2) / (n-1))
    # Note: kurt here is already excess kurtosis
    se_numerator = 1 + 0.5 * sr**2 - skew * sr + (kurt / 4) * sr**2

    if se_numerator < 0:
        # Handle numerical edge cases
        se_numerator = abs(se_numerator)

    se_sr = math.sqrt(se_numerator / (n - 1))

    if se_sr == 0:
        # Perfect certainty (degenerate case)
        psr = 1.0 if sr > benchmark_sr else 0.0
        p_value = 0.0 if sr > benchmark_sr else 1.0
        return PSRResult(psr=psr, p_value=p_value)

    # Calculate test statistic
    z_score = (sr - benchmark_sr) / se_sr

    # PSR is the CDF of the test statistic
    psr = float(scipy_stats.norm.cdf(z_score))

    # p-value for one-sided test H0: SR <= benchmark_sr
    p_value = 1.0 - psr

    return PSRResult(psr=psr, p_value=p_value)


def expected_max_sharpe(n_trials: int, var_sharpe: float) -> float:
    """Expected maximum Sharpe ratio of ``n_trials`` independent trials with no skill.

    E[max SR] = sqrt(var_sharpe) * ((1 - gamma) * Z(1 - 1/n) + gamma * Z(1 - 1/(n*e)))

    where Z is the standard normal quantile, e is Euler's number and gamma is the
    Euler-Mascheroni constant (0.5772...). This is the benchmark the Deflated
    Sharpe Ratio tests against.

    Parameters
    ----------
    n_trials : int
        Number of independent trials (backtests, strategy variants) tried.
    var_sharpe : float
        Variance of the Sharpe ratios across the trials, in the units of the
        result (annualized for ``deflated_sharpe_ratio``).

    Returns
    -------
    float
        Expected maximum Sharpe ratio. 0 for a single trial (nothing was
        selected) or a zero variance.

    Raises
    ------
    ValueError
        If ``n_trials`` < 1 or ``var_sharpe`` < 0.

    References
    ----------
    Bailey, D. H., & Lopez de Prado, M. (2014). The deflated Sharpe ratio:
    correcting for selection bias, backtest overfitting, and non-normality.
    Journal of Portfolio Management, 40(5), 94-107.

    Examples
    --------
    >>> round(expected_max_sharpe(100, 1.0), 4)
    2.5306
    >>> round(expected_max_sharpe(1000, 1.0), 4)
    3.2551
    """
    if n_trials < 1:
        raise ValueError(f"n_trials must be >= 1, got {n_trials}")
    if var_sharpe < 0:
        raise ValueError(f"var_sharpe must be >= 0, got {var_sharpe}")
    if n_trials == 1 or var_sharpe == 0:
        return 0.0
    z = scipy_stats.norm.ppf
    return float(
        math.sqrt(var_sharpe)
        * ((1 - EULER_GAMMA) * z(1 - 1 / n_trials) + EULER_GAMMA * z(1 - 1 / (n_trials * math.e)))
    )


def deflated_sharpe_ratio(
    returns: pl.Series,
    n_trials: int,
    *,
    var_sharpe: float,
    periods_per_year: int | None = None,
) -> float:
    """Calculate Deflated Sharpe Ratio (DSR).

    The DSR adjusts the Sharpe ratio for multiple testing by comparing
    against the expected maximum Sharpe from n independent trials under
    the null hypothesis of no skill.

    Parameters
    ----------
    returns : pl.Series
        Period returns (not prices).
    n_trials : int
        Number of independent trials/strategies tested.
        This represents the total number of backtests run during strategy
        development, including variations that were discarded.
    var_sharpe : float
        Variance of the **annualized** Sharpe ratios across the trials, e.g. the
        sample variance of the trials' Sharpe ratios. Required: the result depends
        on it strongly.
    periods_per_year : int, optional
        Number of periods per year for annualization. If None, uses config default.

    Returns
    -------
    float
        Deflated Sharpe Ratio: probability that true SR > expected max from
        n null trials. Values near 1.0 indicate genuine skill, while values
        near 0.0 suggest the observed Sharpe is likely due to overfitting.

    Notes
    -----
    The DSR uses the PSR framework but replaces the benchmark with the
    expected maximum Sharpe ratio from n independent trials under the null:

    E[max(SR_1, ..., SR_n)] = sqrt(var_sharpe) * ((1 - gamma) * Z(1 - 1/n)
        + gamma * Z(1 - 1/(n*e)))

    where Z is the standard normal quantile and gamma the Euler-Mascheroni
    constant (see ``expected_max_sharpe``).

    The DSR answers: "What is the probability that this strategy's Sharpe
    ratio is greater than what we'd expect from the best of n random strategies?"

    References
    ----------
    Bailey, D. H., & Lopez de Prado, M. (2014). The deflated Sharpe ratio:
    correcting for selection bias, backtest overfitting, and non-normality.
    Journal of Portfolio Management, 40(5), 94-107.

    Examples
    --------
    >>> import polars as pl
    >>> import numpy as np
    >>> np.random.seed(42)
    >>> # Strong strategy
    >>> returns = pl.Series(np.random.normal(0.002, 0.02, 252))
    >>> # 100 trials whose annualized Sharpe ratios had a standard deviation of 0.5
    >>> deflated_sharpe_ratio(returns, n_trials=100, var_sharpe=0.25)
    0.62...

    >>> # After trying 1000 strategies, a lower DSR is expected
    >>> deflated_sharpe_ratio(returns, n_trials=1000, var_sharpe=0.25)
    0.48...
    """
    returns = validate_returns(returns)
    validate_min_length(returns, 3, metric="deflated_sharpe_ratio")

    if n_trials < 1:
        raise ValueError(f"n_trials must be >= 1, got {n_trials}")

    if var_sharpe <= 0:
        raise ValueError(f"var_sharpe must be positive, got {var_sharpe}")

    expected_max_sr = expected_max_sharpe(n_trials, var_sharpe)

    # Use PSR with expected max as the benchmark
    result = probabilistic_sharpe_ratio(
        returns,
        benchmark_sr=expected_max_sr,
        periods_per_year=periods_per_year,
    )

    return result.psr


def minimum_track_record_length(
    returns: pl.Series,
    target_sr: float = 0.0,
    confidence: float = 0.95,
    *,
    periods_per_year: int | None = None,
) -> float:
    """Calculate minimum track record length for statistical significance.

    Determines the minimum number of observations needed to conclude that
    the Sharpe ratio is statistically greater than a target with specified
    confidence.

    Parameters
    ----------
    returns : pl.Series
        Period returns (not prices). Used to estimate skewness and kurtosis.
    target_sr : float, default 0.0
        Target Sharpe ratio to exceed, **annualized**. Default is 0 (testing for a
        positive Sharpe ratio).
    confidence : float, default 0.95
        Confidence level (0 to 1).
    periods_per_year : int, optional
        Number of periods per year for annualization. If None, uses config default.

    Returns
    -------
    float
        Minimum number of observations required (a whole number), or ``inf`` if the
        sample Sharpe ratio does not exceed the target. A constant series (zero
        volatility) takes its Sharpe ratio as +inf, -inf or 0 by the sign of its
        return.

    Notes
    -----
    Formula: n* = 1 + (1 + 0.5*SR^2 - skew*SR + (kurt/4)*SR^2) * (z_alpha / (SR - SR*))^2

    where z_alpha is the critical value for the confidence level.

    This is the Minimum Track Record Length (MinTRL) from Bailey & Lopez de Prado.

    References
    ----------
    Bailey, D. H., & Lopez de Prado, M. (2012). The Sharpe ratio efficient
    frontier. Journal of Risk, 15(2), 3-44.

    Examples
    --------
    >>> import polars as pl
    >>> import numpy as np
    >>> np.random.seed(42)
    >>> returns = pl.Series(np.random.normal(0.001, 0.02, 252))
    >>> minimum_track_record_length(returns, target_sr=0.0, confidence=0.95)
    1170.0
    """
    returns = validate_returns(returns)
    validate_min_length(returns, 3, metric="minimum_track_record_length")

    if not 0 < confidence < 1:
        raise ValueError(f"confidence must be in (0, 1), got {confidence}")

    returns = to_float_series(returns)

    config = get_config()
    ann_factor = get_annualization_factor(
        periods_per_year=periods_per_year or config.periods_per_year
    )

    # Calculate sample statistics
    mean_ret = returns.mean()
    std_ret = returns.std()

    if mean_ret is None or std_ret is None:
        return float("inf")

    # Per-observation target, the units the formula is defined in
    target_sr = target_sr / math.sqrt(ann_factor)

    if std_ret == 0 or returns.n_unique() == 1:
        # (Rounding can leave a tiny nonzero std for a constant series.)
        # A constant series has no higher moments; its Sharpe ratio is +inf for a
        # positive return, -inf for a negative one and 0 for a zero return.
        z = float(scipy_stats.norm.ppf(confidence))
        mean = float(mean_ret)
        if mean > 0:
            # Beats any finite target; the formula tends to 1 + z^2 / 2 as SR -> inf.
            return float(math.ceil(1 + 0.5 * z**2))
        if mean == 0 and target_sr < 0:
            # SR = 0 beats a negative target; no dispersion, so the adjustment is 1.
            return float(math.ceil(1 + (z / target_sr) ** 2))
        return float("inf")

    sr = float(mean_ret / std_ret)

    # If sample SR <= target, we can never achieve significance
    if sr <= target_sr:
        return float("inf")

    # Get skewness and excess kurtosis
    skew = skewness(returns)
    kurt = kurtosis(returns)

    # Critical value for confidence level
    z_alpha = float(scipy_stats.norm.ppf(confidence))

    # Non-normality adjustment factor
    adjustment = 1 + 0.5 * sr**2 - skew * sr + (kurt / 4) * sr**2

    if adjustment < 0:
        adjustment = abs(adjustment)

    # Minimum track record length
    sr_diff = sr - target_sr
    min_trl = 1 + adjustment * (z_alpha / sr_diff) ** 2

    return float(math.ceil(min_trl))


class NeweyWestResult(NamedTuple):
    """Result of :func:`newey_west_t_test`.

    Attributes
    ----------
    t_stat : float
        Mean over its Newey-West standard error.
    p_value : float
        One-tailed p-value in the direction of the mean: ``1 - Phi(|t|)``.
    lags : int
        Bartlett lag used.
    """

    t_stat: float
    p_value: float
    lags: int


def newey_west_t_test(returns: pl.Series, *, lags: int | None = None) -> NeweyWestResult:
    """Test whether the mean return differs from zero, robust to autocorrelation.

    Parameters
    ----------
    returns : pl.Series
        Period returns, or excess returns over a benchmark for a paired test.
        Missing values are dropped.
    lags : int, optional
        Bartlett lag ``L``. Defaults to ``floor(4 * (n / 100)^(2/9))`` (0 when
        ``n <= 1``). Clamped to ``[0, n - 1]``.

    Returns
    -------
    NeweyWestResult
        ``(t_stat, p_value, lags)``. A constant series gives ``t = 0, p = 1``; fewer
        than two observations, or a non-positive long-run variance, give NaN for both.

    Notes
    -----
    ``gamma_j = sum((x_t - m) * (x_{t-j} - m)) / n``;
    ``long_run = gamma_0 + 2 * sum_{j=1..L} (1 - j / (L + 1)) * gamma_j``;
    ``t = m / sqrt(long_run / n)``, ``p = 1 - Phi(|t|)``. For a two-sided test double
    the p-value.

    Examples
    --------
    >>> import polars as pl
    >>> returns = pl.Series([0.01, 0.02, -0.01, 0.03, 0.01, -0.02] * 50)
    >>> newey_west_t_test(returns).lags
    5
    """
    x = to_float_series(validate_returns(returns, allow_empty=True)).to_numpy()
    n = x.shape[0]
    default = 0 if n <= 1 else math.floor(4.0 * (n / 100.0) ** (2.0 / 9.0))
    lag = max(0, min(default if lags is None else lags, n - 1))
    if n < 2:
        return NeweyWestResult(float("nan"), float("nan"), lag)
    if x.min() == x.max():
        return NeweyWestResult(0.0, 1.0, lag)

    mean = math.fsum(x) / n
    d = x - mean
    long_run = float(d @ d) / n
    for j in range(1, lag + 1):
        long_run += 2.0 * (1.0 - j / (lag + 1)) * float(d[j:] @ d[:-j]) / n
    var_mean = long_run / n
    if var_mean <= 0:
        return NeweyWestResult(float("nan"), float("nan"), lag)
    t = mean / math.sqrt(var_mean)
    return NeweyWestResult(t, float(scipy_stats.norm.sf(abs(t))), lag)


def benjamini_hochberg(p_values: npt.ArrayLike | pl.Series) -> pl.Series:
    """Benjamini-Hochberg false-discovery-rate adjusted p-values.

    Parameters
    ----------
    p_values : array-like or pl.Series
        Raw p-values in [0, 1]. Missing values (NaN or null) are left out of the family
        and come back as NaN in their positions.

    Returns
    -------
    pl.Series
        Adjusted p-values, ``"adjusted_p_value"``, in the input order.

    Raises
    ------
    ValueError
        If a p-value is outside [0, 1].

    Notes
    -----
    Over the ``m`` present p-values sorted ascending (ties keep input order), the value
    at rank ``k`` is ``min(1, min_{j >= k} p_(j) * m / j)``.

    Examples
    --------
    >>> benjamini_hochberg([0.01, 0.04, 0.03]).to_list()
    [0.03, 0.04, 0.04]
    """
    if isinstance(p_values, pl.Series):
        p_values = p_values.cast(pl.Float64).fill_null(float("nan")).to_numpy()
    p = np.asarray(p_values, dtype=np.float64).ravel()
    present = ~np.isnan(p)
    family = p[present]
    if ((family < 0) | (family > 1)).any():
        raise ValueError("p-values must be in [0, 1]")
    m = family.shape[0]
    order = np.argsort(family, kind="stable")
    scaled = family[order] * m / np.arange(1, m + 1)
    adjusted = np.empty(m)
    adjusted[order] = np.minimum(1.0, np.minimum.accumulate(scaled[::-1])[::-1])
    out = p.copy()
    out[present] = adjusted
    return pl.Series("adjusted_p_value", out, dtype=pl.Float64)


_TAIL_FIELDS = (
    "tail_score",
    "tail_concentration",
    "excess_kurtosis",
    "base_win_rate",
    "stripped_win_rate",
    "wr_delta",
)


def tail_profile(
    returns: pl.Series, benchmark: pl.Series | None = None, *, quantile: float = 0.95
) -> dict[str, float]:
    """How much of a win rate and of the gains rests on a few extreme days.

    Parameters
    ----------
    returns : pl.Series
        Period returns (for a signal, the returns on the days it fired).
    benchmark : pl.Series, optional
        Benchmark returns on the same periods. A period is a win when the return beats
        the benchmark, or beats 0 without one. Rows where either is missing are dropped.
    quantile : float, default 0.95
        Cut point for the extreme days, as a fraction (linear interpolation).

    Returns
    -------
    dict
        - ``base_win_rate``: share of winning periods.
        - ``stripped_win_rate``: the win rate over periods with ``|r|`` strictly below the
          ``quantile`` of ``|r|``; the base rate when fewer than 5 such periods remain.
        - ``wr_delta``: ``max(base - stripped, 0)``.
        - ``tail_concentration``: share of total gains from gain days at or above the
          ``quantile`` of the gains; 0 with fewer than two gain days.
        - ``excess_kurtosis``: population ``mean(z^4) - 3``; 0 when there is no spread.
        - ``tail_score``: ``min(0.5 * tail_concentration + 0.5 * min(wr_delta / 0.15, 1), 1)``,
          banded like fragility by :func:`fragility_band`.

        Every field is NaN with fewer than 5 periods.

    Raises
    ------
    BenchmarkMismatchError
        If ``benchmark`` differs in length from ``returns``.
    ValueError
        If ``quantile`` is outside [0, 1].

    Examples
    --------
    >>> r = pl.Series([0.01, -0.02, 0.03, 0.01, -0.01, 0.2])
    >>> tail_profile(r)["base_win_rate"]
    0.6666666666666666
    """
    validate_probability(quantile, "quantile")
    if benchmark is None:
        r = to_float_series(validate_returns(returns)).to_numpy()
        b = np.zeros_like(r)
    else:
        ra, ba = align_pair(returns, benchmark)
        r, b = to_float_series(ra).to_numpy(), to_float_series(ba).to_numpy()
    n = r.shape[0]
    if n < 5:
        return dict.fromkeys(_TAIL_FIELDS, float("nan"))
    wins = r > b
    base = float(np.count_nonzero(wins)) / n
    keep = np.abs(r) < np.quantile(np.abs(r), quantile)
    kept = int(np.count_nonzero(keep))
    stripped = float(np.count_nonzero(wins & keep)) / kept if kept >= 5 else base
    wr_delta = max(base - stripped, 0.0)
    gains = r[r > 0]
    total = float(gains.sum())
    concentration = 0.0
    if gains.shape[0] > 1 and total > 0:
        # The gains at and above the ``quantile`` rank; by position, so ties don't all count.
        top = np.sort(gains)[math.ceil(quantile * (gains.shape[0] - 1)) :]
        concentration = float(top.sum()) / total
    sigma = float(r.std())
    kurt = float(np.mean(((r - r.mean()) / sigma) ** 4)) - 3.0 if sigma > 0 else 0.0
    score = min(0.5 * concentration + 0.5 * min(wr_delta / 0.15, 1.0), 1.0)
    return {
        "tail_score": score,
        "tail_concentration": concentration,
        "excess_kurtosis": kurt,
        "base_win_rate": base,
        "stripped_win_rate": stripped,
        "wr_delta": wr_delta,
    }


def fragility(win_rates: npt.ArrayLike | pl.Series, counts: npt.ArrayLike | pl.Series) -> float:
    """Count-weighted coefficient of variation of win rates across a parameter grid.

    Parameters
    ----------
    win_rates : array-like or pl.Series
        Win rate of each grid cell.
    counts : array-like or pl.Series
        Observations behind each cell, the weights. Cells with a NaN win rate or a
        count <= 0 are skipped.

    Returns
    -------
    float
        ``min(1, sqrt(var) / |mean|)`` with ``mean = Σ n·wr / Σ n`` and
        ``var = Σ n·(wr - mean)² / Σ n``; NaN when the mean is 0 or no cell counts.
        Read it with :func:`fragility_band`.

    Raises
    ------
    ValueError
        If the inputs differ in length.

    Examples
    --------
    >>> round(fragility([0.5, 0.6, 0.4], [100, 100, 100]), 6)
    0.163299
    """
    if isinstance(win_rates, pl.Series):
        win_rates = win_rates.cast(pl.Float64).fill_null(float("nan")).to_numpy()
    if isinstance(counts, pl.Series):
        counts = counts.cast(pl.Float64).fill_null(0.0).to_numpy()
    wr = np.asarray(win_rates, dtype=np.float64).ravel()
    n = np.asarray(counts, dtype=np.float64).ravel()
    if wr.shape[0] != n.shape[0]:
        raise ValueError(f"win_rates and counts differ in length ({wr.shape[0]} vs {n.shape[0]})")
    use = ~np.isnan(wr) & (n > 0)
    wr, n = wr[use], n[use]
    weight = float(n.sum())
    if weight <= 0:
        return float("nan")
    mean = float(n @ wr) / weight
    var = float(n @ (wr - mean) ** 2) / weight
    return float("nan") if mean == 0 else min(1.0, math.sqrt(var) / abs(mean))


def fragility_band(score: float) -> str | None:
    """Band for a fragility or tail score: strict ``<`` at 0.15, 0.35, 0.55 and 0.75.

    Returns ``"robust"``, ``"stable"``, ``"moderate"``, ``"fragile"`` or ``"very fragile"``,
    and None for NaN.

    Examples
    --------
    >>> fragility_band(0.15), fragility_band(0.9), fragility_band(float("nan"))
    ('stable', 'very fragile', None)
    """
    if math.isnan(score):
        return None
    for cut, label in ((0.15, "robust"), (0.35, "stable"), (0.55, "moderate"), (0.75, "fragile")):
        if score < cut:
            return label
    return "very fragile"
