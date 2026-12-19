"""Resampling tests: block bootstraps, White's Reality Check, Hansen's SPA, Romano-Wolf stepdown
p-values, slice diagnostics for walk-forward results, Monte Carlo paths and their calibration.

Every function is seeded and draws from xoshiro128** (:mod:`nanuquant._rng`). Resample,
permutation or path ``b`` gets its own stream, seeded with ``splitmix64(seed, b)``, so a seed
gives the same draws here and in the TypeScript port.

Resampling methods (``method``), each on a sample of ``n`` periods:

- ``"stationary"`` (the default): the stationary bootstrap of Politis & Romano (1994). Blocks
  have geometric lengths with mean ``L`` and wrap around the end of the sample. Step 0 draws
  ``next_int(n)``. Each later step draws ``next_double()``; below ``1 / L`` it starts a new
  block at ``next_int(n)``, otherwise it takes the next period, ``(previous + 1) % n``.
- ``"circular"``: the circular block bootstrap (Politis & Romano 1992). Blocks of ``L``
  periods, ``L`` rounded half up, each starting at ``next_int(n)``; the last is truncated.
- ``"iid"``: every step draws ``next_int(n)``. The block length is ignored.

``block_length=None`` picks ``L`` with :func:`optimal_block_length`.

``seed`` must be an int; it is reduced modulo 2^64. The index draws are reproducible bit for
bit across platforms and ports; statistics computed from them agree to floating-point
tolerance. The bootstrap tests and :func:`monte_carlo` generate streams in chunks to bound
memory, and because every stream has its own seed the chunking never changes a result. The
slice functions hold all ``B`` resamples of their (short) slice lists at once.

Every bootstrap and permutation p-value is ``(1 + count) / (B + 1)``, where ``count`` is the
resamples at least as extreme as the observed statistic, so a p-value is never 0.
"""

from __future__ import annotations

import math
import numbers
from collections.abc import Iterator
from typing import Literal, NamedTuple

import numpy as np
import numpy.typing as npt
import polars as pl

from nanuquant._rng import Xoshiro128Array, splitmix64
from nanuquant.core.utils import to_float_series
from nanuquant.core.validation import align_pair, validate_returns
from nanuquant.exceptions import InsufficientDataError
from nanuquant.institutional.oos import walk_forward_windows

Method = Literal["stationary", "circular", "iid"]
_METHODS = ("stationary", "circular", "iid")
# optimal_block_length uses autocovariances up to lag ceil(sqrt(n)) + 5, which needs n >= 11.
_MIN_AUTO_BLOCK = 11
# The SPA's consistent re-centring threshold uses log(log(n)), which is positive from n = 3.
_MIN_MULTIPLE = 3
_EPS = float(np.finfo(float).eps)
# Statistics that are equal in exact arithmetic can differ in the last bits (terms summed in
# another order, platform log1p); a resample this close to the threshold counts as a tie.
_TIE_TOLERANCE = 1e-12
# Streams are drawn and reduced this many index elements at a time (64 MB per int64 or float64
# array), so memory stays flat in the number of resamples or paths.
_CHUNK_ELEMENTS = 1 << 23


def _check_count(name: str, value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, numbers.Integral):
        raise TypeError(f"{name} must be an int, got {type(value).__name__}")
    if value < 1:
        raise ValueError(f"{name} must be at least 1, got {value}")
    return int(value)


def _check_seed(seed: int) -> int:
    if isinstance(seed, bool) or not isinstance(seed, numbers.Integral):
        raise TypeError(f"seed must be an int, got {type(seed).__name__}")
    return int(seed) % (1 << 64)


def _check_finite(x: npt.NDArray[np.float64], metric: str) -> npt.NDArray[np.float64]:
    if not np.isfinite(x).all():
        raise ValueError(f"{metric}: returns must be finite")
    return x


def _p_value(count: npt.ArrayLike, n_resamples: int) -> npt.NDArray[np.float64]:
    """``(1 + count) / (B + 1)``, ``count`` the resamples at least as extreme as observed."""
    return np.asarray((1 + np.asarray(count)) / (n_resamples + 1), dtype=np.float64)


def _is_constant(x: npt.NDArray[np.float64]) -> bool:
    return bool(np.ptp(x) <= 8 * _EPS * np.abs(x).max())


class OptimalBlockLength(NamedTuple):
    """Result of :func:`optimal_block_length`.

    Attributes
    ----------
    stationary : float
        Mean block length for the stationary bootstrap.
    circular : float
        Block length for the circular block bootstrap.
    """

    stationary: float
    circular: float


def _optimal_block(x: npt.NDArray[np.float64], metric: str) -> OptimalBlockLength:
    n = x.shape[0]
    if n < _MIN_AUTO_BLOCK:
        raise InsufficientDataError(required=_MIN_AUTO_BLOCK, actual=n, metric=metric)
    if _is_constant(x):
        return OptimalBlockLength(1.0, 1.0)
    e = x - x.mean()
    k_n = max(5, math.ceil(math.sqrt(math.log10(n))))
    m_max = math.ceil(math.sqrt(n)) + k_n
    b_max = math.ceil(min(3 * math.sqrt(n), n / 3))
    # gamma(k) = (1/n) sum_t e_t e_{t+k}; rho(k) = gamma(k) / gamma(0).
    acv = np.array([e[: n - k] @ e[k:] for k in range(m_max + 1)]) / n
    insignificant = np.abs(acv / acv[0]) < 2 * math.sqrt(math.log10(n) / n)
    # m_hat: the smallest m >= 1 with rho(m + 1), ..., rho(m + K_N) all insignificant.
    m_hat = next(
        (m for m in range(1, m_max - k_n + 1) if insignificant[m + 1 : m + k_n + 1].all()), None
    )
    big_m = m_max if m_hat is None else min(2 * m_hat, m_max)
    lags = np.arange(1, big_m + 1)
    flat_top = np.where(lags / big_m <= 0.5, 1.0, 2.0 * (1.0 - lags / big_m))
    g = 2.0 * float(np.sum(flat_top * lags * acv[1 : big_m + 1]))
    spectrum0 = float(acv[0] + 2.0 * np.sum(flat_top * acv[1 : big_m + 1]))
    b_sb = (2 * g**2 / (2 * spectrum0**2)) ** (1 / 3) * n ** (1 / 3)
    b_cb = (2 * g**2 / (4 / 3 * spectrum0**2)) ** (1 / 3) * n ** (1 / 3)
    return OptimalBlockLength(float(min(b_sb, b_max)), float(min(b_cb, b_max)))


def optimal_block_length(returns: pl.Series) -> OptimalBlockLength:
    """Automatic block length for the stationary and circular block bootstraps.

    Politis & White (2004), with the correction of Patton, Politis & White (2009): the
    flat-top lag window picks a bandwidth from the first run of insignificant
    autocorrelations, and the block length minimises the asymptotic MSE of the bootstrap
    variance of the mean.

    Parameters
    ----------
    returns : pl.Series
        The series to resample. Missing values are dropped.

    Returns
    -------
    OptimalBlockLength
        Capped at ``ceil(min(3 * sqrt(n), n / 3))``. The estimate can be below 1 for a series
        with no autocorrelation; the resampling functions clamp it to ``[1, n]``. A constant
        series has no dependence to preserve and gets 1.

    Raises
    ------
    InsufficientDataError
        With fewer than 11 values.

    Notes
    -----
    With ``e = x - mean(x)``, the sample autocovariances are ``gamma(k) = sum_t e_t e_{t+k} /
    n`` and the autocorrelations ``rho(k) = gamma(k) / gamma(0)``. ``K_N = max(5,
    ceil(sqrt(log10 n)))``; ``m_hat`` is the smallest ``m >= 1`` with ``|rho(m + j)| < 2
    sqrt(log10(n) / n)`` for ``j = 1..K_N``, and the bandwidth is ``M = min(2 m_hat, m_max)``,
    ``m_max = ceil(sqrt(n)) + K_N`` (``M = m_max`` if no such ``m``). With the flat-top window
    ``lambda``, ``G = sum_{|k|<=M} lambda(k/M) |k| gamma(k)`` and ``g = sum_{|k|<=M}
    lambda(k/M) gamma(k)``; ``b = (2 G^2 / D)^(1/3) n^(1/3)`` with ``D = 2 g^2`` (stationary)
    or ``4/3 g^2`` (circular).

    Examples
    --------
    >>> import polars as pl
    >>> r = pl.Series([0.01, 0.012, 0.009, -0.004, -0.006, -0.002, 0.003, 0.005] * 8)
    >>> round(optimal_block_length(r).stationary, 4)
    9.3869
    """
    x = to_float_series(validate_returns(returns)).to_numpy()
    return _optimal_block(_check_finite(x, "optimal_block_length"), "optimal_block_length")


def _block_length(
    rows: npt.NDArray[np.float64], method: str, block_length: float | None, metric: str
) -> float:
    """``L`` for ``method`` on ``rows`` (one series per row), clamped to ``[1, n]``."""
    if method not in _METHODS:
        raise ValueError(f"method must be one of {_METHODS}, got {method!r}")
    if method == "iid":
        return 1.0
    if block_length is None:
        lengths = [_optimal_block(row, metric) for row in rows]
        pick = 0 if method == "stationary" else 1
        size = math.fsum(length[pick] for length in lengths) / len(lengths)
    elif isinstance(block_length, bool):
        raise TypeError("block_length must be a number, got bool")
    elif not block_length > 0:
        raise ValueError("block_length must be positive")
    else:
        size = float(block_length)
    size = min(max(size, 1.0), float(rows.shape[1]))
    return float(math.floor(size + 0.5)) if method == "circular" else size


def _resample_indices(
    n_streams: int,
    length: int,
    pool: int,
    method: str,
    block: float,
    seed: int,
    first: int = 0,
) -> npt.NDArray[np.int64]:
    """``(n_streams, length)`` indices into ``range(pool)``; row ``b`` uses stream ``first + b``."""
    gen = Xoshiro128Array([splitmix64(seed, first + b) for b in range(n_streams)])
    idx = np.empty((n_streams, length), dtype=np.int64)
    if method == "iid":
        for t in range(length):
            idx[:, t] = gen.next_int(pool)
    elif method == "circular":
        size = int(block)
        for t in range(0, length, size):
            width = min(size, length - t)
            idx[:, t : t + width] = (gen.next_int(pool)[:, None] + np.arange(width)) % pool
    else:
        p_new = 1.0 / block
        idx[:, 0] = gen.next_int(pool)
        for t in range(1, length):
            fresh = np.flatnonzero(gen.next_double() < p_new)
            idx[:, t] = (idx[:, t - 1] + 1) % pool
            if fresh.size:
                idx[fresh, t] = gen.next_int(pool, fresh)
    return idx


def _index_chunks(
    n_streams: int,
    length: int,
    pool: int,
    method: str,
    block: float,
    seed: int,
    per_row: int | None = None,
) -> Iterator[tuple[int, npt.NDArray[np.int64]]]:
    """``(first, indices)`` for consecutive blocks of streams, ``per_row`` elements a row.

    ``per_row`` (default ``length``) is how many elements one stream expands to downstream;
    a block holds about ``_CHUNK_ELEMENTS`` of them.
    """
    rows = max(1, _CHUNK_ELEMENTS // (length if per_row is None else per_row))
    for first in range(0, n_streams, rows):
        count = min(rows, n_streams - first)
        yield first, _resample_indices(count, length, pool, method, block, seed, first)


class MeanDifferenceResult(NamedTuple):
    """Result of :func:`bootstrap_mean_difference`.

    Attributes
    ----------
    p_value : float
        One-sided bootstrap p-value of ``H0: mean difference <= 0``.
    mean_difference : float
        Mean per-period difference, strategy minus baseline.
    annualised_difference : float
        ``mean_difference * periods_per_year``.
    ci_lower, ci_upper : float
        Percentile bootstrap confidence interval of the mean difference.
    n : int
        Paired periods used.
    block_length : float
        Block length used (1 for ``"iid"``).
    """

    p_value: float
    mean_difference: float
    annualised_difference: float
    ci_lower: float
    ci_upper: float
    n: int
    block_length: float


def bootstrap_mean_difference(
    strategy: pl.Series,
    baseline: pl.Series,
    *,
    n_resamples: int = 2000,
    method: Method = "stationary",
    block_length: float | None = None,
    confidence: float = 0.95,
    seed: int = 42,
    periods_per_year: int = 252,
) -> MeanDifferenceResult:
    """Is the strategy's mean return above the baseline's? A paired block bootstrap test.

    Resamples the per-period difference ``d = strategy - baseline`` in blocks, so the serial
    dependence of the difference survives (see the module notes for the methods).

    Parameters
    ----------
    strategy, baseline : pl.Series
        Per-period returns on the same periods. Rows where either is missing are dropped and
        the rest treated as consecutive.
    n_resamples : int, default 2000
        Bootstrap resamples ``B``.
    method : {"stationary", "circular", "iid"}, default "stationary"
        Resampling scheme.
    block_length : float, optional
        Mean (stationary) or fixed (circular) block length. Defaults to
        :func:`optimal_block_length` of the difference.
    confidence : float, default 0.95
        Coverage of the percentile interval.
    seed : int, default 42
        An int, reduced modulo 2^64. Resample ``b`` draws from a stream seeded with
        ``splitmix64(seed, b)``.
    periods_per_year : int, default 252
        Scale of ``annualised_difference``.

    Returns
    -------
    MeanDifferenceResult

    Raises
    ------
    InsufficientDataError
        With fewer than 2 paired periods, or fewer than 11 for an automatic block length.
    BenchmarkMismatchError
        If the series lengths differ.

    Notes
    -----
    The p-value centres the resampled means on the observed mean ``m`` to impose the null:
    ``p = (1 + #{m*_b - m >= m}) / (B + 1)``. The interval is the ``(1 - confidence) / 2``
    and ``(1 + confidence) / 2`` quantiles (linear interpolation) of the uncentred
    ``m*_b``.

    Examples
    --------
    >>> import polars as pl
    >>> s = pl.Series([0.01, -0.004, 0.006, 0.002, -0.001] * 20)
    >>> b = pl.Series([0.008, -0.005, 0.004, 0.003, -0.002] * 20)
    >>> res = bootstrap_mean_difference(s, b, n_resamples=500)
    >>> round(res.mean_difference, 6), res.p_value < 0.01
    (0.001, True)
    """
    s, b = align_pair(strategy, baseline)
    diff = _check_finite(
        (to_float_series(s) - to_float_series(b)).to_numpy(), "bootstrap_mean_difference"
    )
    n = diff.shape[0]
    if n < 2:
        raise InsufficientDataError(required=2, actual=n, metric="bootstrap_mean_difference")
    n_resamples = _check_count("n_resamples", n_resamples)
    seed = _check_seed(seed)
    periods_per_year = _check_count("periods_per_year", periods_per_year)
    if not 0 < confidence < 1:
        raise ValueError("confidence must be in (0, 1)")
    block = _block_length(diff[None], method, block_length, "bootstrap_mean_difference")

    means = np.empty(n_resamples)
    for first, idx in _index_chunks(n_resamples, n, n, method, block, seed):
        means[first : first + idx.shape[0]] = diff[idx].mean(axis=1)
    mean = float(diff.mean())
    exceed = int(np.count_nonzero(means - mean >= mean - _TIE_TOLERANCE))
    lower, upper = np.quantile(means, [(1 - confidence) / 2, (1 + confidence) / 2])
    return MeanDifferenceResult(
        p_value=float(_p_value(exceed, n_resamples)),
        mean_difference=mean,
        annualised_difference=mean * periods_per_year,
        ci_lower=float(lower),
        ci_upper=float(upper),
        n=n,
        block_length=block,
    )


def _slices(
    growths: npt.ArrayLike | pl.Series, lengths: npt.ArrayLike | pl.Series, metric: str
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    g = np.asarray(
        growths.cast(pl.Float64).fill_null(float("nan"))
        if isinstance(growths, pl.Series)
        else growths,
        dtype=np.float64,
    ).ravel()
    n = np.asarray(
        lengths.cast(pl.Float64).fill_null(float("nan"))
        if isinstance(lengths, pl.Series)
        else lengths,
        dtype=np.float64,
    ).ravel()
    if g.shape != n.shape:
        raise ValueError(f"lengths ({n.shape[0]}) must match growths ({g.shape[0]})")
    if g.shape[0] < 2:
        raise InsufficientDataError(required=2, actual=g.shape[0], metric=metric)
    if not (np.isfinite(n) & (n == np.floor(n))).all():
        raise ValueError("slice lengths must be whole numbers of periods")
    if (n < 1).any():
        raise ValueError("slice lengths must be at least 1")
    if not (np.isfinite(g) & (g > -1.0)).all():
        raise ValueError("slice growths must be finite and above -1")
    return g, n


class SliceBootstrapResult(NamedTuple):
    """Result of :func:`slice_growth_bootstrap`.

    Attributes
    ----------
    p_value : float
        One-sided bootstrap p-value of ``H0: chained growth <= 0``.
    growth : float
        Chained annualised growth of the slices as given.
    ci_lower, ci_upper : float
        Percentile bootstrap confidence interval of the chained growth.
    n_resamples : int
        Resamples drawn.
    """

    p_value: float
    growth: float
    ci_lower: float
    ci_upper: float
    n_resamples: int


def slice_growth_bootstrap(
    growths: npt.ArrayLike | pl.Series,
    lengths: npt.ArrayLike | pl.Series,
    *,
    n_resamples: int = 2000,
    confidence: float = 0.95,
    seed: int = 42,
) -> SliceBootstrapResult:
    """Is a walk-forward chain's growth robust to which slices it got? A slice bootstrap.

    Parameters
    ----------
    growths : array-like or pl.Series
        Each out-of-sample slice's annualised growth as a decimal (finite, above -1).
    lengths : array-like or pl.Series
        Each slice's length, a whole number of periods (at least 1).
    n_resamples : int, default 2000
        Bootstrap resamples ``B``.
    confidence : float, default 0.95
        Coverage of the percentile interval.
    seed : int, default 42
        An int, reduced modulo 2^64. Resample ``b`` draws from a stream seeded with
        ``splitmix64(seed, b)``.

    Returns
    -------
    SliceBootstrapResult

    Raises
    ------
    InsufficientDataError
        With fewer than 2 slices.

    Notes
    -----
    The statistic is the length-weighted mean log growth ``T = sum(len_i * log1p(g_i)) /
    sum(len_i)``; the chained growth is ``expm1(T)``. Each resample draws ``(growth,
    length)`` pairs with replacement (``next_int(n_slices)`` per draw). The p-value is
    null-centred, ``(1 + #{T*_b - T >= T}) / (B + 1)``, and the interval is ``expm1`` of
    the percentile interval of ``T*``.

    Examples
    --------
    >>> res = slice_growth_bootstrap([0.10, -0.05, 0.08, 0.12, 0.06], [63] * 5)
    >>> round(res.growth, 4)
    0.0603
    """
    g, lens = _slices(growths, lengths, "slice_growth_bootstrap")
    n_resamples = _check_count("n_resamples", n_resamples)
    seed = _check_seed(seed)
    if not 0 < confidence < 1:
        raise ValueError("confidence must be in (0, 1)")
    ns = g.shape[0]
    logs = np.log1p(g)
    stat = float((logs * lens).sum() / lens.sum())
    stars = np.empty(n_resamples)
    for first, idx in _index_chunks(n_resamples, ns, ns, "iid", 1.0, seed):
        weights = lens[idx]
        stars[first : first + idx.shape[0]] = (logs[idx] * weights).sum(axis=1) / weights.sum(
            axis=1
        )
    exceed = int(np.count_nonzero(stars - stat >= stat - _TIE_TOLERANCE))
    lower, upper = np.expm1(np.quantile(stars, [(1 - confidence) / 2, (1 + confidence) / 2]))
    return SliceBootstrapResult(
        p_value=(1 + exceed) / (n_resamples + 1),
        growth=math.expm1(stat),
        ci_lower=float(lower),
        ci_upper=float(upper),
        n_resamples=n_resamples,
    )


class PathPermutationResult(NamedTuple):
    """Result of :func:`path_permutation_drawdown`.

    Attributes
    ----------
    p_value : float
        Permutation p-value: small when the realised order drew down less than most orders.
    max_drawdown : float
        Max drawdown of the slice-level equity path in the realised order (zero or negative).
    n_permutations : int
        Reorderings drawn.
    """

    p_value: float
    max_drawdown: float
    n_permutations: int


def path_permutation_drawdown(
    growths: npt.ArrayLike | pl.Series,
    lengths: npt.ArrayLike | pl.Series,
    *,
    n_permutations: int = 1000,
    seed: int = 42,
    periods_per_year: int = 252,
) -> PathPermutationResult:
    """Was the realised order of walk-forward slices unusually smooth? A permutation test.

    Parameters
    ----------
    growths : array-like or pl.Series
        Each slice's annualised growth as a decimal (finite, above -1), in time order.
    lengths : array-like or pl.Series
        Each slice's length, a whole number of periods (at least 1).
    n_permutations : int, default 1000
        Reorderings ``B``.
    seed : int, default 42
        An int, reduced modulo 2^64. Reordering ``b`` is a Fisher-Yates shuffle
        (``next_int(i + 1)`` for ``i`` from the last position down to 1) on a stream seeded
        with ``splitmix64(seed, b)``.
    periods_per_year : int, default 252
        Converts a slice's annualised growth to its window: ``log1p(g) * len /
        periods_per_year``.

    Returns
    -------
    PathPermutationResult

    Raises
    ------
    InsufficientDataError
        With fewer than 2 slices.

    Notes
    -----
    The equity path is ``exp(cumsum(log1p(g) * len / periods_per_year))`` from 1.0, and its
    drawdown is measured from a running peak that starts at 1.0. Final growth does not depend
    on the order; drawdown does. Under the null that the order is exchangeable,
    ``p = (1 + #{reorderings with a drawdown no deeper}) / (B + 1)``.

    Examples
    --------
    >>> path_permutation_drawdown([0.2, 0.1, 0.3], [63, 63, 63]).p_value
    1.0
    """
    g, lens = _slices(growths, lengths, "path_permutation_drawdown")
    n_permutations = _check_count("n_permutations", n_permutations)
    seed = _check_seed(seed)
    periods_per_year = _check_count("periods_per_year", periods_per_year)
    ns = g.shape[0]
    steps = np.log1p(g) * lens / periods_per_year

    gen = Xoshiro128Array([splitmix64(seed, b) for b in range(n_permutations)])
    orders = np.tile(np.arange(ns), (n_permutations, 1))
    rows = np.arange(n_permutations)
    for i in range(ns - 1, 0, -1):
        j = gen.next_int(i + 1)
        orders[rows, i], orders[rows, j] = orders[rows, j], orders[rows, i].copy()

    def log_drawdown(path_steps: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        level = np.cumsum(path_steps, axis=-1)
        peak = np.maximum(np.maximum.accumulate(level, axis=-1), 0.0)
        return np.asarray((level - peak).min(axis=-1), dtype=np.float64)

    realised = float(log_drawdown(steps))
    no_deeper = int(np.count_nonzero(log_drawdown(steps[orders]) >= realised - _TIE_TOLERANCE))
    return PathPermutationResult(
        p_value=(1 + no_deeper) / (n_permutations + 1),
        max_drawdown=math.expm1(realised),
        n_permutations=n_permutations,
    )


def _as_matrix(excess_matrix: npt.ArrayLike | list[pl.Series]) -> npt.NDArray[np.float64]:
    if isinstance(excess_matrix, list | tuple):
        rows = [
            s.cast(pl.Float64).fill_null(float("nan")).to_numpy()
            if isinstance(s, pl.Series)
            else np.asarray(s, dtype=np.float64)
            for s in excess_matrix
        ]
        if len({r.shape for r in rows}) > 1:
            raise ValueError("every candidate series must have the same length")
        excess_matrix = rows
    m = np.asarray(excess_matrix, dtype=np.float64)
    if m.ndim != 2 or m.shape[0] == 0:
        raise ValueError("excess_matrix must be 2-D with one row per candidate")
    return m


def _candidates(
    excess_matrix: npt.ArrayLike | list[pl.Series],
    block_length: float | None,
    metric: str,
    *,
    studentise: bool,
) -> tuple[npt.NDArray[np.float64], float]:
    """Excess returns as ``(n, k)`` (periods by candidates) and the stationary block length."""
    m = _as_matrix(excess_matrix)
    missing = np.isnan(m)
    m = m[:, ~missing.any(axis=0)]
    if m.shape[1] < _MIN_MULTIPLE:
        detail = metric
        if missing.any():
            empty = np.flatnonzero(missing.all(axis=1)).tolist()
            detail += (
                f" (candidates {empty} have no values at all)"
                if empty
                else f" (after dropping {missing.any(axis=0).sum()} periods where a candidate "
                "was missing)"
            )
        raise InsufficientDataError(required=_MIN_MULTIPLE, actual=m.shape[1], metric=detail)
    if not np.isfinite(m).all():
        raise ValueError("excess returns must be finite")
    if studentise:
        constant = [i for i, row in enumerate(m) if _is_constant(row)]
        if constant:
            raise ValueError(
                f"candidates {constant} have constant excess returns, so no standard error "
                "to studentise with; drop them before testing"
            )
    return m.T, _block_length(m, "stationary", block_length, metric)


def _spectral_weights(t: int, block: float) -> npt.NDArray[np.float64]:
    """Weights turning a periodogram into the stationary bootstrap's variance of the mean.

    The kernel is the exact stationary-bootstrap variance of the mean (Politis & Romano
    1994): ``w_i = (1 - i/t) rho^i + (i/t) rho^(t-i)``, ``rho = 1 - 1/L``, applied to the
    circular autocovariances through one FFT. A circular autocovariance at lag ``i`` is
    ``gamma_i + gamma_(t-i)``, so this equals Hansen's ``gamma_0 + 2 sum_i kappa(t, i)
    gamma_i``.
    """
    lags = np.arange(t, dtype=float)
    rho = 1.0 - 1.0 / block
    weights = (1.0 - lags / t) * rho**lags + (lags / t) * rho ** (t - lags)
    spectrum = np.fft.rfft(weights).real
    multiplicity = np.full(spectrum.shape[0], 2.0)
    multiplicity[0] = 1.0
    if t % 2 == 0:
        multiplicity[-1] = 1.0
    return multiplicity * spectrum / (t * t)


def _long_run_variance(
    spectral: npt.NDArray[np.float64], x: npt.NDArray[np.float64]
) -> npt.NDArray[np.float64]:
    """``t`` times the variance of the mean of each column of ``x``."""
    transform = np.fft.rfft(x - x.mean(axis=0), axis=0)
    variance: npt.NDArray[np.float64] = np.maximum(
        spectral @ (transform.real**2 + transform.imag**2), 0.0
    )
    return variance


def _spa(
    data: npt.NDArray[np.float64],
    block: float,
    n_resamples: int,
    seed: int,
    *,
    studentise: bool,
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """Observed statistics ``(k,)`` and centred resampled ones ``(3, B, k)``.

    Hansen (2005): candidate ``k`` is scaled by ``sqrt(omega_k^2 / n)``, from the full
    sample, for the observed mean and for every resample alike (or by 1 without
    studentising). The three centrings subtract Hansen's ``g_l(d_k) = max(d_k, 0)``,
    ``g_c(d_k) = d_k 1{d_k >= -sqrt(omega_k^2 / n * 2 log log n)}`` and ``g_u(d_k) = d_k``
    from the resampled means.
    """
    t, k = data.shape
    mean = data.mean(axis=0)
    variance = _long_run_variance(_spectral_weights(t, block), data)
    scale = np.sqrt(variance / t) if studentise else np.ones(k)
    keep = mean >= -np.sqrt(variance / t * 2 * math.log(math.log(t)))
    centres = np.stack([np.maximum(mean, 0.0), np.where(keep, mean, 0.0), mean])[:, None]

    simulated = np.empty((3, n_resamples, k))
    for first, idx in _index_chunks(n_resamples, t, t, "stationary", block, seed, t * k):
        resampled = data[idx].mean(axis=1)
        simulated[:, first : first + idx.shape[0]] = (resampled - centres) / scale
    return mean / scale, simulated


class RealityCheckResult(NamedTuple):
    """Result of :func:`reality_check`.

    Attributes
    ----------
    p_value : float
        White's bootstrap p-value of ``H0: no candidate beats the benchmark``.
    statistic : float
        ``sqrt(n) * max_k mean_k``, the largest scaled mean excess return.
    n_resamples : int
        Bootstrap resamples.
    block_length : float
        Mean block length of the stationary bootstrap.
    """

    p_value: float
    statistic: float
    n_resamples: int
    block_length: float


def reality_check(
    excess_matrix: npt.ArrayLike | list[pl.Series],
    *,
    n_resamples: int = 1000,
    block_length: float | None = None,
    seed: int = 42,
) -> RealityCheckResult:
    """White's (2000) Reality Check: does the best of several candidates beat the benchmark?

    Parameters
    ----------
    excess_matrix : 2-D array-like or list of pl.Series
        One row per candidate: its per-period excess return over a common benchmark (or any
        performance differential, higher is better), all on the same periods. Periods where
        any candidate is missing are dropped.
    n_resamples : int, default 1000
        Bootstrap resamples ``B``.
    block_length : float, optional
        Mean block length of the stationary bootstrap. Defaults to the mean over candidates
        of :func:`optimal_block_length`.
    seed : int, default 42
        An int, reduced modulo 2^64. Resample ``b`` draws from a stream seeded with
        ``splitmix64(seed, b)``.

    Returns
    -------
    RealityCheckResult

    Raises
    ------
    InsufficientDataError
        With fewer than 3 periods, or fewer than 11 for an automatic block length.

    Notes
    -----
    The statistic is ``V = max_k sqrt(n) mean_k``. Every resample draws one set of stationary
    bootstrap indices for all candidates, so their correlation survives, and gives
    ``V*_b = max_k sqrt(n) (mean*_k - mean_k)``. ``p = (1 + #{V*_b >= V}) / (B + 1)``. Not
    studentised, as White defines it; :func:`spa_test` is the studentised refinement. ``V`` is
    not floored at zero, so a set of candidates that all lose can still get ``p < 1``; only
    :func:`spa_test` returns exactly 1 then.

    Examples
    --------
    >>> import numpy as np
    >>> x = np.random.default_rng(0).normal(0.0, 0.01, (3, 250))
    >>> reality_check(x, n_resamples=200).p_value > 0.05
    True
    """
    n_resamples = _check_count("n_resamples", n_resamples)
    seed = _check_seed(seed)
    data, block = _candidates(excess_matrix, block_length, "reality_check", studentise=False)
    stat, simulated = _spa(data, block, n_resamples, seed, studentise=False)
    exceed = np.count_nonzero(simulated[2].max(axis=1) >= stat.max())
    return RealityCheckResult(
        p_value=float(_p_value(exceed, n_resamples)),
        statistic=math.sqrt(data.shape[0]) * float(stat.max()),
        n_resamples=n_resamples,
        block_length=block,
    )


class SpaResult(NamedTuple):
    """Result of :func:`spa_test`.

    Attributes
    ----------
    p_value : float
        Hansen's consistent p-value, the one to report.
    p_lower, p_upper : float
        Bounds: ``p_lower`` re-centres only candidates with a positive mean, ``p_upper``
        re-centres all of them (White's Reality Check, studentised).
    statistic : float
        Hansen's ``T = max(max_k sqrt(n) mean_k / omega_k, 0)``.
    n_resamples : int
        Bootstrap resamples.
    block_length : float
        Mean block length of the stationary bootstrap.
    """

    p_value: float
    p_lower: float
    p_upper: float
    statistic: float
    n_resamples: int
    block_length: float


def spa_test(
    excess_matrix: npt.ArrayLike | list[pl.Series],
    *,
    n_resamples: int = 1000,
    block_length: float | None = None,
    seed: int = 42,
) -> SpaResult:
    """Hansen's (2005) test for superior predictive ability.

    Like :func:`reality_check` but studentised, and less sensitive to poor candidates: a
    candidate far below the benchmark is not re-centred in the consistent p-value, so adding
    bad candidates does not make a good one look like luck.

    Parameters
    ----------
    excess_matrix : 2-D array-like or list of pl.Series
        One row per candidate, as in :func:`reality_check`.
    n_resamples : int, default 1000
        Bootstrap resamples ``B``.
    block_length : float, optional
        Mean block length of the stationary bootstrap; defaults as in :func:`reality_check`.
    seed : int, default 42
        An int, reduced modulo 2^64. Resample ``b`` draws from a stream seeded with
        ``splitmix64(seed, b)``.

    Returns
    -------
    SpaResult

    Raises
    ------
    InsufficientDataError
        With fewer than 3 periods, or fewer than 11 for an automatic block length.
    ValueError
        If a candidate's excess returns are constant (no standard error).

    Notes
    -----
    Hansen (2005). ``omega_k^2`` is the long-run variance of ``sqrt(n) mean_k``, Hansen's
    stationary-bootstrap estimator ``gamma_0 + 2 sum_i kappa(n, i) gamma_i`` with
    ``kappa(n, i) = (1 - i/n) (1 - 1/L)^i + (i/n) (1 - 1/L)^(n-i)``, computed once from the
    full sample. The statistic is ``T = max(max_k sqrt(n) mean_k / omega_k, 0)``. Resample
    ``b`` gives ``T*_b = max(max_k sqrt(n) (mean*_{b,k} - g(mean_k)) / omega_k, 0)``,
    studentised by the same fixed ``omega_k``. The centring ``g`` is ``max(mean_k, 0)`` for
    ``p_lower``, ``mean_k`` for ``p_upper``, and for the consistent ``p_value`` ``mean_k`` if
    ``mean_k >= -sqrt(omega_k^2 / n * 2 log log n)``, else 0. Each p-value is ``(1 + #{T*_b
    >= T}) / (B + 1)``, and ``p_lower <= p_value <= p_upper``.

    Examples
    --------
    >>> import numpy as np
    >>> x = np.random.default_rng(0).normal(0.0, 0.01, (3, 250))
    >>> res = spa_test(x, n_resamples=200)
    >>> res.p_lower <= res.p_value <= res.p_upper
    True
    """
    n_resamples = _check_count("n_resamples", n_resamples)
    seed = _check_seed(seed)
    data, block = _candidates(excess_matrix, block_length, "spa_test", studentise=True)
    stat, simulated = _spa(data, block, n_resamples, seed, studentise=True)
    observed = max(float(stat.max()), 0.0)
    exceed = np.count_nonzero(np.maximum(simulated.max(axis=2), 0.0) >= observed, axis=1)
    lower, consistent, upper = _p_value(exceed, n_resamples)
    return SpaResult(
        p_value=float(consistent),
        p_lower=float(lower),
        p_upper=float(upper),
        statistic=observed,
        n_resamples=n_resamples,
        block_length=block,
    )


class RomanoWolfResult(NamedTuple):
    """Result of :func:`romano_wolf`.

    Attributes
    ----------
    p_values : pl.Series
        Adjusted p-value of each candidate, in input order. Rejecting every candidate with
        ``p <= alpha`` controls the familywise error rate at ``alpha`` asymptotically.
    statistics : pl.Series
        Studentised mean excess return of each candidate.
    n_resamples : int
        Bootstrap resamples.
    block_length : float
        Mean block length of the stationary bootstrap.
    """

    p_values: pl.Series
    statistics: pl.Series
    n_resamples: int
    block_length: float


def romano_wolf(
    excess_matrix: npt.ArrayLike | list[pl.Series],
    *,
    n_resamples: int = 1000,
    block_length: float | None = None,
    seed: int = 42,
) -> RomanoWolfResult:
    """Which candidates beat the benchmark? Romano-Wolf stepdown adjusted p-values.

    Parameters
    ----------
    excess_matrix : 2-D array-like or list of pl.Series
        One row per candidate, as in :func:`reality_check`.
    n_resamples : int, default 1000
        Bootstrap resamples ``B``.
    block_length : float, optional
        Mean block length of the stationary bootstrap; defaults as in :func:`reality_check`.
    seed : int, default 42
        An int, reduced modulo 2^64. Resample ``b`` draws from a stream seeded with
        ``splitmix64(seed, b)``.

    Returns
    -------
    RomanoWolfResult

    Raises
    ------
    InsufficientDataError
        With fewer than 3 periods, or fewer than 11 for an automatic block length.
    ValueError
        If a candidate's excess returns are constant (no standard error).

    Notes
    -----
    The StepM of Romano & Wolf (2005), studentised, with the adjusted p-values of Romano &
    Wolf (2016). Candidate ``k`` has ``T_k = sqrt(n) mean_k / omega_k`` and resample ``b``
    has ``T*_{b,k} = sqrt(n) (mean*_{b,k} - mean_k) / omega_k``: every candidate centred on
    its sample mean, all studentised by the fixed full-sample ``omega_k`` of
    :func:`spa_test`. With candidates ordered ``T_(1) >= T_(2) >= ...``, step ``j`` compares
    ``T_(j)`` with the maximum over the candidates not yet rejected, ``(j), (j+1), ...``:
    ``p_(j) = max_{i <= j} (1 + #{max_{l >= i} T*_{b,(l)} >= T_(i)}) / (B + 1)``, so the
    adjusted p-values never decrease down the ordering. Rejecting every candidate with ``p
    <= alpha`` controls the familywise error rate at ``alpha`` asymptotically. When the best
    statistic is positive, its adjusted p-value equals the SPA ``p_upper``.

    Examples
    --------
    >>> import numpy as np
    >>> x = np.random.default_rng(0).normal(0.0, 0.01, (3, 250))
    >>> x[0] += 0.004
    >>> romano_wolf(x, n_resamples=200).p_values.to_list()[0] < 0.05
    True
    """
    n_resamples = _check_count("n_resamples", n_resamples)
    seed = _check_seed(seed)
    data, block = _candidates(excess_matrix, block_length, "romano_wolf", studentise=True)
    stat, simulated = _spa(data, block, n_resamples, seed, studentise=True)
    order = np.argsort(-stat, kind="stable")
    # Column j: the maximum over the sorted candidates j, j+1, ... in each resample.
    tail_max = np.maximum.accumulate(simulated[2][:, order[::-1]], axis=1)[:, ::-1]
    exceed = np.count_nonzero(tail_max >= stat[order], axis=0)
    adjusted = np.empty(stat.shape[0])
    adjusted[order] = np.maximum.accumulate(_p_value(exceed, n_resamples))
    return RomanoWolfResult(
        p_values=pl.Series("p_value", adjusted),
        statistics=pl.Series("statistic", stat),
        n_resamples=n_resamples,
        block_length=block,
    )


class MonteCarloResult(NamedTuple):
    """Result of :func:`monte_carlo`. Returns and drawdowns are decimals.

    Attributes
    ----------
    final_returns : pl.Series
        Cumulative return of each path at the horizon.
    max_drawdowns : pl.Series
        Deepest drawdown of each path, zero or negative (-0.3 is a 30% drawdown).
    max_drawdown_durations : pl.Series
        Longest run of periods each path spent below its peak.
    return_to_vol : pl.Series
        Each path's annualised compound return over its annualised volatility, with no
        risk-free rate (0 when the volatility is 0). Not :func:`~nanuquant.sharpe`.
    bands : pl.DataFrame
        ``day`` (0 to horizon; day 0 is the start, all zeros) and one column per
        percentile, e.g. ``p5``, of the cumulative return across paths.
    paths : numpy.ndarray or None
        ``(n_sims, horizon + 1)`` cumulative returns, only with ``return_paths=True``.
    block_length : float
        Block length used (1 for ``"iid"``).
    """

    final_returns: pl.Series
    max_drawdowns: pl.Series
    max_drawdown_durations: pl.Series
    return_to_vol: pl.Series
    bands: pl.DataFrame
    paths: npt.NDArray[np.float64] | None
    block_length: float


def monte_carlo(
    returns: pl.Series,
    *,
    n_sims: int = 10_000,
    horizon: int | None = None,
    method: Method = "stationary",
    block_length: float | None = None,
    seed: int = 42,
    percentiles: tuple[float, ...] = (5, 25, 50, 75, 95),
    periods_per_year: int = 252,
    return_paths: bool = False,
) -> MonteCarloResult:
    """Bootstrap Monte Carlo paths from historical returns.

    Parameters
    ----------
    returns : pl.Series
        Historical per-period returns (decimals). Missing values are dropped.
    n_sims : int, default 10_000
        Paths simulated.
    horizon : int, optional
        Periods per path. Defaults to the number of returns.
    method : {"stationary", "circular", "iid"}, default "stationary"
        Resampling scheme (see the module notes); blocks keep volatility clustering and
        autocorrelation in the paths.
    block_length : float, optional
        Mean (stationary) or fixed (circular) block length. Defaults to
        :func:`optimal_block_length` of the returns.
    seed : int, default 42
        An int, reduced modulo 2^64. Path ``s`` draws from a stream seeded with
        ``splitmix64(seed, s)``.
    percentiles : tuple of float, default (5, 25, 50, 75, 95)
        Columns of ``bands``, in percent within ``[0, 100]``; linear interpolation between
        order statistics.
    periods_per_year : int, default 252
        Annualisation of ``return_to_vol``.
    return_paths : bool, default False
        Also return every path (``n_sims * (horizon + 1)`` floats).

    Returns
    -------
    MonteCarloResult

    Raises
    ------
    EmptySeriesError
        If no returns remain after dropping missing values.
    InsufficientDataError
        With fewer than 11 returns for an automatic block length.
    TypeError
        If ``n_sims``, ``horizon`` or ``seed`` is not an int.
    ValueError
        For an unknown method, a non-positive ``n_sims`` or ``horizon``, or a percentile
        outside ``[0, 100]``.

    Notes
    -----
    A path compounds its returns, ``wealth = cumprod(max(1 + r, 0))``: a return of -100% or
    worse is ruin, and the path stays at a cumulative return of -1 from then on. Its
    drawdown is measured from a running peak that starts at the initial 1.0. Paths are
    simulated in chunks; only the ``(n_sims, horizon + 1)`` matrix of cumulative returns,
    which the bands need, is held in full.

    Examples
    --------
    >>> import polars as pl
    >>> r = pl.Series([0.01, -0.02, 0.015, -0.005, 0.02] * 20)
    >>> monte_carlo(r, n_sims=100).bands.columns
    ['day', 'p5', 'p25', 'p50', 'p75', 'p95']
    """
    x = _check_finite(to_float_series(validate_returns(returns)).to_numpy(), "monte_carlo")
    n = x.shape[0]
    n_sims = _check_count("n_sims", n_sims)
    periods_per_year = _check_count("periods_per_year", periods_per_year)
    horizon = _check_count("horizon", n if horizon is None else horizon)
    seed = _check_seed(seed)
    levels = np.asarray(percentiles, dtype=np.float64)
    if levels.ndim != 1 or not ((levels >= 0) & (levels <= 100)).all():
        raise ValueError(f"percentiles must be within [0, 100], got {percentiles!r}")
    if len({f"{q:g}" for q in percentiles}) != len(percentiles):
        raise ValueError(f"percentiles must be distinct, got {percentiles!r}")
    block = _block_length(x[None], method, block_length, "monte_carlo")

    # The one full-size array: the bands need every path's value on every day.
    paths = np.empty((n_sims, horizon + 1))
    paths[:, 0] = 0.0
    drawdowns = np.empty(n_sims)
    longest = np.zeros(n_sims, dtype=np.int64)
    ratio = np.zeros(n_sims)
    for first, idx in _index_chunks(n_sims, horizon, n, method, block, seed):
        rows = slice(first, first + idx.shape[0])
        r = x[idx]
        del idx
        if horizon > 1:
            vol = r.std(axis=1, ddof=1) * math.sqrt(periods_per_year)
            # A flat path has no volatility; summation residue must not read as some.
            flat = r.max(axis=1) - r.min(axis=1) <= 8 * _EPS * np.abs(r).max(axis=1)
            vol[flat] = 0.0
        else:
            vol = np.zeros(r.shape[0])
        # Wealth multipliers are floored at 0: a loss beyond -100% is ruin, which stays ruin.
        wealth = np.cumprod(np.maximum(np.add(r, 1.0, out=r), 0.0, out=r), axis=1, out=r)
        peak = np.maximum(np.maximum.accumulate(wealth, axis=1), 1.0)
        below = wealth < peak
        run = np.zeros(r.shape[0], dtype=np.int64)
        best = longest[rows]
        for t in range(horizon):
            run = np.where(below[:, t], run + 1, 0)
            np.maximum(best, run, out=best)
        del below
        drawdowns[rows] = np.divide(wealth, peak, out=peak).min(axis=1) - 1.0
        annual = wealth[:, -1] ** (periods_per_year / horizon) - 1.0
        np.divide(annual, vol, out=ratio[rows], where=vol > 0.0)
        np.subtract(wealth, 1.0, out=paths[rows, 1:])

    # Quantiles a block of days at a time, so their working copy stays chunk-sized.
    quantiles = np.empty((levels.shape[0], horizon + 1))
    days = max(1, _CHUNK_ELEMENTS // n_sims)
    for day in range(0, horizon + 1, days):
        span = slice(day, day + days)
        quantiles[:, span] = np.quantile(paths[:, span], levels / 100.0, axis=0)
    bands: dict[str, npt.NDArray[np.float64] | range] = {"day": range(horizon + 1)}
    for q, band in zip(percentiles, quantiles, strict=True):
        bands[f"p{q:g}"] = band

    return MonteCarloResult(
        final_returns=pl.Series("final_return", paths[:, -1]),
        max_drawdowns=pl.Series("max_drawdown", drawdowns),
        max_drawdown_durations=pl.Series("max_drawdown_duration", longest),
        return_to_vol=pl.Series("return_to_vol", ratio),
        bands=pl.DataFrame(bands),
        paths=paths if return_paths else None,
        block_length=block,
    )


class MonteCarloCalibration(NamedTuple):
    """Result of :func:`monte_carlo_calibration`. One entry per walk-forward window.

    Attributes
    ----------
    windows : list of tuple of int
        ``(train_start, train_end, test_start, test_end)`` positions in the series with
        missing values dropped, ends exclusive, as :func:`~nanuquant.walk_forward_windows`.
    realized : pl.Series
        Cumulative return of each test slice, ``prod(max(1 + r, 0)) - 1``.
    simulated_median : pl.Series
        Median simulated final return of each window.
    pit : pl.Series
        Probability integral transform: the mid-rank share of simulated finals below the
        realised return, ``(#{final < realized} + #{final == realized} / 2) / n_sims``.
    block_lengths : pl.Series
        Block length :func:`monte_carlo` used in each window (1 for ``"iid"``).
    coverage_50 : float
        Share of windows whose realised return lies within the simulated p25 to p75.
    coverage_90 : float
        Share of windows whose realised return lies within the simulated p5 to p95.
    mean_pit : float
        Mean of ``pit``.
    ks_statistic : float
        Kolmogorov-Smirnov distance of the ``pit`` values from Uniform(0, 1).
    """

    windows: list[tuple[int, int, int, int]]
    realized: pl.Series
    simulated_median: pl.Series
    pit: pl.Series
    block_lengths: pl.Series
    coverage_50: float
    coverage_90: float
    mean_pit: float
    ks_statistic: float


def monte_carlo_calibration(
    returns: pl.Series,
    *,
    train: int,
    test: int,
    step: int | None = None,
    embargo: int = 0,
    mode: Literal["rolling", "expanding"] = "rolling",
    n_sims: int = 2000,
    method: Method = "stationary",
    block_length: float | None = None,
    seed: int = 42,
) -> MonteCarloCalibration:
    """Check whether :func:`monte_carlo` bands were honest about what followed.

    For each walk-forward window, simulate :func:`monte_carlo` paths on the train slice with
    a horizon of the test length, then place the realised test return among the simulated
    final returns.

    Parameters
    ----------
    returns : pl.Series
        Per-period returns (decimals). Missing values are dropped; windows are positions in
        what remains.
    train, test, step, embargo, mode
        As :func:`~nanuquant.walk_forward_windows`, whose errors pass through.
    n_sims : int, default 2000
        Paths simulated per window.
    method : {"stationary", "circular", "iid"}, default "stationary"
        Resampling scheme of :func:`monte_carlo`.
    block_length : float, optional
        As :func:`monte_carlo`; defaults to :func:`optimal_block_length` of each train slice,
        which needs ``train >= 11``.
    seed : int, default 42
        An int, reduced modulo 2^64. Window ``w`` runs :func:`monte_carlo` with seed
        ``splitmix64(seed, w)``, so windows draw independently.

    Returns
    -------
    MonteCarloCalibration

    Raises
    ------
    EmptySeriesError
        If no returns remain after dropping missing values.
    InsufficientDataError
        If no walk-forward window fits, or a train slice is too short for an automatic
        block length.
    ValueError
        For non-finite returns, or invalid window or :func:`monte_carlo` arguments.

    Notes
    -----
    If the simulation is calibrated, the PIT values are roughly Uniform(0, 1): ``mean_pit``
    near 0.5, ``coverage_50`` near 0.5, ``coverage_90`` near 0.9 and a small
    ``ks_statistic``. A ``mean_pit`` well below 0.5 says the simulation was too optimistic
    for what followed; coverage below nominal says the bands were too narrow (a regime
    change, or a block length too short to carry volatility clustering). Quantiles are
    linear (numpy's default) over the ``n_sims`` finals. No p-value is given: when ``step <
    test`` the test slices overlap, so the PIT values are dependent.

    Examples
    --------
    >>> import polars as pl
    >>> r = pl.Series([0.01, -0.02, 0.015, -0.005, 0.02] * 20)
    >>> res = monte_carlo_calibration(r, train=50, test=10, n_sims=100, method="iid")
    >>> len(res.windows)
    5
    """
    x = _check_finite(
        to_float_series(validate_returns(returns)).to_numpy(), "monte_carlo_calibration"
    )
    seed = _check_seed(seed)
    windows = walk_forward_windows(
        x.shape[0], train=train, test=test, step=step, embargo=embargo, mode=mode
    )
    if not windows:
        raise InsufficientDataError(
            required=train + embargo + test,
            actual=x.shape[0],
            metric="monte_carlo_calibration (no walk-forward window fits)",
        )
    m = len(windows)
    realized, median, pit, blocks = np.empty(m), np.empty(m), np.empty(m), np.empty(m)
    in50, in90 = np.empty(m, dtype=bool), np.empty(m, dtype=bool)
    for w, (a, b, c, d) in enumerate(windows):
        sim = monte_carlo(
            pl.Series(x[a:b]),
            n_sims=n_sims,
            horizon=d - c,
            method=method,
            block_length=block_length,
            seed=splitmix64(seed, w),
            percentiles=(50,),
        )
        # A plain left-to-right product, so the TypeScript port gets the same double.
        wealth = 1.0
        for r in x[c:d].tolist():
            wealth *= max(1.0 + r, 0.0)
        realized[w] = actual = wealth - 1.0
        finals = sim.final_returns.to_numpy()
        below = np.count_nonzero(finals < actual)
        pit[w] = (below + 0.5 * np.count_nonzero(finals == actual)) / finals.shape[0]
        q5, q25, median[w], q75, q95 = np.quantile(finals, [0.05, 0.25, 0.5, 0.75, 0.95])
        in50[w] = q25 <= actual <= q75
        in90[w] = q5 <= actual <= q95
        blocks[w] = sim.block_length
    u = np.sort(pit)
    i = np.arange(1, m + 1)
    ks = float(max((i / m - u).max(), (u - (i - 1) / m).max()))
    return MonteCarloCalibration(
        windows=windows,
        realized=pl.Series("realized", realized),
        simulated_median=pl.Series("simulated_median", median),
        pit=pl.Series("pit", pit),
        block_lengths=pl.Series("block_lengths", blocks),
        coverage_50=float(in50.mean()),
        coverage_90=float(in90.mean()),
        mean_pit=float(pit.mean()),
        ks_statistic=ks,
    )
