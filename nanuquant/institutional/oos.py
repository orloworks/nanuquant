"""Out-of-sample evaluation: iota degradation score, walk-forward splits and their aggregates.

``iota`` measures how many in-sample spreads an out-of-sample metric sits from the
in-sample median, shrunk for short out-of-sample periods. The split helpers produce
index windows for walk-forward and purged k-fold validation (López de Prado 2018),
and the aggregates summarise per-window results.
"""

from __future__ import annotations

import math
from typing import Literal

import numpy as np
import numpy.typing as npt
import polars as pl
from scipy.special import ndtri

from nanuquant.core.distribution import _ols

IOTA_MIN_VALUES = 10
IOTA_REFERENCE_DAYS = 252
_IOTA_EPS = 1e-6


def _as_array(values: npt.ArrayLike | pl.Series) -> npt.NDArray[np.float64]:
    """Float64 numpy copy of ``values``, nulls as NaN."""
    if isinstance(values, pl.Series):
        values = values.cast(pl.Float64).fill_null(float("nan")).to_numpy()
    return np.array(values, dtype=np.float64).ravel()


def _finite(values: npt.ArrayLike | pl.Series) -> npt.NDArray[np.float64]:
    v = _as_array(values)
    return v[np.isfinite(v)]


def _iota_weight(n_oos: int) -> float:
    if n_oos < 0:
        raise ValueError("n_oos must be >= 0")
    return min(1.0, math.sqrt(n_oos / IOTA_REFERENCE_DAYS))


def detect_distribution(values: npt.ArrayLike | pl.Series) -> dict[str, object]:
    """Shape of an in-sample metric distribution and the iota method it calls for.

    Parameters
    ----------
    values : array-like or pl.Series
        In-sample metric values; non-finite entries are dropped.

    Returns
    -------
    dict
        ``skew`` (sample, bias-corrected), ``excess_kurtosis`` (sample, bias-corrected),
        ``is_skewed`` (``|skew| > 1``), ``fat_tails`` (``excess_kurtosis > 3``) and
        ``method``: ``"robust"`` when either flag is set, otherwise ``"standard"``.

    Notes
    -----
    With fewer than 10 finite values the shape cannot be judged: skew and kurtosis are
    NaN, both flags False and the method ``"standard"``. Values with no spread give NaN
    moments and the ``"standard"`` method.

    Examples
    --------
    >>> detect_distribution([0.1, 0.2, 0.15, 0.3, 0.12, 0.18, 0.22, 0.25, 0.11, 0.19])["method"]
    'standard'
    """
    x = _finite(values)
    n = x.shape[0]
    skew = kurt = float("nan")
    if n >= IOTA_MIN_VALUES:
        d = x - x.mean()
        sd = math.sqrt(float(d @ d) / (n - 1))
        if sd > 0:
            z = d / sd
            skew = n / ((n - 1.0) * (n - 2.0)) * float(np.sum(z**3))
            kurt = n * (n + 1.0) / ((n - 1.0) * (n - 2.0) * (n - 3.0)) * float(
                np.sum(z**4)
            ) - 3.0 * (n - 1.0) ** 2 / ((n - 2.0) * (n - 3.0))
    is_skewed = abs(skew) > 1.0
    fat_tails = kurt > 3.0
    return {
        "skew": skew,
        "excess_kurtosis": kurt,
        "is_skewed": is_skewed,
        "fat_tails": fat_tails,
        "method": "robust" if is_skewed or fat_tails else "standard",
    }


def iota(
    is_values: npt.ArrayLike | pl.Series,
    oos_value: float,
    n_oos: int,
    *,
    method: Literal["auto", "standard", "robust", "percentile"] = "auto",
    lower_is_better: bool = False,
) -> float:
    """Out-of-sample degradation: in-sample spreads between the OOS metric and the IS median.

    Parameters
    ----------
    is_values : array-like or pl.Series
        The metric over in-sample windows (one value per window). Non-finite values are
        dropped.
    oos_value : float
        The same metric over the out-of-sample period.
    n_oos : int
        Out-of-sample length in trading days. The score is scaled by
        ``w = min(1, sqrt(n_oos / 252))``, so short OOS periods count for less.
    method : {"auto", "standard", "robust", "percentile"}, default "auto"
        ``"standard"``: ``w * (oos - median) / std`` (ddof=1).
        ``"robust"``: ``w * (oos - median) / ((q75 - q25) / 1.35)``, linear percentiles.
        ``"percentile"``: ``w * Phi^-1(p)`` with ``p = (below + 0.5 * equal) / n`` the
        OOS value's percentile rank; ``p`` of 0 or 1 gives ``z = -10`` or ``+10``.
        ``"auto"`` picks standard or robust through :func:`detect_distribution`.
    lower_is_better : bool, default False
        Negate the score, for metrics such as drawdown where smaller is better.

    Returns
    -------
    float
        Positive when OOS beat the in-sample typical value. NaN when fewer than 2 finite
        in-sample values remain (10 for ``"auto"``), when their spread is below 1e-6, or
        when ``oos_value`` is NaN. An infinite ``oos_value`` scores ``±2`` (no weight) on
        the side it lies, negated when lower is better.

    Raises
    ------
    ValueError
        If ``method`` is unknown or ``n_oos`` is negative.

    Examples
    --------
    >>> round(iota([1.0, 2.0, 3.0, 4.0, 5.0], 4.0, 252, method="standard"), 6)
    0.632456
    """
    if method not in ("auto", "standard", "robust", "percentile"):
        raise ValueError(f"unknown method {method!r}")
    w = _iota_weight(n_oos)
    x = _finite(is_values)
    n = x.shape[0]
    if method == "auto":
        if n < IOTA_MIN_VALUES:
            return float("nan")
        method = detect_distribution(x)["method"]  # type: ignore[assignment]
    if n < 2 or math.isnan(oos_value):
        return float("nan")
    sign = -1.0 if lower_is_better else 1.0
    if math.isinf(oos_value):
        return sign * math.copysign(2.0, oos_value)
    if method == "percentile":
        below = int(np.count_nonzero(x < oos_value))
        equal = int(np.count_nonzero(x == oos_value))
        p = (below + 0.5 * equal) / n
        z = -10.0 if p <= 0 else 10.0 if p >= 1 else float(ndtri(p))
        return sign * w * z
    if method == "robust":
        q25, q75 = np.percentile(x, [25.0, 75.0])
        scale = float(q75 - q25) / 1.35
    else:
        scale = float(x.std(ddof=1))
    if scale < _IOTA_EPS:
        return float("nan")
    return sign * w * (oos_value - float(np.median(x))) / scale


def persistence_rating(iota_value: float) -> int:
    """``100 * exp(iota / 2)`` rounded half up and clamped to [1, 500]; 100 when not finite.

    Examples
    --------
    >>> persistence_rating(0.0), persistence_rating(-2.0), persistence_rating(float("nan"))
    (100, 37, 100)
    """
    if not math.isfinite(iota_value):
        return 100
    rating = 100.0 * math.exp(min(0.5 * iota_value, 10.0))  # exp(10) is past the clamp
    return max(1, math.floor(min(rating, 500.0) + 0.5))


def iota_confidence_interval(
    iota_value: float, n_oos: int, effective_n: int, z: float = 1.96
) -> tuple[float, float]:
    """Interval around an iota score from the OOS draw, the median and the spread estimates.

    Parameters
    ----------
    iota_value : float
        The point estimate from :func:`iota`.
    n_oos : int
        Out-of-sample length in trading days (for the weight ``w``).
    effective_n : int
        Independent in-sample observations behind the score; overlapping windows count
        as fewer. Floored at 2.
    z : float, default 1.96
        Normal quantile for the interval width.

    Returns
    -------
    tuple of float
        ``(iota - z*se, iota + z*se)`` with
        ``se = w * sqrt(1 + (1.25/sqrt(n))^2 + (iota/w)^2 / (2(n-1)))``. NaN pair when
        ``iota_value`` is not finite or ``n_oos`` is 0.

    Examples
    --------
    >>> lo, hi = iota_confidence_interval(0.0, 252, 4)
    >>> round(hi, 6)
    2.311325
    """
    w = _iota_weight(n_oos)
    if not math.isfinite(iota_value) or w == 0:
        return (float("nan"), float("nan"))
    n = max(2, effective_n)
    se = w * math.sqrt(1.0 + (1.25 / math.sqrt(n)) ** 2 + (iota_value / w) ** 2 / (2.0 * (n - 1)))
    return (iota_value - z * se, iota_value + z * se)


def _check_count(value: int, name: str, minimum: int) -> None:
    if isinstance(value, bool) or not isinstance(value, int | np.integer) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")


def walk_forward_windows(
    n: int,
    *,
    train: int,
    test: int,
    step: int | None = None,
    embargo: int = 0,
    mode: Literal["rolling", "expanding"] = "rolling",
) -> list[tuple[int, int, int, int]]:
    """Walk-forward ``(train_start, train_end, test_start, test_end)`` index windows.

    Ends are exclusive. Each test block starts ``embargo`` periods after its train block
    ends, and windows advance by ``step`` until the next test block would pass ``n``.

    Parameters
    ----------
    n : int
        Series length.
    train : int
        Train length (``"rolling"``) or initial train length (``"expanding"``).
    test : int
        Test length.
    step : int, optional
        Advance between windows; defaults to ``test`` (back-to-back test blocks).
    embargo : int, default 0
        Periods skipped between train and test.
    mode : {"rolling", "expanding"}, default "rolling"
        ``"rolling"`` slides a fixed train window; ``"expanding"`` anchors train at 0.

    Returns
    -------
    list of tuple of int
        Empty when even one window does not fit.

    Raises
    ------
    ValueError
        If ``n`` or ``embargo`` is negative, ``train``/``test``/``step`` is not a positive
        integer, or ``mode`` is unknown.

    Examples
    --------
    >>> walk_forward_windows(10, train=4, test=2)
    [(0, 4, 4, 6), (2, 6, 6, 8), (4, 8, 8, 10)]
    """
    step = test if step is None else step
    _check_count(n, "n", 0)
    _check_count(train, "train", 1)
    _check_count(test, "test", 1)
    _check_count(step, "step", 1)
    _check_count(embargo, "embargo", 0)
    if mode not in ("rolling", "expanding"):
        raise ValueError(f"unknown mode {mode!r}")
    out = []
    train_end = train
    while train_end + embargo + test <= n:
        start = train_end - train if mode == "rolling" else 0
        test_start = train_end + embargo
        out.append((start, train_end, test_start, test_start + test))
        train_end += step
    return out


def purged_kfold(
    n: int, n_splits: int, *, embargo: int = 0
) -> list[tuple[npt.NDArray[np.int64], npt.NDArray[np.int64]]]:
    """Contiguous k-fold splits with ``embargo`` periods purged on both sides of each test block.

    Fold ``f`` tests ``[floor(f*n/k), floor((f+1)*n/k))``, so the remainder spreads over the
    folds. Train is every other index except ``embargo`` periods just before and just after
    the test block. Lopez de Prado purges before the test block by label horizon and
    embargoes after it; one symmetric gap covers both and is the more conservative choice.
    A fold with an empty test or an empty train is skipped, so a large embargo on a
    short series can return fewer than ``n_splits`` folds, or none.

    Parameters
    ----------
    n : int
        Series length.
    n_splits : int
        Number of folds, at least 2.
    embargo : int, default 0
        Periods purged on each side of the test block.

    Returns
    -------
    list of tuple of ndarray
        ``(train_idx, test_idx)`` per fold, both sorted int64 index arrays.

    Raises
    ------
    ValueError
        If ``n`` or ``embargo`` is negative or ``n_splits`` is below 2.

    Examples
    --------
    >>> [(tr.tolist(), te.tolist()) for tr, te in purged_kfold(6, 3, embargo=1)][1]
    ([0, 5], [2, 3])
    """
    _check_count(n, "n", 0)
    _check_count(n_splits, "n_splits", 2)
    _check_count(embargo, "embargo", 0)
    out = []
    for f in range(n_splits):
        test_start, test_end = f * n // n_splits, (f + 1) * n // n_splits
        if test_end <= test_start:
            continue
        train_idx = np.concatenate(
            [
                np.arange(0, max(test_start - embargo, 0), dtype=np.int64),
                np.arange(min(test_end + embargo, n), n, dtype=np.int64),
            ]
        )
        if train_idx.shape[0] > 0:
            out.append((train_idx, np.arange(test_start, test_end, dtype=np.int64)))
    return out


def _pct(sorted_finite: npt.NDArray[np.float64], q: float) -> float:
    return float(np.percentile(sorted_finite, q)) if sorted_finite.shape[0] else float("nan")


def oos_aggregate(
    window_sharpes: npt.ArrayLike | pl.Series,
    window_returns: npt.ArrayLike | pl.Series | None = None,
    window_max_dd: npt.ArrayLike | pl.Series | None = None,
) -> dict[str, float]:
    """Summarise per-window out-of-sample results.

    Parameters
    ----------
    window_sharpes : array-like or pl.Series
        Sharpe ratio of each OOS window; NaN marks a window with no defined Sharpe.
    window_returns : array-like or pl.Series, optional
        Total return of each window.
    window_max_dd : array-like or pl.Series, optional
        Max drawdown of each window, in whatever sign convention the caller uses.

    Returns
    -------
    dict
        ``sharpe_p10``, ``sharpe_p50``, ``sharpe_p90``, ``sharpe_iqr`` (linear percentiles
        over the finite Sharpes), ``sharpe_stripped`` (median after dropping the single
        best window; the lone value when only one is finite), ``consistency`` (share of
        all windows with Sharpe > 0, NaN windows counted as not positive),
        ``return_p10``, ``return_p50`` and ``max_dd_p90`` (over the finite values given,
        NaN when not given).

    Examples
    --------
    >>> oos_aggregate([1.0, 2.0, -1.0, 3.0])["sharpe_stripped"]
    1.0
    """
    s = _as_array(window_sharpes)
    fs = np.sort(s[np.isfinite(s)])
    stripped = (
        float(np.median(fs[:-1])) if fs.shape[0] > 1 else float(fs[0]) if fs.shape[0] else math.nan
    )
    rets = np.sort(_finite(window_returns)) if window_returns is not None else np.empty(0)
    dds = np.sort(_finite(window_max_dd)) if window_max_dd is not None else np.empty(0)
    return {
        "sharpe_p10": _pct(fs, 10.0),
        "sharpe_p50": _pct(fs, 50.0),
        "sharpe_p90": _pct(fs, 90.0),
        "sharpe_iqr": _pct(fs, 75.0) - _pct(fs, 25.0),
        "sharpe_stripped": stripped,
        "consistency": float(np.count_nonzero(s > 0)) / s.shape[0] if s.shape[0] else math.nan,
        "return_p10": _pct(rets, 10.0),
        "return_p50": _pct(rets, 50.0),
        "max_dd_p90": _pct(dds, 90.0),
    }


def walk_forward_decay(
    train_metric: npt.ArrayLike | pl.Series, test_metric: npt.ArrayLike | pl.Series
) -> dict[str, float]:
    """How a metric decays from train to test across walk-forward windows.

    Parameters
    ----------
    train_metric, test_metric : array-like or pl.Series
        The metric on each window's train and test period, index-aligned.

    Returns
    -------
    dict
        ``mean_decay``, ``median_decay`` and ``pct_negative`` (fraction in [0, 1]) over the
        finite decays ``test - train``; ``slope`` and ``r_squared`` of the OLS fit of test
        on train over the windows where both are finite. The fit needs 3 such windows and
        some spread in train, otherwise both are NaN.

    Raises
    ------
    ValueError
        If the two inputs differ in length.

    Examples
    --------
    >>> walk_forward_decay([1.0, 2.0, 3.0], [0.5, 1.5, 2.0])["mean_decay"]
    -0.6666666666666666
    """
    train = _as_array(train_metric)
    test = _as_array(test_metric)
    if train.shape[0] != test.shape[0]:
        raise ValueError(
            f"train_metric and test_metric differ in length ({train.shape[0]} vs {test.shape[0]})"
        )
    decay = test - train
    decay = decay[np.isfinite(decay)]
    pairs = np.isfinite(train) & np.isfinite(test)
    fit = _ols(train[pairs], test[pairs])
    enough = int(pairs.sum()) >= 3 and math.isfinite(fit.slope)
    has = decay.shape[0] > 0
    return {
        "mean_decay": float(decay.mean()) if has else math.nan,
        "median_decay": float(np.median(decay)) if has else math.nan,
        "pct_negative": float(np.count_nonzero(decay < 0)) / decay.shape[0] if has else math.nan,
        "slope": fit.slope if enough else math.nan,
        "r_squared": fit.r_squared if enough else math.nan,
    }
