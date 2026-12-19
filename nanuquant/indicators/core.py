"""Indicator implementations.

Each public function builds a Polars expression from a price expression. ``_apply``
lets the same builder run on a ``pl.Series`` (eager) or a ``pl.Expr`` (lazy,
any number of columns).
"""

from __future__ import annotations

import math
import numbers
from collections.abc import Callable
from typing import Literal, TypeVar

import numpy as np
import numpy.typing as npt
import polars as pl
from numpy.lib.stride_tricks import sliding_window_view

PriceInput = TypeVar("PriceInput", pl.Series, pl.Expr)

# Floats per block of windows in max_drawdown (~2 MB per temporary), so memory stays
# bounded whatever the series length or period.
_MDD_BLOCK_FLOATS = 1 << 18


def _apply(prices: PriceInput, build: Callable[[pl.Expr], pl.Expr]) -> PriceInput:
    """Run ``build`` on a cleaned price expression, eagerly for a Series.

    NaN in the output (e.g. 0/0 from a zero price) is normalised to null, so every
    indicator reports a missing value one way.
    """
    if isinstance(prices, pl.Series):
        frame = pl.DataFrame({"_x": _require_numeric(prices)})
        out = build(_clean(pl.col("_x"))).fill_nan(None)
        return frame.select(out).to_series().alias(prices.name)
    if isinstance(prices, pl.Expr):
        return build(_clean(prices)).fill_nan(None)
    raise TypeError(f"prices must be a polars Series or Expr, got {type(prices).__name__}")


def _require_numeric(s: pl.Series) -> pl.Series:
    """Prices as Float64; non-numeric input raises (a Date column would otherwise be
    averaged as days-since-epoch)."""
    if not (s.dtype.is_numeric() or s.dtype == pl.Null):
        raise TypeError(f"prices must be numeric, got {s.dtype} for {s.name!r}")
    return s.cast(pl.Float64)


def _clean(x: pl.Expr) -> pl.Expr:
    """Float prices with NaN and non-positive values normalised to null.

    A price must be positive: a zero or negative print is bad data, and as a
    divisor it would turn into an infinite return that tops any ranking, so it is
    treated as missing like NaN.

    The type is checked when the expression runs (an expression doesn't know its
    column's dtype until then). That needs a Python callback, which keeps a lazy
    plan using an indicator from being JSON-serialized; silently averaging a Date
    column as days-since-epoch would be worse.
    """
    checked = x.map_batches(
        _require_numeric, return_dtype=pl.Float64, is_elementwise=True
    ).fill_nan(None)
    # (fill_nan first: Polars orders NaN above every number, so NaN > 0 is true.)
    return pl.when(checked > 0).then(checked)


def _check_period(period: int, name: str = "period") -> int:
    """Validate a positive integer (numpy integers included) and return it as ``int``."""
    if isinstance(period, bool) or not isinstance(period, numbers.Integral) or period < 1:
        raise ValueError(f"{name} must be a positive integer, got {period!r}")
    return int(period)


def _scale(percent: bool) -> float:
    return 100.0 if percent else 1.0


def _simple_returns(x: pl.Expr) -> pl.Expr:
    """One-period simple returns; null wherever either price is missing (no padding)."""
    return x / x.shift(1) - 1.0


Kernel = Callable[[npt.NDArray[np.float64]], npt.NDArray[np.float64]]


def _on_present(kernel: Kernel) -> Callable[[pl.Expr], pl.Expr]:
    """Run a numpy kernel over the present prices only and put the result back in place.

    A missing price is skipped as if its row were removed, and its output is null.
    """

    def run(s: pl.Series) -> pl.Series:
        arr: npt.NDArray[np.float64] = s.to_numpy()  # Float64 from _clean; null -> NaN
        out = np.full(arr.shape[0], np.nan)
        keep = ~np.isnan(arr)
        out[keep] = kernel(arr[keep])
        return pl.Series(s.name, out, dtype=pl.Float64)

    return lambda x: x.map_batches(run, return_dtype=pl.Float64)


def _ema_sma_seeded(v: npt.NDArray[np.float64], period: int) -> npt.NDArray[np.float64]:
    """Full-history EMA seeded with the mean of the first ``period`` values; NaN before."""
    out = np.full(v.shape[0], np.nan)
    if v.shape[0] < period:
        return out
    alpha = 2.0 / (period + 1.0)
    vals = v.tolist()
    # cumsum adds left to right (Python 3.12+ sum() compensates, np.sum pairs).
    prev = float(np.cumsum(v[:period])[-1]) / period
    out[period - 1] = prev
    for t in range(period, len(vals)):
        prev = alpha * vals[t] + (1.0 - alpha) * prev
        out[t] = prev
    return out


def _rsi_sma_seeded(v: npt.NDArray[np.float64], period: int) -> npt.NDArray[np.float64]:
    """Wilder RSI seeded with the mean gain and loss of the first ``period`` changes."""
    out = np.full(v.shape[0], np.nan)
    if v.shape[0] <= period:
        return out
    changes = np.diff(v).tolist()
    avg_gain = avg_loss = 0.0
    for c in changes[:period]:  # a plain loop, so the seed sums in order
        if c > 0:
            avg_gain += c
        else:
            avg_loss -= c
    avg_gain /= period
    avg_loss /= period
    out[period] = 100.0 if avg_loss == 0 else 100.0 - 100.0 / (1.0 + avg_gain / avg_loss)
    for i in range(period, len(changes)):
        c = changes[i]
        avg_gain = (avg_gain * (period - 1) + (c if c > 0 else 0.0)) / period
        avg_loss = (avg_loss * (period - 1) + (-c if c < 0 else 0.0)) / period
        out[i + 1] = 100.0 if avg_loss == 0 else 100.0 - 100.0 / (1.0 + avg_gain / avg_loss)
    return out


def _named(out: PriceInput, suffix: str) -> PriceInput:
    """Suffix the output name, so several outputs of one indicator can share a frame."""
    if isinstance(out, pl.Series):
        return out.alias(f"{out.name}_{suffix}")
    return out.name.suffix(f"_{suffix}")


def current_price(prices: PriceInput) -> PriceInput:
    """Price itself, with NaN normalised to null.

    Parameters
    ----------
    prices : pl.Series or pl.Expr
        Price series.

    Returns
    -------
    pl.Series or pl.Expr
        Same kind as the input.
    """
    return _apply(prices, lambda x: x)


def sma(prices: PriceInput, period: int) -> PriceInput:
    """Simple moving average of price over ``period`` observations.

    Parameters
    ----------
    prices : pl.Series or pl.Expr
        Price series.
    period : int
        Window length. The first ``period - 1`` values are null.

    Returns
    -------
    pl.Series or pl.Expr
        Same kind as the input.
    """
    period = _check_period(period)
    return _apply(prices, lambda x: x.rolling_mean(window_size=period, min_samples=period))


def ema(
    prices: PriceInput,
    period: int,
    *,
    adjust: bool = False,
    seed: Literal["first", "sma"] = "first",
) -> PriceInput:
    """Exponential moving average with ``alpha = 2 / (period + 1)``.

    Parameters
    ----------
    prices : pl.Series or pl.Expr
        Price series.
    period : int
        Span. Output is null until ``period`` prices have been seen.
    adjust : bool, default False
        False is the recursive form seeded from the first price,
        ``y_t = (1 - alpha) * y_{t-1} + alpha * x_t``, over the full history (the
        usual trading-platform convention). True uses the finite-history weighted form.
        It cannot be combined with ``seed="sma"``.
    seed : {"first", "sma"}, default "first"
        Where the recursion starts. ``"first"`` is the form above. ``"sma"`` starts at
        the simple average of the first ``period`` prices, placed at the ``period``-th
        price (the TA-Lib convention); a missing price is skipped, as if the row were
        removed.

    Returns
    -------
    pl.Series or pl.Expr
        Same kind as the input.
    """
    period = _check_period(period)
    if seed not in ("first", "sma"):
        raise ValueError(f"unsupported EMA seed {seed!r}; use 'first' or 'sma'")
    if seed == "sma":
        if adjust:
            raise ValueError("seed='sma' is the recursive form; it cannot be used with adjust=True")
        return _apply(prices, _on_present(lambda v: _ema_sma_seeded(v, period)))
    return _apply(
        prices,
        lambda x: x.ewm_mean(span=period, adjust=adjust, min_samples=period, ignore_nulls=False),
    )


def rsi(
    prices: PriceInput,
    period: int,
    *,
    method: Literal["wilder"] = "wilder",
    seed: Literal["zero", "first_change", "sma"] = "zero",
) -> PriceInput:
    """Relative Strength Index, 0 to 100.

    Parameters
    ----------
    prices : pl.Series or pl.Expr
        Price series.
    period : int
        Smoothing length; Wilder smoothing uses ``alpha = 1 / period``.
    method : {"wilder"}, default "wilder"
        Gains and losses are smoothed recursively with ``adjust=False``. After a
        missing price the change is taken from the last valid price and the missing
        row is skipped, so a gap has the same effect as removing that row. There is
        no warm-up cut, so early values are defined but unsettled; callers needing a
        settled value should discard roughly ``3 * period`` observations.
    seed : {"zero", "first_change", "sma"}, default "zero"
        Where the smoothing starts. ``"zero"`` starts at the first price, counting
        its (undefined) change as zero. ``"first_change"`` starts at the second
        price, seeded with the first real change; RSI at the first price is null.
        This is the pandas-ta convention. The two converge as
        the seed decays, but differ for roughly ``3 * period`` observations, which
        can be most of a short history at long periods. ``"sma"`` seeds both
        averages with the simple mean of the first ``period`` changes, then smooths
        with ``avg = (avg * (period - 1) + x) / period``. The first RSI is at the
        seed, price ``period`` (Wilder 1978, as TA-Lib), and it is 100 whenever the
        average loss is 0, a flat series included. A missing price is skipped, as if
        the row were removed.

    Returns
    -------
    pl.Series or pl.Expr
        Same kind as the input. Null where the price is missing or where both average
        gain and loss are zero (e.g. before the first price); 100 where only the
        average loss is zero.
    """
    period = _check_period(period)
    if method != "wilder":
        raise ValueError(f"unsupported RSI method {method!r}; only 'wilder' is implemented")
    if seed not in ("zero", "first_change", "sma"):
        raise ValueError(f"unsupported RSI seed {seed!r}; use 'zero', 'first_change' or 'sma'")
    if seed == "sma":
        return _apply(prices, _on_present(lambda v: _rsi_sma_seeded(v, period)))
    alpha = 1.0 / period

    def build(x: pl.Expr) -> pl.Expr:
        # The change from the last valid price, so the move across a gap is measured
        # rather than lost. The first observation has no change: it counts as zero
        # (seed="zero") or is skipped (seed="first_change").
        delta = x - x.forward_fill().shift(1)
        observed = x.is_not_null()
        if seed == "first_change":
            observed = observed & delta.is_not_null()
        gain = pl.when(observed).then(pl.when(delta > 0).then(delta).otherwise(0.0))
        loss = pl.when(observed).then(pl.when(delta < 0).then(-delta).otherwise(0.0))
        # A missing price is skipped in the smoothing, not counted as a flat day, so
        # RSI on a series with gaps equals RSI on the series with the gaps removed.
        avg_gain = gain.ewm_mean(alpha=alpha, adjust=False, min_samples=1, ignore_nulls=True)
        avg_loss = loss.ewm_mean(alpha=alpha, adjust=False, min_samples=1, ignore_nulls=True)
        rs = avg_gain / avg_loss
        # 100 - 100 / (1 + rs), written expression-first so the output keeps the
        # input column's name (a literal on the left would rename it "literal").
        value = (rs + 1.0).pow(-1.0) * -100.0 + 100.0
        return pl.when(observed).then(value)

    return _apply(prices, build)


def cumulative_return(prices: PriceInput, period: int, *, percent: bool = False) -> PriceInput:
    """Return over the last ``period`` observations: ``x_t / x_{t-period} - 1``.

    Parameters
    ----------
    prices : pl.Series or pl.Expr
        Price series.
    period : int
        Lookback in observations.
    percent : bool, default False
        If True, express in percent (x100).

    Returns
    -------
    pl.Series or pl.Expr
        Same kind as the input.
    """
    period = _check_period(period)
    scale = _scale(percent)
    return _apply(prices, lambda x: (x / x.shift(period) - 1.0) * scale)


def _worst_drawdowns(s: pl.Series, period: int) -> pl.Series:
    """Worst peak-to-trough decline inside each trailing window, as a positive fraction."""
    arr: npt.NDArray[np.float64] = s.to_numpy()  # Float64 from _clean; null -> NaN
    out = np.full(arr.shape[0], np.nan)
    if arr.shape[0] >= period:
        windows = sliding_window_view(arr, period)
        rows = max(1, _MDD_BLOCK_FLOATS // period)
        for start in range(0, windows.shape[0], rows):
            w = windows[start : start + rows]
            peaks = np.maximum.accumulate(w, axis=1)
            with np.errstate(divide="ignore", invalid="ignore"):
                dd = (peaks - w) / peaks
            # A zero peak gives 0/0; skip those points rather than poison the window.
            worst = np.where(np.isnan(dd), -np.inf, dd).max(axis=1)
            worst[np.isneginf(worst) | np.isnan(w).any(axis=1)] = np.nan
            first = start + period - 1
            out[first : first + w.shape[0]] = worst
    return pl.Series(s.name, out, dtype=pl.Float64)


def max_drawdown(prices: PriceInput, period: int, *, percent: bool = False) -> PriceInput:
    """Worst peak-to-trough decline anywhere inside the trailing ``period`` window.

    The peak is the running maximum *within the window*, so a spike and subsequent
    drop mid-window counts even if the price has since recovered (the usual
    platform definition). For distance from the peak to *today*, use :func:`current_drawdown`.

    Parameters
    ----------
    prices : pl.Series or pl.Expr
        Price series.
    period : int
        Window length. Any missing price in the window makes the result null.
    percent : bool, default False
        If True, express in percent (x100).

    Returns
    -------
    pl.Series or pl.Expr
        Same kind as the input. A positive magnitude: 0.2 means a 20% decline.
    """
    period = _check_period(period)
    scale = _scale(percent)
    return _apply(
        prices,
        lambda x: (
            x.map_batches(lambda s: _worst_drawdowns(s, period), return_dtype=pl.Float64) * scale
        ),
    )


def _window_r_squared(s: pl.Series, period: int) -> pl.Series:
    """R^2 of each trailing window against its index (squared Pearson correlation)."""
    arr: npt.NDArray[np.float64] = s.to_numpy()  # Float64 from _clean; null -> NaN
    out = np.full(arr.shape[0], np.nan)
    if arr.shape[0] >= period:
        windows = sliding_window_view(arr, period)
        xc = np.arange(period) - (period - 1) / 2.0
        sxx = float(xc @ xc)
        rows = max(1, _MDD_BLOCK_FLOATS // period)
        for start in range(0, windows.shape[0], rows):
            w = windows[start : start + rows]
            yc = w - w.mean(axis=1, keepdims=True)
            syy = (yc * yc).sum(axis=1)
            sxy = yc @ xc
            with np.errstate(divide="ignore", invalid="ignore"):
                r2 = sxy * sxy / (sxx * syy)
            # Exact flatness: w.mean() leaves residue, so syy of a constant 0.1 window is ~1e-33.
            r2[~(syy > 0) | (w.max(axis=1) == w.min(axis=1))] = np.nan  # flat or missing
            first = start + period - 1
            out[first : first + w.shape[0]] = r2
    return pl.Series(s.name, out, dtype=pl.Float64)


def trend_clarity(prices: PriceInput, period: int) -> PriceInput:
    """How cleanly price trends over the trailing window: R^2 of a straight-line fit.

    ``corr(p_{t-period+1..t}, [0, 1, ..., period-1])^2``, in [0, 1]. 1 means the prices
    lie on a straight line (up or down); near 0 means no linear trend.

    Parameters
    ----------
    prices : pl.Series or pl.Expr
        Price series.
    period : int
        Window length, at least 3. Any missing price in the window makes the result
        null, and so does a flat window (zero variance).

    Returns
    -------
    pl.Series or pl.Expr
        Same kind as the input.
    """
    period = _check_period(period)
    if period < 3:
        raise ValueError(f"period must be at least 3, got {period}")
    return _apply(
        prices,
        lambda x: x.map_batches(lambda s: _window_r_squared(s, period), return_dtype=pl.Float64),
    )


def current_drawdown(
    prices: PriceInput, period: int | None = None, *, percent: bool = False
) -> PriceInput:
    """Decline from the peak to the current price.

    Parameters
    ----------
    prices : pl.Series or pl.Expr
        Price series.
    period : int or None, default None
        None measures from the all-time running peak. An integer measures from the
        maximum of the trailing ``period`` window (null until the window is full).
    percent : bool, default False
        If True, express in percent (x100).

    Returns
    -------
    pl.Series or pl.Expr
        Same kind as the input. A positive magnitude: 0.1 means 10% below the peak.
    """
    if period is not None:
        period = _check_period(period)
    scale = _scale(percent)

    def build(x: pl.Expr) -> pl.Expr:
        if period is None:
            peak = x.cum_max()
        else:
            peak = x.rolling_max(window_size=period, min_samples=period)
        return (peak - x) / peak * scale

    return _apply(prices, build)


def std_dev_return(
    prices: PriceInput,
    period: int,
    *,
    percent: bool = False,
    annualize: bool = False,
    periods_per_year: int = 252,
) -> PriceInput:
    """Sample standard deviation (ddof=1) of one-period returns over ``period`` returns.

    Parameters
    ----------
    prices : pl.Series or pl.Expr
        Price series.
    period : int
        Number of returns in the window (``period + 1`` prices).
    percent : bool, default False
        If True, express in percent (x100).
    annualize : bool, default False
        If True, multiply by ``sqrt(periods_per_year)``. Platforms usually quote it
        daily (not annualized).
    periods_per_year : int, default 252
        Used only when ``annualize`` is True.

    Returns
    -------
    pl.Series or pl.Expr
        Same kind as the input.
    """
    period = _check_period(period)
    periods_per_year = _check_period(periods_per_year, "periods_per_year")
    factor = _scale(percent) * (math.sqrt(periods_per_year) if annualize else 1.0)

    def build(x: pl.Expr) -> pl.Expr:
        r = _simple_returns(x)
        std = r.rolling_std(window_size=period, min_samples=period)
        # Polars' streaming variance leaves ~1e-10 residue on a constant window; a flat
        # window's dispersion is exactly zero, and threshold rules can depend on that.
        flat = r.rolling_min(window_size=period) == r.rolling_max(window_size=period)
        return std * (~flat).cast(pl.Float64) * factor

    return _apply(prices, build)


def moving_average_return(prices: PriceInput, period: int, *, percent: bool = False) -> PriceInput:
    """Arithmetic mean of one-period returns over ``period`` returns.

    Parameters
    ----------
    prices : pl.Series or pl.Expr
        Price series.
    period : int
        Number of returns in the window (``period + 1`` prices).
    percent : bool, default False
        If True, express in percent (x100).

    Returns
    -------
    pl.Series or pl.Expr
        Same kind as the input.
    """
    period = _check_period(period)
    scale = _scale(percent)
    return _apply(
        prices,
        lambda x: _simple_returns(x).rolling_mean(window_size=period, min_samples=period) * scale,
    )


def bollinger_bands(
    prices: PriceInput, period: int = 20, k: float = 2.0
) -> tuple[PriceInput, PriceInput, PriceInput]:
    """Bollinger bands: the SMA and the SMA plus or minus ``k`` population standard deviations.

    Parameters
    ----------
    prices : pl.Series or pl.Expr
        Price series.
    period : int, default 20
        Window length. The first ``period - 1`` values are null.
    k : float, default 2.0
        Band width in population standard deviations (ddof=0), as Bollinger defines it.

    Returns
    -------
    tuple of pl.Series or pl.Expr
        ``(middle, upper, lower)``, each the same kind as the input, named with the
        suffixes ``_middle``, ``_upper`` and ``_lower``.
    """
    period = _check_period(period)

    def band(sign: float) -> Callable[[pl.Expr], pl.Expr]:
        def build(x: pl.Expr) -> pl.Expr:
            std = x.rolling_std(window_size=period, min_samples=period, ddof=0)
            # The streaming variance leaves residue on a flat window; its width is exactly 0.
            flat = x.rolling_min(window_size=period) == x.rolling_max(window_size=period)
            width = std * (~flat).cast(pl.Float64) * (sign * k)
            return x.rolling_mean(window_size=period, min_samples=period) + width

        return build

    return (
        _named(sma(prices, period), "middle"),
        _named(_apply(prices, band(1.0)), "upper"),
        _named(_apply(prices, band(-1.0)), "lower"),
    )


def _oscillator(
    v: npt.NDArray[np.float64], fast: int, slow: int, signal: int, percent_of_slow: bool
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """MACD or PPO line, its signal line and the histogram, over present prices."""
    ema_fast = _ema_sma_seeded(v, fast)
    ema_slow = _ema_sma_seeded(v, slow)
    line = (ema_fast - ema_slow) / ema_slow * 100.0 if percent_of_slow else ema_fast - ema_slow
    sig = np.full(v.shape[0], np.nan)
    if v.shape[0] >= slow:  # the line starts at the slow EMA's seed; the signal seeds after it
        sig[slow - 1 :] = _ema_sma_seeded(line[slow - 1 :], signal)
    return line, sig, line - sig


def _oscillator_outputs(
    prices: PriceInput, fast: int, slow: int, signal: int, percent_of_slow: bool
) -> tuple[PriceInput, PriceInput, PriceInput]:
    fast = _check_period(fast, "fast")
    slow = _check_period(slow, "slow")
    signal = _check_period(signal, "signal")
    if fast >= slow:
        raise ValueError(f"fast must be shorter than slow, got fast={fast}, slow={slow}")

    def part(i: int, suffix: str) -> PriceInput:
        kernel: Kernel = lambda v: _oscillator(v, fast, slow, signal, percent_of_slow)[i]  # noqa: E731
        return _named(_apply(prices, _on_present(kernel)), suffix)

    return part(0, "line"), part(1, "signal"), part(2, "histogram")


def macd(
    prices: PriceInput, fast: int = 12, slow: int = 26, signal: int = 9
) -> tuple[PriceInput, PriceInput, PriceInput]:
    """Moving Average Convergence Divergence.

    ``line = EMA_fast - EMA_slow``, ``signal = EMA_signal(line)`` and
    ``histogram = line - signal``. Every EMA is full-history and seeded with the simple
    average of its first ``period`` inputs (``ema(..., seed="sma")``); the signal EMA
    seeds on the first ``signal`` values of the line. A missing price is skipped as if
    the row were removed.

    Parameters
    ----------
    prices : pl.Series or pl.Expr
        Price series.
    fast, slow, signal : int, default 12, 26, 9
        EMA spans; ``fast`` must be shorter than ``slow``. The line is null for the
        first ``slow - 1`` prices and the signal for the first ``slow + signal - 2``.

    Returns
    -------
    tuple of pl.Series or pl.Expr
        ``(line, signal, histogram)``, each the same kind as the input, named with the
        suffixes ``_line``, ``_signal`` and ``_histogram``.
    """
    return _oscillator_outputs(prices, fast, slow, signal, False)


def ppo(
    prices: PriceInput, fast: int = 12, slow: int = 26, signal: int = 9
) -> tuple[PriceInput, PriceInput, PriceInput]:
    """Percentage Price Oscillator: :func:`macd` with ``line = (EMA_fast - EMA_slow) /
    EMA_slow * 100``, in percent.

    Parameters
    ----------
    prices : pl.Series or pl.Expr
        Price series.
    fast, slow, signal : int, default 12, 26, 9
        EMA spans; ``fast`` must be shorter than ``slow``.

    Returns
    -------
    tuple of pl.Series or pl.Expr
        ``(line, signal, histogram)``, as in :func:`macd`.
    """
    return _oscillator_outputs(prices, fast, slow, signal, True)


def _date_expr(prices: PriceInput, dates: PriceInput) -> pl.Expr:
    """The dates as an expression that lines up with ``prices`` inside ``_apply``."""
    if isinstance(prices, pl.Series) and isinstance(dates, pl.Series):
        if len(dates) != len(prices):
            raise ValueError(f"dates has {len(dates)} rows, prices has {len(prices)}")
        if not dates.dtype.is_temporal():
            raise TypeError(f"dates must be Date or Datetime, got {dates.dtype}")
        if dates.null_count():
            raise ValueError("dates must not contain nulls")
        if not dates.is_sorted():
            raise ValueError("dates must be sorted ascending")
        return pl.lit(dates)
    if isinstance(prices, pl.Expr) and isinstance(dates, pl.Expr):
        return dates
    raise TypeError("prices and dates must both be polars Series or both be Expr")


def _months_ago(x: pl.Expr, dates: pl.Expr, months: int) -> pl.Expr:
    """Price on the latest date on or before ``months`` calendar months earlier.

    The month step clamps to the month's last day (Mar 31 minus one month is Feb 28/29),
    and a missing price there falls back to the last earlier one.
    """
    if months == 0:
        return x
    idx = dates.search_sorted(dates.dt.offset_by(f"-{months}mo"), side="right").cast(pl.Int64) - 1
    return pl.when(idx >= 0).then(x.forward_fill().gather(idx.clip(0)))


def _month_return(x: pl.Expr, dates: pl.Expr, months: int) -> pl.Expr:
    return x / _months_ago(x, dates, months) - 1.0


def momentum_13612w(prices: PriceInput, dates: PriceInput, *, percent: bool = False) -> PriceInput:
    """Weighted 13612 momentum (Keller & Keuning 2014): ``12 r1 + 4 r3 + 2 r6 + r12``.

    ``r_m = P_0 / P_m - 1``, where ``P_m`` is the price on the latest date on or before
    ``m`` calendar months earlier. The weights annualize each lookback, so the score is
    the sum of four annualized returns, equal to ``12 P0/P1 + 4 P0/P3 + 2 P0/P6 + P0/P12 - 19``.

    Parameters
    ----------
    prices : pl.Series or pl.Expr
        Price series.
    dates : pl.Series or pl.Expr
        Dates of the prices (Date or Datetime), sorted ascending; the same kind as
        ``prices`` and, for Series, the same length.
    percent : bool, default False
        If True, express in percent (x100).

    Returns
    -------
    pl.Series or pl.Expr
        Same kind as the input. Null until the history reaches back 12 months.
    """
    d = _date_expr(prices, dates)
    scale = _scale(percent)
    return _apply(
        prices,
        lambda x: (
            _month_return(x, d, 1) * 12.0
            + _month_return(x, d, 3) * 4.0
            + _month_return(x, d, 6) * 2.0
            + _month_return(x, d, 12)
        )
        * scale,
    )


def momentum_13612u(prices: PriceInput, dates: PriceInput, *, percent: bool = False) -> PriceInput:
    """Unweighted 13612 momentum, the mean ``(r1 + r3 + r6 + r12) / 4``.

    See :func:`momentum_13612w` for ``r_m``, the parameters and the result.
    """
    d = _date_expr(prices, dates)
    scale = _scale(percent)
    return _apply(
        prices,
        lambda x: (
            _month_return(x, d, 1)
            + _month_return(x, d, 3)
            + _month_return(x, d, 6)
            + _month_return(x, d, 12)
        )
        * (scale / 4.0),
    )


def sma12_momentum(prices: PriceInput, dates: PriceInput, *, percent: bool = False) -> PriceInput:
    """Price against its 13 month-end average: ``13 P_0 / sum(P_0..P_12) - 1``.

    ``P_m`` is the price on the latest date on or before ``m`` calendar months earlier,
    as in :func:`momentum_13612w`. 0 for a flat series.

    Parameters
    ----------
    prices : pl.Series or pl.Expr
        Price series.
    dates : pl.Series or pl.Expr
        Dates of the prices, as in :func:`momentum_13612w`.
    percent : bool, default False
        If True, express in percent (x100).

    Returns
    -------
    pl.Series or pl.Expr
        Same kind as the input. Null until the history reaches back 12 months.
    """
    d = _date_expr(prices, dates)
    scale = _scale(percent)

    def build(x: pl.Expr) -> pl.Expr:
        total = x
        for m in range(1, 13):
            total = total + _months_ago(x, d, m)
        return (x * 13.0 / total - 1.0) * scale

    return _apply(prices, build)


def _aroon_line(s: pl.Series, period: int, highest: bool) -> pl.Series:
    """``100 * (period - bars since the extreme) / period`` over ``period + 1`` prices."""
    arr: npt.NDArray[np.float64] = s.to_numpy()  # Float64 from _clean; null -> NaN
    out = np.full(arr.shape[0], np.nan)
    if arr.shape[0] > period:
        windows = sliding_window_view(arr, period + 1)
        rows = max(1, _MDD_BLOCK_FLOATS // (period + 1))
        for start in range(0, windows.shape[0], rows):
            w = windows[start : start + rows][:, ::-1]  # newest first, so a tie goes to it
            since = w.argmax(axis=1) if highest else w.argmin(axis=1)
            value = 100.0 * (period - since) / period
            value[np.isnan(w).any(axis=1)] = np.nan
            out[start + period : start + period + w.shape[0]] = value
    return pl.Series(s.name, out, dtype=pl.Float64)


def aroon(
    high: PriceInput, low: PriceInput, period: int = 25
) -> tuple[PriceInput, PriceInput, PriceInput]:
    """Aroon up, down and oscillator.

    ``up = 100 * (period - bars since the highest high) / period`` over the last
    ``period + 1`` bars; on a tie the most recent bar counts. ``down`` is the same on
    the lowest low, and ``oscillator = up - down``.

    Parameters
    ----------
    high, low : pl.Series or pl.Expr
        High and low prices, both Series of the same length or both Expr.
    period : int, default 25
        Lookback. Null until ``period + 1`` bars are available, and wherever a bar in
        the window is missing.

    Returns
    -------
    tuple of pl.Series or pl.Expr
        ``(up, down, oscillator)``; ``up`` and ``oscillator`` are named after ``high``
        with the suffixes ``_up`` and ``_oscillator``, ``down`` after ``low`` with
        ``_down``.
    """
    period = _check_period(period)
    if isinstance(high, pl.Series) and isinstance(low, pl.Series):
        if len(high) != len(low):
            raise ValueError(f"high has {len(high)} rows, low has {len(low)}")
    elif not (isinstance(high, pl.Expr) and isinstance(low, pl.Expr)):
        raise TypeError("high and low must both be polars Series or both be Expr")

    def line(highest: bool) -> Callable[[pl.Expr], pl.Expr]:
        return lambda x: x.map_batches(
            lambda s: _aroon_line(s, period, highest), return_dtype=pl.Float64
        )

    up = _apply(high, line(True))
    down = _apply(low, line(False))
    return _named(up, "up"), _named(down, "down"), _named(up - down, "oscillator")
