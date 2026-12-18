"""QuantStats-compatible API.

Swap the import and keep your code::

    import nanuquant as qs          # was: import quantstats as qs

    qs.stats.sharpe(returns)        # pandas Series, DataFrame, Polars Series, numpy or list
    qs.stats.sharpe(qs.Prices(close))   # prices: say so, nothing is auto-detected
    qs.extend_pandas()
    returns.sharpe()

Function names, argument names and defaults follow QuantStats (``rf``, ``periods=252``,
``annualize``, ``smart``, ``sigma``, ``confidence``...). A pandas DataFrame is computed
column by column, as in QuantStats. Series results (drawdowns, rolling metrics) come back
as a pandas Series on the input's index when the input is pandas.

The numbers match QuantStats 0.0.86 except where nanuquant differs on purpose:
``exposure`` is not rounded up, ``treynor_ratio`` is annualized (CAGR over beta), missing
values are dropped before drawdown metrics, and a benchmark whose dates differ from the
returns' is aligned with the missing rows dropped (QuantStats back-fills it). ``cvar`` and
``serenity_index`` follow 0.0.86 (normal expected shortfall), not the core
:func:`nanuquant.cvar`. See "Known Differences from QuantStats" in the README.

Input is returns unless wrapped in :class:`Prices`. QuantStats guesses: a series with no
value below 0 and some above 1 is read as prices. Here such a series raises ``ValueError``
instead; wrap it as :class:`Prices`, or as :class:`Returns` if it really is returns.

``rf`` is the annual risk-free rate, converted to a per-period rate the QuantStats way,
``(1 + rf) ** (1 / periods) - 1``. As in QuantStats, ``sharpe``, ``sortino`` (and their
smart and adjusted forms) and ``omega`` also take ``rf`` as a series of annual rates, one
per period (a pandas series is aligned on the returns' dates, gaps carried forward), each
converted the same way. For a cash proxy's per-period returns (BIL, SGOV) use the core
API, ``nanuquant.sharpe(returns, risk_free_rate=bil_returns)``. Arguments nanuquant does
not implement (``aggregate``, a non-default ``cutoff``, ``rf`` on a metric that ignores it) raise
``NotImplementedError`` instead of being silently ignored.
"""

from __future__ import annotations

import functools
import math
from collections.abc import Callable
from typing import Any

import numpy as np
import polars as pl

import nanuquant as nq

__all__ = [
    "Prices",
    "Returns",
    "adjusted_sortino",
    "avg_loss",
    "avg_return",
    "avg_win",
    "best",
    "cagr",
    "calmar",
    "common_sense_ratio",
    "comp",
    "conditional_value_at_risk",
    "consecutive_losses",
    "consecutive_wins",
    "cpc_index",
    "cvar",
    "expected_return",
    "expected_shortfall",
    "exposure",
    "gain_to_pain_ratio",
    "geometric_mean",
    "ghpr",
    "greeks",
    "information_ratio",
    "kelly_criterion",
    "kurtosis",
    "max_drawdown",
    "omega",
    "outlier_loss_ratio",
    "outlier_win_ratio",
    "payoff_ratio",
    "profit_factor",
    "r2",
    "r_squared",
    "rar",
    "recovery_factor",
    "risk_of_ruin",
    "risk_return_ratio",
    "rolling_sharpe",
    "rolling_sortino",
    "rolling_volatility",
    "ror",
    "serenity_index",
    "sharpe",
    "skew",
    "smart_sharpe",
    "smart_sortino",
    "sortino",
    "tail_ratio",
    "to_drawdown_series",
    "treynor_ratio",
    "ulcer_index",
    "ulcer_performance_index",
    "upi",
    "value_at_risk",
    "var",
    "volatility",
    "win_loss_ratio",
    "win_rate",
    "worst",
]


def _is_pandas(obj: Any) -> bool:
    return type(obj).__module__.split(".")[0] == "pandas"


class Returns:
    """Marks input as returns, skipping the looks-like-prices check.

    Only needed for returns with no loss and a gain above 100%; anything else is read as
    returns unwrapped: ``qs.stats.sharpe(qs.Returns(r))``.
    """

    __slots__ = ("data",)

    def __init__(self, data: Any) -> None:
        self.data = data

    def __repr__(self) -> str:
        return f"Returns({self.data!r})"

    def returns(self) -> Any:
        """The data, as given."""
        return self.data


class Prices:
    """Marks input as prices; ``nanuquant.stats`` turns it into simple returns.

    Works with anything ``nanuquant.stats`` accepts (pandas Series or DataFrame, Polars,
    numpy, list). The first row has no return and is dropped::

        qs.stats.sharpe(qs.Prices(df["close"]))
    """

    __slots__ = ("data",)

    def __init__(self, data: Any) -> None:
        self.data = data

    def __repr__(self) -> str:
        return f"Prices({self.data!r})"

    def returns(self) -> Any:
        """The period returns, in the input's own type (pandas keeps its index)."""
        data = self.data
        if _is_pandas(data):
            return (data / data.shift(1) - 1).iloc[1:]
        if isinstance(data, pl.Series):
            return (data / data.shift(1) - 1).slice(1)
        values = np.asarray(data, dtype=float)
        return values[1:] / values[:-1] - 1


def _unwrap(data: Any) -> Any:
    """Typed input as returns; untyped input is returns, unless it looks like prices."""
    if isinstance(data, (Prices, Returns)):
        return data.returns()
    _reject_prices(data)
    return data


def _reject_prices(data: Any) -> None:
    # QuantStats' own test for prices (none below 0, some above 1), used to refuse, not guess.
    try:
        if _is_pandas(data):
            values = data.to_numpy(dtype=float, na_value=np.nan)
        else:
            values = np.asarray(data, dtype=float)
    except (TypeError, ValueError):
        return  # not numeric: the metric itself reports it
    for column in np.atleast_2d(values.T):  # each DataFrame column on its own
        finite = column[np.isfinite(column)]
        if finite.size and finite.min() >= 0 and finite.max() > 1:
            break
    else:
        return
    raise ValueError(
        "this looks like prices, not returns (no value below 0, some above 1): wrap "
        "prices as nanuquant.Prices(...), or returns as nanuquant.Returns(...)"
    )


def _series(data: Any) -> pl.Series:
    """Any 1-D input as a Float64 Polars Series; NaN and pandas NA become missing."""
    if isinstance(data, pl.Series):
        return data
    if _is_pandas(data):
        if hasattr(data, "columns"):
            raise TypeError("pass one column; DataFrames are only supported as `returns`")
        return pl.Series(data.to_numpy(dtype=float, na_value=np.nan))
    return pl.Series(np.asarray(data, dtype=float))


def _like(result: pl.Series, original: Any) -> Any:
    """A positional result on the input's index when the input is pandas."""
    if not _is_pandas(original):
        return result
    import pandas as pd  # type: ignore[import-untyped]

    values = result.cast(pl.Float64).to_numpy()
    return pd.Series(values, index=original.index, name=original.name)


def _pair(returns: Any, benchmark: Any) -> tuple[pl.Series, pl.Series]:
    # Align on the returns' dates; rows missing from either side drop out
    # (QuantStats instead back-fills, then zero-fills, the benchmark).
    returns, benchmark = _unwrap(returns), _unwrap(benchmark)
    if _is_pandas(returns) and _is_pandas(benchmark):
        benchmark = benchmark.reindex(returns.index)
    return _series(returns), _series(benchmark)


def _rf(rf: float, periods: float) -> float:
    """QuantStats' per-period rate as the annual rate nanuquant divides by ``periods``."""
    return periods * ((1 + rf) ** (1 / periods) - 1) if rf else 0.0


def _excess(returns: Any, rf: Any, periods: float) -> tuple[pl.Series, float]:
    """Returns and the annual rate to hand to a core metric.

    A series ``rf`` is QuantStats' time-varying annual rate: aligned on the returns'
    dates (gaps take the last rate), de-annualised per period and subtracted here.
    """
    if np.ndim(rf) == 0:
        return _series(returns), _rf(rf, periods)
    if _is_pandas(rf) and _is_pandas(returns):
        rf = rf.reindex(returns.index).ffill().bfill().fillna(0.0)
    per_period = (1 + _series(rf)) ** (1 / periods) - 1
    return nq.excess_returns(_series(returns), per_period), 0.0


def _unsupported(**args: Any) -> None:
    for name, value in args.items():
        if np.ndim(value) or value:  # a series is unsupported too, whatever its truthiness
            raise NotImplementedError(f"nanuquant.stats does not support {name}={value!r}")


def _columnwise(fn: Callable[..., Any]) -> Callable[..., Any]:
    """Apply ``fn`` to each column of a pandas DataFrame, as QuantStats does."""

    @functools.wraps(fn)
    def wrapper(returns: Any, *args: Any, **kwargs: Any) -> Any:
        returns = _unwrap(returns)
        if _is_pandas(returns) and hasattr(returns, "columns"):
            import pandas as pd  # type: ignore[import-untyped]

            out = {col: fn(returns[col], *args, **kwargs) for col in returns.columns}
            if out and all(isinstance(v, pd.Series) for v in out.values()):
                return pd.DataFrame(out)
            return pd.Series(out, dtype=float)
        return fn(returns, *args, **kwargs)

    return wrapper


def _simple(metric: Callable[[pl.Series], Any]) -> Callable[..., Any]:
    """A QuantStats metric whose only extra arguments are aggregation flags."""

    @_columnwise
    def fn(
        returns: Any,
        aggregate: Any = None,
        compounded: bool = True,
        prepare_returns: bool = True,
    ) -> Any:
        _unsupported(aggregate=aggregate)
        return metric(_series(returns))

    fn.__name__ = fn.__qualname__ = metric.__name__
    fn.__doc__ = f"QuantStats-compatible :func:`nanuquant.{metric.__name__}`."
    return fn


def _plain(metric: Callable[[pl.Series], Any]) -> Callable[..., Any]:
    """A QuantStats metric with the signature ``(returns, prepare_returns=True)``."""

    @_columnwise
    def fn(returns: Any, prepare_returns: bool = True) -> Any:
        return metric(_series(returns))

    fn.__name__ = fn.__qualname__ = metric.__name__
    fn.__doc__ = f"QuantStats-compatible :func:`nanuquant.{metric.__name__}`."
    return fn


comp = _simple(nq.comp)
avg_loss = _simple(nq.avg_loss)
avg_win = _simple(nq.avg_win)
best = _simple(nq.best)
worst = _simple(nq.worst)
consecutive_wins = _simple(nq.consecutive_wins)
consecutive_losses = _simple(nq.consecutive_losses)
expected_return = _simple(nq.expected_return)
geometric_mean = _simple(nq.geometric_mean)
ghpr = _simple(nq.ghpr)
exposure = _plain(nq.exposure)
payoff_ratio = _plain(nq.payoff_ratio)
win_loss_ratio = payoff_ratio
profit_factor = _plain(nq.profit_factor)
cpc_index = _plain(nq.cpc_index)
common_sense_ratio = _plain(nq.common_sense_ratio)
kelly_criterion = _plain(nq.kelly_criterion)
risk_of_ruin = _plain(nq.risk_of_ruin)
ror = risk_of_ruin
skew = _plain(nq.skewness)
kurtosis = _plain(nq.kurtosis)
max_drawdown = _simple(nq.max_drawdown)
ulcer_index = _simple(nq.ulcer_index)
risk_return_ratio = _plain(nq.risk_return_ratio)


@_columnwise
def avg_return(
    returns: Any, aggregate: Any = None, compounded: bool = True, prepare_returns: bool = True
) -> float:
    """QuantStats-compatible :func:`nanuquant.avg_return` (zero returns excluded)."""
    _unsupported(aggregate=aggregate)
    return nq.avg_return(_series(returns))


@_columnwise
def win_rate(
    returns: Any, aggregate: Any = None, compounded: bool = True, prepare_returns: bool = True
) -> float:
    """QuantStats-compatible :func:`nanuquant.win_rate` (zero returns excluded)."""
    _unsupported(aggregate=aggregate)
    return nq.win_rate(_series(returns))


@_columnwise
def volatility(
    returns: Any, periods: int = 252, annualize: bool = True, prepare_returns: bool = True
) -> float:
    """QuantStats-compatible :func:`nanuquant.volatility`."""
    return nq.volatility(_series(returns), periods_per_year=periods, annualize=annualize)


def _ratio(
    metric: Callable[..., float], smart_metric: Callable[..., float] | None = None
) -> Callable[..., Any]:
    """Sharpe-style ratio: excess over ``rf``, optionally annualized by ``sqrt(periods)``."""

    @_columnwise
    def fn(
        returns: Any,
        rf: Any = 0.0,
        periods: int = 252,
        annualize: bool = True,
        smart: bool = False,
    ) -> float:
        chosen = smart_metric if smart and smart_metric else metric
        series, rate = _excess(returns, rf, periods)
        value = chosen(series, risk_free_rate=rate, periods_per_year=periods)
        return value if annualize else value / math.sqrt(periods)

    fn.__name__ = fn.__qualname__ = metric.__name__
    fn.__doc__ = f"QuantStats-compatible :func:`nanuquant.{metric.__name__}`."
    return fn


def _adjusted_smart(returns: pl.Series, *, risk_free_rate: float, periods_per_year: int) -> float:
    sortino = nq.smart_sortino(
        returns, risk_free_rate=risk_free_rate, periods_per_year=periods_per_year
    )
    return sortino / math.sqrt(2)


sharpe = _ratio(nq.sharpe, nq.smart_sharpe)
sortino = _ratio(nq.sortino, nq.smart_sortino)
adjusted_sortino = _ratio(nq.adjusted_sortino, _adjusted_smart)


def smart_sharpe(returns: Any, rf: Any = 0.0, periods: int = 252, annualize: bool = True) -> Any:
    """QuantStats-compatible :func:`nanuquant.smart_sharpe`."""
    return sharpe(returns, rf, periods, annualize, smart=True)


def smart_sortino(returns: Any, rf: Any = 0.0, periods: int = 252, annualize: bool = True) -> Any:
    """QuantStats-compatible :func:`nanuquant.smart_sortino`."""
    return sortino(returns, rf, periods, annualize, smart=True)


@_columnwise
def cagr(returns: Any, rf: float = 0.0, compounded: bool = True, periods: int = 252) -> float:
    """QuantStats-compatible :func:`nanuquant.cagr` (years counted in periods, not dates)."""
    _unsupported(rf=rf)
    return nq.cagr(_series(returns), periods_per_year=periods)


@_columnwise
def calmar(
    returns: Any, prepare_returns: bool = True, compounded: bool = True, periods: int = 252
) -> float:
    """QuantStats-compatible :func:`nanuquant.calmar`."""
    return nq.calmar(_series(returns), periods_per_year=periods)


@_columnwise
def rar(returns: Any, rf: float = 0.0, periods: int = 252, compounded: bool = True) -> float:
    """QuantStats-compatible :func:`nanuquant.rar`."""
    _unsupported(rf=rf)
    return nq.rar(_series(returns), periods_per_year=periods)


@_columnwise
def omega(returns: Any, rf: Any = 0.0, required_return: float = 0.0, periods: int = 252) -> float:
    """QuantStats-compatible :func:`nanuquant.omega`."""
    series, rate = _excess(returns, rf, periods)
    return nq.omega(
        series, threshold=required_return, risk_free_rate=rate, periods_per_year=periods
    )


@_columnwise
def gain_to_pain_ratio(returns: Any, rf: float = 0, resolution: str = "D") -> float:
    """QuantStats-compatible :func:`nanuquant.gain_to_pain_ratio` (period returns only)."""
    _unsupported(rf=rf, resolution=None if resolution == "D" else resolution)
    return nq.gain_to_pain_ratio(_series(returns))


@_columnwise
def tail_ratio(returns: Any, cutoff: float = 0.95, prepare_returns: bool = True) -> float:
    """QuantStats-compatible :func:`nanuquant.tail_ratio`."""
    _unsupported(cutoff=None if cutoff == 0.95 else cutoff)
    return nq.tail_ratio(_series(returns))


@_columnwise
def outlier_win_ratio(returns: Any, quantile: float = 0.99, prepare_returns: bool = True) -> float:
    """QuantStats-compatible :func:`nanuquant.outlier_win_ratio`."""
    return nq.outlier_win_ratio(_series(returns), quantile)


@_columnwise
def outlier_loss_ratio(returns: Any, quantile: float = 0.01, prepare_returns: bool = True) -> float:
    """QuantStats-compatible :func:`nanuquant.outlier_loss_ratio`."""
    return nq.outlier_loss_ratio(_series(returns), quantile)


@_columnwise
def var(
    returns: Any, sigma: float = 1, confidence: float = 0.95, prepare_returns: bool = True
) -> float:
    """QuantStats-compatible :func:`nanuquant.var` (parametric); 95 means 0.95."""
    confidence = confidence / 100 if confidence > 1 else confidence
    return nq.var(_series(returns), sigma=sigma, confidence=confidence)


@_columnwise
def cvar(
    returns: Any,
    sigma: float = 1,
    confidence: float = 0.95,
    prepare_returns: bool = True,
    method: str = "parametric",
) -> float:
    """Expected shortfall as QuantStats 0.0.86 computes it; 95 means 0.95.

    ``parametric`` is the closed-form shortfall of a normal distribution fitted to the
    returns, ``historical`` the mean of the returns at or below their ``1 - confidence``
    quantile. The core :func:`nanuquant.cvar` (mean of the returns below the parametric
    VaR, QuantStats' older estimator) is unchanged.
    """
    if method not in ("parametric", "historical"):
        raise ValueError(f"method must be 'parametric' or 'historical', got {method!r}")
    confidence = confidence / 100 if confidence > 1 else confidence
    alpha = 1 - confidence
    values = _series(returns).fill_nan(None).drop_nulls().to_numpy()
    if len(values) == 0:
        return math.nan
    if method == "historical":
        tail = values[values <= np.quantile(values, alpha)]
        return float(tail.mean()) if len(tail) else math.nan
    if alpha <= 0:
        return math.nan
    mu = float(values.mean())
    sd = sigma * float(values.std(ddof=1)) if len(values) > 1 else math.nan
    if sd == 0 or math.isnan(sd):
        return mu
    from scipy.stats import norm

    return mu - sd * float(norm.pdf(norm.ppf(alpha))) / alpha


value_at_risk = var
conditional_value_at_risk = cvar


def expected_shortfall(
    returns: Any, sigma: float = 1, confidence: float = 0.95, method: str = "parametric"
) -> float:
    """QuantStats' ``expected_shortfall``: :func:`cvar` without ``prepare_returns``."""
    return cvar(returns, sigma, confidence, method=method)  # type: ignore[no-any-return]


@_columnwise
def recovery_factor(returns: Any, rf: float = 0.0, prepare_returns: bool = True) -> float:
    """QuantStats-compatible :func:`nanuquant.recovery_factor`."""
    _unsupported(rf=rf)
    return nq.recovery_factor(_series(returns))


@_columnwise
def ulcer_performance_index(returns: Any, rf: float = 0) -> float:
    """QuantStats-compatible :func:`nanuquant.ulcer_performance_index`."""
    _unsupported(rf=rf)
    return nq.ulcer_performance_index(_series(returns), risk_free_rate=0.0)


upi = ulcer_performance_index


@_columnwise
def serenity_index(returns: Any, rf: float = 0) -> float:
    """Serenity index as QuantStats 0.0.86 computes it, from this module's ``cvar``."""
    _unsupported(rf=rf)
    series = _series(returns).fill_nan(None).drop_nulls()
    std = series.std()
    if not std:
        return math.nan
    pitfall = -cvar(nq.to_drawdown_series(series)) / std
    denominator = nq.ulcer_index(series) * pitfall
    return float(series.sum()) / denominator if denominator else math.nan


@_columnwise
def to_drawdown_series(returns: Any) -> Any:
    """QuantStats-compatible :func:`nanuquant.to_drawdown_series` (from starting capital)."""
    return _like(nq.to_drawdown_series(_series(returns)), returns)


@_columnwise
def rolling_volatility(
    returns: Any,
    rolling_period: int = 126,
    periods_per_year: int = 252,
    prepare_returns: bool = True,
) -> Any:
    """QuantStats-compatible :func:`nanuquant.rolling_volatility`."""
    result = nq.rolling_volatility(
        _series(returns), rolling_period=rolling_period, periods_per_year=periods_per_year
    )
    return _like(result, returns)


@_columnwise
def rolling_sharpe(
    returns: Any,
    rf: float = 0.0,
    rolling_period: int = 126,
    annualize: bool = True,
    periods_per_year: int = 252,
    prepare_returns: bool = True,
) -> Any:
    """QuantStats-compatible :func:`nanuquant.rolling_sharpe`."""
    _unsupported(rf=rf)
    result = nq.rolling_sharpe(
        _series(returns),
        rolling_period=rolling_period,
        periods_per_year=periods_per_year,
        annualize=annualize,
    )
    return _like(result, returns)


@_columnwise
def rolling_sortino(
    returns: Any,
    rf: float = 0,
    rolling_period: int = 126,
    annualize: bool = True,
    periods_per_year: int = 252,
    **kwargs: Any,
) -> Any:
    """QuantStats-compatible :func:`nanuquant.rolling_sortino`."""
    _unsupported(rf=rf)
    result = nq.rolling_sortino(
        _series(returns),
        rolling_period=rolling_period,
        periods_per_year=periods_per_year,
        annualize=annualize,
    )
    return _like(result, returns)


def greeks(
    returns: Any, benchmark: Any, periods: float = 252.0, prepare_returns: bool = True
) -> Any:
    """QuantStats-compatible :func:`nanuquant.greeks`: ``beta`` and ``alpha`` by name."""
    alpha, beta = nq.greeks(*_pair(returns, benchmark), periods_per_year=periods)  # type: ignore[arg-type]
    if _is_pandas(returns.data if isinstance(returns, (Prices, Returns)) else returns):
        import pandas as pd  # type: ignore[import-untyped]

        return pd.Series({"beta": beta, "alpha": alpha})
    return {"beta": beta, "alpha": alpha}


def information_ratio(returns: Any, benchmark: Any, prepare_returns: bool = True) -> float:
    """QuantStats-compatible :func:`nanuquant.information_ratio`."""
    return nq.information_ratio(*_pair(returns, benchmark))


def r_squared(returns: Any, benchmark: Any, prepare_returns: bool = True) -> float:
    """QuantStats-compatible :func:`nanuquant.r_squared`."""
    return nq.r_squared(*_pair(returns, benchmark))


r2 = r_squared


def treynor_ratio(returns: Any, benchmark: Any, periods: float = 252.0, rf: float = 0.0) -> float:
    """QuantStats-compatible :func:`nanuquant.treynor_ratio` (annualized: CAGR over beta)."""
    _unsupported(rf=rf)
    return nq.treynor_ratio(*_pair(returns, benchmark), periods_per_year=periods)  # type: ignore[arg-type]


def extend_pandas() -> None:
    """Add every ``nanuquant.stats`` function as a pandas method: ``returns.sharpe()``."""
    from pandas.core.base import PandasObject  # type: ignore[import-untyped]

    for name in __all__:
        if name not in ("Prices", "Returns"):
            setattr(PandasObject, name, globals()[name])
