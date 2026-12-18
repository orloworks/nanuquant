"""QuantStats-compatible API.

Swap the import and keep your code::

    import nanuquant as qs          # was: import quantstats as qs

    qs.stats.sharpe(returns)        # pandas Series, DataFrame, Polars Series, numpy or list
    qs.extend_pandas()
    returns.sharpe()

Function names, argument names and defaults follow QuantStats (``rf``, ``periods=252``,
``annualize``, ``smart``, ``sigma``, ``confidence``...). A pandas DataFrame is computed
column by column, as in QuantStats. Series results (drawdowns, rolling metrics) come back
as a pandas Series on the input's index when the input is pandas.

The numbers are nanuquant's, which match QuantStats except for the documented
differences: drawdowns are measured from the starting capital, missing data is dropped
rather than read as a 0% period, ``cagr`` counts periods rather than calendar days, and
``exposure`` is not rounded up. See "Known Differences from QuantStats" in the README.

``rf`` is the annual risk-free rate, converted to a per-period rate the QuantStats way,
``(1 + rf) ** (1 / periods) - 1``. Arguments nanuquant does not implement
(``aggregate``, a non-default ``cutoff``, ``rf`` on a metric that ignores it) raise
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
    # QuantStats reindexes the benchmark to the returns' dates; missing rows then drop out.
    if _is_pandas(returns) and _is_pandas(benchmark):
        benchmark = benchmark.reindex(returns.index)
    return _series(returns), _series(benchmark)


def _rf(rf: float, periods: float) -> float:
    """QuantStats' per-period rate as the annual rate nanuquant divides by ``periods``."""
    return periods * ((1 + rf) ** (1 / periods) - 1) if rf else 0.0


def _unsupported(**args: Any) -> None:
    for name, value in args.items():
        if value:
            raise NotImplementedError(f"nanuquant.stats does not support {name}={value!r}")


def _columnwise(fn: Callable[..., Any]) -> Callable[..., Any]:
    """Apply ``fn`` to each column of a pandas DataFrame, as QuantStats does."""

    @functools.wraps(fn)
    def wrapper(returns: Any, *args: Any, **kwargs: Any) -> Any:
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
exposure = _simple(nq.exposure)
payoff_ratio = _simple(nq.payoff_ratio)
win_loss_ratio = payoff_ratio
profit_factor = _simple(nq.profit_factor)
cpc_index = _simple(nq.cpc_index)
common_sense_ratio = _simple(nq.common_sense_ratio)
kelly_criterion = _simple(nq.kelly_criterion)
risk_of_ruin = _simple(nq.risk_of_ruin)
ror = risk_of_ruin
skew = _simple(nq.skewness)
kurtosis = _simple(nq.kurtosis)
max_drawdown = _simple(nq.max_drawdown)
ulcer_index = _simple(nq.ulcer_index)
risk_return_ratio = _simple(nq.risk_return_ratio)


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
        rf: float = 0.0,
        periods: int = 252,
        annualize: bool = True,
        smart: bool = False,
    ) -> float:
        chosen = smart_metric if smart and smart_metric else metric
        value = chosen(_series(returns), risk_free_rate=_rf(rf, periods), periods_per_year=periods)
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


def smart_sharpe(returns: Any, rf: float = 0.0, periods: int = 252, annualize: bool = True) -> Any:
    """QuantStats-compatible :func:`nanuquant.smart_sharpe`."""
    return sharpe(returns, rf, periods, annualize, smart=True)


def smart_sortino(returns: Any, rf: float = 0.0, periods: int = 252, annualize: bool = True) -> Any:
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
def omega(returns: Any, rf: float = 0.0, required_return: float = 0.0, periods: int = 252) -> float:
    """QuantStats-compatible :func:`nanuquant.omega`."""
    return nq.omega(
        _series(returns),
        threshold=required_return,
        risk_free_rate=_rf(rf, periods),
        periods_per_year=periods,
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
    """QuantStats-compatible :func:`nanuquant.var` (parametric)."""
    return nq.var(_series(returns), sigma=sigma, confidence=confidence)


@_columnwise
def cvar(
    returns: Any, sigma: float = 1, confidence: float = 0.95, prepare_returns: bool = True
) -> float:
    """QuantStats-compatible :func:`nanuquant.cvar`."""
    return nq.cvar(_series(returns), sigma=sigma, confidence=confidence)


value_at_risk = var
conditional_value_at_risk = cvar
expected_shortfall = cvar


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
    """QuantStats-compatible :func:`nanuquant.serenity_index`."""
    _unsupported(rf=rf)
    return nq.serenity_index(_series(returns))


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
    alpha, beta = nq.greeks(*_pair(returns, benchmark), periods_per_year=int(periods))
    if _is_pandas(returns):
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
    return nq.treynor_ratio(*_pair(returns, benchmark), periods_per_year=int(periods))


def extend_pandas() -> None:
    """Add every ``nanuquant.stats`` function as a pandas method: ``returns.sharpe()``."""
    from pandas.core.base import PandasObject  # type: ignore[import-untyped]

    for name in __all__:
        setattr(PandasObject, name, globals()[name])
