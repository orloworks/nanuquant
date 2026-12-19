"""Polars ``.ind`` expression namespace for price indicators.

>>> import polars as pl
>>> import nanuquant  # registers the namespace
>>> df = pl.DataFrame({"SPY": [100.0, 101.0, 102.5, 101.5, 103.0]})
>>> df.select(pl.col("SPY").ind.sma(3))  # doctest: +SKIP
"""

from __future__ import annotations

from typing import Literal

import polars as pl

from nanuquant.indicators import core


@pl.api.register_expr_namespace("ind")
class IndicatorsNamespace:
    """Price indicators on a Polars expression; see :mod:`nanuquant.indicators`."""

    def __init__(self, expr: pl.Expr) -> None:
        self._expr = expr

    def current_price(self) -> pl.Expr:
        """See :func:`nanuquant.indicators.current_price`."""
        return core.current_price(self._expr)

    def sma(self, period: int) -> pl.Expr:
        """See :func:`nanuquant.indicators.sma`."""
        return core.sma(self._expr, period)

    def ema(
        self, period: int, *, adjust: bool = False, seed: Literal["first", "sma"] = "first"
    ) -> pl.Expr:
        """See :func:`nanuquant.indicators.ema`."""
        return core.ema(self._expr, period, adjust=adjust, seed=seed)

    def rsi(
        self,
        period: int,
        *,
        method: Literal["wilder"] = "wilder",
        seed: Literal["zero", "first_change", "sma"] = "zero",
    ) -> pl.Expr:
        """See :func:`nanuquant.indicators.rsi`."""
        return core.rsi(self._expr, period, method=method, seed=seed)

    def cumulative_return(self, period: int, *, percent: bool = False) -> pl.Expr:
        """See :func:`nanuquant.indicators.cumulative_return`."""
        return core.cumulative_return(self._expr, period, percent=percent)

    def max_drawdown(self, period: int, *, percent: bool = False) -> pl.Expr:
        """See :func:`nanuquant.indicators.max_drawdown`."""
        return core.max_drawdown(self._expr, period, percent=percent)

    def current_drawdown(self, period: int | None = None, *, percent: bool = False) -> pl.Expr:
        """See :func:`nanuquant.indicators.current_drawdown`."""
        return core.current_drawdown(self._expr, period, percent=percent)

    def std_dev_return(
        self,
        period: int,
        *,
        percent: bool = False,
        annualize: bool = False,
        periods_per_year: int = 252,
    ) -> pl.Expr:
        """See :func:`nanuquant.indicators.std_dev_return`."""
        return core.std_dev_return(
            self._expr,
            period,
            percent=percent,
            annualize=annualize,
            periods_per_year=periods_per_year,
        )

    def moving_average_return(self, period: int, *, percent: bool = False) -> pl.Expr:
        """See :func:`nanuquant.indicators.moving_average_return`."""
        return core.moving_average_return(self._expr, period, percent=percent)

    def trend_clarity(self, period: int) -> pl.Expr:
        """See :func:`nanuquant.indicators.trend_clarity`."""
        return core.trend_clarity(self._expr, period)

    def bollinger_bands(self, period: int = 20, k: float = 2.0) -> tuple[pl.Expr, pl.Expr, pl.Expr]:
        """See :func:`nanuquant.indicators.bollinger_bands`."""
        return core.bollinger_bands(self._expr, period, k)

    def macd(
        self, fast: int = 12, slow: int = 26, signal: int = 9
    ) -> tuple[pl.Expr, pl.Expr, pl.Expr]:
        """See :func:`nanuquant.indicators.macd`."""
        return core.macd(self._expr, fast, slow, signal)

    def ppo(
        self, fast: int = 12, slow: int = 26, signal: int = 9
    ) -> tuple[pl.Expr, pl.Expr, pl.Expr]:
        """See :func:`nanuquant.indicators.ppo`."""
        return core.ppo(self._expr, fast, slow, signal)

    def momentum_13612w(self, dates: pl.Expr) -> pl.Expr:
        """See :func:`nanuquant.indicators.momentum_13612w`."""
        return core.momentum_13612w(self._expr, dates)

    def momentum_13612u(self, dates: pl.Expr) -> pl.Expr:
        """See :func:`nanuquant.indicators.momentum_13612u`."""
        return core.momentum_13612u(self._expr, dates)

    def sma12_momentum(self, dates: pl.Expr) -> pl.Expr:
        """See :func:`nanuquant.indicators.sma12_momentum`."""
        return core.sma12_momentum(self._expr, dates)

    def aroon(self, low: pl.Expr, period: int = 25) -> tuple[pl.Expr, pl.Expr, pl.Expr]:
        """See :func:`nanuquant.indicators.aroon`; this expression is the high."""
        return core.aroon(self._expr, low, period)
