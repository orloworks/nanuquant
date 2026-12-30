"""Ordered daily comparison profile used by path replay."""

import polars as pl

from nanuquant import core


def daily_metrics(returns: pl.Series) -> dict[str, float]:
    """Evaluate each public scalar using its default options."""
    metrics = (
        core.comp,
        core.cagr,
        core.avg_return,
        core.avg_win,
        core.avg_loss,
        core.best,
        core.worst,
        core.win_rate,
        core.profit_factor,
        core.payoff_ratio,
        core.volatility,
        core.var,
        core.cvar,
        core.max_drawdown,
        core.sharpe,
        core.sortino,
        core.calmar,
        core.omega,
        core.gain_to_pain_ratio,
        core.tail_ratio,
        core.common_sense_ratio,
        core.kelly_criterion,
        core.skewness,
        core.kurtosis,
    )
    return {metric.__name__: metric(returns) for metric in metrics}
