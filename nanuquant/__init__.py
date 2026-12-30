"""
NanuQuant: Institutional quantitative analytics at Polars speed.

A complete QuantStats replacement with native Polars implementation and
institutional-grade robustness metrics.

This package provides:
- Core metrics: sharpe, sortino, volatility, max_drawdown, etc.
- Advanced trading metrics: exposure, ghpr, smart_sharpe, etc.
- Institutional metrics: deflated_sharpe_ratio, probabilistic_sharpe_ratio, etc.
- Rolling metrics: rolling_volatility, rolling_sharpe, rolling_sortino, etc.
- Report generation: HTML reports with metric summaries
- Trade conversion: Convert trade data to returns series

The package also registers a Polars expression namespace for idiomatic usage:

    >>> import polars as pl
    >>> import nanuquant as nq
    >>>
    >>> df = pl.DataFrame({"returns": [0.01, -0.02, 0.015, -0.01, 0.02] * 50})
    >>> df.select(pl.col("returns").metrics.sharpe())
    >>> df.select(pl.col("returns").metrics.max_drawdown())
"""

try:
    from nanuquant._version import __version__
except ImportError:
    __version__ = "0.0.0.dev0"

# Import namespace to register it with Polars
from nanuquant import indicators
from nanuquant.advanced import (
    CounterexampleResult,
    HorizonRisk,
    MeanDifferenceResult,
    MonteCarloCalibration,
    MonteCarloResult,
    OosSharpeDecisions,
    OptimalBlockLength,
    PathEpisode,
    PathPermutationResult,
    PathSensitivity,
    PathSummary,
    RealityCheckResult,
    ReverseStressResult,
    RomanoWolfResult,
    SharpeDecision,
    SliceBootstrapResult,
    SpaResult,
    StressOffset,
    # Trading metrics
    adjusted_sortino,
    counterexample_search,
    cpc_index,
    expectancy,
    exposure,
    ghpr,
    horizon_risk,
    k_ratio,
    oos_sharpe_decisions,
    path_sensitivity,
    rar,
    reverse_stress_test,
    risk_of_ruin,
    serenity_index,
    sharpe_decision,
    smart_sharpe,
    smart_sortino,
    sqn,
)
from nanuquant.advanced.resampling import (
    bootstrap_mean_difference,
    monte_carlo,
    monte_carlo_calibration,
    optimal_block_length,
    path_permutation_drawdown,
    reality_check,
    romano_wolf,
    slice_growth_bootstrap,
    spa_test,
)
from nanuquant.config import DEFAULT_CONFIG, MetricsConfig, get_config, set_config
from nanuquant.core import (
    CalendarEvent,
    EventCalendar,
    LinearFit,
    # Returns
    annualize,
    avg_loss,
    avg_return,
    avg_win,
    # Performance
    benchmark_correlation,
    best,
    cagr,
    calmar,
    common_sense_ratio,
    comp,
    # Period analysis
    compare,
    # Utils (return conversion)
    compound_returns,
    consecutive_losses,
    consecutive_wins,
    # Timeseries (array/DataFrame outputs)
    cumulative_returns,
    # Risk
    cvar,
    distribution,
    downside_deviation,
    drawdown_details,
    drawdown_distribution,
    drawdown_stats,
    earnings_calendar,
    equity_curve,
    event_study,
    excess_returns,
    # Distribution
    expected_return,
    exponential_spread_volatility,
    exponential_volatility,
    fetch_event_calendar,
    fomc_calendar,
    gain_to_pain_ratio,
    geometric_mean,
    greeks,
    histogram,
    information_ratio,
    jarque_bera,
    kde,
    kelly_criterion,
    kurtosis,
    levered_returns,
    linear_regression,
    log_returns,
    max_drawdown,
    modified_dietz,
    monthly_returns,
    mwr,
    omega,
    outlier_loss_ratio,
    outlier_win_ratio,
    # Outlier detection
    outliers,
    outliers_iqr,
    payoff_ratio,
    period_stats,
    profit_factor,
    quarterly_returns,
    r_squared,
    recovery_factor,
    remove_outliers,
    remove_outliers_iqr,
    risk_return_ratio,
    # Rolling
    rolling_beta,
    rolling_cagr,
    rolling_correlation,
    rolling_greeks,
    rolling_sharpe,
    rolling_sortino,
    rolling_volatility,
    rolling_win_rate,
    seasonally_adjusted,
    shapiro_wilk,
    sharpe,
    simple_dietz,
    simple_returns,
    skewness,
    sortino,
    summary_stats,
    tail_ratio,
    to_drawdown_series,
    trailing_returns,
    trend,
    treynor_ratio,
    twr,
    ulcer_index,
    ulcer_performance_index,
    var,
    volatility,
    weekly_returns,
    win_rate,
    winsorize,
    worst,
    worst_periods,
    yearly_returns,
)
from nanuquant.exceptions import (
    BenchmarkMismatchError,
    EmptySeriesError,
    InsufficientDataError,
    InvalidFrequencyError,
    MetricsError,
)
from nanuquant.indicators import IndicatorsNamespace  # noqa: F401
from nanuquant.institutional import (
    # Robustness metrics
    NeweyWestResult,
    benjamini_hochberg,
    deflated_sharpe_ratio,
    detect_distribution,
    expected_max_sharpe,
    fragility,
    fragility_band,
    iota,
    iota_confidence_interval,
    minimum_track_record_length,
    newey_west_se,
    newey_west_t_test,
    oos_aggregate,
    persistence_rating,
    probabilistic_sharpe_ratio,
    purged_kfold,
    tail_profile,
    walk_forward_decay,
    walk_forward_windows,
)
from nanuquant.institutional.allocation import (
    CovarianceResult,
    equal_weight,
    ewma_cov_matrix,
    inverse_volatility,
    sample_cov_matrix,
    shrink_cov_matrix,
)
from nanuquant.institutional.portfolio import churn, effective_holdings, hhi, turnover
from nanuquant.institutional.systemic import drawdown_correlation
from nanuquant.namespace import MetricsNamespace  # noqa: F401
from nanuquant.reports import (
    MetricsReport,
    full_metrics,
    generate_html_report,
    metrics_summary,
    save_html_report,
)
from nanuquant.trades import (
    Trade,
    TradeConfig,
    TradeResult,
    calculate_single_trade_return,
    trades_to_returns,
)
from nanuquant.types import RiskFree

# QuantStats-compatible API (`import nanuquant as qs; qs.stats.sharpe(pandas_series)`).
# Imported last: it wraps the functions above.
# isort: split
from nanuquant import stats
from nanuquant.stats import Prices, Returns, extend_pandas

__all__ = [
    "CalendarEvent",
    "EventCalendar",
    "earnings_calendar",
    "fomc_calendar",
    "fetch_event_calendar",
    "event_study",
    "exponential_spread_volatility",
    "exponential_volatility",
    "seasonally_adjusted",
    "trend",
    "winsorize",
    "__version__",
    # QuantStats-compatible API
    "stats",
    "extend_pandas",
    "Prices",
    "Returns",
    # Namespace plugins (registered automatically on import)
    "MetricsNamespace",
    "IndicatorsNamespace",
    # Price indicators subpackage
    "indicators",
    # Config
    "MetricsConfig",
    "DEFAULT_CONFIG",
    "get_config",
    "set_config",
    # Exceptions
    "MetricsError",
    "EmptySeriesError",
    "InsufficientDataError",
    "BenchmarkMismatchError",
    "InvalidFrequencyError",
    # Returns
    "RiskFree",
    "excess_returns",
    "comp",
    "cagr",
    "avg_return",
    "avg_win",
    "avg_loss",
    "best",
    "worst",
    "win_rate",
    "payoff_ratio",
    "profit_factor",
    "consecutive_wins",
    "consecutive_losses",
    "levered_returns",
    # Cash-flow returns
    "twr",
    "mwr",
    "modified_dietz",
    "simple_dietz",
    "annualize",
    # Risk
    "volatility",
    "var",
    "cvar",
    "max_drawdown",
    "to_drawdown_series",
    "ulcer_index",
    "downside_deviation",
    # Performance
    "sharpe",
    "sortino",
    "calmar",
    "omega",
    "gain_to_pain_ratio",
    "ulcer_performance_index",
    "kelly_criterion",
    "tail_ratio",
    "common_sense_ratio",
    "risk_return_ratio",
    "recovery_factor",
    # Benchmark metrics
    "greeks",
    "information_ratio",
    "r_squared",
    "treynor_ratio",
    "benchmark_correlation",
    # Distribution metrics
    "skewness",
    "kurtosis",
    "jarque_bera",
    "shapiro_wilk",
    "outlier_win_ratio",
    "outlier_loss_ratio",
    "expected_return",
    "geometric_mean",
    "linear_regression",
    "LinearFit",
    "kde",
    # Rolling metrics
    "rolling_volatility",
    "rolling_sharpe",
    "rolling_sortino",
    "rolling_beta",
    "rolling_greeks",
    "rolling_cagr",
    "rolling_win_rate",
    "worst_periods",
    "rolling_correlation",
    # Outlier detection
    "outliers",
    "remove_outliers",
    "outliers_iqr",
    "remove_outliers_iqr",
    # Period analysis
    "monthly_returns",
    "distribution",
    "compare",
    "period_stats",
    "trailing_returns",
    # Timeseries (array/DataFrame outputs)
    "yearly_returns",
    "quarterly_returns",
    "weekly_returns",
    "drawdown_details",
    "drawdown_distribution",
    "drawdown_stats",
    "histogram",
    "summary_stats",
    "cumulative_returns",
    "equity_curve",
    # Utils (return conversion)
    "log_returns",
    "simple_returns",
    "compound_returns",
    # Trading metrics
    "exposure",
    "ghpr",
    "rar",
    "cpc_index",
    "serenity_index",
    "risk_of_ruin",
    "adjusted_sortino",
    "smart_sharpe",
    "smart_sortino",
    "sqn",
    "expectancy",
    "k_ratio",
    # Resampling
    "MeanDifferenceResult",
    "MonteCarloCalibration",
    "MonteCarloResult",
    "OptimalBlockLength",
    "SharpeDecision",
    "sharpe_decision",
    "OosSharpeDecisions",
    "oos_sharpe_decisions",
    "CounterexampleResult",
    "counterexample_search",
    "HorizonRisk",
    "horizon_risk",
    "ReverseStressResult",
    "StressOffset",
    "reverse_stress_test",
    "PathEpisode",
    "PathPermutationResult",
    "PathSensitivity",
    "PathSummary",
    "RealityCheckResult",
    "RomanoWolfResult",
    "SliceBootstrapResult",
    "SpaResult",
    "bootstrap_mean_difference",
    "monte_carlo",
    "monte_carlo_calibration",
    "optimal_block_length",
    "path_permutation_drawdown",
    "path_sensitivity",
    "reality_check",
    "romano_wolf",
    "slice_growth_bootstrap",
    "spa_test",
    # Institutional / Robustness metrics
    "probabilistic_sharpe_ratio",
    "minimum_track_record_length",
    "newey_west_se",
    "newey_west_t_test",
    "NeweyWestResult",
    "benjamini_hochberg",
    "tail_profile",
    "fragility",
    "fragility_band",
    # Out-of-sample evaluation
    "iota",
    "detect_distribution",
    "persistence_rating",
    "iota_confidence_interval",
    "walk_forward_windows",
    "purged_kfold",
    "oos_aggregate",
    "walk_forward_decay",
    # Concentration and turnover
    "hhi",
    "effective_holdings",
    "turnover",
    "churn",
    "drawdown_correlation",
    # Covariance and allocation
    "sample_cov_matrix",
    "shrink_cov_matrix",
    "ewma_cov_matrix",
    "equal_weight",
    "inverse_volatility",
    "CovarianceResult",
    "deflated_sharpe_ratio",
    "expected_max_sharpe",
    # Reports
    "MetricsReport",
    "full_metrics",
    "metrics_summary",
    "generate_html_report",
    "save_html_report",
    # Trade conversion
    "trades_to_returns",
    "calculate_single_trade_return",
    "Trade",
    "TradeResult",
    "TradeConfig",
]
