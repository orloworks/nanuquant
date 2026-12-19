"""Institutional-grade metrics for quantitative finance.

This module provides advanced metrics used by institutional investors that go
beyond standard QuantStats functionality, including robustness testing,
volatility modeling, systemic risk measures, and execution quality metrics.
"""

from nanuquant.institutional._helpers import newey_west_se
from nanuquant.institutional.allocation import (
    CovarianceResult,
    equal_weight,
    ewma_cov_matrix,
    inverse_volatility,
    sample_cov_matrix,
    shrink_cov_matrix,
)
from nanuquant.institutional.execution import (
    ImplementationShortfallResult,
    execution_vwap,
    implementation_shortfall,
    market_impact_estimate,
    spread_cost,
    vwap_slippage,
)
from nanuquant.institutional.oos import (
    detect_distribution,
    iota,
    iota_confidence_interval,
    oos_aggregate,
    persistence_rating,
    purged_kfold,
    walk_forward_decay,
    walk_forward_windows,
)
from nanuquant.institutional.portfolio import (
    LedoitWolfResult,
    MCRResult,
    churn,
    correlation_from_covariance,
    effective_holdings,
    hhi,
    holdings_returns,
    ledoit_wolf_covariance,
    marginal_contribution_to_risk,
    portfolio_volatility,
    turnover,
)
from nanuquant.institutional.robustness import (
    NeweyWestResult,
    PSRResult,
    benjamini_hochberg,
    deflated_sharpe_ratio,
    expected_max_sharpe,
    fragility,
    fragility_band,
    minimum_track_record_length,
    newey_west_t_test,
    probabilistic_sharpe_ratio,
    tail_profile,
)
from nanuquant.institutional.systemic import (
    AbsorptionRatioResult,
    absorption_ratio,
    downside_correlation,
    drawdown_correlation,
    lower_tail_dependence,
    upside_correlation,
)
from nanuquant.institutional.var_extensions import (
    cornish_fisher_var,
    entropic_var,
    historical_var,
    modified_var,
    parametric_var,
)
from nanuquant.institutional.volatility import (
    ARCHTestResult,
    GARCHResult,
    arch_effect_test,
    garch_volatility,
)

__all__ = [
    # Robustness metrics
    "deflated_sharpe_ratio",
    "expected_max_sharpe",
    "probabilistic_sharpe_ratio",
    "minimum_track_record_length",
    "newey_west_se",
    "newey_west_t_test",
    "benjamini_hochberg",
    "NeweyWestResult",
    "PSRResult",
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
    # Volatility metrics
    "arch_effect_test",
    "garch_volatility",
    "ARCHTestResult",
    "GARCHResult",
    # Systemic metrics
    "absorption_ratio",
    "lower_tail_dependence",
    "downside_correlation",
    "upside_correlation",
    "drawdown_correlation",
    "AbsorptionRatioResult",
    # VaR extensions
    "cornish_fisher_var",
    "entropic_var",
    "historical_var",
    "modified_var",
    "parametric_var",
    # Portfolio metrics
    "holdings_returns",
    "marginal_contribution_to_risk",
    "ledoit_wolf_covariance",
    "portfolio_volatility",
    "correlation_from_covariance",
    "hhi",
    "effective_holdings",
    "turnover",
    "churn",
    "MCRResult",
    "LedoitWolfResult",
    # Covariance and allocation
    "sample_cov_matrix",
    "shrink_cov_matrix",
    "ewma_cov_matrix",
    "equal_weight",
    "inverse_volatility",
    "CovarianceResult",
    # Execution metrics
    "implementation_shortfall",
    "market_impact_estimate",
    "vwap_slippage",
    "spread_cost",
    "execution_vwap",
    "ImplementationShortfallResult",
]
