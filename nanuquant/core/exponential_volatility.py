"""Exponentially weighted volatility, adapted from gs-quant. See NOTICE."""

from __future__ import annotations

import math

import polars as pl

from nanuquant.core.utils import to_float_series
from nanuquant.core.validation import validate_returns


def _annualized_ewm_std(changes: pl.Series, beta: float, periods_per_year: int) -> pl.Series:
    if not 0 <= beta < 1:
        raise ValueError("beta must be in [0, 1)")
    if not math.isfinite(periods_per_year) or periods_per_year <= 0:
        raise ValueError("periods_per_year must be positive and finite")
    if beta == 0:
        return pl.Series(changes.name, [None] * len(changes), dtype=pl.Float64)

    # Portfolio EWMA covariance uses a zero mean and different weights. Here
    # the estimate divides the central moment by twice the sum of weight pairs.
    # Cancel their common decay before dividing, including after a long gap.
    alpha = 1 - beta
    scale = math.sqrt(periods_per_year)
    mean: float | None = None
    estimate: float | None = None
    old_weight = 1.0
    variance = 0.0
    weight_pairs = 0.0
    output: list[float | None] = []
    for change in changes.to_list():
        if mean is not None:
            old_weight *= beta
        if change is not None and math.isfinite(change):
            if mean is None:
                mean = change
            else:
                prior_share = old_weight / (old_weight + alpha)
                new_share = alpha / (old_weight + alpha)
                delta = change - mean
                mean += new_share * delta
                variance_term = variance + new_share * delta**2
                pair_term = prior_share * weight_pairs + new_share
                estimate = math.sqrt(variance_term / (2 * pair_term)) * scale
                variance = prior_share * variance_term
                weight_pairs = prior_share * pair_term
                old_weight = 1.0
        output.append(estimate)
    return pl.Series(changes.name, output, dtype=pl.Float64)


def exponential_volatility(
    prices: pl.Series,
    beta: float = 0.75,
    *,
    periods_per_year: int = 252,
) -> pl.Series:
    """Annualized exponentially weighted sample volatility of simple returns, in percent.

    Missing and non-positive prices leave a gap in returns. Gaps age the weights
    and carry the last volatility. At beta zero the sample estimate is undefined.
    """
    clean = to_float_series(validate_returns(prices, allow_empty=True, drop_nulls=False))
    clean = clean.set(~clean.is_finite() | (clean <= 0), None)
    returns = clean / clean.shift() - 1
    return (_annualized_ewm_std(returns, beta, periods_per_year) * 100).alias(prices.name)


def exponential_spread_volatility(
    spreads: pl.Series,
    beta: float = 0.75,
    *,
    periods_per_year: int = 252,
) -> pl.Series:
    """Annualized exponentially weighted sample volatility of changes, in spread units."""
    clean = to_float_series(validate_returns(spreads, allow_empty=True, drop_nulls=False))
    clean = clean.set(~clean.is_finite(), None)
    return _annualized_ewm_std(clean.diff(), beta, periods_per_year).alias(spreads.name)
