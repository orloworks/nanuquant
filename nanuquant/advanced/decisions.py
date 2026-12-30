"""Exact threshold decisions for daily, zero-rate sample Sharpe."""

from __future__ import annotations

import math
from collections.abc import Iterable
from typing import Literal, NamedTuple

import numpy as np
import polars as pl
from numpy.typing import NDArray

from nanuquant.advanced._exact import sharpe_relation
from nanuquant.core.validation import validate_min_length, validate_returns
from nanuquant.exceptions import EmptySeriesError, MetricsError

_Comparison = Literal["gt", "gte"]


class SharpeDecision(NamedTuple):
    """Relation is the sign of Sharpe minus threshold, absent for a constant sample."""

    relation: int | None
    passed: bool | None
    reason: str | None
    observations: int
    threshold: float
    comparison: _Comparison
    method: str
    periods_per_year: int = 252
    risk_free_rate: float = 0.0
    ddof: int = 1


class OosSharpeDecisions(NamedTuple):
    """Exact decisions in window order. Consistency uses all windows."""

    decisions: tuple[SharpeDecision, ...]
    total: int
    passed_count: int
    undefined_count: int
    consistency: float


def _relation(values: NDArray[np.float64], threshold: float) -> tuple[int, str]:
    relation = sharpe_relation(values.tolist(), threshold)
    return relation, "exact_moments" if threshold else "exact_sum"


def sharpe_decision(
    returns: pl.Series, *, threshold: float = 0.0, comparison: _Comparison = "gt"
) -> SharpeDecision:
    """Compare annualized Sharpe with a finite cutoff using exact binary64 inputs.

    Use zero risk-free rate, 252 periods and sample variance regardless of
    global settings. Reject gaps. A constant sample yields an undefined verdict.
    """
    if not isinstance(returns, pl.Series):
        raise TypeError("Expected a Polars Series")
    if isinstance(threshold, bool) or not isinstance(
        threshold, (int, float, np.floating, np.integer)
    ):
        raise MetricsError("Threshold must be finite")
    try:
        t = float(threshold)
    except OverflowError as exc:
        raise MetricsError("Threshold must be finite") from exc
    if not math.isfinite(t):
        raise MetricsError("Threshold must be finite")
    if comparison not in ("gt", "gte"):
        raise MetricsError("Comparison must be gt or gte")
    data = validate_returns(returns, drop_nulls=False).cast(pl.Float64)
    validate_min_length(data, 2, "sharpe_decision")
    values = data.to_numpy()
    if not np.isfinite(values).all():
        raise MetricsError("Sharpe decisions require finite returns without gaps")
    if (values == values[0]).all():
        return SharpeDecision(None, None, "zero_variance", len(data), t, comparison, "constant")
    relation, method = _relation(values, t)
    passed = relation > 0 if comparison == "gt" else relation >= 0
    return SharpeDecision(relation, passed, None, len(data), t, comparison, method)


def oos_sharpe_decisions(
    windows: Iterable[pl.Series], *, threshold: float = 0.0, comparison: _Comparison = "gt"
) -> OosSharpeDecisions:
    """Count passes over all supplied windows, including undefined windows in the denominator."""
    rows = tuple(sharpe_decision(x, threshold=threshold, comparison=comparison) for x in windows)
    if not rows:
        raise EmptySeriesError("Expected at least one out-of-sample window")
    passed = sum(row.passed is True for row in rows)
    undefined = sum(row.passed is None for row in rows)
    return OosSharpeDecisions(rows, len(rows), passed, undefined, passed / len(rows))
