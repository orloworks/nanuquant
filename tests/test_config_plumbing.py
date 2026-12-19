"""Regression tests: risk-free and periods-per-year reach every metric that needs them."""

from __future__ import annotations

import math

import numpy as np
import polars as pl
import pytest

import nanuquant as nq
from nanuquant.config import MetricsConfig, reset_config, set_config
from nanuquant.reports.metrics import compute_performance_metrics, compute_trading_metrics


@pytest.fixture(autouse=True)
def _reset() -> None:
    reset_config()
    yield
    reset_config()


@pytest.fixture
def returns() -> pl.Series:
    rng = np.random.default_rng(7)
    # every value nonzero, so exposure is exactly 1
    values = rng.normal(0.001, 0.01, 300)
    values[values == 0] = 1e-6
    return pl.Series("r", values)


def test_ulcer_performance_index_deannualises_rf(returns: pl.Series) -> None:
    r = returns.to_numpy()
    expected = (np.prod(1 + r - 0.05 / 12) - 1) / nq.ulcer_index(returns)
    got = nq.ulcer_performance_index(returns, risk_free_rate=0.05, periods_per_year=12)
    assert got == pytest.approx(expected, rel=1e-12)


def test_serenity_deannualises_rf(returns: pl.Series) -> None:
    r = returns.to_numpy()
    base = nq.serenity_index(returns)
    got = nq.serenity_index(returns, risk_free_rate=0.05, periods_per_year=12)
    # only the numerator changes: sum(r) becomes sum(r) - n * rf / ppy
    assert got / base == pytest.approx((r.sum() - len(r) * 0.05 / 12) / r.sum(), rel=1e-12)


def test_report_passes_ppy_and_rf(returns: pl.Series) -> None:
    r = returns.to_numpy()
    trading = compute_trading_metrics(returns, risk_free_rate=0.05, periods_per_year=12)
    assert trading["rar"] == pytest.approx(np.prod(1 + r) ** (12 / len(r)) - 1, rel=1e-12)
    assert trading["serenity_index"] == pytest.approx(
        nq.serenity_index(returns, risk_free_rate=0.05, periods_per_year=12), rel=1e-12
    )
    perf = compute_performance_metrics(returns, risk_free_rate=0.05, periods_per_year=12)
    assert perf["ulcer_performance_index"] == pytest.approx(
        nq.ulcer_performance_index(returns, risk_free_rate=0.05, periods_per_year=12), rel=1e-12
    )


def test_namespace_reads_config(returns: pl.Series) -> None:
    set_config(MetricsConfig(periods_per_year=12, risk_free_rate=0.04, rolling_window=20))
    df = returns.to_frame()
    col = pl.col("r").metrics
    assert df.select(col.sharpe()).item() == pytest.approx(nq.sharpe(returns), rel=1e-12)
    assert df.select(col.sortino()).item() == pytest.approx(nq.sortino(returns), rel=1e-12)
    assert df.select(col.volatility()).item() == pytest.approx(
        returns.std() * math.sqrt(12), rel=1e-12
    )
    rolling = df.select(col.rolling_volatility()).to_series()
    assert rolling.null_count() + rolling.is_nan().sum() == 19
    # explicit arguments still win
    assert df.select(col.sharpe(periods_per_year=252, risk_free_rate=0.0)).item() == (
        pytest.approx(nq.sharpe(returns, periods_per_year=252, risk_free_rate=0.0), rel=1e-12)
    )


def test_rolling_reads_config_window(returns: pl.Series) -> None:
    r = returns.to_numpy()
    default = nq.rolling_volatility(returns)
    assert default[125] is not None and not math.isnan(default[125])
    assert default[124] is None or math.isnan(default[124])

    set_config(MetricsConfig(rolling_window=20))
    vol = nq.rolling_volatility(returns)
    assert vol[-1] == pytest.approx(np.std(r[-20:], ddof=1) * math.sqrt(252), rel=1e-10)
    assert vol[18] is None or math.isnan(vol[18])
    assert not math.isnan(vol[19])
    for fn in (nq.rolling_sharpe, nq.rolling_sortino):
        out = fn(returns)
        assert out[18] is None or math.isnan(out[18])
        assert not math.isnan(out[19])


def test_config_has_no_frequency_field() -> None:
    # removed in 0.16.0: nothing read it; annualization follows periods_per_year
    with pytest.raises(TypeError):
        MetricsConfig(frequency="W")  # type: ignore[call-arg]
    assert not hasattr(MetricsConfig(), "frequency")
