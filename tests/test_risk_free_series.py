"""Risk-free as a per-period series (e.g. daily BIL returns), alongside the annual rate."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import polars as pl
import pytest
import quantstats as qs

import nanuquant as nq
from nanuquant.exceptions import MetricsError


@pytest.fixture(scope="module")
def returns(polars_returns: pl.Series) -> pl.Series:
    return polars_returns


@pytest.fixture(scope="module")
def rf(returns: pl.Series) -> pl.Series:
    # A varying cash yield: 4-5% a year, daily.
    i = np.arange(len(returns))
    return pl.Series("rf", (0.04 + 0.01 * np.sin(i / 50)) / 252)


@pytest.fixture(scope="module")
def excess(returns: pl.Series, rf: pl.Series) -> pl.Series:
    return nq.excess_returns(returns, rf)


def _with_null(series: pl.Series, index: int) -> pl.Series:
    return series.clone().scatter(index, None)  # scatter mutates in place


class TestExcessReturns:
    def test_deannualizes_a_scalar_rate(self) -> None:
        out = nq.excess_returns(pl.Series([0.01, 0.02]), 0.0252, periods_per_year=252)
        assert out.to_list() == pytest.approx([0.0099, 0.0199], abs=1e-15)

    def test_fills_rf_gaps_and_keeps_missing_returns(self) -> None:
        out = nq.excess_returns(
            pl.Series([0.01, float("nan"), 0.03, None, 0.05]),
            pl.Series([None, 0.002, float("nan"), 0.001, None]),
        )
        assert out[0] == pytest.approx(0.008, abs=1e-15)  # leading gap: first value
        assert out[2] == pytest.approx(0.028, abs=1e-15)  # NaN: prior value
        assert out[4] == pytest.approx(0.049, abs=1e-15)  # null: prior value
        assert out[1] is None and out[3] is None

    def test_rejects_a_series_with_no_values(self) -> None:
        with pytest.raises(MetricsError):
            nq.excess_returns(pl.Series([0.01, 0.02]), pl.Series([None, float("nan")]))
        assert (
            nq.excess_returns(
                pl.Series([], dtype=pl.Float64), pl.Series([], dtype=pl.Float64)
            ).len()
            == 0
        )

    def test_rejects_a_series_of_the_wrong_length(self) -> None:
        with pytest.raises(MetricsError, match="length"):
            nq.excess_returns(pl.Series([0.01, 0.02]), pl.Series([0.001]))

    def test_rejects_an_array_rather_than_reading_it_as_rates(self) -> None:
        with pytest.raises(TypeError):
            nq.excess_returns(pl.Series([0.01, 0.02]), np.array([0.001, 0.001]))  # type: ignore[arg-type]
        with pytest.raises(TypeError):
            nq.sharpe(pl.Series([0.01, 0.02, -0.01]), risk_free_rate=[0.0] * 3)  # type: ignore[arg-type]

    def test_rate_zero_returns_the_returns(self) -> None:
        r = pl.Series([0.01, -0.02])
        assert nq.excess_returns(r).to_list() == r.to_list()


class TestMetricsWithSeries:
    def test_sharpe_is_mean_over_std_of_excess(
        self, returns: pl.Series, rf: pl.Series, excess: pl.Series
    ) -> None:
        expected = excess.mean() / excess.std(ddof=1) * math.sqrt(252)  # type: ignore[operator]
        assert nq.sharpe(returns, risk_free_rate=rf) == pytest.approx(expected, rel=1e-12)
        assert nq.sharpe(returns, risk_free_rate=rf) == nq.sharpe(excess, risk_free_rate=0.0)

    @pytest.mark.parametrize("metric", [nq.sharpe, nq.sortino, nq.omega])
    def test_constant_series_matches_the_annual_rate(self, returns: pl.Series, metric) -> None:
        flat = pl.Series([0.05 / 252] * len(returns))
        assert metric(returns, risk_free_rate=flat) == pytest.approx(
            metric(returns, risk_free_rate=0.05), rel=1e-12
        )

    @pytest.mark.parametrize("metric", [nq.sortino, nq.omega])
    def test_equals_the_call_on_presubtracted_returns(
        self, returns: pl.Series, rf: pl.Series, excess: pl.Series, metric
    ) -> None:
        assert metric(returns, risk_free_rate=rf) == metric(excess, risk_free_rate=0.0)

    def test_a_missing_rf_day_uses_the_prior_day(self, returns: pl.Series, rf: pl.Series) -> None:
        filled = rf.clone().scatter(10, rf[9])
        assert nq.sharpe(returns, risk_free_rate=_with_null(rf, 10)) == nq.sharpe(
            returns, risk_free_rate=filled
        )

    def test_rolling_stays_positional(
        self, returns: pl.Series, rf: pl.Series, excess: pl.Series
    ) -> None:
        w = 20
        for metric in (nq.rolling_sharpe, nq.rolling_sortino):
            assert metric(returns, risk_free_rate=rf, rolling_period=w).equals(
                metric(excess, rolling_period=w)
            )
            filled = rf.clone().scatter(30, rf[29])
            assert metric(returns, risk_free_rate=_with_null(rf, 30), rolling_period=w).equals(
                metric(returns, risk_free_rate=filled, rolling_period=w)
            )

    def test_length_mismatch_raises(self, returns: pl.Series, rf: pl.Series) -> None:
        with pytest.raises(MetricsError):
            nq.sharpe(returns, risk_free_rate=rf.slice(1))
        with pytest.raises(MetricsError):
            nq.rolling_sharpe(returns, risk_free_rate=rf.slice(1))


class TestWrappers:
    def test_namespace_passes_a_series(self, returns: pl.Series, rf: pl.Series) -> None:
        df = pl.DataFrame({"r": returns})
        got = df.select(pl.col("r").metrics.sharpe(risk_free_rate=rf)).item()
        assert got == nq.sharpe(returns, risk_free_rate=rf, periods_per_year=252)
        rolling = df.select(
            pl.col("r").metrics.rolling_sortino(risk_free_rate=rf, rolling_period=20)
        )
        assert rolling["r"].equals(
            nq.rolling_sortino(returns, risk_free_rate=rf, rolling_period=20)
        )

    @pytest.mark.parametrize("name", ["sharpe", "sortino", "smart_sharpe", "omega"])
    def test_stats_takes_a_rate_series_like_quantstats(
        self, sample_returns: pd.Series, name: str
    ) -> None:
        # QuantStats reads a series rf as annual rates by date, de-annualised per period.
        annual = pd.Series(
            0.04 + 0.01 * np.sin(np.arange(len(sample_returns)) / 50), index=sample_returns.index
        )
        got = getattr(nq.stats, name)(sample_returns, rf=annual)
        expected = getattr(qs.stats, name)(sample_returns, rf=annual)
        assert got == pytest.approx(expected, rel=1e-9)
        # Sparse (monthly) rates go through QuantStats' reindex + ffill/bfill.
        monthly = annual.iloc[5::21]
        got = getattr(nq.stats, name)(sample_returns, rf=monthly)
        expected = getattr(qs.stats, name)(sample_returns, rf=monthly)
        assert got == pytest.approx(expected, rel=1e-9)

    @pytest.mark.parametrize("fn", [nq.smart_sharpe, nq.smart_sortino, nq.adjusted_sortino])
    def test_rate_only_metrics_reject_a_series(self, returns: pl.Series, rf: pl.Series, fn) -> None:
        with pytest.raises(TypeError, match="excess_returns"):
            fn(returns, risk_free_rate=rf)

    def test_stats_unsupported_rf_series_raises_not_implemented(
        self, sample_returns: pd.Series
    ) -> None:
        with pytest.raises(NotImplementedError):
            nq.stats.rolling_sharpe(sample_returns, rf=sample_returns * 0)
