"""``nanuquant.stats``: QuantStats' API on pandas input, with nanuquant's numbers."""

from __future__ import annotations

import numpy as np
import pandas as pd
import polars as pl
import pytest

import nanuquant as nq
from nanuquant import stats
from tests.conftest import load_cached_returns

# The original QuantStats (0.0.86), the API nanuquant.stats is a drop-in for.
qs = pytest.importorskip("quantstats", reason="quantstats required for parity tests")

pytestmark = [
    pytest.mark.integration,
    pytest.mark.filterwarnings("ignore::RuntimeWarning"),
    pytest.mark.filterwarnings("ignore::FutureWarning"),
]

STRICT = {"rtol": 1e-9, "atol": 1e-12}
P = {"periods": 252}

SPY = load_cached_returns("SPY")
QQQ = load_cached_returns("QQQ")
# Opens with a loss: QuantStats 0.0.86 measures drawdown from the starting capital,
# like nanuquant (quantstats_lumi does not).
SPY_FROM_LOSS = SPY.iloc[int(np.argmax(SPY.to_numpy() < 0)) :]

# (function, kwargs): the same call on both libraries.
PARITY = [
    ("comp", {}),
    ("avg_return", {}),
    ("avg_win", {}),
    ("avg_loss", {}),
    ("best", {}),
    ("worst", {}),
    ("win_rate", {}),
    ("payoff_ratio", {}),
    ("win_loss_ratio", {}),
    ("profit_factor", {}),
    ("consecutive_wins", {}),
    ("consecutive_losses", {}),
    ("cpc_index", {}),
    ("common_sense_ratio", {}),
    ("kelly_criterion", {}),
    ("risk_of_ruin", {}),
    ("ror", {}),
    ("skew", {}),
    ("kurtosis", {}),
    ("expected_return", {}),
    ("geometric_mean", {}),
    ("ghpr", {}),
    ("outlier_win_ratio", {}),
    ("outlier_loss_ratio", {"quantile": 0.05}),
    ("tail_ratio", {}),
    ("gain_to_pain_ratio", {}),
    ("risk_return_ratio", {}),
    ("var", {"confidence": 0.99}),
    ("value_at_risk", {}),
    ("var", {"confidence": 99}),
    ("cvar", {"sigma": 2}),
    ("cvar", {"confidence": 99, "method": "historical"}),
    ("conditional_value_at_risk", {}),
    ("expected_shortfall", {}),
    ("max_drawdown", {}),
    ("ulcer_index", {}),
    ("ulcer_performance_index", {}),
    ("upi", {}),
    ("recovery_factor", {}),
    ("serenity_index", {}),
    ("volatility", P),
    ("volatility", {**P, "annualize": False}),
    ("sharpe", P),
    ("sharpe", {**P, "rf": 0.04}),
    ("sharpe", {**P, "annualize": False}),
    ("sharpe", {**P, "smart": True}),
    ("sortino", {**P, "rf": 0.04}),
    ("sortino", {**P, "smart": True}),
    ("adjusted_sortino", P),
    ("adjusted_sortino", {**P, "smart": True}),
    ("smart_sharpe", P),
    ("smart_sortino", P),
    ("calmar", P),
]


@pytest.mark.parametrize(("name", "kwargs"), PARITY, ids=[f"{n}-{k}" for n, k in PARITY])
def test_same_call_same_number_as_quantstats(name, kwargs):
    ours = getattr(stats, name)(SPY_FROM_LOSS, **kwargs)
    theirs = getattr(qs.stats, name)(SPY_FROM_LOSS, **kwargs)
    np.testing.assert_allclose(ours, theirs, **STRICT)


def test_every_exported_metric_exists_in_quantstats():
    assert set(stats.__all__) - {"Prices", "Returns"} <= set(dir(qs.stats))


def test_expected_shortfall_takes_method_by_position():
    args = (SPY, 1, 0.95, "historical")
    np.testing.assert_allclose(
        stats.expected_shortfall(*args), qs.stats.expected_shortfall(*args), **STRICT
    )


PRICES = 100 * (1 + SPY.iloc[-800:]).cumprod()


@pytest.mark.parametrize("name", ["sharpe", "max_drawdown", "cvar", "volatility"])
def test_prices_give_quantstats_numbers_on_their_returns(name):
    # QuantStats auto-detects prices; nanuquant.stats takes them only when typed.
    ours = getattr(stats, name)(nq.Prices(PRICES))
    np.testing.assert_allclose(ours, getattr(qs.stats, name)(PRICES), **STRICT)


def test_prices_work_for_every_input_kind():
    expected = stats.sharpe(nq.Prices(PRICES))
    values = PRICES.to_numpy()
    for data in (values, list(values), pl.Series(values)):
        assert stats.sharpe(nq.Prices(data)) == pytest.approx(expected, rel=1e-12)
    df = pd.DataFrame({"a": PRICES, "b": PRICES * 3})
    np.testing.assert_allclose(stats.sharpe(nq.Prices(df)).to_numpy(), [expected] * 2)
    assert stats.to_drawdown_series(nq.Prices(PRICES)).index.equals(PRICES.index[1:])
    g = stats.greeks(nq.Prices(PRICES), nq.Prices(PRICES))
    assert g["beta"] == pytest.approx(1.0)


def test_unwrapped_prices_raise_instead_of_a_wrong_number():
    with pytest.raises(ValueError, match="Prices"):
        stats.sharpe(PRICES)
    with pytest.raises(ValueError, match="Prices"):
        stats.greeks(SPY, PRICES)
    with pytest.raises(ValueError, match="Prices"):
        stats.sharpe(pd.DataFrame({"r": SPY.iloc[-800:], "px": PRICES}))


def test_typed_input_skips_the_price_check():
    # Returns with no loss and a gain over 100%, and prices whose returns look the same.
    big = [0.01, 0.02, 1.5, 0.03]
    assert stats.sharpe(nq.Returns(big)) == nq.sharpe(pl.Series(big))
    np.testing.assert_allclose(
        stats.sharpe(nq.Prices([1, 2.5, 3, 3.1])), qs.stats.sharpe(pd.Series([1, 2.5, 3, 3.1]))
    )


def test_cvar_rejects_an_unknown_method():
    with pytest.raises(ValueError, match="method"):
        stats.cvar(SPY, method="cornish")


def test_core_cvar_is_unchanged():
    # Only the QuantStats-compatible cvar moved to 0.0.86's estimator.
    assert nq.cvar(pl.Series(SPY.to_numpy())) != stats.cvar(SPY)


def test_fractional_periods_are_not_truncated():
    a = stats.greeks(SPY, SPY * 0.5 + 0.0001, periods=365.25)["alpha"]
    b = stats.greeks(SPY, SPY * 0.5 + 0.0001, periods=365)["alpha"]
    assert a != b


def test_omega_maps_rf_and_required_return():
    # quantstats_lumi.omega crashes on a Series; this is QuantStats' formula.
    rf, required = 0.02, 0.05
    excess = SPY - ((1 + rf) ** (1 / 252) - 1) - ((1 + required) ** (1 / 252) - 1)
    expected = excess[excess > 0].sum() / -excess[excess < 0].sum()
    got = stats.omega(SPY, rf=rf, required_return=required, periods=252)
    np.testing.assert_allclose(got, expected, **STRICT)


def test_paired_metrics_align_the_benchmark_on_the_returns_index():
    # QQQ has a different history; QuantStats reindexes it to the returns' dates.
    common = SPY.index.intersection(QQQ.index)
    g = stats.greeks(SPY.loc[common], QQQ, periods=252)
    want = qs.stats.greeks(SPY.loc[common], QQQ.loc[common], periods=252)
    np.testing.assert_allclose([g["alpha"], g["beta"]], [want["alpha"], want["beta"]], **STRICT)
    for name in ("information_ratio", "r_squared", "r2"):
        np.testing.assert_allclose(
            getattr(stats, name)(SPY.loc[common], QQQ),
            getattr(qs.stats, name)(SPY.loc[common], QQQ.loc[common]),
            **STRICT,
        )


def test_rolling_metrics_come_back_on_the_input_index():
    r = SPY.iloc[-600:]
    for name in ("rolling_volatility", "rolling_sharpe", "rolling_sortino"):
        ours = getattr(stats, name)(r, periods_per_year=252)
        theirs = getattr(qs.stats, name)(r, periods_per_year=252)
        assert isinstance(ours, pd.Series)
        assert ours.index.equals(r.index)
        np.testing.assert_allclose(ours.to_numpy(), theirs.to_numpy(dtype=float), rtol=1e-8)


def test_dataframe_is_computed_per_column():
    df = pd.DataFrame({"spy": SPY.iloc[-500:], "half": SPY.iloc[-500:] / 2})
    got = stats.sharpe(df)
    assert list(got.index) == ["spy", "half"]
    assert got["spy"] == pytest.approx(stats.sharpe(df["spy"]))
    dd = stats.to_drawdown_series(df)
    assert isinstance(dd, pd.DataFrame)
    assert dd.index.equals(df.index)


def test_any_1d_input_gives_the_same_number():
    values = SPY.to_numpy()[-300:]
    expected = nq.sharpe(pl.Series(values))
    for data in (values, list(values), pl.Series(values), pd.Series(values)):
        assert stats.sharpe(data) == expected


def test_missing_values_are_dropped_not_zeroed():
    r = pd.Series([0.01, np.nan, -0.02, 0.015, pd.NA, 0.005], dtype="Float64")
    clean = pd.Series([0.01, -0.02, 0.015, 0.005])
    assert stats.sharpe(r) == pytest.approx(stats.sharpe(clean))
    dd = stats.to_drawdown_series(r)
    assert len(dd) == len(r)
    assert np.isnan(dd.iloc[1])


def test_extend_pandas_adds_methods():
    nq.extend_pandas()
    assert not hasattr(pd.Series, "Prices")
    r = SPY.iloc[-500:]
    assert r.sharpe() == stats.sharpe(r)
    assert r.max_drawdown() == stats.max_drawdown(r)


@pytest.mark.parametrize(
    ("call", "arg"),
    [
        (lambda: stats.avg_return(SPY, aggregate="M"), "aggregate"),
        (lambda: stats.tail_ratio(SPY, cutoff=0.9), "cutoff"),
        (lambda: stats.cagr(SPY, rf=0.02), "rf"),
        (lambda: stats.gain_to_pain_ratio(SPY, resolution="M"), "resolution"),
    ],
)
def test_unsupported_arguments_raise_instead_of_being_ignored(call, arg):
    with pytest.raises(NotImplementedError, match=arg):
        call()
