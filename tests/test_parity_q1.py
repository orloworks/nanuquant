"""Edge cases for Newey-West, Benjamini-Hochberg, concentration, rolling CAGR/win rate/correlation,
regression, trend clarity and the opt-in conventions (sortino ddof, cvar strict, streak zeros,
information-ratio annualization, CAGR alpha)."""

import math

import numpy as np
import polars as pl
import pytest

import nanuquant as nq
from nanuquant import indicators as ind

NAN = float("nan")


def nan_eq(got: list[float | None], want: list[float | None]) -> bool:
    def norm(v: float | None) -> float | None:
        return None if v is None or (isinstance(v, float) and math.isnan(v)) else round(v, 12)

    return [norm(v) for v in got] == [norm(v) for v in want]


# --- Newey-West ------------------------------------------------------------------------------


@pytest.mark.parametrize("values", [[], [0.01], [NAN, 0.02], [None, None]])
def test_newey_west_too_short_is_nan(values):
    res = nq.newey_west_t_test(pl.Series(values, dtype=pl.Float64))
    assert math.isnan(res.t_stat) and math.isnan(res.p_value)
    assert res.lags == 0


def test_newey_west_flat_series():
    assert nq.newey_west_t_test(pl.Series([0.002] * 50))[:2] == (0.0, 1.0)


def test_newey_west_drops_missing():
    clean = [0.01, -0.02, 0.03, 0.005, -0.01] * 20
    gappy = clean[:10] + [None] + clean[10:]
    assert nq.newey_west_t_test(pl.Series(gappy)) == nq.newey_west_t_test(pl.Series(clean))


def test_newey_west_zero_lags_is_plain_t():
    x = np.array([0.01, -0.02, 0.03, 0.005, -0.01, 0.02, 0.0, -0.004])
    res = nq.newey_west_t_test(pl.Series(x), lags=0)
    plain = x.mean() / (x.std(ddof=0) / math.sqrt(len(x)))
    assert res.lags == 0
    assert math.isclose(res.t_stat, plain, rel_tol=1e-12)


def test_newey_west_lag_default_and_clamp():
    x = pl.Series([0.01, -0.02, 0.03, 0.005, -0.01] * 100)  # n = 500
    assert nq.newey_west_t_test(x).lags == math.floor(4 * 5 ** (2 / 9))
    assert nq.newey_west_t_test(pl.Series([0.01, -0.02, 0.03]), lags=10).lags == 2
    assert nq.newey_west_t_test(x, lags=-3).lags == 0


def test_newey_west_p_is_one_tailed():
    x = pl.Series([0.01, -0.005, 0.02, 0.0, 0.015] * 40)
    res = nq.newey_west_t_test(x)
    assert res.t_stat > 0
    assert math.isclose(res.p_value, 0.5 * math.erfc(res.t_stat / math.sqrt(2)), rel_tol=1e-9)


# --- Benjamini-Hochberg ----------------------------------------------------------------------


def test_bh_textbook_values():
    got = nq.benjamini_hochberg([0.01, 0.04, 0.03, 0.005]).to_list()
    assert nan_eq(got, [0.02, 0.04, 0.04, 0.02])


def test_bh_missing_values_leave_the_family():
    got = nq.benjamini_hochberg(pl.Series([0.01, None, 0.04, NAN])).to_list()
    assert nan_eq(got, [0.02, None, 0.04, None])


@pytest.mark.parametrize("values", [[], [NAN, NAN], pl.Series([None, None], dtype=pl.Float64)])
def test_bh_empty_or_all_missing(values):
    got = nq.benjamini_hochberg(values)
    assert got.dtype == pl.Float64
    assert len(got) == len(values)
    assert all(math.isnan(v) for v in got.to_list())


def test_bh_caps_at_one_and_keeps_single_value():
    assert nq.benjamini_hochberg([0.9, 0.95]).to_list() == [0.95, 0.95]
    assert nq.benjamini_hochberg([0.3]).to_list() == [0.3]


@pytest.mark.parametrize("bad", [[0.5, 1.2], [-0.1]])
def test_bh_rejects_out_of_range(bad):
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        nq.benjamini_hochberg(bad)


# --- Concentration and turnover --------------------------------------------------------------


def test_concentration_does_not_normalise():
    w = [0.6, 0.3]  # sums to 0.9
    assert math.isclose(nq.hhi(w), 0.45)
    assert math.isclose(nq.effective_holdings(w), 1 / 0.45)


def test_concentration_of_zero_weights():
    assert nq.hhi([0.0, 0.0]) == 0.0
    assert math.isnan(nq.effective_holdings([0.0, 0.0]))
    assert math.isnan(nq.effective_holdings([]))


def test_concentration_accepts_series_and_propagates_missing():
    assert math.isclose(nq.hhi(pl.Series([0.5, 0.5])), 0.5)
    assert math.isnan(nq.hhi(pl.Series([0.5, None])))


def test_turnover():
    assert math.isclose(nq.turnover([0.6, 0.4, 0.0], [0.5, 0.3, 0.2]), 0.2)
    assert nq.turnover([1.0, 0.0], [0.0, 1.0]) == 1.0
    with pytest.raises(ValueError, match="length"):
        nq.turnover([0.5, 0.5], [1.0])
    with pytest.raises(ValueError, match="one-dimensional"):
        nq.hhi([[0.5, 0.5]])


# --- Rolling CAGR, win rate, correlation -----------------------------------------------------


def test_rolling_cagr_matches_cagr_on_each_window():
    r = pl.Series([0.01, -0.02, 0.015, 0.005, -0.01, 0.02])
    got = nq.rolling_cagr(r, rolling_period=4, periods_per_year=252).to_list()
    assert got[:3] == [None] * 3
    for end in range(3, 6):
        window = r[end - 3 : end + 1]
        want = abs(float((1 + window).product())) ** (252 / 4) - 1
        assert math.isclose(got[end], want, rel_tol=1e-12)


def test_rolling_cagr_ruin_and_missing():
    r = pl.Series([0.01, -1.0, 0.02, None, 0.01, 0.01])
    got = nq.rolling_cagr(r, rolling_period=2).to_list()
    assert got[:3] == [None, -1.0, -1.0]
    assert got[3] is None and got[4] is None
    assert got[5] is not None


def test_rolling_short_series_all_null():
    r = pl.Series([0.01, 0.02])
    assert nq.rolling_cagr(r, rolling_period=3).to_list() == [None, None]
    assert nq.rolling_win_rate(r, rolling_period=3).to_list() == [None, None]
    assert nq.rolling_correlation(r, r, rolling_period=3).to_list() == [None, None]
    assert nq.rolling_cagr(pl.Series([], dtype=pl.Float64), rolling_period=3).to_list() == []


def test_rolling_win_rate_counts_zeros_and_skips_missing_windows():
    r = pl.Series([0.01, 0.0, -0.01, None, 0.02, 0.03])
    assert nan_eq(
        nq.rolling_win_rate(r, rolling_period=2).to_list(),
        [None, 0.5, 0.0, None, None, 1.0],
    )


def test_rolling_correlation_flat_window_is_nan_and_missing_is_null():
    r = pl.Series([0.01, 0.01, 0.01, 0.02, -0.01, 0.03, None, 0.01])
    b = pl.Series([0.02, 0.01, 0.03, 0.04, -0.02, 0.06, 0.01, 0.02])
    got = nq.rolling_correlation(r, b, rolling_period=3).to_list()
    assert got[:2] == [None, None]
    assert math.isnan(got[2])  # r flat over [0, 3)
    assert math.isclose(got[5], 1.0, rel_tol=1e-9)  # b = 2r over [3, 6)
    assert got[6] is None and got[7] is None


def test_rolling_correlation_on_level_data_matches_numpy():
    rng = np.random.default_rng(0)
    a = 1e8 + rng.normal(size=60)
    b = 2 * a + rng.normal(size=60)
    got = nq.rolling_correlation(pl.Series(a), pl.Series(b), rolling_period=10).to_list()
    want = [np.corrcoef(a[i - 9 : i + 1], b[i - 9 : i + 1])[0, 1] for i in range(9, 60)]
    assert np.allclose(got[9:], want, rtol=1e-9, atol=0)
    assert max(abs(x) for x in got[9:]) <= 1.0


# --- Regression and trend clarity ------------------------------------------------------------


def test_linear_regression_degenerate():
    for values in ([], [1.0], [NAN, 2.0, None]):
        fit = nq.linear_regression(pl.Series(values, dtype=pl.Float64))
        assert math.isnan(fit.slope) and math.isnan(fit.intercept) and fit.r_squared == 0.0
    flat = nq.linear_regression(pl.Series([2.0, 2.0, 2.0]))
    assert flat == nq.LinearFit(0.0, 2.0, 0.0)


def test_linear_regression_skips_missing_but_keeps_index():
    fit = nq.linear_regression(pl.Series([1.0, None, 5.0, NAN, 9.0]))
    assert fit == nq.LinearFit(2.0, 1.0, 1.0)


def test_trend_clarity():
    p = pl.Series([1.0, 2, 3, 4, 4, 4, 5, None, 7, 8, 9])
    assert nan_eq(
        ind.trend_clarity(p, 3).to_list(),
        [None, None, 1.0, 1.0, 0.75, None, 0.75, None, None, None, 1.0],
    )
    with pytest.raises(ValueError, match="at least 3"):
        ind.trend_clarity(p, 2)
    df = pl.DataFrame({"p": [1.0, 3.0, 2.0, 4.0]})
    assert df.select(pl.col("p").ind.trend_clarity(4)).item(3, 0) == pytest.approx(0.64)


@pytest.mark.parametrize("level", [0.1, 0.7, 3.3, 100.1])
@pytest.mark.parametrize("period", [3, 7])
def test_trend_clarity_flat_inexact_constant_is_null(level, period):
    assert ind.trend_clarity(pl.Series([level] * 20), period).drop_nulls().len() == 0


# --- Opt-in conventions ----------------------------------------------------------------------


def test_sortino_ddof():
    r = pl.Series([0.01, -0.02, 0.015, -0.005, 0.02])
    n = len(r)
    assert math.isclose(
        nq.sortino(r, ddof=1), nq.sortino(r) * math.sqrt((n - 1) / n), rel_tol=1e-12
    )
    assert nq.sortino(pl.Series([0.01]), ddof=1) == 0.0


@pytest.mark.parametrize("level", [0.01, 0.5, 0.0])
def test_cvar_strict_falls_back_to_var(level):
    flat = pl.Series([level] * 20)
    assert nq.cvar(flat, strict=True) == nq.var(flat)


@pytest.mark.parametrize("level", [0.5, 0.0, -0.25])
def test_var_of_zero_std_series_is_its_mean(level):
    # std is exactly 0 here on every platform; scipy's ppf would return NaN
    assert nq.var(pl.Series([level] * 20)) == level


def test_cvar_strict_excludes_the_cutoff():
    r = pl.Series([-0.05, -0.01, 0.0, 0.01, 0.02] * 10)
    threshold = nq.var(r)
    want = float(r.filter(r < threshold).mean())  # type: ignore[arg-type]
    assert nq.cvar(r, strict=True) == want


def test_streak_zeros():
    r = pl.Series([0.01, 0.0, 0.02, -0.01, 0.0, -0.02, -0.01])
    assert nq.consecutive_wins(r) == 1
    assert nq.consecutive_wins(r, zeros="skip") == 2
    assert nq.consecutive_losses(r) == 2
    assert nq.consecutive_losses(r, zeros="skip") == 3
    with pytest.raises(ValueError, match="zeros"):
        nq.consecutive_wins(r, zeros="keep")  # type: ignore[arg-type]


def test_information_ratio_annualize():
    r = pl.Series([0.01, -0.02, 0.015, -0.005, 0.02])
    b = pl.Series([0.005, -0.01, 0.01, 0.0, 0.01])
    assert math.isclose(
        nq.information_ratio(r, b, annualize=True),
        nq.information_ratio(r, b) * math.sqrt(252),
        rel_tol=1e-12,
    )


def test_greeks_cagr_alpha():
    r = pl.Series([0.01, -0.02, 0.015, -0.005, 0.02] * 10)
    b = pl.Series([0.005, -0.01, 0.01, 0.0, 0.01] * 10)
    alpha, beta = nq.greeks(r, b, alpha_method="cagr")
    assert beta == nq.greeks(r, b)[1]
    assert math.isclose(alpha, nq.cagr(r) - beta * nq.cagr(b), rel_tol=1e-12)
    with pytest.raises(ValueError, match="alpha_method"):
        nq.greeks(r, b, alpha_method="median")  # type: ignore[arg-type]


def test_namespace_passthroughs():
    df = pl.DataFrame({"r": [0.01, 0.0, -0.01, 0.02]})
    col = pl.col("r").metrics
    assert df.select(col.rolling_win_rate(rolling_period=2))["r"].to_list() == [
        None,
        0.5,
        0.0,
        0.5,
    ]
    assert nan_eq(
        df.select(col.rolling_cagr(rolling_period=2))["r"].to_list(),
        nq.rolling_cagr(df["r"], rolling_period=2).to_list(),
    )
    df2 = pl.DataFrame({"r": [0.1, 0.0, 0.1]})
    assert df2.select(pl.col("r").metrics.consecutive_wins(zeros="skip")).item() == 2
    assert df2.select(pl.col("r").metrics.consecutive_wins()).item() == 1
    assert df.select(col.sortino(ddof=1)).item() == nq.sortino(df["r"], ddof=1)
    assert df.select(col.cvar(strict=True)).item() == nq.cvar(df["r"], strict=True)
