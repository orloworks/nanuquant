"""0.10.0: indicators (seeded EMA/RSI, Bollinger, MACD/PPO, 13612 momentum, Aroon), KDE,
histogram range, iota, tail profile, fragility and walk-forward helpers.

Each value is checked against an independent pandas/scipy/numpy computation or a hand
calculation, never against a second call of the function under test.
"""

from __future__ import annotations

import itertools
import math
from datetime import date

import numpy as np
import pandas as pd
import polars as pl
import pytest
from scipy import stats

import nanuquant as nq
from nanuquant import indicators as ind


def nan_list(s: pl.Series) -> np.ndarray:
    return s.cast(pl.Float64).fill_null(float("nan")).to_numpy()


@pytest.fixture(scope="module")
def prices() -> pl.Series:
    rng = np.random.default_rng(7)
    return pl.Series("px", 100.0 * np.cumprod(1.0 + rng.normal(0.0004, 0.012, 400)))


@pytest.fixture(scope="module")
def daily() -> tuple[pl.Series, pl.Series]:
    dates = pd.bdate_range("2020-01-31", periods=700)
    rng = np.random.default_rng(11)
    px = 50.0 * np.cumprod(1.0 + rng.normal(0.0003, 0.01, len(dates)))
    return pl.Series("px", px), pl.Series("date", dates.date.tolist(), dtype=pl.Date)


def ref_ema_sma(values: np.ndarray, period: int) -> np.ndarray:
    """pandas EWM started from the mean of the first ``period`` values."""
    out = np.full(len(values), np.nan)
    if len(values) < period:
        return out
    tail = pd.Series(values[period - 1 :].copy())
    tail.iloc[0] = values[:period].mean()
    out[period - 1 :] = tail.ewm(span=period, adjust=False).mean().to_numpy()
    return out


# --- EMA / RSI seeds -------------------------------------------------------------------------


def test_ema_sma_seed_by_hand():
    got = ind.ema(pl.Series("x", [1.0, 2.0, 3.0, 4.0, 5.0]), 2, seed="sma")
    assert got.to_list()[0] is None
    np.testing.assert_allclose(got.to_list()[1:], [1.5, 2.5, 3.5, 4.5], rtol=1e-14)


def test_ema_sma_seed_matches_pandas(prices):
    np.testing.assert_allclose(
        nan_list(ind.ema(prices, 20, seed="sma")), ref_ema_sma(prices.to_numpy(), 20), rtol=1e-12
    )


def test_ema_seed_validation():
    x = pl.Series([1.0, 2.0, 3.0])
    with pytest.raises(ValueError):
        ind.ema(x, 2, seed="bogus")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        ind.ema(x, 2, adjust=True, seed="sma")
    assert ind.ema(x, 5, seed="sma").null_count() == 3  # shorter than the period


def test_rsi_sma_seed_by_hand():
    # changes 1, 1, -1, 1; seed gain 1, loss 0 (RSI 100 at the seed); then Wilder steps of 1/2.
    got = ind.rsi(pl.Series([1.0, 2.0, 3.0, 2.0, 3.0]), 2, seed="sma")
    assert got.to_list()[:2] == [None, None]
    np.testing.assert_allclose(got.to_list()[2:], [100.0, 50.0, 75.0], rtol=1e-14)


def test_rsi_sma_seed_matches_pandas(prices):
    period = 14
    v = prices.to_numpy()
    ch = np.diff(v)
    gains, losses = np.clip(ch, 0, None), np.clip(-ch, 0, None)

    def wilder(x: np.ndarray) -> np.ndarray:
        s = pd.Series(np.concatenate([[x[:period].mean()], x[period:]]))
        return s.ewm(alpha=1 / period, adjust=False).mean().to_numpy()

    want = np.full(len(v), np.nan)
    want[period:] = 100 - 100 / (1 + wilder(gains) / wilder(losses))
    np.testing.assert_allclose(nan_list(ind.rsi(prices, period, seed="sma")), want, rtol=1e-12)


def test_rsi_sma_flat_and_rising_read_100():
    assert ind.rsi(pl.Series([0.5] * 6), 3, seed="sma").to_list()[3:] == [100.0] * 3
    assert ind.rsi(pl.Series([1.0, 2.0, 3.0, 4.0, 5.0]), 3, seed="sma").to_list()[4] == 100.0
    assert ind.rsi(pl.Series([1.0, 2.0, 3.0]), 3, seed="sma").null_count() == 3
    assert ind.rsi(pl.Series([1.0, 2.0, 3.0, 2.5]), 3, seed="sma").null_count() == 3


# --- Bollinger -------------------------------------------------------------------------------


def test_bollinger_matches_pandas(prices):
    mid, up, lo = ind.bollinger_bands(prices, 20, 2.0)
    s = prices.to_pandas()
    m, sd = s.rolling(20).mean().to_numpy(), s.rolling(20).std(ddof=0).to_numpy()
    np.testing.assert_allclose(nan_list(mid), m, rtol=1e-12)
    np.testing.assert_allclose(nan_list(up), m + 2 * sd, rtol=1e-9)
    np.testing.assert_allclose(nan_list(lo), m - 2 * sd, rtol=1e-9)
    assert (mid.name, up.name, lo.name) == ("px_middle", "px_upper", "px_lower")


def test_bollinger_uses_population_std():
    _, up, lo = ind.bollinger_bands(pl.Series([1.0, 2.0, 3.0, 4.0, 5.0]), 5, 2.0)
    assert up[-1] == pytest.approx(3 + 2 * math.sqrt(2), rel=1e-14)  # population sd is sqrt(2)
    assert lo[-1] == pytest.approx(3 - 2 * math.sqrt(2), rel=1e-14)


def test_bollinger_flat_window_has_zero_width():
    mid, up, lo = ind.bollinger_bands(pl.Series("x", [0.5] * 5), 3)
    assert up.to_list()[2:] == mid.to_list()[2:] == lo.to_list()[2:] == [0.5] * 3


def test_bollinger_expr_and_invalid_window(prices):
    df = pl.DataFrame({"px": prices})
    out = df.select(*ind.bollinger_bands(pl.col("px"), 10))
    assert out.columns == ["px_middle", "px_upper", "px_lower"]
    assert out["px_upper"].equals(ind.bollinger_bands(prices, 10)[1])
    with pytest.raises(ValueError):
        ind.bollinger_bands(prices, 0)


# --- MACD / PPO ------------------------------------------------------------------------------


@pytest.mark.parametrize("func", ["macd", "ppo"])
def test_oscillator_matches_pandas(prices, func):
    v = prices.to_numpy()
    fast, slow = ref_ema_sma(v, 12), ref_ema_sma(v, 26)
    line = (fast - slow) / slow * 100 if func == "ppo" else fast - slow
    signal = np.full(len(v), np.nan)
    signal[25:] = ref_ema_sma(line[25:], 9)
    got_line, got_sig, got_hist = getattr(ind, func)(prices)
    np.testing.assert_allclose(nan_list(got_line), line, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(nan_list(got_sig), signal, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(nan_list(got_hist), line - signal, rtol=1e-9, atol=1e-12)
    assert got_sig.null_count() == 26 + 9 - 2


def test_oscillator_validation_and_short_series():
    with pytest.raises(ValueError):
        ind.macd(pl.Series([1.0] * 40), fast=26, slow=12)
    line, sig, _ = ind.macd(pl.Series([1.0, 2.0, 3.0]))
    assert line.null_count() == sig.null_count() == 3


def test_macd_skips_missing_price(prices):
    line = ind.macd(prices.clone().scatter(50, None))[0]
    assert line[50] is None
    others = pl.Series(np.arange(prices.len()) != 50)
    want = ind.macd(prices.filter(others))[0]
    np.testing.assert_allclose(nan_list(line.filter(others)), nan_list(want))


# --- 13612 momentum --------------------------------------------------------------------------


def _months_back_ref(px: pd.Series, months: int) -> np.ndarray:
    return np.array([px.asof(d - pd.DateOffset(months=months)) for d in px.index])


@pytest.mark.parametrize("func", ["momentum_13612w", "momentum_13612u", "sma12_momentum"])
def test_momentum_matches_pandas(daily, func):
    px, dates = daily
    s = pd.Series(px.to_numpy(), index=pd.to_datetime(dates.to_list()))
    p = {m: _months_back_ref(s, m) for m in range(13)}
    r = {m: p[0] / p[m] - 1 for m in (1, 3, 6, 12)}
    want = {
        "momentum_13612w": 12 * r[1] + 4 * r[3] + 2 * r[6] + r[12],
        "momentum_13612u": (r[1] + r[3] + r[6] + r[12]) / 4,
        "sma12_momentum": 13 * p[0] / sum(p[m] for m in range(13)) - 1,
    }[func]
    got = nan_list(getattr(ind, func)(px, dates))
    np.testing.assert_allclose(got, want, rtol=1e-12)
    assert np.isnan(got[:250]).all() and np.isfinite(got[300:]).all()
    pct = nan_list(getattr(ind, func)(px, dates, percent=True))
    np.testing.assert_allclose(pct, want * 100, rtol=1e-12)


def test_13612w_is_keller_score():
    # 12 P0/P1 + 4 P0/P3 + 2 P0/P6 + P0/P12 - 19, on 1% monthly growth.
    days = pl.Series([date(2023 + m // 12, m % 12 + 1, 1) for m in range(13)])
    px = pl.Series([1.01**m for m in range(13)])
    want = 12 * 1.01 + 4 * 1.01**3 + 2 * 1.01**6 + 1.01**12 - 19
    assert ind.momentum_13612w(px, days)[-1] == pytest.approx(want, rel=1e-12)


def test_month_step_clamps_to_month_end():
    days = pl.date_range(date(2023, 1, 1), date(2024, 3, 31), eager=True)
    px = pl.Series(np.arange(1.0, days.len() + 1))  # price = day number, so P_m names its date

    def p(d: date) -> float:
        return float((days == d).arg_max()) + 1.0  # type: ignore[arg-type]

    # Mar 31 minus 1, 3, 6, 12 months: Feb 29 (clamped), Dec 31, Sep 30, Mar 31.
    lookback = [date(2024, 2, 29), date(2023, 12, 31), date(2023, 9, 30), date(2023, 3, 31)]
    p0 = p(date(2024, 3, 31))
    want = sum(p0 / p(d) - 1 for d in lookback) / 4
    assert ind.momentum_13612u(px, days)[-1] == pytest.approx(want, rel=1e-14)


def test_momentum_validation(daily):
    px, dates = daily
    with pytest.raises(ValueError):
        ind.momentum_13612w(px, dates[:-1])
    with pytest.raises(ValueError):
        ind.momentum_13612w(px, dates.reverse())
    with pytest.raises(ValueError, match="nulls"):
        ind.momentum_13612w(px, dates.clone().scatter(5, None))
    with pytest.raises(TypeError):
        ind.momentum_13612w(px, pl.Series(range(len(px))))
    with pytest.raises(TypeError):
        ind.momentum_13612w(px, pl.col("d"))


def test_sma12_flat_is_zero(daily):
    _, dates = daily
    got = ind.sma12_momentum(pl.Series([0.5] * len(dates)), dates).drop_nulls()
    assert got.len() > 0 and (got == 0.0).all()


# --- Aroon -----------------------------------------------------------------------------------


def _aroon_ref(x: np.ndarray, period: int, pick: str) -> np.ndarray:
    def one(w: np.ndarray) -> float:
        best = w.max() if pick == "max" else w.min()
        since = len(w) - 1 - np.flatnonzero(w == best)[-1]
        return 100.0 * (period - since) / period

    return pd.Series(x).rolling(period + 1).apply(one, raw=True).to_numpy()


def test_aroon_matches_pandas(prices):
    v = prices.to_numpy()
    high, low = pl.Series("h", v * 1.01), pl.Series("l", v * 0.99)
    up, down, osc = ind.aroon(high, low, 25)
    want_up, want_down = _aroon_ref(v * 1.01, 25, "max"), _aroon_ref(v * 0.99, 25, "min")
    np.testing.assert_allclose(nan_list(up), want_up)
    np.testing.assert_allclose(nan_list(down), want_down)
    np.testing.assert_allclose(nan_list(osc), want_up - want_down)
    assert (up.name, down.name, osc.name) == ("h_up", "l_down", "h_oscillator")


def test_aroon_tie_goes_to_latest_and_validation():
    up, down, _ = ind.aroon(pl.Series([1.0, 3.0, 2.0, 3.0]), pl.Series([1.0, 1.0, 2.0, 1.0]), 3)
    assert up.to_list() == [None, None, None, 100.0]
    assert down.to_list() == [None, None, None, 100.0]
    with pytest.raises(ValueError):
        ind.aroon(pl.Series([1.0, 2.0]), pl.Series([1.0]), 1)
    with pytest.raises(ValueError):
        ind.aroon(pl.Series([1.0, 2.0]), pl.Series([1.0, 2.0]), 0)
    gap = ind.aroon(pl.Series([1.0, None, 2.0, 3.0]), pl.Series([1.0, 1.0, 1.0, 1.0]), 1)[0]
    assert gap.to_list() == [None, None, None, 100.0]


@pytest.mark.parametrize(
    "name,args",
    [
        ("bollinger_bands", (20,)),
        ("macd", ()),
        ("ppo", (5, 10, 3)),
    ],
)
def test_namespace_multi_output(prices, name, args):
    df = pl.DataFrame({"px": prices})
    via_ns = df.select(*getattr(pl.col("px").ind, name)(*args))
    for got, want in zip(via_ns.get_columns(), getattr(ind, name)(prices, *args), strict=True):
        assert got.equals(want)


def test_namespace_dates_and_aroon(daily):
    px, dates = daily
    df = pl.DataFrame({"p": px, "d": dates})
    got = df.select(pl.col("p").ind.momentum_13612w(pl.col("d")))["p"]
    assert got.equals(ind.momentum_13612w(px, dates).alias("p"))
    up = df.select(pl.col("p").ind.aroon(pl.col("p"), 10)[0])["p_up"]
    assert up.equals(ind.aroon(px.alias("p"), px.alias("p"), 10)[0])


# --- KDE and histogram range -----------------------------------------------------------------


def test_kde_matches_scipy():
    r = pl.Series(np.random.default_rng(3).standard_t(4, 3000) * 0.01)  # several grid blocks
    x = r.to_numpy()
    q25, q75 = np.percentile(x, [25, 75])
    h = 0.9 * min(x.std(ddof=1), (q75 - q25) / 1.34) * len(x) ** -0.2
    pts, dens = nq.kde(r)
    grid = np.linspace(x.min() - 3 * h, x.max() + 3 * h, 512)
    np.testing.assert_allclose(pts.to_numpy(), grid, rtol=1e-12, atol=1e-15)
    want = stats.gaussian_kde(x, bw_method=h / x.std(ddof=1))(grid)
    np.testing.assert_allclose(dens.to_numpy(), want, rtol=1e-10)
    _, dens2 = nq.kde(r, points=[0.0, 0.01], bandwidth=0.005)
    np.testing.assert_allclose(
        dens2.to_numpy(), stats.norm.pdf((np.array([[0.0], [0.01]]) - x) / 0.005).mean(1) / 0.005
    )


def test_kde_edges():
    pts, dens = nq.kde(pl.Series([0.5] * 20))  # flat: no bandwidth
    assert pts.len() == 512 and (pts == 0.5).all() and dens.is_nan().all()
    _, dens = nq.kde(pl.Series([0.5, 0.5, 0.5, 0.5, 0.7]))  # IQR 0 falls back to sd
    assert dens.is_finite().all()
    assert nq.kde(pl.Series([0.01]))[1].is_nan().all()
    _, d = nq.kde(pl.Series([0.01, None, float("nan"), 0.03]), points=[0.02], bandwidth=0.01)
    assert d[0] == pytest.approx(stats.norm.pdf(1.0) / 0.01)
    with pytest.raises(ValueError):
        nq.kde(pl.Series([0.01, 0.02]), bandwidth=0.0)
    with pytest.raises(ValueError):
        nq.kde(pl.Series([0.01, 0.02]), bandwidth="scott")  # type: ignore[arg-type]


def test_histogram_range_matches_numpy_with_clamping():
    x = np.random.default_rng(5).normal(0, 0.02, 500)
    got = nq.histogram(pl.Series(x), bins=10, range=(-0.03, 0.03))
    want, edges = np.histogram(np.clip(x, -0.03, 0.03), bins=10, range=(-0.03, 0.03))
    assert got["count"].to_list() == want.tolist()
    np.testing.assert_allclose(got["bin_start"].to_numpy(), edges[:-1], atol=1e-15)
    assert got["frequency"].sum() == pytest.approx(1.0)
    dens = nq.histogram(pl.Series(x), bins=10, range=(-0.03, 0.03), density=True)["density"]
    assert (dens * 0.006).sum() == pytest.approx(1.0)


def test_histogram_range_edges():
    got = nq.histogram(pl.Series([0.5, 0.5, float("nan")]), bins=4, range=(0.5, 0.5))
    assert got["count"].to_list() == [2, 0, 0, 0]
    assert nq.histogram(pl.Series([], dtype=pl.Float64), bins=3, range=(0, 1))["count"].sum() == 0
    with pytest.raises(ValueError):
        nq.histogram(pl.Series([0.1]), range=(1.0, 0.0))
    with pytest.raises(ValueError):
        nq.histogram(pl.Series([0.1]), range=(0.0, float("inf")))
    with pytest.raises(ValueError):
        nq.histogram(pl.Series([0.1]), bins=0, range=(0.0, 1.0))


# --- iota ------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def is_values() -> np.ndarray:
    return np.random.default_rng(9).normal(1.0, 0.4, 40)


def test_iota_methods_match_scipy(is_values):
    w = math.sqrt(126 / 252)
    med = np.median(is_values)
    assert nq.iota(is_values, 1.3, 126, method="standard") == pytest.approx(
        w * (1.3 - med) / is_values.std(ddof=1), rel=1e-12
    )
    assert nq.iota(is_values, 1.3, 126, method="robust") == pytest.approx(
        w * (1.3 - med) / (stats.iqr(is_values) / 1.35), rel=1e-12
    )
    pct = stats.percentileofscore(is_values, 1.3, kind="mean") / 100
    assert nq.iota(is_values, 1.3, 126, method="percentile") == pytest.approx(
        w * stats.norm.ppf(pct), rel=1e-12
    )
    assert nq.iota(is_values, 1.3, 500, method="standard", lower_is_better=True) == pytest.approx(
        -(1.3 - med) / is_values.std(ddof=1), rel=1e-12
    )
    assert nq.iota(pl.Series(is_values), 1.3, 126) == nq.iota(
        is_values, 1.3, 126, method="standard"
    )


def test_iota_auto_picks_robust_for_fat_tails():
    x = np.random.default_rng(1).normal(0.0, 1.0, 60)
    x[:3] = [8.0, -9.0, 10.0]
    assert nq.detect_distribution(x)["fat_tails"] is True
    want = nq.iota(x, 0.5, 252, method="robust")
    assert math.isfinite(want) and nq.iota(x, 0.5, 252) == want


def test_iota_edges(is_values):
    assert math.isnan(nq.iota(is_values[:9], 1.0, 252))  # auto needs 10
    assert not math.isnan(nq.iota(is_values[:2], 1.0, 252, method="standard"))
    assert math.isnan(nq.iota([1.0, float("nan")], 1.0, 252, method="standard"))
    assert math.isnan(nq.iota([0.5] * 12, 1.0, 252))  # no spread
    assert math.isnan(nq.iota(is_values, float("nan"), 252, method="percentile"))
    assert nq.iota(is_values, float("inf"), 10) == 2.0
    assert nq.iota(is_values, float("-inf"), 10) == -2.0
    assert nq.iota(is_values, float("-inf"), 10, lower_is_better=True) == 2.0
    assert nq.iota(is_values, 99.0, 252, method="percentile") == 10.0
    assert nq.iota(is_values, -99.0, 0, method="percentile") == 0.0
    with pytest.raises(ValueError):
        nq.iota(is_values, 1.0, -1)
    with pytest.raises(ValueError):
        nq.iota(is_values, 1.0, 252, method="mean")  # type: ignore[arg-type]


def test_detect_distribution_matches_scipy(is_values):
    got = nq.detect_distribution(is_values)
    assert got["skew"] == pytest.approx(stats.skew(is_values, bias=False), rel=1e-10)
    assert got["excess_kurtosis"] == pytest.approx(stats.kurtosis(is_values, bias=False), rel=1e-10)
    assert got["method"] == "standard" and got["is_skewed"] is False
    short = nq.detect_distribution([1.0, 2.0, 3.0])
    assert math.isnan(short["skew"]) and short["method"] == "standard"
    flat = nq.detect_distribution([0.5] * 15)
    assert math.isnan(flat["excess_kurtosis"]) and flat["fat_tails"] is False


@pytest.mark.parametrize(
    "value,want",
    [(0.0, 100), (-2.0, 37), (2 * math.log(5.0), 500), (10.0, 500), (-20.0, 1), (1e9, 500)],
)
def test_persistence_rating(value, want):
    assert nq.persistence_rating(value) == want


def test_persistence_rating_not_finite():
    assert nq.persistence_rating(float("nan")) == nq.persistence_rating(float("inf")) == 100


def test_iota_confidence_interval():
    w = math.sqrt(63 / 252)
    se = w * math.sqrt(1 + (1.25 / 2) ** 2 + (0.8 / w) ** 2 / 6)
    lo, hi = nq.iota_confidence_interval(0.8, 63, 4)
    assert (lo, hi) == pytest.approx((0.8 - 1.96 * se, 0.8 + 1.96 * se), rel=1e-14)
    assert nq.iota_confidence_interval(0.8, 63, 1) == nq.iota_confidence_interval(0.8, 63, 2)
    assert all(math.isnan(v) for v in nq.iota_confidence_interval(float("nan"), 63, 4))
    assert all(math.isnan(v) for v in nq.iota_confidence_interval(0.5, 0, 4))


# --- Tail profile and fragility --------------------------------------------------------------


def test_tail_profile_by_numpy():
    r = np.random.default_rng(4).normal(0.0005, 0.01, 250)
    b = np.random.default_rng(5).normal(0.0003, 0.008, 250)
    got = nq.tail_profile(pl.Series(r), pl.Series(b))
    base = np.mean(r > b)
    keep = np.abs(r) < pd.Series(np.abs(r)).quantile(0.95)
    stripped = np.mean((r > b)[keep])
    gains = r[r > 0]
    conc = gains[gains >= pd.Series(gains).quantile(0.95)].sum() / gains.sum()
    delta = max(base - stripped, 0)
    assert got["base_win_rate"] == pytest.approx(base)
    assert got["stripped_win_rate"] == pytest.approx(stripped)
    assert got["wr_delta"] == pytest.approx(delta)
    assert got["tail_concentration"] == pytest.approx(conc)
    assert got["excess_kurtosis"] == pytest.approx(stats.kurtosis(r, fisher=True, bias=True))
    assert got["tail_score"] == pytest.approx(min(0.5 * conc + 0.5 * min(delta / 0.15, 1), 1))


def test_tail_profile_concentrated_wins():
    # Five tiny wins and one huge one: stripping the top day drops the win rate.
    r = pl.Series([0.001] * 5 + [-0.002] * 4 + [0.5])
    got = nq.tail_profile(r)
    assert got["base_win_rate"] == pytest.approx(0.6)
    assert got["stripped_win_rate"] == pytest.approx(5 / 9)
    assert got["tail_concentration"] == pytest.approx(0.5 / 0.505)


def test_tail_profile_edges():
    short = nq.tail_profile(pl.Series([0.01, -0.01, 0.02, 0.01]))
    assert all(math.isnan(v) for v in short.values())
    flat = nq.tail_profile(pl.Series([0.5] * 8))
    assert (
        flat["excess_kurtosis"] == 0.0 and flat["tail_concentration"] == 1 / 8
    )  # tied: top rank only
    assert flat["stripped_win_rate"] == flat["base_win_rate"] == 1.0  # nothing below the cutoff
    one_gain = nq.tail_profile(pl.Series([0.01, -0.01, -0.02, -0.01, -0.03]))
    assert one_gain["tail_concentration"] == 0.0
    nan_row = nq.tail_profile(  # 6 rows, 4 with both present: too few
        pl.Series([0.01, None, 0.02, -0.01, 0.03, 0.01]), pl.Series([0.0] * 5 + [float("nan")])
    )
    assert all(math.isnan(v) for v in nan_row.values())
    with pytest.raises(nq.BenchmarkMismatchError):
        nq.tail_profile(pl.Series([0.01] * 6), pl.Series([0.0] * 5))
    with pytest.raises(ValueError):
        nq.tail_profile(pl.Series([0.01] * 6), quantile=1.5)


def test_fragility_matches_weighted_cv():
    wr = np.array([0.55, 0.62, 0.48, 0.51, float("nan"), 0.7])
    n = np.array([120, 80, 200, 60, 50, 0])
    keep = ~np.isnan(wr) & (n > 0)
    mean = np.average(wr[keep], weights=n[keep])
    sd = math.sqrt(np.average((wr[keep] - mean) ** 2, weights=n[keep]))
    assert nq.fragility(wr, n) == pytest.approx(sd / mean, rel=1e-12)
    assert nq.fragility(pl.Series(wr), pl.Series(n)) == pytest.approx(sd / mean, rel=1e-12)


def test_fragility_edges():
    assert nq.fragility([0.5, 0.5], [10, 10]) == 0.0
    assert math.isnan(nq.fragility([0.0, 0.0], [10, 10]))  # mean 0: no scale
    assert nq.fragility([0.1, 0.9], [10, 10]) == pytest.approx(0.8)
    assert nq.fragility([0.0, 1.0], [3, 1]) == 1.0  # sqrt(0.1875) / 0.25 is capped
    assert math.isnan(nq.fragility([0.5], [0]))
    assert math.isnan(nq.fragility([], []))
    with pytest.raises(ValueError):
        nq.fragility([0.5, 0.6], [10])


@pytest.mark.parametrize(
    "score,band",
    [
        (0.0, "robust"),
        (0.1499, "robust"),
        (0.15, "stable"),
        (0.35, "moderate"),
        (0.55, "fragile"),
        (0.75, "very fragile"),
        (1.0, "very fragile"),
        (float("nan"), None),
    ],
)
def test_fragility_band(score, band):
    assert nq.fragility_band(score) == band


# --- Walk-forward ----------------------------------------------------------------------------


def test_walk_forward_rolling_and_expanding():
    assert nq.walk_forward_windows(10, train=4, test=2) == [
        (0, 4, 4, 6),
        (2, 6, 6, 8),
        (4, 8, 8, 10),
    ]
    assert nq.walk_forward_windows(10, train=4, test=2, step=3, embargo=1) == [
        (0, 4, 5, 7),
        (3, 7, 8, 10),
    ]
    assert nq.walk_forward_windows(10, train=4, test=2, mode="expanding") == [
        (0, 4, 4, 6),
        (0, 6, 6, 8),
        (0, 8, 8, 10),
    ]
    assert nq.walk_forward_windows(5, train=4, test=2) == []


@pytest.mark.parametrize(
    "kwargs",
    [
        {"train": 0, "test": 2},
        {"train": 2, "test": 0},
        {"train": 2, "test": 2, "step": 0},
        {"train": 2, "test": 2, "embargo": -1},
        {"train": 2.5, "test": 2},
        {"train": 2, "test": 2, "mode": "anchored"},
    ],
)
def test_walk_forward_validation(kwargs):
    with pytest.raises(ValueError):
        nq.walk_forward_windows(10, **kwargs)


def test_purged_kfold():
    folds = nq.purged_kfold(10, 3, embargo=1)
    assert [te.tolist() for _, te in folds] == [[0, 1, 2], [3, 4, 5], [6, 7, 8, 9]]
    assert [tr.tolist() for tr, _ in folds] == [
        [4, 5, 6, 7, 8, 9],
        [0, 1, 7, 8, 9],
        [0, 1, 2, 3, 4],
    ]
    plain = nq.purged_kfold(7, 7)
    assert len(plain) == 7 and all(len(te) == 1 and len(tr) == 6 for tr, te in plain)
    assert [len(te) for _, te in nq.purged_kfold(3, 5)] == [1, 1, 1]  # empty blocks skipped
    assert nq.purged_kfold(4, 2, embargo=5) == []  # every train purged away
    with pytest.raises(ValueError):
        nq.purged_kfold(10, 1)
    with pytest.raises(ValueError):
        nq.purged_kfold(10, 3, embargo=-1)


@pytest.mark.parametrize("n", [1, 7, 23, 100])
@pytest.mark.parametrize("embargo", [0, 1, 3])
def test_splitter_properties(n, embargo):
    for mode, train, test, step in itertools.product(
        ["rolling", "expanding"], [1, 5, 20], [1, 4], [None, 1, 7]
    ):
        windows = nq.walk_forward_windows(
            n, train=train, test=test, step=step, embargo=embargo, mode=mode
        )
        for k, (a, b, c, d) in enumerate(windows):
            assert 0 <= a < b and c == b + embargo and d == c + test <= n  # gap, no overlap
            assert b - a == (train if mode == "rolling" else train + k * (step or test))
        # every window that fits is produced: the next one would run past n
        last_end = windows[-1][1] if windows else train - (step or test)
        assert last_end + (step or test) + embargo + test > n
    for k in range(2, 8):
        folds = nq.purged_kfold(n, k, embargo=embargo)
        tested = np.concatenate([te for _, te in folds]) if folds else np.array([], int)
        assert len(tested) == len(set(tested.tolist()))  # no index tested twice
        if embargo == 0 and n >= 2:
            assert sorted(tested.tolist()) == list(range(n))  # every index tested exactly once
        for tr, te in folds:
            assert len(te) and len(tr) and not set(tr) & set(te)
            assert np.all(te == np.arange(te[0], te[-1] + 1))  # contiguous test block
            dist = np.abs(tr[:, None] - te[None, :]).min()
            assert dist > embargo  # purged on both sides


def test_oos_aggregate_matches_numpy():
    s = np.array([0.8, -0.2, 1.5, float("nan"), 0.3, 2.4, 0.9])
    f = s[np.isfinite(s)]
    rets = np.array([0.05, -0.02, 0.1, float("nan"), 0.01, 0.2, 0.04])
    dd = np.array([-0.1, -0.2, -0.05, -0.3, -0.15, -0.08, -0.12])
    got = nq.oos_aggregate(s, rets, dd)
    p10, p25, p50, p75, p90 = np.percentile(f, [10, 25, 50, 75, 90])
    assert got["sharpe_p10"] == pytest.approx(p10)
    assert got["sharpe_p50"] == pytest.approx(p50)
    assert got["sharpe_p90"] == pytest.approx(p90)
    assert got["sharpe_iqr"] == pytest.approx(p75 - p25)
    assert got["sharpe_stripped"] == pytest.approx(np.median(np.sort(f)[:-1]))
    assert got["consistency"] == pytest.approx(5 / 7)
    assert got["return_p10"] == pytest.approx(np.nanpercentile(rets, 10))
    assert got["return_p50"] == pytest.approx(np.nanpercentile(rets, 50))
    assert got["max_dd_p90"] == pytest.approx(np.percentile(dd, 90))


def test_oos_aggregate_edges():
    one = nq.oos_aggregate([0.7])
    assert one["sharpe_stripped"] == 0.7 and one["sharpe_iqr"] == 0.0 and one["consistency"] == 1.0
    assert math.isnan(one["return_p50"]) and math.isnan(one["max_dd_p90"])
    none = nq.oos_aggregate([float("nan"), float("nan")])
    assert math.isnan(none["sharpe_p50"]) and math.isnan(none["sharpe_stripped"])
    assert none["consistency"] == 0.0
    assert math.isnan(nq.oos_aggregate([])["consistency"])


def test_walk_forward_decay_matches_scipy():
    train = np.array([1.2, 0.8, 1.5, 2.0, 0.4, float("nan"), 1.1])
    test = np.array([0.6, 0.5, 0.9, 1.1, 0.5, 0.3, float("inf")])
    got = nq.walk_forward_decay(train, test)
    pairs = np.isfinite(train) & np.isfinite(test)
    decay = (test - train)[pairs]
    fit = stats.linregress(train[pairs], test[pairs])
    assert got["mean_decay"] == pytest.approx(decay.mean())
    assert got["median_decay"] == pytest.approx(np.median(decay))
    assert got["pct_negative"] == pytest.approx(np.mean(decay < 0))
    assert got["slope"] == pytest.approx(fit.slope)
    assert got["r_squared"] == pytest.approx(fit.rvalue**2)


def test_walk_forward_decay_edges():
    two = nq.walk_forward_decay([1.0, 2.0], [0.5, 2.5])
    assert two["mean_decay"] == 0.0 and math.isnan(two["slope"]) and math.isnan(two["r_squared"])
    flat = nq.walk_forward_decay([0.5, 0.5, 0.5], [0.1, 0.2, 0.3])  # no spread in train
    assert math.isnan(flat["slope"])
    level = nq.walk_forward_decay([1.0, 2.0, 3.0], [0.5, 0.5, 0.5])
    assert level["slope"] == 0.0 and level["r_squared"] == 0.0
    empty = nq.walk_forward_decay([float("nan")], [1.0])
    assert math.isnan(empty["mean_decay"]) and math.isnan(empty["pct_negative"])
    with pytest.raises(ValueError):
        nq.walk_forward_decay([1.0, 2.0], [1.0])
