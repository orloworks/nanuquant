"""Tests for drawdown_stats, period_stats, trailing_returns and the period tables.

Expected values are worked by hand or computed independently here with numpy,
pandas and scipy.
"""

from __future__ import annotations

import math
from datetime import date

import numpy as np
import pandas as pd
import polars as pl
import pytest
from scipy import stats as scipy_stats

import nanuquant as nq
from nanuquant.core.periods import period_stats, trailing_returns
from nanuquant.core.risk import max_drawdown
from nanuquant.core.timeseries import (
    drawdown_details,
    drawdown_stats,
    quarterly_returns,
    weekly_returns,
)

# =============================================================================
# drawdown_stats
# =============================================================================


def _episodes_numpy(r: np.ndarray) -> list[tuple[float, int]]:
    """Episodes as (depth, days), split at each strict new high of wealth."""
    wealth = np.cumprod(1 + r)
    prior_peak = np.maximum.accumulate(np.concatenate([[1.0], wealth]))[:-1]
    highs = np.flatnonzero(wealth > prior_peak)
    bounds = [-1, *highs.tolist(), len(r)]  # -1: the starting capital
    episodes = []
    for h, nxt in zip(bounds[:-1], bounds[1:], strict=True):
        peak = 1.0 if h < 0 else wealth[h]
        inside = wealth[h + 1 : nxt]
        if len(inside) and inside.min() < peak:
            episodes.append((inside.min() / peak - 1, nxt - h - 1))
    return episodes


class TestDrawdownStats:
    def test_hand_example(self) -> None:
        # wealth 1.1, 0.935, 0.8415, 0.88358, 1.14865 (new high), 1.09122
        s = drawdown_stats(pl.Series([0.10, -0.15, -0.10, 0.05, 0.30, -0.05]))
        assert s["max_dd"] == pytest.approx(0.8415 / 1.1 - 1)
        assert s["max_dd_days"] == 3
        assert s["longest_dd_days"] == 3
        assert s["current_dd"] == pytest.approx(-0.05)
        assert s["current_dd_days"] == 1
        assert s["episodes"] == 2
        assert s["avg_dd"] == pytest.approx((0.8415 / 1.1 - 1 - 0.05) / 2)
        assert s["avg_dd_days"] == 2.0

    def test_flat_days_at_the_peak_count(self) -> None:
        # peak on day 0; days 1-3 are flat, flat, down; day 4 is a new high
        s = drawdown_stats(pl.Series([0.10, 0.0, 0.0, -0.10, 0.20]))
        assert s["max_dd_days"] == 3
        assert s["current_dd_days"] == 0

    def test_loss_from_the_first_period(self) -> None:
        s = drawdown_stats(pl.Series([-0.10, 0.20]))
        assert s["max_dd"] == pytest.approx(-0.10)
        assert s["max_dd_days"] == 1
        assert s["episodes"] == 1

    def test_returning_exactly_to_the_peak_is_not_a_recovery(self) -> None:
        # wealth 1.0, 0.5, 1.0 (equal to the peak), 1.1
        s = drawdown_stats(pl.Series([0.0, -0.5, 1.0, 0.1]))
        assert s["episodes"] == 1
        assert s["max_dd_days"] == 3

    def test_ruin(self) -> None:
        s = drawdown_stats(pl.Series([-1.0, 0.5]))
        assert s["max_dd"] == -1.0
        assert s["current_dd"] == -1.0
        assert s["current_dd_days"] == 2

    def test_no_drawdown(self) -> None:
        s = drawdown_stats(pl.Series([0.01, 0.02]))
        assert s["max_dd"] == 0.0
        assert s["episodes"] == 0
        assert s["current_dd"] == 0.0

    def test_missing_values_are_dropped(self) -> None:
        gappy = drawdown_stats(pl.Series([0.1, None, -0.1, float("nan"), 0.2]))
        assert gappy == drawdown_stats(pl.Series([0.1, -0.1, 0.2]))

    def test_against_numpy_on_random_returns(self) -> None:
        r = np.random.default_rng(7).normal(0.0004, 0.012, 2000)
        episodes = _episodes_numpy(r)
        depths = [d for d, _ in episodes]
        days = [n for _, n in episodes]
        s = drawdown_stats(pl.Series(r))
        assert s["episodes"] == len(episodes)
        assert s["max_dd"] == pytest.approx(min(depths))
        assert s["max_dd"] == pytest.approx(max_drawdown(pl.Series(r)))
        assert s["max_dd_days"] == days[int(np.argmin(depths))]
        assert s["longest_dd_days"] == max(days)
        assert s["avg_dd"] == pytest.approx(np.mean(depths))
        assert s["avg_dd_days"] == pytest.approx(np.mean(days))
        # without exact returns to a peak, the episodes are drawdown_details' rows
        assert len(drawdown_details(pl.Series(r))) == len(episodes)


def test_drawdown_details_returns_every_episode_by_default() -> None:
    r = pl.Series(np.random.default_rng(1).normal(0.002, 0.01, 1000))
    everything = drawdown_details(r)
    assert len(everything) > 5
    assert everything.head(5).equals(drawdown_details(r, top_n=5))


# =============================================================================
# quarterly_returns, weekly_returns, period_stats
# =============================================================================


def _business_days(start: str, end: str) -> pd.DatetimeIndex:
    return pd.bdate_range(start, end)


def test_quarterly_and_weekly_match_pandas() -> None:
    idx = _business_days("2021-02-15", "2023-08-10")
    r = np.random.default_rng(3).normal(0.0003, 0.01, len(idx))
    dates = pl.Series(idx.date.tolist())

    s = pd.Series(1 + r, index=idx)
    q = s.groupby([idx.year, idx.quarter]).prod() - 1
    got_q = quarterly_returns(pl.Series(r), dates=dates)
    assert got_q.select("year", "quarter").rows() == list(q.index)
    np.testing.assert_allclose(got_q["return"].to_numpy(), q.to_numpy(), rtol=1e-12)

    iso = idx.isocalendar()
    w = s.groupby([iso.year.to_numpy(), iso.week.to_numpy()]).prod() - 1
    got_w = weekly_returns(pl.Series(r), dates=dates)
    assert got_w.select("year", "week").rows() == list(w.index)
    np.testing.assert_allclose(got_w["return"].to_numpy(), w.to_numpy(), rtol=1e-12)


class TestPeriodStats:
    def test_against_pandas_and_scipy(self) -> None:
        # Starts and ends mid-month: the partial first and last periods are kept.
        idx = _business_days("2019-03-14", "2023-10-17")
        r = np.random.default_rng(11).normal(0.0004, 0.011, len(idx))
        s = pd.Series(1 + r, index=idx)
        m = (s.groupby([idx.year, idx.month]).prod() - 1).to_numpy()
        q = (s.groupby([idx.year, idx.quarter]).prod() - 1).to_numpy()
        y = (s.groupby(idx.year).prod() - 1).to_numpy()

        got = period_stats(pl.Series(r), pl.Series(idx.date.tolist()))
        expected = {
            "expected_month": np.prod(1 + m) ** (1 / len(m)) - 1,
            "expected_year": np.prod(1 + y) ** (1 / len(y)) - 1,
            "best_month": m.max(),
            "worst_month": m.min(),
            "best_year": y.max(),
            "worst_year": y.min(),
            "avg_up_month": m[m > 0].mean(),
            "avg_down_month": m[m < 0].mean(),
            "month_win_rate": (m > 0).sum() / (m != 0).sum(),
            "quarter_win_rate": (q > 0).mean(),
            "year_win_rate": (y > 0).mean(),
            "month_skew": scipy_stats.skew(m, bias=False),
            "month_kurtosis": scipy_stats.kurtosis(m, bias=False),
        }
        assert got.keys() == expected.keys()
        for key, value in expected.items():
            assert got[key] == pytest.approx(value, rel=1e-10), key

    def test_flat_months_are_left_out_of_the_month_win_rate(self) -> None:
        dates = pl.Series([date(2024, 1, 31), date(2024, 2, 29), date(2024, 3, 29)])
        got = period_stats(pl.Series([0.02, -0.01, 0.0]), dates)
        assert got["month_win_rate"] == 0.5  # one up of two non-zero months
        assert got["quarter_win_rate"] == 1.0  # Q1 = 1.02 * 0.99 - 1 > 0
        assert math.isnan(got["month_kurtosis"])  # fewer than 4 months

    def test_no_dispersion_gives_nan_moments(self) -> None:
        dates = pl.Series([date(2024, m, 15) for m in range(1, 6)])
        got = period_stats(pl.Series([0.01] * 5), dates)
        assert math.isnan(got["month_skew"])
        assert math.isnan(got["month_kurtosis"])
        assert got["avg_down_month"] == 0.0

    def test_empty(self) -> None:
        got = period_stats(pl.Series([], dtype=pl.Float64), pl.Series([], dtype=pl.Date))
        assert got["expected_month"] == 0.0
        assert got["year_win_rate"] == 0.0
        assert math.isnan(got["month_skew"])


# =============================================================================
# trailing_returns
# =============================================================================


def _daily(start: str, end: str, seed: int = 5) -> tuple[pl.Series, pl.Series, pd.Series]:
    idx = pd.date_range(start, end, freq="D")
    r = np.random.default_rng(seed).normal(0.0002, 0.01, len(idx))
    return pl.Series(r), pl.Series(idx.date.tolist()), pd.Series(r, index=idx.date)


def _after(series: pd.Series, base: date) -> float:
    return float(np.prod(1 + series[series.index > base].to_numpy()) - 1)


class TestTrailingReturns:
    def test_windows_end_of_may_in_a_leap_year(self) -> None:
        r, d, s = _daily("2013-01-01", "2024-05-31")
        got = trailing_returns(r, d)
        assert got["mtd"] == pytest.approx(_after(s, date(2024, 4, 30)))
        assert got["ytd"] == pytest.approx(_after(s, date(2023, 12, 31)))
        assert got["m3"] == pytest.approx(_after(s, date(2024, 2, 29)))  # May 31 - 3 months
        assert got["m6"] == pytest.approx(_after(s, date(2023, 11, 30)))
        assert got["y1"] == pytest.approx(_after(s, date(2023, 5, 31)))
        for key, years in (("y3", 3), ("y5", 5), ("y10", 10)):
            total = _after(s, date(2024 - years, 5, 31))
            assert got[key] == pytest.approx((1 + total) ** (1 / years) - 1), key

    def test_leap_day_minus_one_year_is_february_28(self) -> None:
        r, d, s = _daily("2022-01-01", "2024-02-29")
        assert trailing_returns(r, d)["y1"] == pytest.approx(_after(s, date(2023, 2, 28)))

    def test_nan_when_history_starts_after_the_base(self) -> None:
        r, d, _ = _daily("2023-06-01", "2024-05-31")
        got = trailing_returns(r, d)
        assert math.isnan(got["y1"])  # base 2023-05-31 is before the first date
        assert not math.isnan(got["m6"])
        r, d, s = _daily("2023-05-31", "2024-05-31")
        # starting on the base date is enough; that day's return is not in the window
        assert trailing_returns(r, d)["y1"] == pytest.approx(_after(s, date(2023, 5, 31)))

    def test_mtd_and_ytd_are_never_nan(self) -> None:
        dates = pl.Series([date(2024, 3, 1)])
        got = trailing_returns(pl.Series([0.01]), dates)
        assert got["mtd"] == pytest.approx(0.01)
        assert got["ytd"] == pytest.approx(0.01)
        assert math.isnan(got["m3"])

    def test_as_of_truncates_the_history(self) -> None:
        r, d, s = _daily("2020-01-01", "2024-05-31")
        got = trailing_returns(r, d, as_of=date(2023, 3, 31))
        assert got["mtd"] == pytest.approx(
            _after(s[s.index <= date(2023, 3, 31)], date(2023, 2, 28))
        )
        r2, d2, _ = _daily("2020-01-01", "2023-03-31")
        assert got == trailing_returns(r2, d2)

    def test_missing_returns_are_dropped(self) -> None:
        dates = pl.Series([date(2024, 1, 2), date(2024, 1, 3), date(2024, 1, 4)])
        got = trailing_returns(pl.Series([0.01, None, 0.02]), dates)
        assert got["ytd"] == pytest.approx(1.01 * 1.02 - 1)

    def test_empty_is_all_nan(self) -> None:
        got = trailing_returns(pl.Series([], dtype=pl.Float64), pl.Series([], dtype=pl.Date))
        assert all(math.isnan(v) for v in got.values())


def test_new_functions_are_exported_at_top_level() -> None:
    for name in (
        "drawdown_stats",
        "period_stats",
        "trailing_returns",
        "quarterly_returns",
        "weekly_returns",
    ):
        assert callable(getattr(nq, name)), name


def test_null_dates_are_dropped():
    from datetime import date

    r = pl.Series([0.01, 0.02, 0.03])
    d = pl.Series([date(2024, 1, 2), None, date(2024, 1, 4)])
    clean_r, clean_d = pl.Series([0.01, 0.03]), pl.Series([date(2024, 1, 2), date(2024, 1, 4)])
    assert nq.quarterly_returns(r, dates=d).equals(nq.quarterly_returns(clean_r, dates=clean_d))
    for fn in (nq.trailing_returns, nq.period_stats):
        got, want = fn(r, d), fn(clean_r, clean_d)
        assert got.keys() == want.keys()
        for k in got:
            assert got[k] == want[k] or (math.isnan(got[k]) and math.isnan(want[k])), (fn, k)
