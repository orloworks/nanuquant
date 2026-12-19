"""Tests for drawdown_stats' underwater fields, distribution's per-period stats and
histograms, and worst_periods.

Expected values are worked by hand or recomputed here with plain loops and numpy.
"""

from __future__ import annotations

import math
import warnings
from datetime import date, timedelta

import numpy as np
import polars as pl
import pytest

import nanuquant as nq

NAN = float("nan")
TOL = 1e-12


# =============================================================================
# drawdown_stats: time_underwater, avg_underwater
# =============================================================================


def _underwater_loop(values: list[float | None]) -> tuple[float, float]:
    """Both fields from a direct loop over to_drawdown_series of the observed returns."""
    observed = [v for v in values if v is not None and not math.isnan(v)]
    if not observed:
        return 0.0, 0.0
    dd = nq.to_drawdown_series(pl.Series(observed, dtype=pl.Float64)).to_list()
    return sum(1 for d in dd if d < 0) / len(dd), sum(dd) / len(dd)


class TestUnderwater:
    def test_hand_example(self) -> None:
        # drawdowns 0, -0.15, -0.235, 0.883575/1.1 - 1, 0 (new high), -0.05
        s = nq.drawdown_stats(pl.Series([0.10, -0.15, -0.10, 0.05, 0.30, -0.05]))
        assert s["time_underwater"] == pytest.approx(4 / 6, abs=TOL)
        want = (0.935 / 1.1 - 1 + 0.8415 / 1.1 - 1 + 0.883575 / 1.1 - 1 - 0.05) / 6
        assert s["avg_underwater"] == pytest.approx(want, abs=TOL)

    def test_flat_periods_at_the_peak_are_not_underwater(self) -> None:
        # one 3-day episode (flat, flat, down) but only one period under water
        s = nq.drawdown_stats(pl.Series([0.10, 0.0, 0.0, -0.10, 0.20]))
        assert s["max_dd_days"] == 3
        assert s["time_underwater"] == 1 / 5
        assert s["avg_underwater"] == pytest.approx(-0.10 / 5, abs=TOL)

    def test_exact_return_to_the_peak_is_not_underwater(self) -> None:
        # wealth 1.0, 0.5, 1.0 (equal to the peak), 1.1
        s = nq.drawdown_stats(pl.Series([0.0, -0.5, 1.0, 0.1]))
        assert s["time_underwater"] == 1 / 4
        assert s["avg_underwater"] == -0.5 / 4

    def test_ruin(self) -> None:
        s = nq.drawdown_stats(pl.Series([-1.0, 0.5]))
        assert s["time_underwater"] == 1.0
        assert s["avg_underwater"] == -1.0

    def test_no_drawdown(self) -> None:
        s = nq.drawdown_stats(pl.Series([0.01, 0.02]))
        assert s["time_underwater"] == 0.0
        assert s["avg_underwater"] == 0.0

    @pytest.mark.parametrize("values", [[], [None, NAN]])
    def test_empty(self, values: list[float | None]) -> None:
        s = nq.drawdown_stats(pl.Series(values, dtype=pl.Float64))
        assert s["time_underwater"] == 0.0
        assert s["avg_underwater"] == 0.0

    def test_missing_values_are_dropped(self) -> None:
        gappy = nq.drawdown_stats(pl.Series([0.1, None, -0.1, NAN, 0.2]))
        assert gappy == nq.drawdown_stats(pl.Series([0.1, -0.1, 0.2]))
        assert gappy["time_underwater"] == 1 / 3

    @pytest.mark.parametrize("seed", range(20))
    def test_against_a_loop_over_the_drawdown_series(self, seed: int) -> None:
        rng = np.random.default_rng(seed)
        n = int(rng.integers(1, 300))
        values: list[float | None] = rng.normal(0.0, 0.02, n).round(3).tolist()
        for i in rng.choice(n, size=n // 10, replace=False):
            values[int(i)] = None if rng.random() < 0.5 else NAN
        s = nq.drawdown_stats(pl.Series(values, dtype=pl.Float64))
        time_uw, avg_uw = _underwater_loop(values)
        assert s["time_underwater"] == pytest.approx(time_uw, abs=TOL)
        assert s["avg_underwater"] == pytest.approx(avg_uw, abs=TOL)


# =============================================================================
# distribution: median, p5, p95, pct_positive, skew, kurtosis, histogram
# =============================================================================

NEW_FIELDS = ("median", "p5", "p95", "pct_positive", "skew", "kurtosis")


def _daily(values: list[float]) -> tuple[pl.Series, pl.Series]:
    dates = pl.Series([date(2021, 1, 4) + timedelta(days=i) for i in range(len(values))])
    return pl.Series(values, dtype=pl.Float64), dates


class TestDistributionStats:
    def test_hand_example_even_count(self) -> None:
        returns, dates = _daily([0.02, 0.0, -0.01, 0.01])
        daily = nq.distribution(returns, dates=dates)["Daily"]
        # sorted -0.01, 0, 0.01, 0.02; p5 sits at position 0.15, p95 at 2.85
        assert daily["median"] == pytest.approx(0.005, abs=TOL)
        assert daily["p5"] == pytest.approx(-0.01 + 0.15 * 0.01, abs=TOL)
        assert daily["p95"] == pytest.approx(0.01 + 0.85 * 0.01, abs=TOL)
        assert daily["pct_positive"] == 0.5  # the zero counts in the denominator

    def test_hand_example_odd_count(self) -> None:
        returns, dates = _daily([0.03, -0.02, 0.01])
        daily = nq.distribution(returns, dates=dates)["Daily"]
        # sorted -0.02, 0.01, 0.03; p5 at position 0.1, p95 at 1.9
        assert daily["median"] == 0.01
        assert daily["p5"] == pytest.approx(-0.02 + 0.1 * 0.03, abs=TOL)
        assert daily["p95"] == pytest.approx(0.01 + 0.9 * 0.02, abs=TOL)
        assert daily["pct_positive"] == pytest.approx(2 / 3, abs=TOL)
        assert daily["skew"] == nq.skewness(returns)
        assert daily["kurtosis"] == 0.0  # fewer than 4 values

    def test_against_numpy_and_the_library_moments(self) -> None:
        rng = np.random.default_rng(3)
        returns, dates = _daily(rng.normal(0.0004, 0.012, 800).tolist())
        dist = nq.distribution(returns, dates=dates)
        for name, period in dist.items():
            v = np.array(period["values"])
            assert period["median"] == pytest.approx(np.quantile(v, 0.5), abs=TOL), name
            assert period["p5"] == pytest.approx(np.quantile(v, 0.05), abs=TOL), name
            assert period["p95"] == pytest.approx(np.quantile(v, 0.95), abs=TOL), name
            assert period["pct_positive"] == pytest.approx(np.mean(v > 0), abs=TOL), name
            assert period["skew"] == nq.skewness(pl.Series(v)), name
            assert period["kurtosis"] == nq.kurtosis(pl.Series(v)), name

    @pytest.mark.parametrize("level", [0.5, 0.01])
    def test_constant_period_moments_are_zero(self, level: float) -> None:
        # A period with no spread reports 0 skew and kurtosis (not NaN), with no warning.
        returns, dates = _daily([level] * 6)
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            daily = nq.distribution(returns, dates=dates)["Daily"]
        assert daily["skew"] == 0.0 and daily["kurtosis"] == 0.0
        assert daily["median"] == daily["p5"] == daily["p95"] == level
        assert daily["pct_positive"] == 1.0

    def test_single_value_periods(self) -> None:
        returns, dates = _daily([0.01, -0.02])
        yearly = nq.distribution(returns, dates=dates)["Yearly"]
        assert yearly["count"] == 1
        assert yearly["median"] == yearly["p5"] == yearly["p95"] == yearly["values"][0]
        assert yearly["skew"] == 0.0 and yearly["kurtosis"] == 0.0

    def test_no_histogram_without_bins(self) -> None:
        returns, dates = _daily([0.01, -0.02, 0.03])
        for period in nq.distribution(returns, dates=dates).values():
            assert "histogram" not in period
            assert set(NEW_FIELDS) <= period.keys()

    def test_histogram_per_period(self) -> None:
        rng = np.random.default_rng(5)
        returns, dates = _daily(rng.normal(0.0, 0.01, 400).tolist())
        for period in nq.distribution(returns, dates=dates, bins=7).values():
            want = nq.histogram(pl.Series(period["values"]), bins=7)
            assert period["histogram"].equals(want)

    @pytest.mark.parametrize("bins", [0, -3])
    def test_bad_bins(self, bins: int) -> None:
        returns, dates = _daily([0.01, -0.02])
        with pytest.raises(ValueError, match="bins"):
            nq.distribution(returns, dates=dates, bins=bins)


# =============================================================================
# worst_periods
# =============================================================================


def _worst_loop(values: list[float | None], window: int, k: int) -> list[tuple[int, int, float]]:
    """The greedy rule written out plainly."""
    candidates = []
    for end in range(window - 1, len(values)):
        chunk = values[end - window + 1 : end + 1]
        if any(v is None or math.isnan(v) for v in chunk):
            continue
        if any(v <= -1 for v in chunk):  # type: ignore[operator]
            ret = -1.0
        else:
            growth = 1.0
            for v in chunk:
                growth *= 1.0 + v  # type: ignore[operator]
            ret = growth - 1.0
        candidates.append((ret, end))
    candidates.sort()
    taken: list[tuple[float, int]] = []
    for ret, end in candidates:
        if len(taken) < k and all(abs(end - e) >= window for _, e in taken):
            taken.append((ret, end))
    return [(end - window + 1, end, ret) for ret, end in taken]


def _rows(df: pl.DataFrame) -> list[tuple[int, int, float]]:
    return [(s, e, r) for s, e, r in df.iter_rows()]


class TestWorstPeriods:
    def test_overlap_rejection(self) -> None:
        # windows of 2: [-0.1, -0.2] is worst; [-0.2, 0.05] overlaps it and is skipped
        r = pl.Series([0.0, -0.1, -0.2, 0.05, 0.1, -0.05, 0.0])
        got = _rows(nq.worst_periods(r, window=2, k=3))
        assert [(s, e) for s, e, _ in got] == [(1, 2), (5, 6), (3, 4)]
        assert got[0][2] == pytest.approx(0.9 * 0.8 - 1, abs=TOL)
        assert got[1][2] == pytest.approx(-0.05, abs=TOL)
        assert got[2][2] == pytest.approx(1.05 * 1.1 - 1, abs=TOL)

    def test_ties_take_the_earlier_end(self) -> None:
        # every window of 2 returns -0.1: take end 1, skip 2, take 3, skip 4
        r = pl.Series([0.0, -0.1, 0.0, -0.1, 0.0])
        got = nq.worst_periods(r, window=2, k=4)
        assert got["end"].to_list() == [1, 3]

    def test_missing_values_skip_windows_and_keep_positions(self) -> None:
        r = pl.Series([-0.1, None, -0.2, -0.3, NAN, -0.05])
        got = _rows(nq.worst_periods(r, window=2, k=5))
        assert got == [(2, 3, pytest.approx(0.8 * 0.7 - 1, abs=TOL))]

    def test_ruin_is_minus_one(self) -> None:
        # ends 1 and 2 are ruined (-1); the earlier is taken, the other overlaps it
        r = pl.Series([0.1, -1.0, 0.5, 0.2])
        got = _rows(nq.worst_periods(r, window=2, k=5))
        assert got == [(0, 1, -1.0), (2, 3, pytest.approx(0.8, abs=TOL))]
        # -150% twice multiplies back to a positive wealth (0.25) without the ruin rule
        assert _rows(nq.worst_periods(pl.Series([-1.5, -1.5]), window=2)) == [(0, 1, -1.0)]

    def test_window_one_is_the_single_worst_returns(self) -> None:
        got = nq.worst_periods(pl.Series([0.02, -0.03, 0.01, -0.01]), window=1, k=2)
        assert _rows(got) == [
            (1, 1, pytest.approx(-0.03, abs=TOL)),
            (3, 3, pytest.approx(-0.01, abs=TOL)),
        ]

    @pytest.mark.parametrize(
        "values", [[0.01, 0.02], [], [None, None, None], [0.01, NAN, 0.02, None]]
    )
    def test_no_complete_window_is_empty(self, values: list[float | None]) -> None:
        got = nq.worst_periods(pl.Series(values, dtype=pl.Float64), window=3)
        assert got.is_empty()
        assert got.schema == pl.Schema({"start": pl.Int64, "end": pl.Int64, "return": pl.Float64})

    def test_k_larger_than_available(self) -> None:
        got = nq.worst_periods(pl.Series([0.01, -0.02, 0.03, -0.04, 0.05]), window=2, k=10)
        assert len(got) == 2

    @pytest.mark.parametrize("arg", ["window", "k"])
    @pytest.mark.parametrize("bad", [0, -1, 2.5, True, None])
    def test_bad_arguments(self, arg: str, bad: object) -> None:
        kwargs = {"window": 2, "k": 2, arg: bad}
        with pytest.raises(ValueError, match=arg):
            nq.worst_periods(pl.Series([0.01, -0.02, 0.03]), **kwargs)  # type: ignore[arg-type]

    def test_numpy_integer_arguments(self) -> None:
        r = pl.Series([0.01, -0.02, 0.03, -0.04])
        got = nq.worst_periods(r, window=np.int64(2), k=np.int64(1))  # type: ignore[arg-type]
        assert got.equals(nq.worst_periods(r, window=2, k=1))

    @pytest.mark.parametrize("seed", range(200))
    def test_against_the_greedy_rule_in_a_loop(self, seed: int) -> None:
        rng = np.random.default_rng(seed)
        n = int(rng.integers(0, 31))
        window = int(rng.integers(2, 6))
        k = int(rng.integers(1, 5))
        # a coarse grid makes tied window returns likely
        values: list[float | None] = rng.choice([-0.1, -0.05, 0.0, 0.05, 0.1], n).tolist()
        for i in range(n):
            u = rng.random()
            if u < 0.05:
                values[i] = None
            elif u < 0.08:
                values[i] = NAN
            elif u < 0.10:
                values[i] = -1.0
        got = _rows(nq.worst_periods(pl.Series(values, dtype=pl.Float64), window, k))
        want = _worst_loop(values, window, k)
        assert [(s, e) for s, e, _ in got] == [(s, e) for s, e, _ in want]
        for (_, _, g), (_, _, w) in zip(got, want, strict=True):
            assert g == pytest.approx(w, abs=TOL)

    def test_rolling_cagr_gives_every_window_return(self) -> None:
        rng = np.random.default_rng(11)
        r = pl.Series(rng.normal(0.0, 0.02, 60))
        every = nq.rolling_cagr(r, rolling_period=5, periods_per_year=5).to_list()[4:]
        worst = nq.worst_periods(r, window=5, k=1)
        assert worst["return"][0] == pytest.approx(min(every), abs=TOL)
        assert worst["end"][0] == 4 + int(np.argmin(every))
