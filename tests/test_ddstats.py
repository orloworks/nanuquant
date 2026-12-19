"""Tests for summary_stats, drawdown_distribution and drawdown_details' time_to_valley.

Expected values are worked by hand or recomputed here with numpy, scipy and plain loops.
"""

from __future__ import annotations

import math

import numpy as np
import polars as pl
import pytest
from scipy import stats as scipy_stats

import nanuquant as nq
from nanuquant.core import timeseries

NAN = float("nan")
TOL = 1e-12
STAT_KEYS = [
    "mean",
    "std",
    "min",
    "max",
    "count",
    "median",
    "p5",
    "p95",
    "pct_positive",
    "skew",
    "kurtosis",
]
EMPTY = dict.fromkeys(STAT_KEYS, 0.0) | {"count": 0}


def _approx_stats(got: dict, want: dict, rel: float = 1e-12) -> None:
    for key in STAT_KEYS:
        assert got[key] == pytest.approx(want[key], rel=rel, abs=1e-15), key


# =============================================================================
# summary_stats
# =============================================================================


class TestSummaryStats:
    def test_odd_count(self) -> None:
        s = nq.summary_stats([0.03, 0.01, 0.02])
        assert s["count"] == 3
        assert s["mean"] == pytest.approx(0.02, abs=TOL)
        assert s["std"] == pytest.approx(0.01, abs=TOL)
        assert (s["min"], s["max"]) == (0.01, 0.03)
        assert s["median"] == 0.02
        # linear interpolation: positions 0.1 and 1.9 of the sorted values
        assert s["p5"] == pytest.approx(0.011, abs=TOL)
        assert s["p95"] == pytest.approx(0.029, abs=TOL)
        assert s["pct_positive"] == 1.0
        assert s["skew"] == pytest.approx(0.0, abs=1e-9)  # symmetric
        assert s["kurtosis"] == 0.0  # below 4 values

    def test_even_count_and_zero_not_positive(self) -> None:
        s = nq.summary_stats([0.04, -0.02, 0.0, 0.02])
        assert s["count"] == 4
        assert s["mean"] == pytest.approx(0.01, abs=TOL)
        assert s["std"] == pytest.approx(math.sqrt(0.002 / 3), abs=TOL)
        assert s["median"] == pytest.approx(0.01, abs=TOL)
        assert s["p5"] == pytest.approx(-0.017, abs=TOL)
        assert s["p95"] == pytest.approx(0.037, abs=TOL)
        assert s["pct_positive"] == 0.5
        assert s["skew"] == pytest.approx(0.0, abs=1e-9)
        # sample excess kurtosis of four equally spaced values
        want = scipy_stats.kurtosis([-0.02, 0.0, 0.02, 0.04], bias=False)
        assert s["kurtosis"] == pytest.approx(want, rel=1e-9)

    def test_one_value(self) -> None:
        s = nq.summary_stats([0.05])
        assert s == {
            "mean": 0.05,
            "std": 0.0,
            "min": 0.05,
            "max": 0.05,
            "count": 1,
            "median": 0.05,
            "p5": 0.05,
            "p95": 0.05,
            "pct_positive": 1.0,
            "skew": 0.0,
            "kurtosis": 0.0,
        }

    def test_all_equal_has_no_moments(self) -> None:
        s = nq.summary_stats([0.01] * 10)
        assert s["count"] == 10
        assert s["min"] == s["max"] == 0.01
        assert s["skew"] == 0.0
        assert s["kurtosis"] == 0.0

    @pytest.mark.parametrize("values", [[], [None, NAN], pl.Series([], dtype=pl.Float64)])
    def test_empty(self, values: list | pl.Series) -> None:
        assert nq.summary_stats(values) == EMPTY

    def test_empty_with_bins_has_an_empty_histogram(self) -> None:
        s = nq.summary_stats([], bins=5)
        empty_hist = nq.histogram(pl.Series([], dtype=pl.Float64), bins=5)
        assert s["histogram"].is_empty()
        assert s["histogram"].schema == empty_hist.schema

    def test_missing_values_are_dropped(self) -> None:
        with_gaps = nq.summary_stats([0.01, None, NAN, -0.03, 0.02], bins=3)
        clean = nq.summary_stats([0.01, -0.03, 0.02], bins=3)
        assert with_gaps["histogram"].equals(clean["histogram"])
        assert {k: with_gaps[k] for k in STAT_KEYS} == {k: clean[k] for k in STAT_KEYS}

    def test_series_input_and_integer_dtype(self) -> None:
        assert nq.summary_stats(pl.Series([1, 2, 3])) == nq.summary_stats([1.0, 2.0, 3.0])

    def test_bins_adds_the_histogram(self) -> None:
        values = [0.01, -0.02, 0.03, 0.0, 0.05]
        s = nq.summary_stats(values, bins=4)
        assert s["histogram"].equals(nq.histogram(pl.Series(values), bins=4))
        assert "histogram" not in nq.summary_stats(values)

    @pytest.mark.parametrize("bins", [0, -3, 2.5, True])
    def test_bad_bins(self, bins: object) -> None:
        with pytest.raises(ValueError, match="bins must be >= 1"):
            nq.summary_stats([0.01, 0.02], bins=bins)  # type: ignore[arg-type]

    @pytest.mark.parametrize("seed", range(20))
    def test_against_numpy(self, seed: int) -> None:
        rng = np.random.default_rng(seed)
        x = rng.standard_t(4, size=int(rng.integers(2, 300))) * 0.01
        s = nq.summary_stats(pl.Series(x))
        want = {
            "mean": x.mean(),
            "std": x.std(ddof=1),
            "min": x.min(),
            "max": x.max(),
            "count": len(x),
            "median": np.percentile(x, 50),
            "p5": np.percentile(x, 5),
            "p95": np.percentile(x, 95),
            "pct_positive": (x > 0).mean(),
            "skew": scipy_stats.skew(x, bias=False) if len(x) >= 3 else 0.0,
            "kurtosis": scipy_stats.kurtosis(x, bias=False) if len(x) >= 4 else 0.0,
        }
        _approx_stats(s, want, rel=1e-9)
        assert s["skew"] == nq.skewness(pl.Series(x))
        assert s["kurtosis"] == nq.kurtosis(pl.Series(x))

    def test_distribution_fields_are_summary_stats(self) -> None:
        rng = np.random.default_rng(7)
        dist = nq.distribution(pl.Series(rng.normal(0, 0.01, 400)), bins=6)
        for period in dist.values():
            s = nq.summary_stats(period["values"], bins=6)
            assert {k: period[k] for k in STAT_KEYS} == {k: s[k] for k in STAT_KEYS}
            assert period["histogram"].equals(s["histogram"])

    def test_exported(self) -> None:
        assert nq.summary_stats is timeseries.summary_stats
        assert "summary_stats" in nq.__all__


# =============================================================================
# drawdown_distribution
# =============================================================================

# wealth 1.1 (peak), 0.99, 0.9405, 1.1286 (recovered), 1.1286 (flat), 1.106028,
# 1.1613294 (recovered), 0.81293058, 0.82105989 (open)
THREE = [0.10, -0.10, -0.05, 0.20, 0.0, -0.02, 0.05, -0.30, 0.01]
DEPTHS = [0.9405 / 1.1 - 1, -0.02, -0.30]


def _values(stats: dict, key: str) -> tuple[int, float, float, float]:
    return stats[key]["count"], stats[key]["mean"], stats[key]["min"], stats[key]["max"]


class TestDrawdownDistribution:
    def test_two_recovered_one_open(self) -> None:
        d = nq.drawdown_distribution(pl.Series(THREE))
        assert (d["episodes"], d["unrecovered"]) == (3, 1)
        assert d["depth"]["count"] == 3
        assert d["depth"]["min"] == pytest.approx(-0.30, abs=TOL)
        assert d["depth"]["mean"] == pytest.approx(sum(DEPTHS) / 3, abs=TOL)
        # time to valley 2, 1, 1; recovery 1, 1; duration 3, 2
        assert _values(d, "time_to_valley") == (3, pytest.approx(4 / 3, abs=TOL), 1.0, 2.0)
        assert _values(d, "recovery_time") == (2, 1.0, 1.0, 1.0)
        assert _values(d, "duration") == (2, 2.5, 2.0, 3.0)

    def test_min_depth_filters(self) -> None:
        r = pl.Series(THREE)
        d = nq.drawdown_distribution(r, min_depth=0.1)
        assert (d["episodes"], d["unrecovered"]) == (2, 1)
        assert _values(d, "time_to_valley") == (2, 1.5, 1.0, 2.0)
        assert _values(d, "recovery_time") == (1, 1.0, 1.0, 1.0)
        assert _values(d, "duration") == (1, 3.0, 3.0, 3.0)

        d = nq.drawdown_distribution(r, min_depth=0.2)
        assert (d["episodes"], d["unrecovered"]) == (1, 1)
        assert d["recovery_time"] == EMPTY
        assert d["duration"] == EMPTY

        d = nq.drawdown_distribution(r, min_depth=0.5)
        assert (d["episodes"], d["unrecovered"]) == (0, 0)
        assert all(d[k] == EMPTY for k in ("depth", "time_to_valley", "recovery_time", "duration"))

    def test_min_depth_is_inclusive(self) -> None:
        # one episode of exactly -50%: 1.0 -> 0.5 -> 1.0
        d = nq.drawdown_distribution(pl.Series([-0.5, 1.0]), min_depth=0.5)
        assert (d["episodes"], d["unrecovered"]) == (1, 0)
        assert _values(d, "duration") == (1, 2.0, 2.0, 2.0)  # from the starting capital

    def test_min_depth_survives_float_rounding(self) -> None:
        # 1.0 -> 0.9 computes as a depth of -0.09999999999999998
        d = nq.drawdown_distribution(pl.Series([-0.1, 0.2]), min_depth=0.1)
        assert d["episodes"] == 1

    def test_ruin_never_recovers(self) -> None:
        d = nq.drawdown_distribution(pl.Series([0.1, -1.0, 0.5, 0.5]), min_depth=1.0)
        assert (d["episodes"], d["unrecovered"]) == (1, 1)
        assert d["depth"]["min"] == -1.0
        assert _values(d, "time_to_valley") == (1, 1.0, 1.0, 1.0)
        assert d["recovery_time"] == EMPTY

    def test_gaps_count_observed_periods_only(self) -> None:
        clean = nq.drawdown_distribution(pl.Series([0.10, -0.15, -0.10, 0.10, 0.20]))
        gappy = nq.drawdown_distribution(pl.Series([0.10, -0.15, None, -0.10, NAN, 0.10, 0.20]))
        assert gappy == clean
        assert _values(clean, "duration") == (1, 4.0, 4.0, 4.0)

    @pytest.mark.parametrize("values", [[0.01, 0.0, 0.02], [], [None]])
    def test_no_drawdown(self, values: list) -> None:
        d = nq.drawdown_distribution(pl.Series(values, dtype=pl.Float64), bins=3)
        assert (d["episodes"], d["unrecovered"]) == (0, 0)
        for key in ("depth", "time_to_valley", "recovery_time", "duration"):
            assert {k: d[key][k] for k in STAT_KEYS} == EMPTY
            assert d[key]["histogram"].is_empty()

    def test_bins_reach_every_summary(self) -> None:
        d = nq.drawdown_distribution(pl.Series(THREE), bins=2)
        assert d["duration"]["histogram"].equals(nq.histogram(pl.Series([3.0, 2.0]), bins=2))
        assert all("histogram" in d[k] for k in ("depth", "time_to_valley", "recovery_time"))
        assert "histogram" not in nq.drawdown_distribution(pl.Series(THREE))["depth"]

    @pytest.mark.parametrize("min_depth", [-0.1, NAN, 1.5])
    def test_bad_min_depth(self, min_depth: float) -> None:
        with pytest.raises(ValueError, match="min_depth must be between 0 and 1"):
            nq.drawdown_distribution(pl.Series(THREE), min_depth=min_depth)

    @pytest.mark.parametrize("bins", [0, 2.5, True])
    def test_bad_bins(self, bins: object) -> None:
        with pytest.raises(ValueError, match="bins must be >= 1"):
            nq.drawdown_distribution(pl.Series(THREE), bins=bins)  # type: ignore[arg-type]

    @pytest.mark.parametrize("min_depth", [0.0, 0.02, 0.1])
    @pytest.mark.parametrize("seed", range(15))
    def test_against_drawdown_details(self, seed: int, min_depth: float) -> None:
        rng = np.random.default_rng(seed)
        values: list[float | None] = list(rng.normal(0.0005, 0.015, 600))
        for i in rng.choice(600, 20, replace=False):
            values[int(i)] = None
        r = pl.Series(values, dtype=pl.Float64)
        rows = nq.drawdown_details(r).filter(pl.col("depth") <= -min_depth)
        done = rows.filter(pl.col("recovery").is_not_null())
        d = nq.drawdown_distribution(r, min_depth=min_depth)
        assert d["episodes"] == len(rows)
        assert d["unrecovered"] == len(rows) - len(done)
        duration = (done["time_to_valley"] + done["recovery"]).to_list()
        _approx_stats(d["depth"], nq.summary_stats(rows["depth"]))
        _approx_stats(d["time_to_valley"], nq.summary_stats(rows["time_to_valley"]))
        _approx_stats(d["recovery_time"], nq.summary_stats(done["recovery"]))
        _approx_stats(d["duration"], nq.summary_stats(duration))

    def test_exported(self) -> None:
        assert nq.drawdown_distribution is timeseries.drawdown_distribution
        assert "drawdown_distribution" in nq.__all__


# =============================================================================
# drawdown_details: time_to_valley
# =============================================================================


def _time_to_valley_loop(values: list[float | None]) -> dict[int, int]:
    """Valley input position -> observed periods from the peak, from wealth directly."""
    result: dict[int, int] = {}
    wealth = peak = 1.0
    k = -1  # observed ordinal
    start = valley_k = valley_pos = 0
    low = math.inf
    in_dd = False
    for pos, v in enumerate(values):
        if v is None or math.isnan(v):
            continue
        k += 1
        wealth = max(wealth * (1.0 + v), 0.0)
        if wealth < peak:
            if not in_dd:
                in_dd, start, low = True, k - 1, math.inf
            if wealth < low:
                low, valley_k, valley_pos = wealth, k, pos
        else:
            if in_dd:
                result[valley_pos] = valley_k - start
                in_dd = False
            peak = wealth
    if in_dd:
        result[valley_pos] = valley_k - start
    return result


class TestTimeToValley:
    def test_hand_examples(self) -> None:
        details = nq.drawdown_details(pl.Series(THREE))
        got = dict(zip(details["valley"].to_list(), details["time_to_valley"].to_list()))
        assert got == {2: 2, 5: 1, 7: 1}
        # from the starting capital: the peak is the virtual period before the first
        row = nq.drawdown_details(pl.Series([-0.1, -0.1, 0.5])).row(0, named=True)
        assert (row["start"], row["valley"], row["time_to_valley"]) == (None, 1, 2)

    def test_column_order_and_empty_schema(self) -> None:
        cols = ["start", "valley", "end", "depth", "length", "time_to_valley", "recovery"]
        assert nq.drawdown_details(pl.Series(THREE)).columns == cols
        empty = nq.drawdown_details(pl.Series([0.01, 0.02]))
        assert empty.columns == cols
        assert empty.schema["time_to_valley"] == pl.Int64

    def test_gap_is_not_counted(self) -> None:
        row = nq.drawdown_details(pl.Series([0.10, -0.15, None, -0.10, 0.30])).row(0, named=True)
        assert (row["valley"], row["time_to_valley"]) == (3, 2)

    @pytest.mark.parametrize("seed", range(20))
    def test_against_loop(self, seed: int) -> None:
        rng = np.random.default_rng(seed)
        values: list[float | None] = list(rng.normal(0.0003, 0.02, 400))
        for i in rng.choice(400, 15, replace=False):
            values[int(i)] = None
        details = nq.drawdown_details(pl.Series(values, dtype=pl.Float64))
        got = dict(zip(details["valley"].to_list(), details["time_to_valley"].to_list()))
        assert got == _time_to_valley_loop(values)
