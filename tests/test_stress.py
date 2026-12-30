"""Reverse stress decisions checked against independent direct tail consumption."""

import json
import math
from fractions import Fraction
from pathlib import Path

import numpy as np
import polars as pl
import pytest

import nanuquant as nq
from nanuquant.advanced._exact import stress_interval

ROOT = Path(__file__).parent
CORPUS = json.loads((ROOT / "fixtures/risk_diagnostics_v1.json").read_text())


def evaluate(base, stress, weight, confidence):
    pooled = [(x, (1 - weight) / len(base)) for x in base] + [
        (x, weight / len(stress)) for x in stress
    ]
    remaining = 1 - confidence
    loss = 0
    for x, mass in sorted(pooled, reverse=True):
        take = min(remaining, mass)
        loss += take * x
        remaining -= take
        if remaining <= 0:
            break
    return loss / (1 - confidence)


def check_weights(base, stress, result):
    weights = [k / 100 for k in range(101)]
    if result.interval:
        for w in result.interval:
            weights.extend([w, max(0, w - 1e-8), min(1, w + 1e-8)])
    for w in weights:
        es = evaluate(base, stress, w, result.confidence)
        if abs(es - result.loss_budget) > 1e-12:
            inside = result.interval is not None and result.interval[0] <= w <= result.interval[1]
            assert inside == (es >= result.loss_budget)


@pytest.mark.parametrize("case", CORPUS["stress_cases"], ids=lambda c: c["name"])
def test_stress(case):
    a, b = [pl.Series(case[k], dtype=pl.Float64) for k in ("baseline", "stress")]
    opts = {k: case[k] for k in ["confidence", "horizon", "loss_budget"]}
    row = nq.reverse_stress_test(a, b, **opts)
    assert row == nq.reverse_stress_test(a, b, **opts)
    assert row.offsets == () and row.offset_range is None
    assert a.to_list() == case["baseline"] and b.to_list() == case["stress"]
    swap = nq.reverse_stress_test(b, a, **opts)
    if case["interval"] is None:
        assert row.interval is None and row.first_weight is None and swap.interval is None
    else:
        assert row.interval == pytest.approx(case["interval"], abs=1e-14)
        assert row.first_weight == row.interval[0]
        assert swap.interval == pytest.approx([1 - row.interval[1], 1 - row.interval[0]], abs=1e-14)
    for side, data in [("baseline", a), ("stress", b)]:
        (risk,) = nq.horizon_risk(data, horizons=[row.horizon], confidence=row.confidence)
        assert getattr(row, side + "_es") == risk.expected_shortfall
        assert getattr(row, side + "_windows") == risk.valid_windows
        assert getattr(row, side + "_skipped") == risk.skipped_windows
    if row.horizon == 1:
        check_weights((-a).to_list(), (-b).to_list(), row)


def test_offsets_keep_gaps_and_distinguish_unavailable_from_no_solution():
    c = next(c for c in CORPUS["stress_cases"] if c["name"] == "gaps")
    row = nq.reverse_stress_test(
        pl.Series(c["baseline"]),
        pl.Series(c["stress"]),
        horizon=2,
        loss_budget=0.25,
        confidence=0.5,
        offsets=True,
    )
    even, odd = row.offsets
    assert even.offset == 0 and even.baseline_windows == 0 and even.baseline_skipped == 2
    assert even.reason == "no_complete_windows" and even.first_weight is None
    assert even.baseline_es is None and even.stress_es is None and even.interval is None
    assert (odd.baseline_windows, odd.stress_windows) == (1, 1)
    assert odd.interval == (0.25, 1.0) and odd.reason is None
    assert row.offset_range == (0.25, 0.25)
    data = pl.Series([0.0, 0.0])
    empty = nq.reverse_stress_test(data, data, horizon=2, loss_budget=1.0, offsets=True)
    assert (
        empty.offset_range is None and empty.offsets[0].reason is None and empty.offsets[1].reason
    )
    data[1] = -1
    assert nq.reverse_stress_test(data, data, horizon=2, loss_budget=1.0).interval == (0.0, 1.0)


def test_exhaustive_grid_and_incorrect_cutoff_hints():
    rng = np.random.default_rng(321)
    for _ in range(60):
        x = sorted(rng.integers(-2, 9, size=5) / 8)
        y = sorted(rng.integers(-2, 9, size=8) / 8)
        confidence = int(rng.integers(1, 8)) / 8
        budget = int(rng.integers(9)) / 8
        interval = stress_interval(x, y, budget, confidence)
        assert stress_interval(x, y, budget, confidence, [x[0], y[-1]]) == interval
        for j in range(17):
            w = Fraction(j, 16)
            actual = evaluate(
                list(map(Fraction, x)), list(map(Fraction, y)), w, Fraction(confidence)
            )
            inside = interval is not None and interval[0] <= w <= interval[1]
            assert inside == (actual >= budget)


def test_spy_years():
    spy = CORPUS["spy"]
    data = pl.read_parquet(ROOT / ".data_cache/SPY_max.parquet")

    def sample(year):
        return data.filter(pl.col("Date").dt.year() == year)["returns"]

    def losses(series):
        x = series.to_list()
        return [1 - math.prod(1 + r for r in x[i : i + 10]) for i in range(len(x) - 9)]

    y = sample(spy["stress"]["year"])
    for case in spy["baselines"]:
        x = sample(case["year"])
        row = nq.reverse_stress_test(x, y, horizon=10, loss_budget=0.05, offsets=True)
        assert (row.baseline_windows, row.stress_windows) == (case["windows"], 244)
        assert row.interval == pytest.approx(case["interval"], abs=1e-12)
        assert [row.baseline_es, row.stress_es] == pytest.approx(case["endpoint_es"], abs=1e-12)
        check_weights(losses(x), losses(y), row)
        weights = [c["interval"][0] for c in case["offsets"]]
        assert row.offset_range == pytest.approx([min(weights), max(weights)], abs=1e-12)
        for part, expected in zip(row.offsets, case["offsets"], strict=True):
            assert part.interval == pytest.approx(expected["interval"], abs=1e-12)
            for key in ["offset", "baseline_windows", "stress_windows"]:
                assert getattr(part, key) == expected[key]


def test_invalid_options_or_windows():
    a = pl.Series([0.1, 0.2])
    for key, values in [
        ("loss_budget", [-1, math.nan, math.inf, True, "0"]),
        ("horizon", [0, 3, False, 1.2]),
        ("confidence", [0, 1, math.nan]),
        ("offsets", [1, "yes"]),
    ]:
        for value in values:
            with pytest.raises(nq.MetricsError):
                nq.reverse_stress_test(a, a, **{"loss_budget": 0.1, "horizon": 1, key: value})
    for bad in [[-1.1], [math.inf], [1e308, 1e308], [-0.999999] * 60]:
        x = pl.Series(bad)
        with pytest.raises(nq.MetricsError):
            nq.reverse_stress_test(x, x, horizon=len(bad), loss_budget=0.0)
    with pytest.raises(nq.EmptySeriesError):
        nq.reverse_stress_test(a, pl.Series([], dtype=pl.Float64), horizon=1, loss_budget=0.0)
    for x, y in [(a, pl.Series([None])), (pl.Series([math.nan]), a)]:
        with pytest.raises(nq.InsufficientDataError):
            nq.reverse_stress_test(x, y, horizon=1, loss_budget=0.0)
