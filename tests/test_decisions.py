"""Exact comparisons, independent centered moments and out-of-sample counts."""

import json
import math
import random
import struct
from dataclasses import replace
from fractions import Fraction
from pathlib import Path

import polars as pl
import pytest

import nanuquant as nq
from nanuquant.exceptions import EmptySeriesError, InsufficientDataError, MetricsError

CORPUS = json.loads((Path(__file__).parent / "fixtures/risk_diagnostics_v1.json").read_text())


@pytest.mark.parametrize(
    "case", CORPUS["sharpe"] + CORPUS["decision_edges"], ids=lambda c: c["name"]
)
def test_exact_boundaries(case):
    original = list(case["returns"])
    shuffled = original.copy()
    random.Random(29).shuffle(shuffled)
    for values in (original, shuffled):
        x = pl.Series(values)
        for expected in case["decisions"]:
            t = struct.unpack(">d", bytes.fromhex(expected["threshold_bits"]))[0]
            for rule in ("gt", "gte"):
                row = nq.sharpe_decision(x, threshold=t, comparison=rule)
                assert row == nq.sharpe_decision(x, threshold=t, comparison=rule)
                assert row.relation == expected["relation"]
                assert row.passed is expected[rule]
                assert row.reason == ("zero_variance" if row.relation is None else None)
                assert row.method == (
                    "constant" if row.relation is None else "exact_moments" if t else "exact_sum"
                )
                assert (row.threshold, row.comparison, row.observations) == (t, rule, len(values))
        assert x.to_list() == values


def test_centered_rational_reference():
    rng = random.Random(811)
    for _ in range(180):
        xs = [math.ldexp(rng.uniform(-1, 1), rng.randint(-1073, 1023)) for _ in range(10)]
        threshold = rng.uniform(-17, 17)
        exact = list(map(Fraction, xs))
        mean = sum(exact) / len(xs)
        variance = sum((v - mean) ** 2 for v in exact) / (len(xs) - 1)
        cutoff = Fraction(threshold)
        if (mean < 0) != (cutoff < 0):
            relation = -1 if mean < 0 else 1
        else:
            diff = 252 * mean**2 / variance - cutoff**2
            relation = ((diff > 0) - (diff < 0)) * (-1 if mean < 0 else 1)
        assert nq.sharpe_decision(pl.Series(xs), threshold=threshold).relation == relation


def test_counts_and_config():
    current = nq.get_config()
    try:
        nq.set_config(replace(current, periods_per_year=12, risk_free_rate=0.1, ddof=0))
        windows = [pl.Series(case["returns"]) for case in CORPUS["sharpe"]] + [pl.Series([0, 0])]
        result = nq.oos_sharpe_decisions(windows)
        assert (result.total, result.passed_count, result.undefined_count, result.consistency) == (
            4,
            1,
            1,
            0.25,
        )
        assert [r.passed for r in result.decisions] == [False, True, False, None]
        for row in result.decisions:
            assert (row.periods_per_year, row.risk_free_rate, row.ddof) == (252, 0, 1)
        assert nq.oos_sharpe_decisions(windows, comparison="gte").passed_count == 2
        assert nq.oos_sharpe_decisions(windows, threshold=1).passed_count == 0
        assert nq.oos_sharpe_decisions(windows, threshold=1, comparison="gte").passed_count == 1
        assert nq.oos_aggregate([0.0, 1.0, -1.0, math.nan])["consistency"] == 0.25
    finally:
        nq.set_config(current)


def test_validation():
    x = pl.Series([1, -1])
    assert nq.sharpe_decision(x).relation == 0
    x[0] = 2
    assert nq.sharpe_decision(x).relation == 1
    for v in (math.inf, -math.inf, math.nan, None):
        with pytest.raises(MetricsError):
            nq.oos_sharpe_decisions([x, pl.Series([0.0, v])])
    for t in (math.nan, math.inf, True, 10**400, "0"):
        with pytest.raises(MetricsError):
            nq.sharpe_decision(x, threshold=t)
    with pytest.raises(MetricsError):
        nq.sharpe_decision(x, comparison="lt")
    with pytest.raises(TypeError):
        nq.sharpe_decision([1, -1])
    with pytest.raises(EmptySeriesError):
        nq.sharpe_decision(pl.Series([]))
    with pytest.raises(InsufficientDataError):
        nq.sharpe_decision(pl.Series([1]))
    with pytest.raises(EmptySeriesError):
        nq.oos_sharpe_decisions([])
