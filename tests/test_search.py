"""Bounded search checked against independent move enumeration and full P1 replays."""

import itertools
import json
import math
from dataclasses import replace
from pathlib import Path

import polars as pl
import pytest

import nanuquant as nq
from nanuquant.exceptions import EmptySeriesError, InsufficientDataError, MetricsError

CORPUS = json.loads((Path(__file__).parent / "fixtures/risk_diagnostics_v1.json").read_text())


@pytest.mark.parametrize("case", CORPUS["search_cases"], ids=lambda c: c["name"])
def test_search(case):
    original = CORPUS["replays"][case["replay"]]["returns"]
    data = pl.Series(original)
    horizons = [10, 1] if len(data) >= 10 else [2, 1]
    opts = {
        "horizons": horizons,
        "confidence": 0.95,
        "move_index": case["move_index"],
        "max_candidates": case["budget"],
    }
    result = nq.counterexample_search(data, **opts)
    assert result == nq.counterexample_search(data, **opts)
    assert original == data.to_list()
    assert result.status == case["status"]
    assert result.move_index == case["source"]
    assert result.max_candidates == case["budget"]
    assert result.eligible == case["eligible"]
    assert result.attempts == min(result.eligible, case["budget"])
    assert result.complete == (result.eligible == result.attempts)
    assert result.accepted == case["accepted"]
    if case["destination"] is None:
        assert result.move is result.order is result.comparison is None
        return
    assert result.move == (case["source"], case["destination"])
    expected = list(range(len(data)))
    expected.insert(case["destination"], expected.pop(case["source"]))
    assert result.order == tuple(expected)
    replay = nq.path_sensitivity(data, result.order, horizons=horizons)
    assert result.comparison == replay
    assert replay.changed_metrics == ()
    assert replay.after.longest_underwater == case["longest"] > replay.before.longest_underwater
    if case["name"] == "delayed":
        assert replay.before.deepest.recovery_periods == 1
        assert replay.after.deepest.recovery_periods == 201
        assert replay.after.horizons[0].expected_shortfall == pytest.approx(0.02340942, abs=1e-8)


def test_drawdown_screen_alone_cannot_accept_a_move():
    data = pl.Series([0.001, -0.0001, 0.0015, -5e-13, 0.001, -0.00005])
    replay = nq.path_sensitivity(data, [0, 1, 3, 2, 4, 5], horizons=[2])
    assert replay.changed_metrics == ("calmar",)
    result = nq.counterexample_search(data, max_candidates=1, horizons=[2])
    assert result.accepted == 0 and result.status == "budget_exhausted"


def test_exhaustive_small_replays():
    # Enumerate every distinct ordering, including negative and zero custom moves.
    for values in itertools.permutations([-0.25, 0.0, 0.125, 0.5]):
        data = pl.Series(values)
        for i in range(len(values)):
            result = nq.counterexample_search(
                data, move_index=i, max_candidates=8, horizons=[2], confidence=0.75
            )
            accepted = 0
            best = None
            longest = 0
            for j in range(i + 1, len(values)):
                order = list(range(len(data)))
                order.insert(j, order.pop(i))
                row = nq.path_sensitivity(data, order, horizons=[2], confidence=0.75)
                if not row.changed_metrics:
                    accepted += 1
                    if row.after.longest_underwater > max(longest, row.before.longest_underwater):
                        best, longest = row, row.after.longest_underwater
            assert result.complete and result.accepted == accepted
            assert result.comparison == best


def test_validation_and_mutation():
    opts = {"horizons": [2], "max_candidates": 1}
    x = pl.Series([0.5, -0.125, 0.25, -0.125, 0.5])
    assert nq.counterexample_search(x, **opts).move_index == 0
    x[0] = -0.25
    assert nq.counterexample_search(x, **opts).move_index == 4
    for key, bad in [
        ("move_index", [-1, 5, False, 1.5]),
        ("max_candidates", [0, -1, True, 1.5, math.inf]),
        ("horizons", [[], [1, 1], [0], [6], None]),
        ("confidence", [0, 1, math.nan]),
    ]:
        for value in bad:
            with pytest.raises(MetricsError):
                nq.counterexample_search(x, **{**opts, key: value})
    for value in [math.nan, None, -1, -2, math.inf]:
        with pytest.raises(MetricsError):
            nq.counterexample_search(pl.Series([0.1, -0.2, 0.25, value]), **opts)
    for values in [[-0.1] * 4, [0.1] * 4, [-0.1, 0.1, 1e308, 1e308]]:
        with pytest.raises(MetricsError):
            nq.counterexample_search(pl.Series(values), **opts)
    with pytest.raises(EmptySeriesError):
        nq.counterexample_search(pl.Series([]), **opts)
    with pytest.raises(InsufficientDataError):
        nq.counterexample_search(x[:3], **opts)
    current = nq.get_config()
    try:
        nq.set_config(replace(current, periods_per_year=12))
        with pytest.raises(MetricsError):
            nq.counterexample_search(x, **opts)
    finally:
        nq.set_config(current)
