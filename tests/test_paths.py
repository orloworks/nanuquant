"""Portable corpus and public path replay contract."""

import itertools
import json
import math
import operator
import subprocess
import sys
from pathlib import Path

import numpy as np
import polars as pl
import pytest

import nanuquant as nq
from nanuquant.advanced.paths import _recovery
from nanuquant.exceptions import EmptySeriesError, InsufficientDataError, MetricsError

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = json.loads((ROOT / "tests/fixtures/risk_diagnostics_v1.json").read_text())
PROFILE = FIXTURE["profile"]


def test_fixture_regeneration():
    subprocess.run(
        [sys.executable, str(ROOT / "scripts/generate_risk_diagnostics.py"), "--check"],
        check=True,
    )
    assert FIXTURE["weighted_tail"]["shares"] == ["1/3", "1/6", "1/2", "0"]
    assert FIXTURE["weighted_tail"]["es"] == "22/3"
    assert FIXTURE["reverse_stress"]["interval"] == ["15/16", "143/144"]


@pytest.mark.parametrize("case", FIXTURE["replays"], ids=lambda c: c["name"])
def test_replay(case):
    data, order = pl.Series(case["returns"]), list(case["order"])
    result = nq.path_sensitivity(data, order)
    assert result == nq.path_sensitivity(data, order)
    assert data.to_list() == case["returns"] and order == case["order"]
    assert list(result.changed_metrics) == case["changed_metrics"]
    assert list(result.deltas) == PROFILE["metrics"]
    for side, values in [("before", data), ("after", data.gather(order))]:
        path = getattr(result, side)
        expected = case[side]
        assert path.longest_underwater == expected["longest_underwater"]
        assert path.deepest is not None
        assert path.deepest._asdict() == {
            **expected["deepest"],
            "depth": pytest.approx(expected["deepest"]["depth"], abs=1e-12),
        }
        assert list(path.metrics) == PROFILE["metrics"]
        for name, actual in path.metrics.items():
            assert actual == getattr(nq, name)(values)
            assert result.deltas[name] == result.after.metrics[name] - result.before.metrics[name]


def test_all_rebound_placements():
    data = pl.Series(FIXTURE["replays"][0]["returns"])
    move = FIXTURE["placements"]
    for k in range(move["count"]):
        order = list(range(len(data)))
        order.insert(move["first"] + k * move["step"], order.pop(move["source"]))
        result = nq.path_sensitivity(data, order)
        assert result.changed_metrics == ()
        path = result.after
        assert path.deepest is not None
        assert path.deepest.depth == pytest.approx(-0.03)
        assert path.deepest.recovery_periods == path.longest_underwater == 1 + 2 * k


def test_all_short_paths_against_legal_peak_trough_pairs():
    for values in itertools.product((-0.125, 0.0, 0.125), repeat=5):
        wealth = [1.0] + list(itertools.accumulate((1 + r for r in values), operator.mul))
        expected = min(wealth[j] / wealth[i] - 1 for j in range(1, 6) for i in range(j + 1))
        data = pl.Series(values)
        assert nq.max_drawdown(data) == expected
        episode, longest = _recovery(data)
        if expected == 0:
            assert episode is None and longest == 0
        else:
            assert episode is not None and episode.depth == expected


def test_mutation_between_calls():
    data = pl.Series([-0.5, 1.0, -0.5, 1.0])
    order = np.arange(4)
    original = nq.path_sensitivity(data, order)
    data[0] = -0.25
    order[0], order[1] = 1, 0
    replay = nq.path_sensitivity(data, order)
    assert original.before.metrics["comp"] == 0
    assert replay.before.metrics["comp"] == 0.5
    assert replay.after.deepest.peak_index == 0


@pytest.mark.parametrize("order", FIXTURE["invalid_orders"])
def test_invalid_order(order):
    with pytest.raises(MetricsError):
        nq.path_sensitivity(pl.Series([-0.5, 1.0, -0.5, 1.0]), order)


@pytest.mark.parametrize("bad", [None, math.nan, math.inf, -math.inf, -1.0, -1.01])
def test_invalid_returns(bad):
    with pytest.raises(MetricsError):
        nq.path_sensitivity(pl.Series([0.1, -0.1, bad, 0.2]), range(4))


def test_order_shape_and_type():
    data = pl.Series([-0.5, 1.0, -0.5, 1.0])
    for unordered in [{0, 1, 2, 3}, dict.fromkeys(range(4)), "0123"]:
        with pytest.raises(TypeError):
            nq.path_sensitivity(data, unordered)
    with pytest.raises(MetricsError):
        nq.path_sensitivity(data, np.arange(4).reshape(4, 1))


def test_invalid_profile():
    with pytest.raises(EmptySeriesError):
        nq.path_sensitivity(pl.Series([], dtype=pl.Float64), [])
    with pytest.raises(InsufficientDataError):
        nq.path_sensitivity(pl.Series([1.0, -0.5, 1.0]), range(3))
    with pytest.raises(TypeError):
        nq.path_sensitivity([1.0, -0.5, 1.0, -0.5], range(4))
    for values in [[0.01, 0.02, 0.03, 0.04], [1e308, 1e308, -0.1, 0.1], [-0.99999] * 4]:
        with pytest.raises(MetricsError):
            nq.path_sensitivity(pl.Series(values), range(4))


def test_nondefault_config():
    original = nq.get_config()
    try:
        for config in [
            nq.MetricsConfig(ddof=0),
            nq.MetricsConfig(periods_per_year=12),
            nq.MetricsConfig(risk_free_rate=0.01),
            nq.MetricsConfig(var_confidence=0.9),
        ]:
            nq.set_config(config)
            with pytest.raises(MetricsError, match="settings"):
                nq.path_sensitivity(pl.Series([1.0, -0.5] * 2), range(4))
            assert nq.get_config() is config
    finally:
        nq.set_config(original)
