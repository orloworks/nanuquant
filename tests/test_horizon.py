"""Holding-period losses use the original observation clock and fractional tail mass."""

import json
import math
from pathlib import Path

import numpy as np
import polars as pl
import pytest

import nanuquant as nq

CORPUS = json.loads((Path(__file__).parent / "fixtures/risk_diagnostics_v1.json").read_text())


@pytest.mark.parametrize("case", CORPUS["horizon_cases"], ids=lambda c: c["name"])
def test_horizon_cases(case):
    data = pl.Series(case["returns"], dtype=pl.Float64)
    original = data.clone()
    options = {"horizons": case["horizons"], "confidence": case["confidence"]}
    result = nq.horizon_risk(data, **options)
    assert result == nq.horizon_risk(data.fill_null(math.nan), **options)
    assert data.equals(original)
    for row, expected in zip(result, case["rows"], strict=True):
        assert row._asdict().keys() == expected.keys()
        for name, value in expected.items():
            if isinstance(value, int):
                assert getattr(row, name) == value
            else:
                assert getattr(row, name) == pytest.approx(value, rel=1e-12, abs=1e-25)


def test_replay_horizons():
    c = CORPUS["replays"][0]
    data = pl.Series(c["returns"])
    original = nq.path_sensitivity(data, c["order"])
    assert original.before.horizons == ()
    result = nq.path_sensitivity(data, c["order"], horizons=[10, 1])
    assert result.changed_metrics == original.changed_metrics == ()
    for i, summary in enumerate([result.before, result.after]):
        assert summary.horizons[0].expected_shortfall == pytest.approx(
            CORPUS["horizon_cases"][i]["rows"][0]["expected_shortfall"]
        )
        assert summary.horizons[1].horizon == 1
    custom = nq.path_sensitivity(data, c["order"], horizons=[5], confidence=0.8)
    assert custom.before.horizons == nq.horizon_risk(data, horizons=[5], confidence=0.8)
    assert custom.before.metrics == original.before.metrics


def test_weighted_ties():
    from nanuquant.advanced.horizon import _weighted_tail

    es, cutoff, shares = _weighted_tail(np.array([10.0, 6.0]), np.array([0.05, 0.95]), 0.95)
    assert (es, cutoff) == (10.0, 10.0)
    np.testing.assert_array_equal(shares, [1.0, 0.0])
    es, cutoff, shares = _weighted_tail(
        np.array([20.0, 10.0, 6.0]), np.array([0.0, 1e308, 1e308]), 0.25
    )
    assert es == pytest.approx(26 / 3) and cutoff == 6
    np.testing.assert_allclose(shares, [0, 2 / 3, 1 / 3])
    for invalid in [[-1, 1], [0, 0], [1], [math.inf, 1]]:
        with pytest.raises(nq.MetricsError):
            _weighted_tail(np.array([10.0, 6.0]), np.array(invalid), 0.95)

    c = CORPUS["weighted_tail"]
    losses, weights = np.array(c["losses"], float), np.array(c["weights"], float)
    for order in [np.arange(4), np.array([2, 3, 0, 1])]:
        es, cutoff, shares = _weighted_tail(losses[order], weights[order], c["confidence"])
        assert es == pytest.approx(22 / 3)
        assert cutoff == 6
        np.testing.assert_allclose(shares, np.array([1 / 3, 1 / 6, 1 / 2, 0])[order])


@pytest.mark.parametrize("horizons", [[], [1, 1], [0], [-2], [1.5], [True], {1}, None])
def test_invalid_horizons(horizons):
    with pytest.raises(nq.MetricsError):
        nq.horizon_risk(pl.Series([0.1]), horizons=horizons)


@pytest.mark.parametrize("confidence", [0, 1, math.inf, math.nan, -1, True, "0.5"])
def test_invalid_confidence(confidence):
    with pytest.raises(nq.MetricsError):
        nq.horizon_risk(pl.Series([0.1]), horizons=[1], confidence=confidence)


def test_window_errors_and_ruin():
    with pytest.raises(nq.EmptySeriesError):
        nq.horizon_risk(pl.Series([], dtype=pl.Float64), horizons=[1])
    for x in [[0.1], [0.1, None, 0.2], [None, None]]:
        with pytest.raises(nq.InsufficientDataError):
            nq.horizon_risk(pl.Series(x), horizons=[2])
    for x in [[math.inf], [-math.inf], [-1.1], [1e308, 1e308], [-0.999999] * 60]:
        with pytest.raises(nq.MetricsError):
            nq.horizon_risk(pl.Series(x), horizons=[len(x)])
    for end in [None, -1.0]:
        x = pl.Series([1e308, 1e308, end, 0.1, 0.2, -0.5])
        assert nq.horizon_risk(x, horizons=[3])[0].valid_windows == (1 if end is None else 4)
    x = pl.Series([0.25, -0.125])
    assert nq.horizon_risk(x, horizons=[1])[0].worst_start == 1
    x[0] = -0.25
    assert nq.horizon_risk(x, horizons=[1])[0].worst_start == 0
