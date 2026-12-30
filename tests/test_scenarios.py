"""Offline model responses must earn their score by public replay."""

import json
from copy import deepcopy
from pathlib import Path

import polars as pl
import pytest

import nanuquant as nq
from experiments.scenarios import evaluate, prepare

ROOT = Path(__file__).resolve().parents[1] / "experiments"
CASE = json.loads((ROOT / "example.json").read_text())
REPLY = json.loads((ROOT / "proposals.json").read_text())


def test_model_orders_are_replayed_and_the_input_is_preserved():
    original = deepcopy((CASE, REPLY))
    assert prepare(CASE)["returns_sha256"] == REPLY["returns_sha256"]
    report = evaluate(CASE, REPLY, nq)
    assert report == evaluate(CASE, REPLY, nq)
    assert report["input"] == CASE
    assert report["model"] == REPLY["model"]
    assert report["baseline"]["accepted"] == 2
    assert report["baseline"]["verified"] == 0
    assert report["proposed"]["verified"] == 2
    assert report["proposed"]["best"] == 1
    for i, row in enumerate(report["proposed"]["candidates"]):
        assert row["order"] == REPLY["proposals"][i]["order"]
        assert row["rationale"] == REPLY["proposals"][i]["rationale"]
        assert row["returns_sha256"] == REPLY["returns_sha256"]
        replay = nq.path_sensitivity(pl.Series(CASE["returns"]), row["order"], horizons=[2, 1])
        assert row["after"]["metrics"] == replay.after.metrics
        assert row["deltas"] == replay.deltas
        assert row["after"]["longest_underwater"] == [3, 5][i]
        assert row["after"]["horizons"][0]["expected_shortfall"] == pytest.approx(0.028933)
        assert row["after"]["deepest"]["open"] == bool(i)
    assert report["before"]["longest_underwater"] == 1
    assert original == (CASE, REPLY)


def test_baseline_counts_all_improvements_and_rejects_changed_profiles():
    case = {**CASE, "returns": [-0.001, 0.0011, *CASE["returns"][2:]]}
    reply = deepcopy(REPLY)
    reply["returns_sha256"] = prepare(case)["returns_sha256"]
    reply["proposals"][0]["order"] = [0, 1, 3, 4, 2, 5, 6, 7]
    result = evaluate(case, reply, nq)
    assert result["baseline"]["verified"] == 2
    assert result["baseline"]["best"] == 1
    assert result["proposed"]["verified"] == 1
    assert result["proposed"]["candidates"][0]["changed_metrics"] == ["max_drawdown", "calmar"]


@pytest.mark.parametrize(
    "field,bad",
    [
        ("order", [0, 1, 1, 3, 4, 5, 6, 7]),
        ("order", list(range(8))),
        ("order", [1, False, 2, 3, 4, 5, 6, 7]),
        ("order", [0, 2, 3, 4, 1, 5, 6, 7]),
        ("order", [1, 0, 2, 3, 4, 5, 6, 8]),
        ("order", [1, 0]),
        ("rationale", " "),
        ("verified", True),
        ("score", 100),
        ("order", REPLY["proposals"][1]["order"]),
    ],
)
def test_invalid_proposal_rejected_before_replay(field, bad):
    reply = deepcopy(REPLY)
    reply["proposals"][0][field] = bad
    with pytest.raises(ValueError):
        evaluate(CASE, reply, None)


def test_request_and_response_cannot_exchange_authority():
    for key, bad in [
        ("returns", [None, 0.01, 0.02, -0.01]),
        ("returns", [-1, 1, 1, 1]),
        ("returns", [0.1, -0.1, float("nan"), 0.2]),
        ("horizons", []),
        ("horizons", [1, 1]),
        ("horizons", [9]),
        ("max_candidates", False),
        ("max_displacement", 0),
        ("confidence", 1),
    ]:
        with pytest.raises(ValueError):
            prepare({**CASE, key: bad})
    for updates in [
        {"returns_sha256": "0" * 64},
        {"max_candidates": 100},
        {"model": ""},
        {"proposals": []},
        {"proposals": REPLY["proposals"] * 2},
    ]:
        with pytest.raises(ValueError):
            evaluate(CASE, {**REPLY, **updates}, None)


def test_different_orders_for_the_same_realized_path_count_once():
    case = {**CASE, "returns": [0.05, 0.002, -0.03, 0.032, 0.001, 0.001]}
    reply = {
        "model": "test",
        "returns_sha256": prepare(case)["returns_sha256"],
        "proposals": [
            {"order": [0, 1, 3, 2, 4, 5], "rationale": "Move the loss."},
            {"order": [0, 1, 3, 2, 5, 4], "rationale": "Also swap equal gains."},
        ],
    }
    arm = evaluate(case, reply, nq)["proposed"]
    assert (arm["attempts"], arm["accepted"], arm["verified"], arm["best"]) == (2, 2, 1, 0)


def test_limits_apply_independently_and_input_snapshot_survives_mutation():
    case, reply = deepcopy((CASE, REPLY))
    case["max_displacement"] = 1
    reply["proposals"] = [
        reply["proposals"][1],
        {"order": [1, 0, 2, 3, 4, 5, 6, 7], "rationale": "Swap gains."},
    ]
    result = evaluate(case, reply, nq)
    assert result["baseline"]["attempts"] == 1 and not result["matched_attempts"]
    case["returns"][0] = 5
    reply["proposals"][0]["order"][2] = 7
    assert result["input"]["returns"][0] == 0.05
    assert result["proposed"]["candidates"][0]["order"][2] == 3
    with pytest.raises(ValueError):
        evaluate(case, reply, None)


def test_synthetic_selector_trains_separately_and_proposes_legal_delays():
    from experiments.propose import fit, propose

    assert sum(n for _, n in fit().values()) == 14580
    request = prepare(CASE)
    reply = propose(request)
    assert reply == propose(request)
    assert [p["order"].index(3) for p in reply["proposals"]] == [4, 5]
    result = evaluate(CASE, reply, nq)
    assert result["matched_attempts"] and result["proposed"]["verified"] == 2
    limited = {**CASE, "max_displacement": 1}
    assert len(propose(prepare(limited))["proposals"]) == 1
    with pytest.raises(ValueError):
        propose(prepare({**CASE, "returns": [-0.01, 0.0, 0.0, 0.05]}))


def test_the_source_can_be_last_and_the_model_can_still_propose_a_move():
    case = {**CASE, "returns": [0.125, -0.0, -0.25, 0.5]}
    request = prepare(case)
    assert (
        request["returns_sha256"]
        != prepare({**case, "returns": [0.125, 0, -0.25, 0.5]})["returns_sha256"]
    )
    reply = {
        "model": "test",
        "returns_sha256": request["returns_sha256"],
        "proposals": [{"order": [1, 0, 2, 3], "rationale": "Swap gain and zero."}],
    }
    result = evaluate(case, reply, nq)
    assert result["baseline"]["attempts"] == 0 and not result["matched_attempts"]
    assert result["before"]["longest_underwater"] == 1
