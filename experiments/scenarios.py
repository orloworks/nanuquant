"""Prepare a proposal request or independently replay a saved response offline."""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import struct
import sys
from collections.abc import Iterable, Iterator
from copy import deepcopy
from pathlib import Path
from types import ModuleType
from typing import Any

import polars as pl

Record = dict[str, Any]
INSTRUCTIONS = (
    "Return only JSON with model, returns_sha256 and proposals. Give each proposal "
    "a zero-based order and a short rationale. Use each original index exactly once. "
    "Move no index more than max_displacement places. Submit 1 to max_candidates "
    "distinct nonidentity orders. Seek a longer consecutive run below peak wealth "
    "while preserving all 24 daily metrics. Do not report scores."
)


def _fields(record: Record, *keys: str) -> None:
    if not isinstance(record, dict) or set(record) != set(keys):
        raise ValueError(f"Expected exactly {', '.join(keys)}")


def _number(x: Any) -> bool:
    return type(x) in (int, float) and abs(x) <= sys.float_info.max


def _integer(x: Any) -> bool:
    return _number(x) and abs(x) < 2**53 and int(x) == x


def prepare(case: Record) -> Record:
    """Build the model request from caller-controlled inputs, before any search."""
    _fields(case, "returns", "horizons", "confidence", "max_candidates", "max_displacement")
    x, h, c = case["returns"], case["horizons"], case["confidence"]
    if (
        not isinstance(x, list)
        or len(x) < 4
        or not all(_number(v) and v > -1 for v in x)
        or not min(x) < 0 < max(x)
    ):
        raise ValueError("Expected finite simple returns above -1 with a gain and a loss")
    if (
        not isinstance(h, list)
        or not h
        or not all(_integer(v) and 1 <= v <= len(x) for v in h)
        or len(set(h)) != len(h)
        or not _number(c)
        or not 0 < c < 1
    ):
        raise ValueError("Invalid horizons or confidence")
    for name in ("max_candidates", "max_displacement"):
        if not _integer(case[name]) or case[name] <= 0:
            raise ValueError(f"Invalid {name}")
    digest = hashlib.sha256(struct.pack(f"<{len(x)}d", *x)).hexdigest()
    return {**deepcopy(case), "returns_sha256": digest, "instructions": INSTRUCTIONS}


def _validate(request: Record, response: Record) -> None:
    _fields(response, "model", "returns_sha256", "proposals")
    if response["returns_sha256"] != request["returns_sha256"]:
        raise ValueError("Response belongs to different returns")
    if not isinstance(response["model"], str) or not response["model"].strip():
        raise ValueError("Expected a model name")
    proposals = response["proposals"]
    if not isinstance(proposals, list) or not 1 <= len(proposals) <= request["max_candidates"]:
        raise ValueError("Expected a nonempty response within the candidate budget")
    n = len(request["returns"])
    seen = {tuple(range(n))}
    for item in proposals:
        _fields(item, "order", "rationale")
        if not isinstance(item["rationale"], str) or not item["rationale"].strip():
            raise ValueError("Expected a rationale")
        order = item["order"]
        if (
            not isinstance(order, list)
            or len(order) != n
            or not all(_integer(i) and 0 <= i < n for i in order)
            or len(set(order)) != n
            or tuple(order) in seen
        ):
            raise ValueError("Expected a distinct nonidentity permutation")
        if any(abs(i - j) > request["max_displacement"] for j, i in enumerate(order)):
            raise ValueError("Displacement exceeds the limit")
        seen.add(tuple(order))


def _summary(path: Any) -> Record:
    return {
        "metrics": path.metrics,
        "deepest": path.deepest._asdict() if path.deepest else None,
        "longest_underwater": path.longest_underwater,
        "horizons": [row._asdict() for row in path.horizons],
    }


def evaluate(case: Record, response: Record, api: ModuleType) -> Record:
    """Count distinct improvements for each arm and reconcile P5 with direct replay."""
    request = prepare(case)
    _validate(request, response)
    data = pl.Series(case["returns"], dtype=pl.Float64)
    opts = {"horizons": [int(h) for h in case["horizons"]], "confidence": case["confidence"]}
    budget = int(min(case["max_candidates"], case["max_displacement"]))
    p5 = api.counterexample_search(data, max_candidates=budget, **opts)
    source = p5.move_index

    def moves() -> Iterator[Record]:
        for dest in range(source + 1, source + 1 + p5.attempts):
            order = list(range(len(data)))
            order.insert(dest, order.pop(source))
            yield {"order": order, "rationale": f"Delay index {source} to {dest}."}

    before: Record | None = None

    def score(items: Iterable[Record]) -> Record:
        nonlocal before
        rows: list[Record] = []
        accepted = 0
        best = None
        paths = set()
        for item in items:
            order = [int(i) for i in item["order"]]
            replay = api.path_sensitivity(data, order, **opts)
            if before is None:
                before = _summary(replay.before)
            duration = replay.after.longest_underwater
            matched = not replay.changed_metrics
            accepted += int(matched)
            improved = matched and duration > replay.before.longest_underwater
            if improved:
                # Swapping equal returns can give different orders for the same path.
                paths.add(tuple(case["returns"][i] for i in order))
                if best is None or duration > rows[best]["after"]["longest_underwater"]:
                    best = len(rows)
            rows.append(
                {
                    "returns_sha256": request["returns_sha256"],
                    "order": order,
                    "rationale": item["rationale"],
                    "changed_metrics": list(replay.changed_metrics),
                    "deltas": replay.deltas,
                    "after": _summary(replay.after),
                    "improved": improved,
                }
            )
        return {
            "attempts": len(rows),
            "accepted": accepted,
            "verified": len(paths),
            "best": best,
            "candidates": rows,
        }

    baseline = score(moves())
    best = baseline["best"]
    winner = None if best is None else tuple(baseline["candidates"][best]["order"])
    if baseline["accepted"] != p5.accepted or winner != p5.order:
        raise RuntimeError("P5 and direct replay disagree")
    proposed = score(response["proposals"])
    return {
        "input": deepcopy(case),
        "returns_sha256": request["returns_sha256"],
        "model": response["model"],
        "before": before,
        "baseline": {**baseline, "source": source, "status": p5.status},
        "proposed": proposed,
        "matched_attempts": baseline["attempts"] == proposed["attempts"],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", type=Path)
    parser.add_argument("response", type=Path, nargs="?")
    parser.add_argument("--blood", action="store_true", help="Use the named Blood package")
    args = parser.parse_args()
    # Keep the sign of a JSON integer spelled -0 for the binary64 fingerprint.
    case = json.loads(args.case.read_text(), parse_int=lambda v: -0.0 if v == "-0" else int(v))
    if args.response:
        api = importlib.import_module("nanuquant_blood" if args.blood else "nanuquant")
        result = evaluate(case, json.loads(args.response.read_text()), api)
    else:
        result = prepare(case)
    print(json.dumps(result, allow_nan=False, indent=2))
