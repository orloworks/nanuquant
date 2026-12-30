"""Optional offline proposer. Read a prepared request on stdin, write a batch on stdout."""

import itertools
import json
import math
import sys
from collections import defaultdict
from functools import lru_cache
from typing import Any


def _runs(x: list[float]) -> tuple[float, list[int]]:
    """Return minimum signed drawdown and consecutive underwater counts."""
    wealth = peak = 1.0
    depth = 0.0
    runs = []
    run = 0
    for r in x:
        wealth *= 1 + r
        peak = max(peak, wealth)
        dd = wealth / peak - 1
        if not math.isfinite(dd) or dd <= -1:
            raise ValueError("Unresolvable wealth")
        depth = min(depth, dd)
        run = run + 1 if dd < 0 else 0
        runs.append(run)
    return depth, runs


def _roles(x: list[float], runs: list[int]) -> dict[int, str]:
    longest = max(runs)
    starts = {i - run for i, run in enumerate(runs) if run == longest and run}
    roles = {}
    for i, gain in enumerate(x[:-1]):
        if gain <= 0:
            continue
        prior = runs[i - 1] if i else 0
        if runs[i]:
            roles[i] = "gain below peak"
        elif prior and prior == longest:
            roles[i] = "recovery from a longest spell"
        elif i in starts:
            roles[i] = "peak before a longest spell"
        else:
            roles[i] = "other recovery" if prior else "other peak"
    return roles


@lru_cache(maxsize=1)
def fit() -> dict[str, tuple[int, int]]:
    """Estimate hit rates by role on every synthetic seven-step path.

    The training target is a proxy. Only the independent verifier sees all
    24 metrics and can establish whether a proposed order actually qualifies.
    """
    totals: dict[str, int] = defaultdict(int)
    hits: dict[str, int] = defaultdict(int)
    for values in itertools.product((-1 / 32, 0.0, 1 / 16), repeat=7):
        x = list(values)
        depth, runs = _runs(x)
        for i, role in _roles(x, runs).items():
            for j in range(i + 1, min(i + 6, len(x))):
                moved = x.copy()
                moved.insert(j, moved.pop(i))
                after, durations = _runs(moved)
                totals[role] += 1
                if abs(after - depth) <= 1e-12 + 1e-9 * abs(depth) and max(durations) > max(runs):
                    hits[role] += 1
    return {k: (hits[k], total) for k, total in totals.items()}


def propose(request: dict[str, Any]) -> dict[str, Any]:
    """Choose a source from the original path alone, then try consecutive delays."""
    counts = fit()
    x = request["returns"]
    k = min(request["max_candidates"], request["max_displacement"], len(x) - 1)
    roles = _roles(x, _runs(x)[1])
    if not roles:
        raise ValueError("This proposer needs a gain before the final observation")

    # Prefer sources with room for the budget, then the highest learned hit rate.
    # Iteration order breaks ties by earliest source.
    def rank(i: int) -> tuple[int, float]:
        hits, total = counts[roles[i]]
        return min(k, len(x) - i - 1), hits / total

    source = max(roles, key=rank)
    role = roles[source]
    hits, total = counts[role]
    proposals = []
    for dest in range(source + 1, min(len(x), source + 1 + int(k))):
        order = list(range(len(x)))
        order.insert(dest, order.pop(source))
        proposals.append(
            {
                "order": order,
                "rationale": (
                    f"Delay index {source} to {dest}. Its role was {role}. "
                    f"On synthetic paths {hits} of {total} delays in this group "
                    "lengthened the spell while preserving drawdown depth."
                ),
            }
        )
    return {
        "model": "synthetic-role-frequency-v1",
        "returns_sha256": request["returns_sha256"],
        "proposals": proposals,
    }


if __name__ == "__main__":
    print(json.dumps(propose(json.load(sys.stdin)), allow_nan=False, indent=2))
