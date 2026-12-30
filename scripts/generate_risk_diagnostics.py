"""Regenerate the portable diagnostics corpus using only the checked-in price history."""

import argparse
import hashlib
import json
import math
import struct
from fractions import Fraction
from pathlib import Path

import polars as pl

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "tests/fixtures/risk_diagnostics_v1.json"
METRICS = [
    "comp",
    "cagr",
    "avg_return",
    "avg_win",
    "avg_loss",
    "best",
    "worst",
    "win_rate",
    "profit_factor",
    "payoff_ratio",
    "volatility",
    "var",
    "cvar",
    "max_drawdown",
    "sharpe",
    "sortino",
    "calmar",
    "omega",
    "gain_to_pain_ratio",
    "tail_ratio",
    "common_sense_ratio",
    "kelly_criterion",
    "skewness",
    "kurtosis",
]


def fingerprint(values):
    return hashlib.sha256(struct.pack(f"<{len(values)}d", *values)).hexdigest()


def episode(values):
    """Independent exact wealth and peak oracle, including the initial capital."""
    wealth = [Fraction(1)]
    for r in values:
        wealth.append(wealth[-1] * (1 + Fraction(r)))
    peaks = [i for i, x in enumerate(wealth) if x == max(wealth[: i + 1])]
    gaps = [b - a - 1 for a, b in zip(peaks, peaks[1:] + [len(wealth)], strict=True)]
    longest = max(gaps)
    if not longest:
        return {"longest_underwater": 0, "deepest": None}
    trough = min(range(1, len(wealth)), key=lambda i: wealth[i] / max(wealth[:i]))
    peak = max(i for i in peaks if i < trough)
    end = next((i for i in peaks if i > trough), None)
    return {
        "longest_underwater": longest,
        "deepest": {
            "peak_index": peak - 1 if peak else None,
            "trough_index": trough - 1,
            "recovery_index": end - 1 if end else None,
            "recovery_periods": end - trough if end else None,
            "open": end is None,
            "depth": float(wealth[trough] / wealth[peak] - 1),
        },
    }


def replay(name, values, order, changed):
    return {
        "name": name,
        "returns": values,
        "returns_sha256": fingerprint(values),
        "order": order,
        "before": episode(values),
        "after": episode([values[i] for i in order]),
        "changed_metrics": changed,
    }


def decision_edges():
    """Reference via centered sample variance, independent of production raw moments."""
    tiny, huge = math.ulp(0.0), math.nextafter(math.inf, 0.0)
    balanced = ([-0.01] * 3 + [0.01] * 3) * 22
    cases = []
    for name, values in [
        ("below_balance", [*balanced[:-1], math.nextafter(0.01, 0.0)]),
        ("above_balance", [*balanced[:-1], math.nextafter(0.01, 1.0)]),
        ("signed_zeros", [-0.0, 0.0]),
        ("constant", [0.01] * 7),
        ("subnormal", [-tiny, tiny, tiny]),
        ("extreme_cancel", [huge, -tiny, -huge]),
        ("huge", [huge, huge, -huge]),
        ("negative", [-1.125, 0.125, -0.5]),
        ("almost_constant", [1.0, math.nextafter(1.0, 0.0)]),
    ]:
        xs = list(map(Fraction, values))
        mean = sum(xs, Fraction()) / len(xs)
        variance = sum((x - mean) ** 2 for x in xs) / (len(xs) - 1)
        decisions = []
        for t in [-huge, -12.0, -tiny, 0.0, tiny, 12.0, huge]:
            relation = None
            if variance:
                if (mean < 0) != (t < 0):
                    relation = -1 if mean < 0 else 1
                else:
                    delta = 252 * mean**2 / variance - Fraction(t) ** 2
                    relation = ((delta > 0) - (delta < 0)) * (-1 if mean < 0 else 1)
            decisions.append(
                {
                    "threshold_bits": struct.pack(">d", t).hex(),
                    "relation": relation,
                    "gt": relation > 0 if relation is not None else None,
                    "gte": relation >= 0 if relation is not None else None,
                }
            )
        cases.append({"name": name, "returns": values, "decisions": decisions})
    return cases


def sharpe_cases():
    # Exact sample moments of the supplied binary64 inputs, with zero risk-free rate.
    cases = []
    for name, values, boundary in [
        ("balanced", ([-0.01] * 3 + [0.01] * 3) * 22, 0.0),
        ("unit", [0.0] * 251 + [1 / 32], 1.0),
        ("negative_unit", [0.0] * 251 + [-1 / 32], -1.0),
    ]:
        n = len(values)
        total = sum(map(Fraction, values))
        d = n * sum(Fraction(x) ** 2 for x in values) - total**2
        assert d > 0 and 252 * (n - 1) * total**2 == n * d * Fraction(boundary) ** 2
        assert (total > 0) - (total < 0) == boundary
        decisions = []
        for t in [
            math.nextafter(boundary, -math.inf),
            boundary,
            math.nextafter(boundary, math.inf),
        ]:
            decisions.append(
                {
                    "threshold_bits": struct.pack(">d", t).hex(),
                    "relation": (boundary > t) - (boundary < t),
                    "gt": boundary > t,
                    "gte": boundary >= t,
                }
            )
        cases.append({"name": name, "returns": values, "decisions": decisions})
    return cases


def tail(losses, weights, q):
    """Consume mass in order, pro rata within each group of equal losses."""
    remaining = q
    shares = [0] * len(losses)
    for t in sorted(set(losses), reverse=True):
        group = [i for i, x in enumerate(losses) if x == t]
        mass = sum(weights[i] for i in group)
        if not mass:
            continue
        take = min(remaining, mass)
        for i in group:
            shares[i] = take * weights[i] / (mass * q)
        remaining -= take
        if remaining <= 0:
            break
    return sum(s * x for s, x in zip(shares, losses, strict=True)), shares


def interior_case():
    base, stress, q, budget = Fraction(4, 100), Fraction(1, 10), Fraction(1, 20), Fraction(85, 1000)
    # On the left the tail contains the shock and baseline. On the right it
    # contains the shock, all remaining baseline mass and some zero losses.
    lo = (budget - base) * 25 * q / (stress - base)
    hi = (base - budget * q) / (base - stress / 25)

    def evaluate(w: Fraction) -> Fraction:
        return tail([base, stress, 0], [1 - w, w / 25, 24 * w / 25], q)[0]

    assert evaluate(lo) == evaluate(hi) == budget
    assert evaluate(Fraction(0)) < budget < evaluate((lo + hi) / 2)
    assert evaluate(Fraction(1)) < budget
    return {
        "baseline_losses": [float(base)],
        "stress_losses": [float(stress)] + [0] * 24,
        "confidence": 0.95,
        "budget": float(budget),
        "interval": [str(lo), str(hi)],
        "endpoint_es": [float(evaluate(Fraction(0))), float(evaluate(Fraction(1)))],
    }


def stress_cases():
    """Hand-solved mixtures. Inputs are decimal returns, with gaps left in place."""
    return [
        {
            "name": name,
            "baseline": base,
            "stress": crisis,
            "horizon": h,
            "confidence": confidence,
            "loss_budget": budget,
            "interval": interval,
        }
        for name, base, crisis, h, confidence, budget, interval in [
            ("interior", [-0.04], [-0.1] + [0.0] * 24, 1, 0.95, 0.085, [15 / 16, 143 / 144]),
            ("singleton", [-0.375], [-1.0, 0.0, 0.0, 0.0], 1, 0.375, 0.5, [0.5, 0.5]),
            ("above_peak", [-0.375], [-1.0, 0.0, 0.0, 0.0], 1, 0.375, math.nextafter(0.5, 1), None),
            ("equal", [-0.25] * 3, [-0.25], 1, 0.95, 0.25, [0.0, 1.0]),
            ("none", [-0.25], [-0.25], 1, 0.95, math.nextafter(0.25, 1), None),
            ("already_over", [-0.5], [0.0], 1, 0.5, 0.25, [0.0, 0.75]),
            ("rising", [0.0], [-0.5], 1, 0.5, 0.25, [0.25, 1.0]),
            ("gains", [0.25, 0.5], [0.125], 1, 0.95, 0.0, None),
            ("only_zero", [-0.5, 0.0], [0.0], 1, 0.5, 0.5, [0.0, 0.0]),
            ("zero_budget", [0.0], [0.0], 1, 0.5, 0.0, [0.0, 1.0]),
            ("only_one", [0.0], [-0.5, 0.0], 1, 0.5, 0.5, [1.0, 1.0]),
            (
                "gaps",
                [None, 0.0, 0.0, None],
                [-0.5, 0.0, None, -0.5, 0.0],
                2,
                0.5,
                0.25,
                [0.25, 1.0],
            ),
        ]
    ]


def historical_mixture(base, stress):
    # Deliberately independent of the production inequality solver. These specific
    # historical samples bracket the target, so direct tail evaluation suffices.
    pooled = sorted([(x, False) for x in base] + [(x, True) for x in stress], reverse=True)

    def es(w: float) -> float:
        remaining, loss = 0.05, 0.0
        for x, is_crisis in pooled:
            take = min(remaining, w / len(stress) if is_crisis else (1 - w) / len(base))
            loss += take * x
            remaining -= take
            if remaining <= 0:
                break
        return loss / 0.05

    lo, hi = 0.0, 1.0
    assert es(lo) < 0.05 < es(hi)
    for _ in range(60):
        mid = (hi + lo) / 2
        if es(mid) >= 0.05:
            hi = mid
        else:
            lo = mid
    return {"endpoint_es": [es(0), es(1)], "interval": [hi, 1.0]}


def spy_cases():
    data = pl.read_parquet(ROOT / "tests/.data_cache/SPY_max.parquet")
    h = 10

    def losses(year: int) -> tuple[list[float], dict[str, int | str]]:
        rows = data.filter(pl.col("Date").dt.year() == year)
        values = rows["returns"].to_list()
        sample = [
            1 - math.prod(1 + r for r in values[i : i + h]) for i in range(len(values) - h + 1)
        ]
        return sample, {
            "year": year,
            "first": str(rows["Date"][0].date()),
            "last": str(rows["Date"][-1].date()),
            "windows": len(sample),
        }

    stress, crisis = losses(2008)
    cases = []
    for year in [2017, 2019, 2023]:
        base, meta = losses(year)
        offsets = [
            {
                "offset": i,
                "baseline_windows": len(base[i::h]),
                "stress_windows": len(stress[i::h]),
                **historical_mixture(base[i::h], stress[i::h]),
            }
            for i in range(h)
        ]
        cases.append({**meta, **historical_mixture(base, stress), "offsets": offsets})
    return {
        "returns_sha256": fingerprint(data["returns"].to_list()),
        "rows": len(data),
        "horizon": h,
        "confidence": 0.95,
        "budget": 0.05,
        "stress": crisis,
        "baselines": cases,
    }


def horizon_row(values, h, confidence):
    """Enumerate original positions and consume exact fractions of sorted windows."""
    windows = []
    for start in range(len(values) - h + 1):
        xs = values[start : start + h]
        if None not in xs:
            loss = -xs[0] if h == 1 else 1 - math.prod(1 + x for x in xs)
            windows.append((loss, start))
    windows.sort(key=lambda pair: -pair[0])
    n = len(windows)
    mass = 1 - Fraction(str(confidence))
    count = mass * n
    total = Fraction(0)
    for rank, (loss, _) in enumerate(windows):
        if rank >= count:
            break
        total += min(1, count - rank) * Fraction(loss)
    worst, start = windows[0]
    return {
        "horizon": h,
        "confidence": confidence,
        "valid_windows": n,
        "skipped_windows": len(values) - h + 1 - n,
        "expected_shortfall": float(total / count),
        "cutoff_loss": windows[math.ceil(count) - 1][0],
        "tail_mass": float(mass),
        "tail_count": float(count),
        "worst_loss": worst,
        "worst_start": start,
        "worst_end": start + h,
    }


def horizon_cases(values, order):
    cases = []
    for name, data, horizons, confidence in [
        ("rebound_before", values, [10, 1, 5, 21], 0.95),
        ("rebound_after", [values[i] for i in order], [10, 1, 5, 21], 0.95),
        ("gaps", [0.125, None, -0.5, 0.25, None, -0.25, -0.5, 0.125], [3, 1, 2], 0.7),
        ("ruin", [-1, 0.25, 0.5, -0.125, -1], [2, 1, 5], 0.5),
        ("gains", [0.125, 0.25, 0.125, 0.5], [1, 2, 4], 0.99),
        ("cutoff_ties", [-0.5, -0.25, -0.25, -0.25, 0.25], [1], 0.5),
        ("equal", [-0.125] * 8, [1, 3], 0.6),
        ("exact_count", [-0.25, -0.125] + [0.0] * 18, [1], 0.95),
        ("tiny_daily", [-1e-20], [1], 0.95),
        ("one_window", [None, -0.25, 0.125, None], [2], 0.9),
    ]:
        cases.append(
            {
                "name": name,
                "returns": data,
                "confidence": confidence,
                "horizons": horizons,
                "rows": [horizon_row(data, h, confidence) for h in horizons],
            }
        )
    return cases


def search_cases():
    """Expected counts from direct move enumeration on the replay fixtures.

    These examples stay well clear of rounding boundaries. Only maximum
    drawdown and Calmar can change materially under the listed permutations.
    A destination is the final index after removal and reinsertion.
    """
    return [
        {
            "name": name,
            "replay": rid,
            "move_index": move_index,
            "budget": budget,
            "source": source,
            "eligible": eligible,
            "accepted": accepted,
            "destination": dest,
            "longest": longest,
            "status": status,
        }
        for name, rid, move_index, budget, source, eligible, accepted, dest, longest, status in [
            ("delayed", 0, None, 200, 25, 226, 200, 225, 201, "found"),
            ("one_move", 0, 25, 1, 25, 226, 1, 26, 2, "found"),
            ("partial", 1, None, 1, 2, 3, 0, None, None, "budget_exhausted"),
            ("rejected", 1, None, 3, 2, 3, 0, None, None, "no_match"),
            ("no_improvement", 1, 0, 20, 0, 5, 5, None, None, "no_match"),
            ("earliest_source", 2, None, 3, 1, 2, 0, None, None, "no_match"),
            ("last", 2, 3, 4, 3, 0, 0, None, None, "no_match"),
            ("tied_winners", 3, 0, 5, 0, 5, 5, 3, 4, "found"),
            ("short_of_winner", 3, 0, 2, 0, 5, 2, None, None, "budget_exhausted"),
        ]
    ]


def corpus():
    values = [-0.001, 0.0011] * 12 + [-0.03, 0.032] + [0.0011, -0.001] * 113
    order = list(range(len(values)))
    order.insert(225, order.pop(25))
    es, shares = tail([10, 6, 6, 0], [Fraction(x, 10) for x in [1, 1, 3, 5]], Fraction(3, 10))
    return {
        "version": 1,
        "profile": {
            "metrics": METRICS,
            "periods_per_year": 252,
            "ddof": 1,
            "risk_free_rate": 0,
            "confidence": 0.95,
            "atol": 1e-12,
            "rtol": 1e-9,
        },
        "replays": [
            replay("delayed_rebound", values, order, []),
            replay(
                "clustered_losses",
                [0.125, -0.125, 0.25, -0.125, 0.0, 0.125],
                [0, 2, 1, 3, 4, 5],
                ["max_drawdown", "calmar"],
            ),
            replay("inception_and_ties", [-0.5, 1.0, -0.5, 1.0], [1, 0, 3, 2], []),
            replay(
                "longest_is_shallower", [0.125, -0.5, 1.0, -0.125, 0.0, 0.0], [0, 3, 4, 5, 2, 1], []
            ),
        ],
        "search_cases": search_cases(),
        "placements": {"source": 25, "first": 25, "count": 114, "step": 2, "initial_recovery": 1},
        "invalid_orders": [
            [0, 1, 2],
            [0, 1, 2, 2],
            [0, 1, 2, 4],
            [-1, 0, 1, 2],
            [0, 1, 2, 2.5],
            [False, 1, 2, 3],
        ],
        "horizon_cases": horizon_cases(values, order),
        "sharpe": sharpe_cases(),
        "decision_edges": decision_edges(),
        "weighted_tail": {
            "losses": [10, 6, 6, 0],
            "weights": [1, 1, 3, 5],
            "confidence": 0.7,
            "shares": list(map(str, shares)),
            "es": str(es),
        },
        "reverse_stress": interior_case(),
        "stress_cases": stress_cases(),
        "spy": spy_cases(),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    content = (json.dumps(corpus(), allow_nan=False, separators=(",", ":")) + "\n").encode()
    if parser.parse_args().check:
        if OUTPUT.read_bytes() != content:
            raise SystemExit("Stale risk diagnostics fixtures. Regenerate and sync all copies.")
    else:
        OUTPUT.write_bytes(content)
    print(hashlib.sha256(content).hexdigest(), OUTPUT.name)
