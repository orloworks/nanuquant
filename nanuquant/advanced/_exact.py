"""Exact binary64 arithmetic for historical risk thresholds."""

from __future__ import annotations

import heapq
from collections.abc import Iterable, Sequence
from fractions import Fraction
from itertools import groupby


def _units(x: float) -> int:
    """Represent every finite binary64 as an integer multiple of 2**-1074."""
    numerator, denominator = float(x).as_integer_ratio()
    return numerator << (1075 - denominator.bit_length())


def stress_interval(
    base: Sequence[float],
    stress: Sequence[float],
    budget: float,
    confidence: float,
    candidates: Sequence[float] | None = None,
) -> tuple[float, float] | None:
    """Inputs are ascending. Optional candidate cutoffs are untrusted hints."""
    m, n = len(base), len(stress)
    p, d = confidence.as_integer_ratio()
    q = d - p
    target = _units(budget)
    thresholds: Iterable[float]
    if candidates is None:
        merged = heapq.merge(reversed(base), reversed(stress), reverse=True)
        thresholds = (t for t, _ in groupby(merged))
    else:
        # Always include the exact minimizing cutoffs at w=0 and w=1.
        thresholds = sorted({base[m * p // d], stress[n * p // d], *candidates}, reverse=True)

    lo, hi = Fraction(0), Fraction(1)
    left_ok = right_ok = True
    i, j = m, n
    sx = sy = 0
    for t in thresholds:
        while i and base[i - 1] > t:
            i -= 1
            sx += _units(base[i])
        while j and stress[j - 1] > t:
            j -= 1
            sy += _units(stress[j])
        u = _units(t)
        above_x, above_y = m - i, n - j
        gap = (u - target) * q
        # Residuals at w=0 and w=1 share a positive denominator m*n*d.
        a = (gap * m + (sx - above_x * u) * d) * n
        b = (gap * n + (sy - above_y * u) * d) * m
        if a < 0 and b < 0:
            return None

        while i and base[i - 1] == t:
            i -= 1
            sx += u
        while j and stress[j - 1] == t:
            j -= 1
            sy += u
        if a < 0 or b < 0:
            root = Fraction(a, a - b)
            if (a < 0 and root > lo) or (b < 0 and root < hi):
                # A candidate crossing is tight iff its tail straddles this
                # cutoff. This certifies feasibility against every omitted line.
                supported = True
                if candidates is not None:
                    x = (root.denominator - root.numerator) * n
                    y = root.numerator * m
                    mass = q * m * n * root.denominator
                    supported = (
                        (x * above_x + y * above_y) * d <= mass <= (x * (m - i) + y * (n - j)) * d
                    )
                if a < 0:
                    lo, left_ok = root, supported
                else:
                    hi, right_ok = root, supported
                if lo > hi:
                    return None
        # All lower thresholds have at least q mass above them in both groups.
        if (m - i) * d >= m * q and (n - j) * d >= n * q:
            break

    if not (left_ok and right_ok):
        return stress_interval(base, stress, budget, confidence)
    return float(lo), float(hi)


def sharpe_relation(values: Sequence[float], threshold: float) -> int:
    """Compare a nonconstant, finite sample with a finite annualized threshold."""
    total = squares = 0
    for value in values:
        x = _units(value)
        total += x
        if threshold:
            squares += x * x

    direction = (total > 0) - (total < 0)
    target = (threshold > 0) - (threshold < 0)
    if direction != target or not direction:
        return (direction > target) - (direction < target)

    # Scaling all returns by 2**1074 cancels from S² / (nQ - S²).
    n = len(values)
    p, d = threshold.as_integer_ratio()
    left = 252 * (n - 1) * total * total * d * d
    right = n * (n * squares - total * total) * p * p
    return direction * ((left > right) - (left < right))
