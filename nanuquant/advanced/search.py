"""Bounded search for a longer underwater spell with unchanged daily metrics."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal, NamedTuple

import numpy as np
import polars as pl

from nanuquant.advanced.horizon import _horizon_inputs
from nanuquant.advanced.paths import (
    PathSensitivity,
    _outside,
    _path_data,
    _profile,
    _recovery,
    path_sensitivity,
)
from nanuquant.exceptions import MetricsError


class CounterexampleResult(NamedTuple):
    """A verified witness, or the coverage of an unsuccessful forward search."""

    status: Literal["found", "budget_exhausted", "no_match"]
    move_index: int
    max_candidates: int
    eligible: int
    attempts: int
    accepted: int
    complete: bool
    move: tuple[int, int] | None
    order: tuple[int, ...] | None
    comparison: PathSensitivity | None


def _score(data: pl.Series) -> tuple[float, int]:
    episode, longest = _recovery(data)
    return (episode.depth if episode else 0.0), longest


def _search(data: pl.Series, source: int, attempts: int) -> tuple[int, int | None, int]:
    _, best = _score(data)
    reference = _profile(data)
    accepted = 0
    winner = None
    work = data.to_numpy().copy()
    for dest in range(source + 1, source + attempts + 1):
        # Slide the same observation forward one place. No candidate matrix.
        work[dest - 1], work[dest] = work[dest], work[dest - 1]
        candidate = pl.Series(work)
        depth, longest = _score(candidate)
        if _outside(depth, reference["max_drawdown"]):
            continue
        metrics = _profile(candidate)
        if any(_outside(metrics[k], v) for k, v in reference.items()):
            continue
        accepted += 1
        if longest > best:
            best, winner = longest, dest
    return accepted, winner, best


def counterexample_search(
    returns: pl.Series,
    *,
    horizons: Sequence[int],
    max_candidates: int,
    move_index: int | None = None,
    confidence: float = 0.95,
) -> CounterexampleResult:
    """Delay one observation while keeping the 24 daily metrics within replay tolerance.

    Default to the earliest largest positive return. Try later final positions
    in order. Count every matching profile, including ties and shorter spells.
    A witness requires a strictly longer underwater spell. The earliest best
    destination wins. Horizons describe the winner and do not affect selection.
    """
    data = _path_data(returns)
    _, periods = _horizon_inputs(data, horizons, confidence)
    if (
        isinstance(max_candidates, bool)
        or not isinstance(max_candidates, (int, np.integer))
        or max_candidates <= 0
    ):
        raise MetricsError("Expected a positive integer candidate budget")
    if move_index is None:
        source = int(data.to_numpy().argmax())
        if data[source] <= 0:
            raise MetricsError("Expected a positive return for automatic selection")
    elif (
        isinstance(move_index, bool)
        or not isinstance(move_index, (int, np.integer))
        or not 0 <= move_index < len(data)
    ):
        raise MetricsError("Expected a valid zero-based move index")
    else:
        source = int(move_index)
    if not (data < 0).any():
        raise MetricsError("Search requires a finite daily profile with a loss")
    budget = int(max_candidates)
    eligible = len(data) - source - 1
    attempts = min(budget, eligible)
    complete = attempts == eligible
    accepted, winner, longest = _search(data, source, attempts)
    if winner is None:
        return CounterexampleResult(
            "no_match" if complete else "budget_exhausted",
            source,
            budget,
            eligible,
            attempts,
            accepted,
            complete,
            None,
            None,
            None,
        )
    indices = list(range(len(data)))
    indices.insert(winner, indices.pop(source))
    order = tuple(indices)
    comparison = path_sensitivity(data, order, horizons=periods, confidence=confidence)
    if (
        comparison.changed_metrics
        or comparison.after.longest_underwater != longest
        or longest <= comparison.before.longest_underwater
    ):
        raise MetricsError("Search winner failed replay verification")
    return CounterexampleResult(
        "found",
        source,
        budget,
        eligible,
        attempts,
        accepted,
        complete,
        (source, winner),
        order,
        comparison,
    )
