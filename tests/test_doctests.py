"""The docstring examples are documentation of the library's accuracy: run them.

Covers the modules whose examples have been checked; add a module here once its
examples pass.
"""

from __future__ import annotations

import doctest
import importlib

import pytest

from nanuquant.advanced import resampling
from nanuquant.core import cashflow, performance, periods, risk, timeseries
from nanuquant.institutional import allocation, oos, robustness

# The package re-exports a ``distribution`` function, which shadows the module attribute.
distribution = importlib.import_module("nanuquant.core.distribution")

FLAGS = doctest.ELLIPSIS | doctest.NORMALIZE_WHITESPACE


@pytest.mark.parametrize(
    "module",
    [
        distribution,
        risk,
        performance,
        periods,
        timeseries,
        cashflow,
        robustness,
        oos,
        allocation,
        resampling,
    ],
    ids=lambda m: m.__name__,
)
def test_docstring_examples(module) -> None:
    result = doctest.testmod(module, optionflags=FLAGS, verbose=False)
    assert result.attempted > 0
    assert result.failed == 0, f"{result.failed} docstring example(s) failed in {module.__name__}"
