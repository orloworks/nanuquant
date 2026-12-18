"""Cross-check against values from an independent reference implementation (tests/fixtures/reference.json)."""

import json
import math
from datetime import date, timedelta
from pathlib import Path

import polars as pl
import pytest

import nanuquant as nq

REF = json.loads((Path(__file__).parent / "fixtures" / "reference.json").read_text())
RETURNS = pl.Series(REF["returns"])
DATES = pl.Series([date(2020, 1, 1) + timedelta(days=i) for i in range(len(RETURNS))])
RF = {
    "fixture": pl.Series([0.0] * len(RETURNS)),
    "fixture_cash": pl.Series(
        [0.04 / 252 * (1 + 0.5 * math.sin(i / 30)) for i in range(len(RETURNS))]
    ),
}
SCENARIOS = sorted(REF["scenarios"])


def close(got: float, want: float | None, rtol: float = 1e-9) -> bool:
    if want is None:
        return math.isnan(got) or math.isinf(got)
    return math.isclose(got, want, rel_tol=rtol, abs_tol=rtol)


@pytest.mark.parametrize("scn", SCENARIOS)
@pytest.mark.parametrize(
    ("group", "fn"),
    [
        ("drawdown_stats", lambda: nq.drawdown_stats(RETURNS)),
        ("period_stats", lambda: nq.period_stats(RETURNS, DATES)),
        ("trailing_returns", lambda: nq.trailing_returns(RETURNS, DATES)),
    ],
)
def test_raw_series_stats(scn, group, fn):
    got = fn()
    for key, want in REF["scenarios"][scn][group].items():
        assert close(got[key], want), f"{group}.{key}: {got[key]} != {want}"


@pytest.mark.parametrize("scn", SCENARIOS)
def test_drawdown_episode_count(scn):
    assert nq.drawdown_stats(RETURNS)["episodes"] == REF["scenarios"][scn]["drawdown_episodes"]


@pytest.mark.parametrize("scn", SCENARIOS)
def test_excess_return_stats(scn):
    want = REF["scenarios"][scn]["return_stats"]
    excess = RETURNS - RF[scn]
    assert close(nq.smart_sharpe(excess), want["smart_sharpe"])
    assert close(nq.smart_sortino(excess), want["smart_sortino"])
    assert close(nq.risk_of_ruin(excess), want["risk_of_ruin"])
    assert close(nq.cpc_index(excess), want["cpc_index"])
    assert close(
        nq.serenity_index(excess, cvar_method="empirical"), want["serenity_index_empirical"]
    )
    # The reference's normal CDF is an approximation good to ~1e-7.
    assert close(nq.probabilistic_sharpe_ratio(excess).psr, want["probabilistic_sharpe"], rtol=1e-6)


def test_serenity_rejects_unknown_cvar_method():
    with pytest.raises(ValueError, match="cvar_method"):
        nq.serenity_index(RETURNS, cvar_method="historical")  # type: ignore[arg-type]
