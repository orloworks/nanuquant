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


BENCHMARK = pl.Series(REF["benchmark"])
PRICE = 100 * (1 + RETURNS).cum_prod()


def close_all(got: list[float | None], want: list[float | None], rtol: float = 1e-9) -> None:
    assert len(got) == len(want)
    for i, (g, w) in enumerate(zip(got, want, strict=True)):
        assert close(float("nan") if g is None else g, w, rtol), f"[{i}] {g} != {w}"


@pytest.mark.parametrize("scn", SCENARIOS)
@pytest.mark.parametrize(
    ("key", "series"),
    [
        ("newey_west_excess", lambda scn: RETURNS - RF[scn]),
        ("newey_west_vs_benchmark", lambda scn: RETURNS - BENCHMARK),
    ],
)
def test_newey_west(scn, key, series):
    want = REF["scenarios"][scn]["series"][key]
    got = nq.newey_west_t_test(series(scn))
    assert close(got.t_stat, want["t"])
    # The reference's normal CDF is an approximation good to ~1.5e-7.
    assert math.isclose(got.p_value, want["p"], abs_tol=2e-7)


def test_newey_west_flat_series():
    want = REF["fixed"]["newey_west_flat"]
    got = nq.newey_west_t_test(pl.Series([0.001] * 100))
    assert (got.t_stat, got.p_value) == (want["t"], want["p"])


def test_benjamini_hochberg_with_missing():
    bh = REF["fixed"]["benjamini_hochberg"]
    p = [float("nan") if v is None else v for v in bh["p_values"]]
    close_all(nq.benjamini_hochberg(p).to_list(), bh["adjusted"])


def test_concentration_and_turnover():
    for row in REF["fixed"]["concentration"]:
        assert close(nq.hhi(row["weights"]), row["hhi"])
        assert close(nq.effective_holdings(row["weights"]), row["effective_holdings"])
    for row in REF["fixed"]["turnover"]:
        assert close(nq.turnover(row["new"], row["old"]), row["turnover"])


@pytest.mark.parametrize("scn", SCENARIOS)
def test_rolling_series(scn):
    want = REF["scenarios"][scn]["series"]
    w = want["rolling_window"]
    close_all(nq.rolling_cagr(RETURNS, rolling_period=w).to_list()[w - 1 :], want["rolling_cagr"])
    close_all(
        nq.rolling_win_rate(RETURNS, rolling_period=w).to_list()[w - 1 :], want["rolling_win_rate"]
    )
    close_all(
        nq.rolling_correlation(RETURNS, BENCHMARK, rolling_period=w).to_list()[w - 1 :],
        want["rolling_correlation"],
    )


@pytest.mark.parametrize("scn", SCENARIOS)
def test_regression_and_trend_clarity(scn):
    want = REF["scenarios"][scn]["series"]
    for key, y in (("linear_regression_returns", RETURNS), ("linear_regression_price", PRICE)):
        fit = nq.linear_regression(y)
        ref = want[key]
        close_all(list(fit), [ref["slope"], ref["intercept"], ref["r_squared"]])
    t = want["trend_window"]
    close_all(nq.indicators.trend_clarity(PRICE, t).to_list()[t - 1 :], want["trend_clarity"])


@pytest.mark.parametrize("scn", SCENARIOS)
def test_opt_in_conventions(scn):
    want = REF["scenarios"][scn]["options"]
    rf = RF[scn]
    excess = RETURNS - rf
    assert close(nq.sortino(RETURNS, risk_free_rate=rf, ddof=1), want["sortino"])
    assert close(-nq.cvar(RETURNS, strict=True), want["expected_shortfall"])
    assert nq.consecutive_wins(excess, zeros="skip") == want["max_consec_wins"]
    assert nq.consecutive_losses(excess, zeros="skip") == want["max_consec_losses"]
    ir = nq.information_ratio(RETURNS, BENCHMARK, annualize=True)
    assert close(ir, want["information_ratio_annualized"])
    alpha, beta = nq.greeks(RETURNS, BENCHMARK, alpha_method="cagr")
    assert close(alpha, want["alpha_cagr"])
    assert close(beta, want["beta"])


def test_serenity_rejects_unknown_cvar_method():
    with pytest.raises(ValueError, match="cvar_method"):
        nq.serenity_index(RETURNS, cvar_method="historical")  # type: ignore[arg-type]
