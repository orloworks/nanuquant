# Advanced Trading Metrics API Reference

> **Disclaimer**: NanuQuant is for educational and research purposes only. These metrics do **NOT** constitute financial advice and should not be the sole basis for trading decisions. See [DISCLAIMER](https://github.com/launchstack-dev/nanuquant/blob/main/DISCLAIMER.md).

This document covers advanced trading metrics designed for systematic strategy evaluation.

Module: `nanuquant.advanced.trades`

---

## Table of Contents

- [Strategy-aware replay](#strategy-aware-replay)
- [Strategy Fragility Report](#strategy-fragility-report)
- [Exposure Metrics](#exposure-metrics)
- [Return Adjustments](#return-adjustments)
- [Quality Metrics](#quality-metrics)
- [Risk Metrics](#risk-metrics)
- [Autocorrelation-Adjusted Metrics](#autocorrelation-adjusted-metrics)
- [Resampling](#resampling)

---

## Strategy-aware replay

`nq.strategy_replay` reruns your algorithm after an execution change. Use it
when the next order depends on fills, exposure, equity, drawdown or strategy
memory. For a precomputed schedule or observed account returns, use the
[Strategy Fragility Report](#strategy-fragility-report).

```python
import polars as pl
import nanuquant as nq

def make_strategy():
    stopped = False

    def decide(state: nq.ReplayState):
        nonlocal stopped
        stopped |= state.drawdown <= -0.04
        return [0.0, 0.0] if stopped else [0.5, -0.5]

    return decide

moves = pl.DataFrame({
    "A": [-0.06, 0.08, 0.02, -0.01, 0.04],
    "B": [0.04, -0.04, -0.02, 0.03, 0.02],
})
result = nq.strategy_replay(
    moves, make_strategy, horizons=[1, 2], initial_equity=1000, trace=True,
    scenarios=[
        nq.ExecutionScenario("late", delay_bars=1),
        nq.ExecutionScenario("thin", fill_fraction=0.5, extra_cost_bps=2),
    ],
)
late = result.scenarios[0]
print(late.fixed.total_return, late.replayed.risk.total_return, late.first_changed_bar)
```

The baseline loses 5% in the first bar and stops. The late run starts flat,
misses that loss and continues trading. The first decision change is at
index 1. A new factory invocation gives each path separate private memory.
Keep all mutable strategy state inside the factory. The callback is synchronous.

### Bar timing and units

1. Supply one row of simple asset returns per bar, in chronological order.
   Columns define asset order. Horizons count bars. Defaults are 95% confidence,
   unit equity and zero fees and borrow. The baseline starts flat.
2. At each open `ReplayState` holds the zero-based `bar`, `equity`,
   `peak_equity`, signed `drawdown`, drifted `weights` and `previous`
   (the last completed `ReplayBar`, initially `None`). Read prices through
   `previous.asset_returns`. Keep external features aligned to what was
   available at that decision.
3. Return signed target weights as a sequence, one-dimensional NumPy array
   or Polars Series. A zero vector requests liquidation. `None` submits
   nothing. Any older order due now still executes. The delay counts bars
   from decision to execution. The default scenario delays one bar.
   Pass `scenarios=[]` for the baseline alone.
4. At execution, each leg fills `fill_fraction` of the difference between
   the due target and the drifted holding. Use a scalar in [0, 1] or a
   DataFrame matching the market shape and column order, indexed by **fill
   bar**. Unfilled amounts expire. Charge `cost_bps + extra_cost_bps` on
   actual absolute traded notional and `short_borrow_bps_per_bar` on the
   resulting short magnitude. Never normalize signed exposure. The current
   market move then updates NAV and the next bar's weights. Cash earns zero.
   No forced exit or orders beyond the sample are executed.

### Reading a run

Each scenario reports the risk of the original submissions under the stress
(`fixed`) and the strategy rerun (`replayed`). `changed_decisions` and
`first_changed_bar` compare submissions at decision time, including any
change between no order and a target. `feedback_return_delta` subtracts the
fixed compounded return from the rerun's. A hypothetical ruin stops that
path at `risk.ruin_bar` and leaves its full-path statistics and the delta
unavailable. Baseline ruin raises an error because later control decisions
would be missing.

The baseline and reruns expose `positions`, `net_returns`, `traded_notional`,
`total_traded_notional` and `risk`. Use `trace=True` to retain `bars`. The
trace separates each submitted `target` from `due_target` and its `source_bar`.
Signed `fills`, post-fill `held`, execution and borrow costs are fractions of
opening NAV. Equity is the closing account value. The default omits the log
while keeping the previous bar available to the strategy.

## Strategy Fragility Report

`nq.strategy_fragility_report` evaluates one chronological trading strategy. Use
one row per bar, from intraday to daily or slower. All returns are decimal
simple returns. Use consistent intervals and align the data before calling.
The report keeps zero-return and flat bars. It rejects gaps, nonfinite values
and baseline insolvency.

### From a trading ledger

Pass after-cost NAV returns and the **sum of absolute fill values divided by
opening NAV** for each bar. Count entry and exit separately, even if the
strategy finishes the bar flat. A $50,000 buy and a $50,000 sell on $100,000
of opening equity give 1.0. Include any existing fees, financing and borrow
in the net series once.

```python
import polars as pl
import nanuquant as nq

net = pl.Series([0.002, -0.001, 0.002, 0.0, -0.002])
fills = pl.Series([2.0, 3.0, 1.0, 4.0, 0.0])
report = nq.strategy_fragility_report(
    net, horizons=[1, 2], traded_notional=fills, extra_cost_bps=2,
)
print(report.trading.break_even_extra_bps, report.trading.at_extra_cost.total_return)
```

For a daily mark-to-market history, use the aligned `.returns` from
`nq.trades_to_returns(..., aggregation="equity", prices=..., initial_capital=...)`.
Check the initial NAV convention and include any missing financing. Individual
overlapping trade returns cannot be compounded as account returns.
Omitting turnover leaves `trading` unavailable. Net returns alone leave
`positions` and `delayed` unavailable.

### From a long/short algorithm

```python
targets = pl.DataFrame({"A": [1.0, -1.0, 0.0, 0.5], "B": [-1.0, 1.0, 0.0, -0.5]})
moves = pl.DataFrame({"A": [0.02, 0.015, -0.03, 0.01], "B": [0.01, 0.01, 0.02, -0.01]})
book = nq.StrategyPositions(targets, moves, cost_bps=5, short_borrow_bps_per_bar=0.1)
report = nq.strategy_fragility_report(
    book, horizons=[1, 3], confidence=0.95, remove_best=1,
    stress_returns=pl.Series([-0.08, 0.01, -0.05, 0.02]), loss_budget=0.04,
)
print(report.positions, report.baseline.total_return, report.delayed.total_return)
```

Use the same asset columns in identical order. Row `t` holds the signed
fraction of opening NAV **already effective for** return `t`. Shift close-based
signals to their first executable bar. A +1/−1 pair has gross exposure 2
and net exposure 0. Targets are never normalized. Repeated targets rebalance
after drift. Supply realized NAV and fills for trades within a bar.

- The book starts flat, pays for initial entry and has no forced final exit.
  Each bar trades the absolute difference from the prior risky holdings
  marked to market and divided by current NAV. A direct +1 to −1 reversal
  with no drift trades 2. Fees use full traded notional. Short carry uses
  positive short exposure per bar. Idle cash earns zero.
- `net_returns` is the modeled or supplied baseline. `positions` counts
  active bars, simultaneous long/short bars and direct per-asset flips.
  Long and short contributions are signed sums of each bar's P&L divided by
  that bar's opening NAV. Subtract summed fees and borrow to reconcile the
  arithmetic sum of returns. `baseline.total_return` compounds them.
- `delayed` starts flat and applies the prior target to each current bar.
  The last target falls outside the sample. Turnover, fees and borrow are
  recomputed. Signals and market prices stay fixed.
- `trading.at_extra_cost` subtracts `extra_cost_bps / 10000` times each bar's
  fixed turnover (default 1 bp). `break_even_extra_bps` estimates the added
  rate that erases the compounded gain. It is zero for a nonprofitable book
  with turnover and `None` for zero turnover.
- `best_bars` ranks up to `remove_best` positive bars (default 1), earliest
  first on ties. `without_best` sets those net returns to zero in place.
  Each scenario includes the deepest drawdown, longest underwater run and
  overlapping horizon losses with expected shortfall. All indices start
  at zero. A hypothetical loss of 100% or more sets `ruin_bar` and leaves
  full-path statistics unavailable.
- Pass `stress_returns` and `loss_budget` together to get `reverse_stress`
  intervals at every horizon. Use another net strategy path at the same
  frequency. The interval gives the hypothetical stress weight meeting
  the ES budget. It is independent of the execution scenarios.
- For daily histories only, set `daily_search_budget=5` to try delaying
  the first recovery of a longest underwater stretch by up to five slots.
  If the full budget does not fit, the search uses the largest gain. This
  checks reordered P&L against the 24 default daily metrics and requires a
  finite daily profile. Inspect `daily_search.status` and `comparison`.

## Exposure Metrics

### exposure

Percentage of time capital is deployed in the market.

```python
nq.exposure(returns: pl.Series) -> float
```

**Parameters:**
- `returns`: Series of period returns (0 indicates no position)

**Returns:** Fraction of periods with non-zero returns (0.0 to 1.0)

**Example:**
```python
returns = pl.Series([0.01, 0, 0.02, 0, 0, 0.01])
exp = nq.exposure(returns)  # 0.5 (50% of time in market)
```

**Use Case:** Useful for comparing strategies with different investment intensities. A strategy with high returns but low exposure may not utilize capital efficiently.

---

## Return Adjustments

### ghpr

Geometric Holding Period Return - the geometric mean of (1 + returns).

```python
nq.ghpr(returns: pl.Series) -> float
```

**Parameters:**
- `returns`: Series of period returns

**Returns:** Geometric mean return per period

**Note:** GHPR better represents compound growth than arithmetic mean, especially for volatile return series.

---

### rar

Risk-Adjusted Return - CAGR divided by market exposure.

```python
nq.rar(
    returns: pl.Series,
    periods_per_year: int = 252
) -> float
```

**Parameters:**
- `returns`: Series of period returns
- `periods_per_year`: Annualization factor

**Returns:** Annualized return per unit of exposure

**Use Case:** Compares strategies that are in the market for different amounts of time. A strategy in the market 50% of the time with 10% annual return has RAR of 20%.

---

## Quality Metrics

### cpc_index

Combines Profit Factor, Win Rate, and Payoff Ratio (QuantStats definition).

```python
nq.cpc_index(returns: pl.Series) -> float
```

**Formula:** `CPC = Profit Factor × Win Rate × Payoff Ratio`

**Returns:** CPC Index value

**Interpretation:**
- > 1.2: Strong strategy
- 0.8 - 1.2: Average strategy
- < 0.8: Weak strategy

---

### serenity_index

Measures the smoothness of equity growth relative to drawdowns (QuantStats definition).

```python
nq.serenity_index(
    returns: pl.Series,
    *,
    risk_free_rate: float = 0.0,
    periods_per_year: int | None = None,
    cvar_method: Literal["parametric", "empirical"] = "parametric",
) -> float
```

**Formula:** `(sum(returns) - n * rf / periods_per_year) / (ulcer_index * pitfall)`, where
`pitfall = -cvar(drawdown_series) / std(returns)` penalises deep tail drawdowns.
`cvar_method="parametric"` takes `cvar` at 95%; `"empirical"` takes the mean of the
`floor(0.05 m) + 1` lowest drawdowns, with a leading 0 for inception (`m = n + 1`).

**Returns:** Serenity index (higher = smoother equity curve)

**Use Case:** Identifies strategies that produce steady returns with minimal drawdown periods.

---

### sqn

System Quality Number - measures the quality of a trading system.

```python
nq.sqn(returns: pl.Series) -> float
```

**Formula:** `SQN = √n × (mean return / std deviation)`

**Returns:** SQN value

**Interpretation (Van Tharp's guidelines):**
- 1.6 - 1.9: Below average
- 2.0 - 2.4: Average
- 2.5 - 2.9: Good
- 3.0 - 5.0: Excellent
- 5.0 - 6.9: Superb
- 7.0+: Holy Grail (be skeptical)

**Warning:** Very high SQN values may indicate overfitting or data issues.

---

### expectancy

Average expected return per trade.

```python
nq.expectancy(returns: pl.Series) -> float
```

**Formula:** `Expectancy = (Win Rate × Avg Win) + (Loss Rate × Avg Loss)`

**Returns:** Expected value per trade

**Use Case:** Determines if a strategy has positive expected value. Should be positive for a viable strategy.

---

### k_ratio

Measures the consistency of equity curve growth.

```python
nq.k_ratio(returns: pl.Series) -> float
```

**Returns:** K-Ratio value

**Interpretation:**
- Higher values indicate more consistent growth
- Penalizes equity curves with high variability around the trend

**Use Case:** Useful for identifying strategies with smooth, consistent performance vs. those with erratic returns.

---

## Risk Metrics

### risk_of_ruin

QuantStats' risk-of-ruin heuristic.

```python
nq.risk_of_ruin(returns: pl.Series) -> float
```

**Formula:** `((1 - W) / (1 + W)) ** n`, with `W` the win rate (zero periods excluded)
and `n` the number of periods. Computed in log space, so it cannot overflow.

**Returns:** Value in [0, 1]. It tends to 0 for any long series with a positive win
rate, so treat it as a coarse indicator.

**Warning:** This is a simplified model that assumes:
- Independent returns
- Constant win rate and payoff ratio
- No position sizing changes

Real risk of ruin may be higher due to:
- Correlated losses
- Psychological factors
- Market regime changes

---

## Autocorrelation-Adjusted Metrics

Financial returns often exhibit autocorrelation (serial correlation), which can inflate traditional performance metrics. These adjusted metrics account for this effect.

### smart_sharpe

Sharpe Ratio divided by QuantStats' autocorrelation penalty.

```python
nq.smart_sharpe(
    returns: pl.Series,
    risk_free_rate: float = 0.0,
    periods_per_year: int = 252
) -> float
```

**Parameters:**
- `returns`: Series of period returns
- `risk_free_rate`: Annualized risk-free rate
- `periods_per_year`: Annualization factor

**Returns:** Autocorrelation-adjusted Sharpe ratio

**Formula:** `sharpe / penalty`, with
`penalty = sqrt(1 + 2 * sum_{k=1}^{n-1} ((n - k) / n) * |rho|^k)` and `rho` the lag-1
autocorrelation (QuantStats `autocorr_penalty`).

**Note:** If returns are positively autocorrelated, traditional Sharpe overestimates risk-adjusted performance. Smart Sharpe provides a more conservative estimate.

**Background:** Lo, A. W. (2002). "The Statistics of Sharpe Ratios." Financial Analysts Journal.

---

### smart_sortino

Sortino Ratio adjusted for autocorrelation.

```python
nq.smart_sortino(
    returns: pl.Series,
    *,
    risk_free_rate: float | None = None,
    periods_per_year: int | None = None
) -> float
```

**Parameters:**
- `returns`: Series of period returns
- `risk_free_rate`: Annualized risk-free rate
- `periods_per_year`: Annualization factor

**Returns:** `sortino / penalty`, with the same autocorrelation penalty as `smart_sharpe`

---

### adjusted_sortino

Sortino Ratio divided by sqrt(2) (QuantStats / Jack Schwager).

```python
nq.adjusted_sortino(
    returns: pl.Series,
    *,
    risk_free_rate: float | None = None,
    periods_per_year: int | None = None
) -> float
```

**Returns:** `sortino / sqrt(2)`

**Use Case:** Makes the Sortino ratio directly comparable with the Sharpe ratio.

---

## Resampling

Module: `nanuquant.advanced.resampling` (all functions also at the top level)

Seeded bootstrap tests and Monte Carlo paths. Every function draws from xoshiro128** (Blackman & Vigna 2018), with resample `b` on its own stream seeded by `splitmix64(seed, b)`, so a seed gives the same resample indices, bit for bit, on every platform and in the TypeScript port; statistics computed from them agree to floating-point tolerance. `seed` must be an int (not a bool) and is reduced modulo 2^64, so `-1` and `2**64 - 1` are the same seed. Long runs are generated in chunks of about 64 MB per array; chunking never changes the results.

**Resampling methods** (`method=`), on a sample of `n` periods:

- `"stationary"` (default): Politis & Romano (1994). Geometric blocks with mean length `L` that wrap around the end. Step 0 draws `next_int(n)`; each later step draws `next_double()` and starts a new block at `next_int(n)` when it is below `1 / L`, otherwise takes `(previous + 1) % n`.
- `"circular"`: circular block bootstrap, fixed blocks of `L` (rounded half up) periods starting at `next_int(n)`; the last block is truncated.
- `"iid"`: every period drawn independently; `block_length` is ignored.

`block_length=None` picks `L` with `optimal_block_length` (the mean over candidates for a matrix), clamped to `[1, n]`. An automatic block length needs at least 11 periods.

### optimal_block_length

```python
nq.optimal_block_length(returns: pl.Series) -> OptimalBlockLength  # (stationary, circular)
```

Politis & White (2004) with the Patton, Politis & White (2009) correction: sample autocovariances `γ̂(k) = (1/n) Σ e_t e_{t+k}`, the lag cutoff from the first run of `K_n = max(5, ⌈√log10 n⌉)` insignificant autocorrelations (`|ρ̂(k)| < 2 √(log10 n / n)`), a flat-top lag window, and a cap of `⌈min(3√n, n/3)⌉`. A constant series returns `(1.0, 1.0)`. Longer blocks mean more persistent returns.

### bootstrap_mean_difference

```python
nq.bootstrap_mean_difference(
    strategy: pl.Series, baseline: pl.Series, *,
    n_resamples=2000, method="stationary", block_length=None,
    confidence=0.95, seed=42, periods_per_year=252,
) -> MeanDifferenceResult
# (p_value, mean_difference, annualised_difference, ci_lower, ci_upper, n, block_length)
```

Is the strategy's mean return above the baseline's? Resamples the paired differences `d = strategy - baseline` (rows where both are present). One-sided, null-centred p-value `(1 + #{mean*_b - mean >= mean}) / (B + 1)`, and a percentile confidence interval for the mean difference.

### reality_check, spa_test, romano_wolf

```python
nq.reality_check(excess_matrix, *, n_resamples=1000, block_length=None, seed=42)
    -> RealityCheckResult  # (p_value, statistic, n_resamples, block_length)
nq.spa_test(excess_matrix, *, n_resamples=1000, block_length=None, seed=42)
    -> SpaResult  # (p_value, p_lower, p_upper, statistic, n_resamples, block_length)
nq.romano_wolf(excess_matrix, *, n_resamples=1000, block_length=None, seed=42)
    -> RomanoWolfResult  # (p_values: pl.Series, statistics: pl.Series, n_resamples, block_length)
```

Data snooping tests over several candidates. `excess_matrix` has one row per candidate (or a list of `pl.Series`): its excess return over a common benchmark on the same periods. Periods where any candidate is missing are dropped; if too few remain, the error says whether a candidate had no values at all or how many periods were dropped. All three resample the periods with the stationary bootstrap, the same indices for every candidate.

- `reality_check`: White (2000). `statistic = V = sqrt(n) max_k mean_k`, not studentised, and the resampled `V*_b = sqrt(n) max_k (mean*_k - mean_k)`. Use it when the best candidate's raw mean is the question.
- `spa_test`: Hansen (2005). Each candidate is studentised by a fixed full-sample `ω̂_k`, the stationary-bootstrap long-run standard deviation of `sqrt(n) mean_k`. The statistic is floored at zero, `T = max(max_k sqrt(n) mean_k / ω̂_k, 0)`, and so is each resampled `T*_b = max(max_k sqrt(n) (mean*_k - c_k) / ω̂_k, 0)`. The centring `c_k` gives the three p-values: `p_lower` uses `max(mean_k, 0)`, `p_value` (consistent) keeps `mean_k` only when `mean_k >= -sqrt(ω̂²_k / n · 2 log log n)` and uses 0 otherwise, and `p_upper` uses `mean_k`. `p_lower <= p_value <= p_upper`. Clearly poor candidates do not inflate the consistent p-value the way they inflate `p_upper` and the Reality Check. When every mean is at or below zero, `T = 0` and every p-value is 1. Constant candidates raise `ValueError` (no standard error).
- `romano_wolf`: the Romano & Wolf (2005) StepM, studentised by the same fixed `ω̂_k` and fully centred (`mean*_k - mean_k`). Candidates are taken from the largest statistic down; each step compares a candidate's statistic with the resampled maximum over the candidates not yet rejected, and the adjusted p-values (Romano & Wolf 2016) are made monotone along that order. They control the family-wise error rate asymptotically. Returned in input order. When the best statistic is positive, the best candidate's p-value equals the SPA `p_upper`.

Every p-value here counts resamples at least as extreme as the observed statistic: `(1 + #{T*_b >= T}) / (B + 1)`, so it is never 0 and is at least `1 / (B + 1)`. At least 3 periods are needed (11 with an automatic block length).

### monte_carlo

```python
nq.monte_carlo(
    returns: pl.Series, *, n_sims=10_000, horizon=None, method="stationary",
    block_length=None, seed=42, percentiles=(5, 25, 50, 75, 95),
    periods_per_year=252, return_paths=False,
) -> MonteCarloResult
# (final_returns, max_drawdowns, max_drawdown_durations, return_to_vol, bands, paths, block_length)
```

Bootstrapped equity paths of `horizon` periods (default: the sample length). Per path: the compounded return, the maximum drawdown (≤ 0, from starting capital 1.0), the longest drawdown in periods, and annualised return over annualised volatility. `bands` is a DataFrame with a `day` column (0 to `horizon`) and one cumulative-return column per percentile (`p5`, `p25`, ...). `paths` (`n_sims x (horizon + 1)` cumulative returns) only with `return_paths=True`. Wealth compounds as `cumprod(max(1 + r, 0))`: a return of -100% or worse is ruin, and the path stays at -1 from then on. `percentiles` must lie in `[0, 100]`; `n_sims` and `horizon` must be positive ints. Paths are simulated in chunks, so memory holds one cumulative-return matrix (`n_sims x (horizon + 1)` float64, about 100 MB for 10,000 x 1,260) plus a chunk of working space. 10,000 paths of 252 days run in about a tenth of a second.

### monte_carlo_calibration

```python
nq.monte_carlo_calibration(
    returns: pl.Series, *, train, test, step=None, embargo=0, mode="rolling",
    n_sims=2000, method="stationary", block_length=None, seed=42,
) -> MonteCarloCalibration
# (windows, realized, simulated_median, pit, block_lengths,
#  coverage_50, coverage_90, mean_pit, ks_statistic)
```

Checks whether `monte_carlo` bands were honest about what followed. Missing values are dropped and `windows` come from `walk_forward_windows` on what remains (its errors pass through; no window fitting raises `InsufficientDataError`). Window `w` runs `monte_carlo` on its train slice with `horizon` = test length and seed `splitmix64(seed, w)`, then places the realised test return, `prod(max(1 + r, 0)) - 1`, among the `n_sims` simulated finals:

- `pit`: `(#{final < realized} + #{final == realized} / 2) / n_sims`, the probability integral transform.
- `simulated_median`: median simulated final. `block_lengths`: the block length `monte_carlo` used.
- `coverage_50` / `coverage_90`: share of windows whose realised return lies within the simulated p25-p75 / p5-p95 (linear quantiles).
- `mean_pit`, and `ks_statistic`, the Kolmogorov-Smirnov distance of the PIT values from Uniform(0, 1).

Calibrated bands give PIT values near uniform: `mean_pit` near 0.5, coverage near 0.5 and 0.9. A `mean_pit` well below 0.5 says the simulation was too optimistic for what followed; coverage below nominal says the bands were too narrow (a regime change, or a block length too short to carry volatility clustering). There is no p-value: when `step < test` the test slices overlap and the PIT values are dependent. An automatic block length needs `train >= 11`.

### Offline scenario exploration

The [source experiment](../../experiments/README.md) replays a saved batch of
model proposals under the same candidate and displacement limits as bounded
search. It records the original series, fingerprint, orders, explanations
and verified daily and holding-period changes. It runs outside the package.

### counterexample_search

Find a later placement of one return that keeps the 24 daily metrics within
replay tolerance and strictly increases the longest underwater spell.

```python
import nanuquant as nq
import polars as pl

returns = pl.Series([-0.001, 0.0011] * 12 + [-0.03, 0.032] + [0.0011, -0.001] * 113)
result = nq.counterexample_search(returns, horizons=[10], max_candidates=200)
assert result.move == (25, 225)
assert result.attempts == result.accepted == 200
assert result.eligible == 226 and not result.complete
assert result.comparison.after.longest_underwater == 201
assert nq.path_sensitivity(returns, result.order, horizons=[10]) == result.comparison
```

`counterexample_search(returns, *, horizons, max_candidates, move_index=None, confidence=0.95)`
returns a `CounterexampleResult`. Supply a positive integer budget, distinct
valid horizons and returns meeting the [replay requirements](#path_sensitivity).
The default source is the earliest largest positive return. Set `move_index`
to choose any zero-based source. Try each later final index in ascending order,
preserving all other relative positions. The earliest destination wins ties.
The horizons and confidence describe the winner only.

The result records `move_index`, `max_candidates`, the number of `eligible`
destinations, `attempts` and `accepted`. Every matching daily profile counts
as accepted, including shorter or equal underwater spells. `complete` means
all later destinations for this source were tried.

- `found` returns the best improvement tried, even when coverage is partial.
  Inspect `move` (source, destination), `order` and the full replay in `comparison`.
- `budget_exhausted` means no improvement yet and more destinations remain.
- `no_match` means no improvement across all later destinations for this
  source, including when the source was already last.

Without a winner, `move`, `order` and `comparison` are `None`.

### sharpe_decision

Compare annualized Sharpe to a finite threshold without rounding the ratio.
The default rule is strictly positive Sharpe. For example, a single nonzero
return in 252 observations gives a Sharpe of exactly 1 when the return is positive.

```python
import nanuquant as nq
import polars as pl

unit = pl.Series([0.0] * 251 + [1 / 32])
strict = nq.sharpe_decision(unit, threshold=1)
inclusive = nq.sharpe_decision(unit, threshold=1, comparison="gte")
assert strict.relation == 0 and strict.passed is False
assert inclusive.passed is True
```

`sharpe_decision(returns, *, threshold=0.0, comparison="gt")` requires a
Polars Series with at least two finite observations. Gaps and infinities
are errors. Returns are converted to binary64. The [comparison](../mathematics.md#exact-sharpe-decisions)
uses the exact values after conversion. It assumes zero risk-free rate,
252 periods per year and sample variance, regardless of global settings.
The existing `sharpe` calculation and reports keep their current settings.

| `SharpeDecision` field | Meaning |
| --- | --- |
| `relation` | −1 below the cutoff, 0 equal, 1 above |
| `passed` | `"gt"` accepts 1. `"gte"` accepts 0 and 1. |
| `reason` | `"zero_variance"` for constant returns, with `relation` and `passed` both `None`. Otherwise `None`. |
| `observations`, `threshold`, `comparison` | Sample size and requested rule |
| `risk_free_rate`, `periods_per_year`, `ddof` | Fixed values 0, 252 and 1 |
| `method` | `exact_sum` for zero, `exact_moments` for other thresholds, `constant` for zero variance |

### oos_sharpe_decisions

Pass a nonempty iterable of raw out-of-sample return series. The same
keyword-only `threshold` and `comparison` apply to every window. A malformed
window raises an error. Constant windows are undefined and stay in the
denominator. The returned `OosSharpeDecisions` includes the individual
`decisions` in input order, `total`, `passed_count`, `undefined_count` and
`consistency = passed_count / total`.

```python
balanced = pl.Series(([-0.01] * 3 + [0.01] * 3) * 22)
windows = [balanced, unit, -unit, pl.Series([0.0, 0.0])]
counts = nq.oos_sharpe_decisions(windows)
assert (counts.passed_count, counts.undefined_count, counts.consistency) == (1, 1, 0.25)
assert nq.oos_sharpe_decisions(windows, comparison="gte").passed_count == 2
```

`oos_aggregate` still summarizes precomputed Sharpe ratios. Use the raw
windows when rounding might change the pass count.

### reverse_stress_test

Find every mixture of two return histories whose expected shortfall (ES)
meets or exceeds a loss budget. A weight of 0 uses only the baseline. A
weight of 1 uses only the stress history.

```python
import nanuquant as nq
import polars as pl

result = nq.reverse_stress_test(
    pl.Series([-0.04]), pl.Series([-0.10] + [0.0] * 24),
    horizon=1, loss_budget=0.085, confidence=0.95,
)
assert result.interval is not None
print([round(100 * w, 2) for w in result.interval])  # [93.75, 99.31]
```

The two histories have ES of 4% and about 8%. Only an interior range of
mixtures reaches 8.5%. The worst 5% can include both the 10% shock and
some 4% losses. A mixture weight describes a hypothetical allocation of
scenario mass. It does not estimate how often a crisis occurs.

Pass two chronological Polars series of simple returns. Use a positive
integer `horizon`, finite nonnegative `loss_budget` and `confidence` strictly
between 0 and 1 (default 0.95). Form windows separately using the
[horizon rules](#horizon_risk). Each history needs a complete window.
Distribute each history's weight equally across its complete windows.

| `ReverseStressResult` field | Meaning |
| --- | --- |
| `horizon`, `loss_budget`, `confidence` | Inputs in observations and decimal fractions |
| `baseline_windows`, `stress_windows`, `baseline_skipped`, `stress_skipped` | Complete and skipped overlapping windows in each history |
| `baseline_es`, `stress_es` | ES of each history alone, positive for losses |
| `interval`, `first_weight` | Closed bounds and lower bound. Both are `None` if no weight qualifies. `(0.0, 1.0)` covers all weights. |
| `offsets`, `offset_range` | Optional `StressOffset` rows and min/max of their available first weights. The range is `None` if there are none. |

Set `offsets=True` to try each non-overlapping alignment. Row `i` uses
original starts `i, i + horizon, …` in both histories, preserving gaps.
Each row has separate counts, ES values and bounds. If either history has
no complete window at this offset, `reason` is `"no_complete_windows"` and
estimates are `None`. A valid row with no qualifying weight has `reason=None`.
The range measures sensitivity to window placement. Check sample sizes
before interpreting it. [Boundary calculations](../mathematics.md#reverse-stress)
use the represented inputs before rounding the results for display.

### horizon_risk

Estimate the average loss in the worst fraction of overlapping holding periods.

```python
import nanuquant as nq
import polars as pl

returns = pl.Series([0.01, None, -0.25, 0.125, -0.125])
two, daily = nq.horizon_risk(returns, horizons=[2, 1], confidence=0.95)
assert (two.valid_windows, two.skipped_windows) == (2, 2)
assert (two.worst_start, two.worst_end) == (2, 4)
assert two.expected_shortfall == 0.15625
```

The result is a tuple of `HorizonRisk` records in caller order. Request distinct
positive observation counts. Confidence defaults to 0.95 and must lie strictly
between 0 and 1. Null and NaN invalidate every window they touch without
shifting positions. A return of −1 means total loss for that window. Infinities,
values below −1 and unrepresentable products raise `MetricsError`. If any
requested horizon has no complete window, the call raises `InsufficientDataError`.

| Fields | Meaning |
| --- | --- |
| `horizon`, `confidence` | Holding period and tail confidence for this row |
| `valid_windows`, `skipped_windows` | Included windows and windows crossing gaps |
| `expected_shortfall`, `cutoff_loss` | Mean tail loss and least severe included loss |
| `tail_mass`, `tail_count` | Target probability and equivalent number of complete windows, including fractional weight |
| `worst_loss`, `worst_start`, `worst_end` | Largest loss and earliest zero-based half-open bounds in the supplied series |

Losses are decimal fractions. Positive values mean losses and an all-gain tail
has negative ES. See [holding-period losses](../mathematics.md#holding-period-losses)
for the weighting rule. Daily `cvar` keeps its existing definition.

### path_sensitivity

Replay one hypothetical ordering of the same daily observations. A delayed
rebound can leave every headline metric within tolerance while changing how
long capital stays underwater.

```python
import nanuquant as nq
import polars as pl

returns = pl.Series([-0.001, 0.0011] * 12 + [-0.03, 0.032] + [0.0011, -0.001] * 113)
order = list(range(len(returns)))
order.insert(225, order.pop(25))
result = nq.path_sensitivity(returns, order, horizons=[10])
assert round(result.before.horizons[0].expected_shortfall * 100, 6) == 0.189580
assert round(result.after.horizons[0].expected_shortfall * 100, 6) == 2.340942
assert result.changed_metrics == ()
assert result.before.deepest.recovery_periods == 1
assert result.after.deepest.recovery_periods == 201
```

`order` must contain each zero-based position exactly once. Replay position
`j` takes `returns[order[j]]`. Neither input changes. Supply a numeric Polars
Series of at least four finite simple returns above −1, with no missing rows.
Use 252 periods per year, zero risk-free rate, sample deviation and 95% VaR
confidence. Incompatible settings, unresolvable wealth or a nonfinite metric
raise `MetricsError`. For example, an all-gain path has an infinite profit
factor. Use `drawdown_details` for episode analysis in that case.

The returned `PathSensitivity` contains `before` and `after` summaries. Each
has an ordered `metrics` dictionary, `longest_underwater` in observations and
`deepest`, a `PathEpisode` when a drawdown exists. Its fields are `peak_index`,
`trough_index`, `recovery_index`, `recovery_periods`, `open` and signed `depth`.
Indices refer to the respective path. A peak at inception has index `None`.
An open episode has no recovery index or duration. See the
[recovery conventions](../mathematics.md#path-replay) for ties and equality.

The `horizons` tuple is empty unless requested. Optional `confidence` applies
only to these rows. Window positions refer to the respective path.

`deltas` contains every daily after-minus-before difference. `changed_metrics`
lists keys in profile order where the absolute difference exceeds
`1e-12 + 1e-9 * abs(before)`. The result describes the supplied scenario.
It assigns no likelihood to that ordering.

### slice_growth_bootstrap, path_permutation_drawdown

```python
nq.slice_growth_bootstrap(growths, lengths, *, n_resamples=2000, confidence=0.95, seed=42)
    -> SliceBootstrapResult  # (p_value, growth, ci_lower, ci_upper, n_resamples)
nq.path_permutation_drawdown(growths, lengths, *, n_permutations=1000, seed=42, periods_per_year=252)
    -> PathPermutationResult  # (p_value, max_drawdown, n_permutations)
```

Diagnostics for walk-forward or out-of-sample slices: each slice's annualised growth (a decimal above -1) and its length in periods.

- `slice_growth_bootstrap` resamples slices with replacement. `growth` is the chained annualised growth, `expm1` of the length-weighted mean of `log1p(g)`; the p-value tests whether it is above zero.
- `path_permutation_drawdown` reorders the slices. Slice `i` moves the log equity curve by `log1p(g_i) * length_i / periods_per_year`, and the p-value is the share of orderings whose maximum drawdown is no deeper than the realised one. A small p-value says the realised order was unusually smooth.

Both use `(1 + count) / (B + 1)` p-values and need at least 2 slices.

---

## Trade Conversion Module

Module: `nanuquant.trades`

For converting trade-level data to return series.

### trades_to_returns

Convert a DataFrame of trades to a return series.

```python
from nanuquant.trades import trades_to_returns, TradeConfig

config = TradeConfig(
    initial_capital=100000,
    return_method="percentage",
    aggregation_mode="daily"
)

returns = trades_to_returns(trades_df, config)
```

**Trade DataFrame Expected Columns:**
- `entry_date`: Trade entry date
- `exit_date`: Trade exit date
- `entry_price`: Entry price
- `exit_price`: Exit price
- `quantity`: Position size
- `direction`: "long" or "short"

---

## Usage Notes

### Combining Metrics

For comprehensive strategy evaluation, consider using multiple metrics:

```python
import nanuquant as nq

returns = pl.Series([...])  # Your strategy returns

# Quality assessment
sqn = nq.sqn(returns)
expectancy = nq.expectancy(returns)
k_ratio = nq.k_ratio(returns)

# Risk assessment
risk_ruin = nq.risk_of_ruin(returns)
smart_sr = nq.smart_sharpe(returns)

# Exposure efficiency
rar = nq.rar(returns)
exposure = nq.exposure(returns)

print(f"SQN: {sqn:.2f}")
print(f"Expectancy: {expectancy:.4f}")
print(f"K-Ratio: {k_ratio:.2f}")
print(f"Risk of Ruin: {risk_ruin:.2%}")
print(f"Smart Sharpe: {smart_sr:.2f}")
print(f"RAR: {rar:.2%}")
print(f"Exposure: {exposure:.2%}")
```

### Limitations

1. **Backtested results**: These metrics calculated on historical data do not guarantee future performance
2. **Overfitting**: High metric values may indicate overfitting to historical data
3. **Regime changes**: Metrics assume stable market conditions
4. **Transaction costs**: Unless explicitly included in returns, costs are not reflected
5. **Slippage**: Real execution may differ from backtested prices

---

## See Also

- [Core Metrics](core.md)
- [Institutional Metrics](institutional.md)
- [Mathematical Formulas](../mathematics.md)
- [Use Cases](../use-cases.md)
