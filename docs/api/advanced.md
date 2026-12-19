# Advanced Trading Metrics API Reference

> **Disclaimer**: NanuQuant is for educational and research purposes only. These metrics do **NOT** constitute financial advice and should not be the sole basis for trading decisions. See [DISCLAIMER](https://github.com/launchstack-dev/nanuquant/blob/main/DISCLAIMER.md).

This document covers advanced trading metrics designed for systematic strategy evaluation.

Module: `nanuquant.advanced.trades`

---

## Table of Contents

- [Exposure Metrics](#exposure-metrics)
- [Return Adjustments](#return-adjustments)
- [Quality Metrics](#quality-metrics)
- [Risk Metrics](#risk-metrics)
- [Autocorrelation-Adjusted Metrics](#autocorrelation-adjusted-metrics)
- [Resampling](#resampling)

---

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
