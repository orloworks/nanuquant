# Institutional Metrics API Reference

> **Disclaimer**: NanuQuant is for educational and research purposes only. These institutional-grade metrics do **NOT** constitute financial advice. They require proper understanding and should be used alongside professional judgment. See [DISCLAIMER](https://github.com/launchstack-dev/nanuquant/blob/main/DISCLAIMER.md).

This document covers institutional-grade metrics for professional quantitative analysis.

Module: `nanuquant.institutional`

---

## Table of Contents

- [Robustness Testing](#robustness-testing)
- [Volatility Modeling](#volatility-modeling)
- [Advanced Value at Risk](#advanced-value-at-risk)
- [Portfolio Analytics](#portfolio-analytics)
- [Covariance and Allocation](#covariance-and-allocation)
- [Systemic Risk](#systemic-risk)
- [Execution Quality](#execution-quality)

---

## Robustness Testing

Module: `nanuquant.institutional.robustness`

These metrics help determine if observed performance is statistically significant or potentially due to chance.

### probabilistic_sharpe_ratio

Calculates the probability that the true Sharpe ratio exceeds a benchmark value.

```python
from nanuquant import institutional

psr = institutional.probabilistic_sharpe_ratio(
    returns: pl.Series,
    benchmark_sr: float = 0.0,
    periods_per_year: int = 252
) -> PSRResult
```

**Parameters:**
- `returns`: Series of period returns
- `benchmark_sr`: Benchmark Sharpe ratio to compare against, **annualized** (default 0)
- `periods_per_year`: Annualization factor

**Returns:** `PSRResult` NamedTuple containing:
- `psr`: The probability that the true Sharpe ratio exceeds the benchmark (0 to 1)
- `p_value`: The p-value for the one-sided hypothesis test that the true Sharpe ratio is less than or equal to the benchmark

**Example:**
```python
result = institutional.probabilistic_sharpe_ratio(returns, benchmark_sr=0.5)
print(f"Probability SR > 0.5: {result.psr:.2%}")
print(f"P-value: {result.p_value:.4f}")
```

The standard error follows Bailey & López de Prado and is computed on the
per-observation Sharpe ratio; the annualized benchmark is converted to the same unit.

**Interpretation:**
- PSR > 0.95: High confidence that true SR exceeds benchmark
- PSR < 0.50: True SR likely below benchmark
- Accounts for non-normality (skewness and kurtosis)

**Reference:** Bailey, D. H., & López de Prado, M. (2012). "The Sharpe Ratio Efficient Frontier."

---

### deflated_sharpe_ratio

Adjusts for multiple testing (strategy selection bias).

```python
dsr = institutional.deflated_sharpe_ratio(
    returns: pl.Series,
    n_trials: int,
    *,
    var_sharpe: float,
    periods_per_year: int | None = None,
) -> float
```

**Parameters:**
- `returns`: Series of period returns
- `n_trials`: Number of strategy variations tested
- `var_sharpe`: Variance of the trials' annualized Sharpe ratios (required, no default)
- `periods_per_year`: Annualization factor (config default if None)

**Returns:** Deflated Sharpe Ratio (probability 0-1): the PSR against
`expected_max_sharpe(n_trials, var_sharpe)`.

**Example:**
```python
# If you tested 100 parameter combinations whose Sharpe ratios had a std of 0.5
dsr = institutional.deflated_sharpe_ratio(returns, n_trials=100, var_sharpe=0.25)
print(f"Deflated SR: {dsr:.4f}")
```

**Interpretation:**
- DSR penalizes for the number of strategies tested
- DSR > 0.95: Strategy likely robust despite multiple testing
- DSR near 0: Observed performance likely due to selection bias

**Warning:** This is critical when backtesting multiple strategy variations. A Sharpe of 2.0 found after testing 1000 variations may be pure luck.

**Reference:** Bailey, D. H., & López de Prado, M. (2014). "The Deflated Sharpe Ratio."

---

### expected_max_sharpe

Expected maximum Sharpe ratio of `n_trials` independent trials with no skill.

```python
nq.expected_max_sharpe(n_trials: int, var_sharpe: float) -> float
```

`sqrt(var_sharpe) * ((1 - g) * Z(1 - 1/N) + g * Z(1 - 1/(N e)))`, with `Z` the standard
normal quantile and `g` the Euler-Mascheroni constant. Returns 0 for one trial or zero
variance; raises `ValueError` for `n_trials < 1` or a negative variance.

```python
nq.expected_max_sharpe(100, 1.0)  # 2.5306
```

---

### minimum_track_record_length

Minimum number of observations needed for the Sharpe ratio to exceed a target with the
given confidence (Bailey & López de Prado).

```python
min_trl = institutional.minimum_track_record_length(
    returns: pl.Series,
    target_sr: float = 0.0,
    confidence: float = 0.95,
    *,
    periods_per_year: int | None = None
) -> float
```

**Parameters:**
- `returns`: Series of period returns (the Sharpe ratio, skewness and kurtosis are estimated from it)
- `target_sr`: Target Sharpe ratio to exceed, **annualized**
- `confidence`: Required confidence level
- `periods_per_year`: Annualization factor used to convert `target_sr`

**Returns:** Minimum number of observations (a whole number), or `inf` if the sample
Sharpe ratio does not exceed the target. Also available as `nq.minimum_track_record_length`.

**Example:**
```python
min_periods = institutional.minimum_track_record_length(returns, target_sr=0.0)
print(f"Minimum track record: {min_periods:.0f} periods ({min_periods / 252:.1f} years)")
```

---

### newey_west_t_test

Test whether the mean return differs from zero, with a standard error robust to
autocorrelation and heteroskedasticity.

```python
res = institutional.newey_west_t_test(returns: pl.Series, *, lags: int | None = None) -> NeweyWestResult
```

**Parameters:**
- `returns`: Period returns. For a paired test against a benchmark or cash, pass the difference (`returns - benchmark`). Missing values are dropped.
- `lags`: Bartlett lag `L`. Default `floor(4 (n/100)^(2/9))`; always clamped to `[0, n - 1]`.

**Returns:** `NeweyWestResult(t_stat, p_value, lags)`, with

- `gamma_j = sum_t (x_t - m)(x_{t-j} - m) / n`
- `long_run = gamma_0 + 2 sum_{j=1..L} (1 - j/(L+1)) gamma_j`
- `t = m / sqrt(long_run / n)`, `p = 1 - Phi(|t|)` (one-tailed, in the direction of the mean; double it for a two-sided test).

A constant series gives `t = 0, p = 1`. Fewer than two observations, or a non-positive
long-run variance, give NaN for both. Also available as `nq.newey_west_t_test`.

---

### benjamini_hochberg

False-discovery-rate adjusted p-values for a family of tests.

```python
adjusted = institutional.benjamini_hochberg(p_values) -> pl.Series
```

**Parameters:**
- `p_values`: Sequence, NumPy array or Series of raw p-values in [0, 1]. A missing value (NaN or null) is left out of the family.

**Returns:** Adjusted p-values in input order, NaN where the input was missing. With the
`m` present p-values sorted ascending (ties keep their order), the value at rank `k` is
`min(1, min_{j >= k} p_(j) m / j)`. Raises `ValueError` for a p-value outside [0, 1].
Also available as `nq.benjamini_hochberg`.

**Example:**
```python
institutional.benjamini_hochberg([0.01, 0.04, 0.03, 0.005]).to_list()  # [0.02, 0.04, 0.04, 0.02]
```

---

## Volatility Modeling

Module: `nanuquant.institutional.volatility`

### arch_effect_test

Engle's Lagrange Multiplier test for ARCH effects (volatility clustering).

```python
result = institutional.arch_effect_test(
    returns: pl.Series,
    lags: int = 12
) -> ARCHTestResult
```

**Parameters:**
- `returns`: Series of period returns
- `lags`: Number of lags to test

**Returns:** `ARCHTestResult` NamedTuple containing:
- `statistic`: LM test statistic
- `p_value`: P-value of the test
- `lags`: Number of lags used
- `has_arch_effects`: Boolean (True if p_value < 0.05)

**Example:**
```python
result = institutional.arch_effect_test(returns)
if result.has_arch_effects:
    print("Volatility clustering detected - consider GARCH modeling")
```

**Use Case:** Determines if returns exhibit time-varying volatility, which would make constant-volatility assumptions invalid.

---

### garch_volatility

Fit GARCH(1,1) model for conditional volatility estimation.

```python
result = institutional.garch_volatility(
    returns: pl.Series,
    p: int = 1,
    q: int = 1,
    *,
    forecast_horizon: int = 1
) -> GARCHResult
```

**Parameters:**
- `returns`: Series of period returns
- `p`, `q`: GARCH orders (only 1, 1 is supported)
- `forecast_horizon`: Periods ahead for the volatility forecast

Parameters are estimated by maximum likelihood with the optional `arch` package
(`pip install arch`). Without it a `UserWarning` is issued and alpha/beta are fixed at
0.10/0.85 with variance targeting.

**Returns:** `GARCHResult` NamedTuple containing:
- `omega`: Constant term (long-run variance weight)
- `alpha`: ARCH coefficient (shock impact)
- `beta`: GARCH coefficient (persistence)
- `conditional_volatility`: Series of conditional volatilities
- `persistence`: alpha + beta (should be < 1 for stationarity)
- `long_run_variance`: omega / (1 - persistence)
- `forecast`: One-step-ahead volatility forecast
- `method`: `"mle"` (estimated with `arch`) or `"variance_targeting"` (fixed parameters)

**Example:**
```python
garch = institutional.garch_volatility(returns)
print(f"Persistence: {garch.persistence:.4f}")
print(f"Current Vol Forecast: {garch.forecast:.2%}")

# Plot conditional volatility
import matplotlib.pyplot as plt
plt.plot(garch.conditional_volatility)
plt.title("GARCH(1,1) Conditional Volatility")
```

**Interpretation:**
- High persistence (> 0.95): Volatility shocks are long-lasting
- High alpha: Recent shocks have large impact
- High beta: Volatility changes slowly

**Warning:** GARCH models require sufficient data (typically 500+ observations) for reliable estimation.

---

## Advanced Value at Risk

Module: `nanuquant.institutional.var_extensions`

### parametric_var

Standard parametric VaR assuming normality.

```python
var = institutional.parametric_var(
    returns: pl.Series,
    confidence: float = 0.95
) -> float
```

---

### historical_var

Non-parametric VaR using historical quantiles.

```python
var = institutional.historical_var(
    returns: pl.Series,
    confidence: float = 0.95
) -> float
```

**Returns:** The `1 - confidence` quantile of returns, as a signed return (a loss is
negative), like `nq.var` and QuantStats.

**Advantage:** No distributional assumptions
**Disadvantage:** Requires sufficient historical data

---

### cornish_fisher_var

VaR adjusted for skewness and kurtosis using Cornish-Fisher expansion.

```python
cf_var = institutional.cornish_fisher_var(
    returns: pl.Series,
    confidence: float = 0.95
) -> float
```

**Returns:** Cornish-Fisher adjusted VaR as a signed return (a loss is negative)

**Advantage:** Accounts for non-normal distribution features
**Use Case:** More accurate VaR when returns exhibit fat tails or skewness

---

### modified_var

Modified VaR with full higher-moment adjustments.

```python
m_var = institutional.modified_var(
    returns: pl.Series,
    confidence: float = 0.95
) -> float
```

---

### entropic_var

Entropic VaR - a coherent risk measure based on exponential utility.

```python
e_var = institutional.entropic_var(
    returns: pl.Series,
    confidence: float = 0.95
) -> float
```

**Returns:** `-EVaR` as a signed return (a loss is negative), so it can be compared
directly with `nq.var` and `nq.cvar`; EVaR is the most conservative of the three.

**Advantage:** Coherent risk measure (satisfies subadditivity)
**Use Case:** Portfolio optimization where VaR's non-coherence causes issues

---

## Portfolio Analytics

Module: `nanuquant.institutional.portfolio`

### holdings_returns

The returns the current holdings would have earned over the assets' history (historical simulation with constant weights). Metrics on a strategy's own returns describe what it held in the past; pass this series to any return metric to measure what it holds now.

```python
series = institutional.holdings_returns(
    returns_matrix: pl.DataFrame,
    weights: list[float]
) -> pl.Series
```

**Parameters:**
- `returns_matrix`: DataFrame with asset returns as columns
- `weights`: Position value / NAV per column. Signed and not renormalised: a sum above 1 is leverage, below 1 holds the rest in cash at a zero return

Rows where an asset with a non-zero weight is missing are dropped; zero-weight assets never drop a row.

**Example:**
```python
book = institutional.holdings_returns(returns_df, [0.6, -0.2, 0.5])
institutional.historical_var(book, confidence=0.99)        # 1-day 99% VaR of the current book
institutional.historical_var(book, confidence=0.99) * nav  # in currency
```

**Limits:** constant weights are exact for a one-period horizon and an approximation over longer ones. Linear positions only: options need a delta or full revaluation.

---

### marginal_contribution_to_risk

Decompose portfolio risk by asset contribution.

```python
result = institutional.marginal_contribution_to_risk(
    returns: pl.DataFrame,
    weights: list[float]
) -> MCRResult
```

**Parameters:**
- `returns`: DataFrame with asset returns as columns
- `weights`: Portfolio weights (must sum to 1)

**Returns:** `MCRResult` NamedTuple containing:
- `mcr`: Marginal contribution to risk for each asset
- `pcr`: Percentage contribution to risk for each asset (sums to 1)
- `total_risk`: Total portfolio volatility
- `asset_names`: Names of the assets (column names from input)

**Example:**
```python
returns_df = pl.DataFrame({
    "stock_a": [...],
    "stock_b": [...],
    "stock_c": [...]
})
weights = [0.4, 0.35, 0.25]

result = institutional.marginal_contribution_to_risk(returns_df, weights)
for asset, pcr in zip(result.asset_names, result.pcr):
    print(f"{asset}: {pcr:.1%} of total risk")
print(f"Total portfolio risk: {result.total_risk:.2%}")
```

**Use Case:** Identify which assets contribute most to portfolio risk for potential rebalancing.

---

### hhi, effective_holdings, turnover

Concentration of a weight vector and the trading between two of them.

```python
institutional.hhi(weights) -> float                       # sum(w_i^2)
institutional.effective_holdings(weights) -> float        # 1 / sum(w_i^2); NaN when that is 0
institutional.turnover(new_weights, old_weights) -> float # 0.5 * sum(|new_i - old_i|)
```

Weights are a sequence, NumPy array or Series, used as given: they are **not** normalised
to sum to 1, so cash (weights summing below 1) or leverage changes the result. A missing
weight makes the result NaN. `turnover` is one-way (a full switch from one asset to
another is 1.0) and raises `ValueError` when the vectors differ in length. All three are
also exported at the top level.

```python
institutional.hhi([0.5, 0.25, 0.25])                          # 0.375
institutional.effective_holdings([0.25] * 4)                  # 4.0
institutional.turnover([0.6, 0.4, 0.0], [0.5, 0.3, 0.2])      # 0.2
```

---

### churn

Per-period one-way turnover of a rebalanced portfolio, after price drift.

```python
institutional.churn(
    weights: pl.DataFrame | np.ndarray,       # T x N target weights
    asset_returns: pl.DataFrame | np.ndarray  # T x N asset returns
) -> pl.Series
```

Period `t` is `0.5 * (sum_i |w_t,i - d_t,i| + |c_t - c^d_t|)`, where `d_t = w_{t-1} (1 + r_t) / (1 + w_{t-1} . r_t)` are the weights `w_{t-1}` have drifted to over period `t`, and `c = 1 - sum(w)` is the cash weight (cash earns 0; negative when levered), `c^d_t = 1 - sum(d_t)` its drifted value. The rebalance is self-financed, so this is the larger of the buys and the sells: going from 0% to 50% invested churns 0.5, from 2x to 1x leverage 1.0; for fully invested weights the cash term is 0. A period that only lets weights drift trades nothing. Row `t` of `asset_returns` is the return between the rebalances at `t - 1` and `t`. DataFrames are matched by column name, arrays by position.

**Returns:** Series of length T named `churn`; the first period is 0. A period is NaN when a weight (of it or the period before) or a return in it is missing or not finite, or the portfolio is wiped out. Mean and median are left to you: `churn(w, r).mean()` is average churn per period. Also exported at the top level.

```python
w = pl.DataFrame({"A": [0.5, 0.5], "B": [0.5, 0.5]})
r = pl.DataFrame({"A": [0.0, 0.10], "B": [0.0, -0.10]})
institutional.churn(w, r)  # [0.0, 0.05]: A drifted to 55%, trade 5% back
```

---

### ledoit_wolf_covariance

Shrinkage estimator for more stable covariance matrix.

```python
result = institutional.ledoit_wolf_covariance(
    returns: pl.DataFrame
) -> LedoitWolfResult
```

**Returns:** `LedoitWolfResult` NamedTuple containing:
- `covariance`: Shrunk covariance matrix
- `shrinkage`: Optimal shrinkage intensity (0-1)

**Advantage:** More stable than sample covariance, especially with limited data
**Use Case:** Portfolio optimization with many assets or limited history

**Reference:** Ledoit, O., & Wolf, M. (2004). "A Well-Conditioned Estimator for Large-Dimensional Covariance Matrices."

---

### portfolio_volatility

Calculate portfolio volatility from asset returns and weights.

```python
vol = institutional.portfolio_volatility(
    returns: pl.DataFrame,
    weights: list[float],
    periods_per_year: int = 252
) -> float
```

---

### correlation_from_covariance

Extract correlation matrix from covariance matrix.

```python
corr = institutional.correlation_from_covariance(
    covariance: np.ndarray
) -> np.ndarray
```

---

## Covariance and Allocation

Module: `nanuquant.institutional.allocation`

Covariance estimators and simple allocations. Inputs are a T x N returns DataFrame or array (rows are periods, columns assets); rows with a missing value are dropped, and at least 2 rows are required.

### sample_cov_matrix

```python
institutional.sample_cov_matrix(returns_matrix) -> np.ndarray  # N x N, ddof = 1
```

---

### shrink_cov_matrix

Ledoit-Wolf shrinkage of the sample covariance `S` toward a structured target `F`.

```python
institutional.shrink_cov_matrix(
    returns_matrix,
    target: Literal["diagonal", "constant_correlation"] = "diagonal",
    *,
    periods_per_year: int = 252
) -> CovarianceResult
```

`Sigma = delta * F + (1 - delta) * S`, with `delta = clip((pi - rho) / (gamma * T), 0, 1)`, the Ledoit-Wolf (2003, 2004) estimator, all moments `1/T` as in the paper (`s_ij = mean_t x_ti x_tj`, demeaned `x`): `pi = sum_ij mean_t (x_ti x_tj - s_ij)^2`; `gamma = ||F - S||_F^2`; `rho = sum_i pi_ii` for the `diagonal` target (variances kept, covariances dropped), and for `constant_correlation` (every correlation set to the average `rbar`) `rho = sum_i pi_ii + sum_{i != j} (rbar / 2) (sqrt(s_jj / s_ii) theta_ii,ij + sqrt(s_ii / s_jj) theta_jj,ij)` with `theta_ii,ij = mean_t (x_ti^2 - s_ii)(x_ti x_tj - s_ij)` (2004, Appendix B). The returned matrix is the paper's `1/T` estimate scaled by `T / (T - 1)`, so its diagonal is the `ddof = 1` variance of `sample_cov_matrix`; `delta` and the correlations are the paper's. When `gamma <= 1e-20 ||S||_F^2` the target is the sample up to rounding (two assets, constant correlation) and `delta = 1`. `ledoit_wolf_covariance` (above) uses a different target and estimator.

**Returns:** `CovarianceResult` NamedTuple:
- `matrix`: the N x N covariance, per period
- `correlation_matrix`: from `matrix`; an asset with zero variance gets 1 on the diagonal and 0 elsewhere
- `volatilities`: annualised, `sqrt(diag * periods_per_year)`
- `shrinkage_intensity`: `delta`

---

### ewma_cov_matrix

Exponentially weighted covariance, recent periods weighted most.

```python
institutional.ewma_cov_matrix(
    returns_matrix,
    half_life: float = 63,
    *,
    periods_per_year: int = 252
) -> CovarianceResult
```

`Sigma = sum_t w_t x_t x_t' / sum_t w_t`, with `w_t = lambda ** (T - 1 - t)` and `lambda = exp(-ln 2 / half_life)`. Returns are not demeaned (the zero-mean convention of RiskMetrics). `shrinkage_intensity` is 0.

---

### equal_weight, inverse_volatility

```python
institutional.equal_weight(n: int) -> list[float]       # [1/n] * n; [] for n = 0
institutional.inverse_volatility(vols) -> list[float]   # (1/v_i) / sum_j (1/v_j)
```

An asset whose volatility is zero, negative, missing or NaN gets weight 0; if none has a positive volatility, equal weights.

```python
res = institutional.shrink_cov_matrix(returns_df)
institutional.inverse_volatility(res.volatilities)
institutional.inverse_volatility([0.1, 0.2, 0.4])  # [0.571, 0.286, 0.143]
```

---

## Systemic Risk

Module: `nanuquant.institutional.systemic`

### absorption_ratio

Measures systemic fragility based on PCA.

```python
ar = institutional.absorption_ratio(
    returns: pl.DataFrame,
    n_components: int = 5
) -> float
```

**Parameters:**
- `returns`: DataFrame with asset returns as columns
- `n_components`: Number of principal components

**Returns:** Fraction of variance explained by top components (0-1)

**Interpretation:**
- High AR (> 0.8): Market is "tight" - assets move together, fragile
- Low AR (< 0.5): Market is "loose" - diverse, more stable

**Use Case:** Identify periods of elevated systemic risk when correlations increase.

**Reference:** Kritzman, M., et al. (2011). "Principal Components as a Measure of Systemic Risk."

---

### lower_tail_dependence

Measures co-movement in extreme down markets.

```python
ltd = institutional.lower_tail_dependence(
    returns_a: pl.Series,
    returns_b: pl.Series,
    threshold: float = 0.05
) -> float
```

**Parameters:**
- `returns_a`, `returns_b`: Two return series
- `threshold`: Percentile threshold for "extreme" (default 5%)

**Returns:** Tail dependence coefficient (0-1)

**Interpretation:**
- 0: No tail dependence (diversification works in crises)
- 1: Perfect tail dependence (crash together)

**Use Case:** Assess diversification benefits during market stress.

---

### drawdown_correlation

Pearson correlation of two strategies' drawdown series: whether they are under water at the same time, which return correlation can miss.

```python
institutional.drawdown_correlation(
    returns_a: pl.Series,
    returns_b: pl.Series
) -> float
```

Both series are aligned first (rows where either is missing are dropped), then each is turned into its drawdown series with `to_drawdown_series` (peak starting at 1.0), and the two are correlated. **Returns** NaN when either has no drawdown (its drawdown series is constant) or fewer than 2 rows remain. Raises `BenchmarkMismatchError` on different lengths. Also exported at the top level.

---

### downside_correlation

Correlation computed only during down markets.

```python
down_corr = institutional.downside_correlation(
    returns_a: pl.Series,
    returns_b: pl.Series,
    threshold: float = 0.0
) -> float
```

---

### upside_correlation

Correlation computed only during up markets.

```python
up_corr = institutional.upside_correlation(
    returns_a: pl.Series,
    returns_b: pl.Series,
    threshold: float = 0.0
) -> float
```

**Use Case:** Identify asymmetric correlations - assets that are more correlated in down markets than up markets provide less diversification when needed most.

---

## Execution Quality

Module: `nanuquant.institutional.execution`

### implementation_shortfall

Measures the gap between paper performance and actual execution across multiple tranches.

```python
result = institutional.implementation_shortfall(
    decision_price: float,
    execution_prices: pl.Series | list[float],
    quantities: pl.Series | list[float],
    side: int = 1,  # 1 for buy, -1 for sell
    *,
    arrival_price: float | None = None,
    end_price: float | None = None,
    unfilled_quantity: float = 0.0,
) -> ImplementationShortfallResult
```

**Parameters:**
- `decision_price`: Price at the time of investment decision
- `execution_prices`: Prices at which each tranche was executed
- `quantities`: Quantity executed at each price (must match length of execution_prices)
- `side`: Trade direction: 1 for buy, -1 for sell
- `arrival_price`: Price at start of execution (defaults to first execution price)
- `end_price`: Price at end of trading (defaults to last execution price)
- `unfilled_quantity`: Quantity that was not filled

**Returns:** `ImplementationShortfallResult` NamedTuple containing:
- `total_shortfall`: Total implementation shortfall in price units
- `delay_cost`: Cost from decision to execution start
- `trading_cost`: Cost during execution (market impact)
- `opportunity_cost`: Cost from unfilled orders
- `shortfall_bps`: Total shortfall in basis points
- `realized_pnl`: Actual P&L achieved
- `paper_pnl`: P&L at decision price

**Example:**
```python
# Buy 1000 shares in two tranches
result = institutional.implementation_shortfall(
    decision_price=100.0,
    execution_prices=[100.5, 101.0],
    quantities=[500, 500],
    side=1  # buy
)
print(f"Shortfall: {result.shortfall_bps:.2f} bps")
print(f"Trading Cost: ${result.trading_cost:.2f}")
```

**Use Case:** Analyze trading costs and execution quality for multi-tranche orders.

---

### market_impact_estimate

Estimate market impact using the square-root law.

```python
impact = institutional.market_impact_estimate(
    trade_volume: float,
    avg_daily_volume: float,
    volatility: float,
    *,
    impact_coefficient: float = 0.1,
    exponent: float = 0.5,
) -> float
```

**Parameters:**
- `trade_volume`: Volume of the trade in shares/contracts
- `avg_daily_volume`: Average daily trading volume
- `volatility`: Annualized volatility (as decimal, e.g., 0.20 for 20%)
- `impact_coefficient`: Market impact coefficient eta (typical: 0.05-0.15)
- `exponent`: Power law exponent (0.5 for square-root law)

**Returns:** Estimated price impact as a fraction (e.g., 0.005 = 0.5%)

**Formula:** Impact = η × σ_daily × (Q / V)^0.5

**Example:**
```python
# Trade 100,000 shares when ADV is 1 million
impact = institutional.market_impact_estimate(
    trade_volume=100_000,
    avg_daily_volume=1_000_000,
    volatility=0.20,  # 20% annual vol
)
print(f"Estimated impact: {impact:.4%}")
```

**Use Case:** Pre-trade estimation of execution costs.

---

### vwap_slippage

Calculate slippage versus a benchmark VWAP.

```python
slippage = institutional.vwap_slippage(
    execution_prices: pl.Series | list[float],
    quantities: pl.Series | list[float],
    benchmark_vwap: float,
    side: int = 1,  # 1 for buy, -1 for sell
) -> float
```

**Parameters:**
- `execution_prices`: Prices at which each tranche was executed
- `quantities`: Quantity executed at each price
- `benchmark_vwap`: Benchmark VWAP (e.g., market VWAP for the period)
- `side`: Trade direction: 1 for buy, -1 for sell

**Returns:** Slippage in basis points. Positive = worse than benchmark.

**Example:**
```python
slippage = institutional.vwap_slippage(
    execution_prices=[100.5, 101.0, 100.8],
    quantities=[300, 400, 300],
    benchmark_vwap=100.6,
    side=1
)
print(f"Slippage vs VWAP: {slippage:.2f} bps")
```

---

### spread_cost

Calculate the cost of bid-ask spread.

```python
cost = institutional.spread_cost(
    bid: float | pl.Series,
    ask: float | pl.Series,
    mid: float | pl.Series | None = None,
) -> float
```

**Parameters:**
- `bid`: Bid price(s)
- `ask`: Ask price(s)
- `mid`: Mid price(s). If None, calculated as (bid + ask) / 2

**Returns:** Average spread cost in basis points.

**Example:**
```python
cost = institutional.spread_cost(bid=99.95, ask=100.05)
print(f"Spread cost: {cost:.1f} bps")  # 10.0 bps
```

---

### execution_vwap

Calculate volume-weighted average price of execution.

```python
vwap = institutional.execution_vwap(
    execution_prices: pl.Series | list[float],
    quantities: pl.Series | list[float],
) -> float
```

**Parameters:**
- `execution_prices`: Prices at which each tranche was executed
- `quantities`: Quantity executed at each price

**Returns:** VWAP of the execution.

**Example:**
```python
vwap = institutional.execution_vwap(
    execution_prices=[100, 101, 102],
    quantities=[100, 200, 100]
)
print(f"Execution VWAP: ${vwap:.2f}")  # $100.75
```

---

## Usage Examples

### Complete Robustness Check

```python
from nanuquant import institutional
import polars as pl

returns = pl.Series([...])  # Your strategy returns

# 1. Check for statistical significance
psr = institutional.probabilistic_sharpe_ratio(returns, benchmark_sr=0.0)
print(f"PSR (SR > 0): {psr.psr:.2%}")

# 2. Adjust for multiple testing
dsr = institutional.deflated_sharpe_ratio(returns, n_trials=50, var_sharpe=0.25)
print(f"DSR (after 50 trials): {dsr:.2%}")

# 3. Check required track record
min_trl = institutional.minimum_track_record_length(
    observed_sr=psr.observed_sr,
    skewness=psr.skewness,
    kurtosis=psr.kurtosis
)
print(f"Minimum track record needed: {min_trl} periods")
print(f"Current track record: {len(returns)} periods")

# 4. Test for volatility clustering
arch = institutional.arch_effect_test(returns)
if arch.has_arch_effects:
    print("Warning: Returns exhibit volatility clustering")
    garch = institutional.garch_volatility(returns)
    print(f"GARCH persistence: {garch.persistence:.4f}")
```

### Portfolio Risk Decomposition

```python
from nanuquant import institutional
import polars as pl

# Multi-asset portfolio
returns_df = pl.DataFrame({
    "SPY": [...],
    "AGG": [...],
    "GLD": [...]
})
weights = [0.6, 0.3, 0.1]

# Get risk contributions
mcr = institutional.marginal_contribution_to_risk(returns_df, weights)
print("\nRisk Contributions:")
for asset, pct in zip(returns_df.columns, mcr.pcr):
    print(f"  {asset}: {pct:.1%}")

# Use Ledoit-Wolf for stable covariance
lw = institutional.ledoit_wolf_covariance(returns_df)
print(f"\nShrinkage intensity: {lw.shrinkage:.4f}")

# Check systemic risk
ar = institutional.absorption_ratio(returns_df)
print(f"Absorption Ratio: {ar:.2%}")
```

---

## See Also

- [Core Metrics](core.md)
- [Advanced Trading Metrics](advanced.md)
- [Mathematical Formulas](../mathematics.md)
- [Testing Methodology](../testing.md)
