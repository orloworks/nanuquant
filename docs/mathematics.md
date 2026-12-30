# Mathematical Foundations

> **Disclaimer**: NanuQuant is for educational and research purposes only. Understanding these formulas does **NOT** constitute financial advice. Mathematical models have limitations - see [Statistical Assumptions](#statistical-assumptions-and-limitations). See [DISCLAIMER](https://github.com/launchstack-dev/nanuquant/blob/main/DISCLAIMER.md).

This document details the mathematical formulas implemented in NanuQuant.

---

## Table of Contents

- [Return Calculations](#return-calculations)
- [Risk Metrics](#risk-metrics)
- [Performance Ratios](#performance-ratios)
- [Distribution Statistics](#distribution-statistics)
- [Advanced Trading Metrics](#advanced-trading-metrics)
- [Institutional Metrics](#institutional-metrics)
- [Statistical Assumptions and Limitations](#statistical-assumptions-and-limitations)

---

## Return Calculations

### Simple Returns

Simple (percentage) returns from prices:

$$r_t = \frac{P_t - P_{t-1}}{P_{t-1}} = \frac{P_t}{P_{t-1}} - 1$$

Where:
- $r_t$ = Return at time t
- $P_t$ = Price at time t

### Log Returns

Continuously compounded returns:

$$r_t^{log} = \ln\left(\frac{P_t}{P_{t-1}}\right) = \ln(P_t) - \ln(P_{t-1})$$

**Property:** Log returns are additive: $r_{t_1 \to t_n}^{log} = \sum_{i=1}^{n} r_{t_i}^{log}$

### Compounded Return

Total return from compounding period returns:

$$R_{total} = \prod_{t=1}^{n}(1 + r_t) - 1$$

### Compound Annual Growth Rate (CAGR)

Annualized geometric mean return:

$$CAGR = \left(\prod_{t=1}^{n}(1 + r_t)\right)^{\frac{k}{n}} - 1$$

Where:
- $n$ = Number of periods
- $k$ = Periods per year (252 for daily, 12 for monthly)

**Alternative form:**

$$CAGR = \left(1 + R_{total}\right)^{\frac{k}{n}} - 1$$

### Geometric Mean

Per-period geometric mean return:

$$G = \left(\prod_{t=1}^{n}(1 + r_t)\right)^{\frac{1}{n}} - 1$$

### Trailing Returns

For an end date $T$ (the last date on or before `as_of`), each window has a base date $B$
and compounds the returns dated strictly after it:

$$R_{window} = \prod_{B < t \leq T}(1 + r_t) - 1$$

- MTD: $B$ = last day of the previous month. YTD: $B$ = 31 December of the previous year.
- 3M, 6M, 1Y, 3Y, 5Y, 10Y: $B = T$ minus that many months, clamped to the month end
  (31 May minus 3 months is 29 February in a leap year; 29 February 2024 minus 1 year is
  28 February 2023).
- A fixed window is NaN when the first return is dated after $B$ (the history does not
  cover it). MTD and YTD are always reported.
- 3Y, 5Y and 10Y are annualised: $(1 + R)^{1/years} - 1$.

### Period Statistics

`period_stats` compounds returns into calendar months, quarters and years. Expected month
and year are geometric means of those period returns. Win rates are the share of
periods with a positive return among periods with a nonzero return. Monthly skewness and
kurtosis use the bias-corrected estimators below.

---

## Risk Metrics

### Volatility (Standard Deviation)

Annualized standard deviation of returns:

$$\sigma_{annual} = \sigma \cdot \sqrt{k}$$

Where:

$$\sigma = \sqrt{\frac{1}{n-1}\sum_{t=1}^{n}(r_t - \bar{r})^2}$$

- $\bar{r}$ = Mean return
- $k$ = Periods per year

### Downside Deviation

Standard deviation of returns below a threshold (MAR):

$$\sigma_d = \sqrt{\frac{1}{n}\sum_{t=1}^{n}\min(r_t - MAR, 0)^2}$$

Where MAR = Minimum Acceptable Return (often 0 or the risk-free rate). The sum runs over
all $n$ periods, and the result is annualised as $\sigma_d \sqrt{k}$.

### Value at Risk (VaR)

VaR is reported as a signed return: a loss is negative.

**Parametric VaR** (assuming normal distribution):

$$VaR_\alpha = \mu + z_{1-\alpha} \cdot \sigma$$

Where:
- $\mu$ = Mean return
- $\sigma$ = Sample standard deviation
- $z_{1-\alpha}$ = Standard normal quantile at $1-\alpha$ (-1.645 for 95%)

**Historical VaR:**

$$VaR_\alpha = \text{Percentile}_{1-\alpha}(r_1, r_2, ..., r_n)$$

(linear interpolation between order statistics).

### Conditional VaR (Expected Shortfall)

Mean of the returns at or below the parametric VaR, also signed:

$$CVaR_\alpha = E[r \mid r \leq VaR_\alpha]$$

If no return falls at or below the VaR (small samples), the worst return is used.

### Cornish-Fisher VaR

Adjusts parametric VaR for skewness and kurtosis:

$$z_{CF} = z + \frac{(z^2 - 1)S}{6} + \frac{(z^3 - 3z)K}{24} - \frac{(2z^3 - 5z)S^2}{36}$$

Where:
- $z$ = Standard normal quantile
- $S$ = Skewness
- $K$ = Excess kurtosis

Here $z = z_{1-\alpha}$, and $S$ and $K$ are the bias-corrected sample skewness and excess
kurtosis. Then: $VaR_{CF} = \mu + z_{CF} \cdot \sigma$ (signed, like parametric VaR).

### Maximum Drawdown

With wealth $W_t = \prod_{s=1}^{t}(1 + r_s)$ and starting capital $W_0 = 1$:

$$DD_t = \frac{W_t}{\max\left(1, \max_{s \leq t} W_s\right)} - 1, \qquad MDD = \min_t DD_t$$

The running peak includes the starting capital, so a series that loses from its first
period is in drawdown from the start: two -5% periods give -9.75%. QuantStats starts the
peak at $W_1$ instead, which reports 0 at the first period and -5% after the second; the
two agree whenever $r_1 \geq 0$. Once $W_t \leq 0$ (ruin), $DD$ is -100% from then on.

### Ulcer Index

Root mean square of drawdowns, with an $n-1$ denominator (as in QuantStats):

$$UI = \sqrt{\frac{1}{n-1}\sum_{t=1}^{n}DD_t^2}$$

Where $DD_t$ = Drawdown at time t as a fraction (defined above)

### Drawdown Episodes

`drawdown_stats` splits the wealth path into episodes. An episode starts when wealth falls
below its running peak and ends on the first period that sets a strictly new peak; a
return to exactly the old peak does not end it. Its depth is the lowest $DD_t$ inside it
and its length is the number of periods after the peak, up to but not including the
period that sets the new peak.
An episode still open at the end counts every period after its peak.

Time under water is the share of periods with $DD_t < 0$, and the average under water is
$\frac{1}{n}\sum_t DD_t$. Episode lengths also count periods flat at the peak, so time under
water is not the episode lengths divided by $n$.

---

## Performance Ratios

### Sharpe Ratio

Excess return per unit of total risk:

$$SR = \frac{\bar{x}}{\sigma_x} \cdot \sqrt{k}, \qquad x_t = r_t - \frac{r_f}{k}$$

Where:
- $x_t$ = Per-period excess return; an annual rate $r_f$ is de-annualised as $r_f/k$
  (a per-period risk-free series is subtracted as is)
- $\sigma_x$ = Sample standard deviation of $x$

### Sortino Ratio

Excess return per unit of downside risk:

$$Sortino = \frac{\bar{x}}{\sqrt{\frac{1}{n}\sum_{t=1}^{n}\min(x_t, 0)^2}} \cdot \sqrt{k}$$

With $x_t$ the per-period excess return, as for Sharpe.

### Calmar Ratio

CAGR relative to maximum drawdown:

$$Calmar = \frac{CAGR}{|MDD|}$$

### Omega Ratio

Probability-weighted ratio of gains to losses:

$$\Omega(\theta) = \frac{\int_\theta^\infty (1 - F(r)) dr}{\int_{-\infty}^\theta F(r) dr}$$

Where:
- $F(r)$ = CDF of returns
- $\theta$ = Threshold return (usually 0)

**Discrete approximation:**

$$\Omega = \frac{\sum_{x_t > \tau}(x_t - \tau)}{\sum_{x_t < \tau}(\tau - x_t)}, \qquad \tau = (1 + \theta)^{1/k} - 1$$

Where $x_t$ is the per-period excess return and $\theta$ an annual threshold converted to a
per-period one.

### Information Ratio

Mean active return per unit of tracking error, per period (not annualised):

$$IR = \frac{\overline{r_p - r_b}}{\sigma(r_p - r_b)}$$

$\sigma$ is the sample standard deviation. Multiply by $\sqrt{k}$ for an annual figure.

### Ulcer Performance Index

$$UPI = \frac{\prod_{t=1}^{n}(1 + x_t) - 1}{UI}$$

With $x_t$ the per-period excess return ($r_f/k$ subtracted each period). QuantStats
subtracts the annual rate once instead, so the two differ when $r_f \neq 0$.

### Treynor Ratio

Excess return per unit of systematic risk:

$$Treynor = \frac{CAGR - r_f}{\beta}$$

### Alpha and Beta (CAPM)

From linear regression of returns against benchmark:

$$r_t = \alpha + \beta \cdot r_{benchmark,t} + \epsilon_t$$

- $\beta$ = Systematic risk (sensitivity to benchmark)
- $\alpha$ = Excess return after adjusting for beta (annualized)

$$\beta = \frac{Cov(r, r_b)}{Var(r_b)}$$

$$\alpha = \left(\bar{r} - \beta \cdot \bar{r}_b\right) \cdot k$$

No risk-free rate enters alpha (as in QuantStats).

### Kelly Criterion

Optimal position sizing:

$$f^* = \frac{p \cdot b - q}{b} = \frac{p}{q} - \frac{1}{b}$$

Where:
- $p$ = Probability of win (win rate)
- $q$ = Probability of loss = 1 - p
- $b$ = Win/loss ratio (payoff ratio)

---

## Distribution Statistics

### Skewness

Measure of asymmetry (third standardized moment):

$$g_1 = \frac{\frac{1}{n}\sum(r_t - \bar{r})^3}{\left(\frac{1}{n}\sum(r_t - \bar{r})^2\right)^{3/2}}, \qquad Skew = \frac{\sqrt{n(n-1)}}{n-2} \, g_1$$

The bias-corrected (adjusted Fisher-Pearson) estimator, `scipy.stats.skew(bias=False)`.

- Positive: Right tail longer (large gains more likely)
- Negative: Left tail longer (large losses more likely)

### Excess Kurtosis

Measure of tail heaviness (fourth standardized moment - 3):

$$g_2 = \frac{\frac{1}{n}\sum(r_t - \bar{r})^4}{\left(\frac{1}{n}\sum(r_t - \bar{r})^2\right)^{2}} - 3, \qquad Kurt = \frac{n-1}{(n-2)(n-3)}\left((n+1)\,g_2 + 6\right)$$

The bias-corrected estimator, `scipy.stats.kurtosis(bias=False)`.

- Positive: Fat tails (extreme events more likely than normal)
- Zero: Normal distribution
- Negative: Thin tails

### Jarque-Bera Test

Test for normality based on skewness and kurtosis:

$$JB = \frac{n}{6}\left(S^2 + \frac{K^2}{4}\right)$$

With the uncorrected $S = g_1$ and $K = g_2$. Under null hypothesis of normality: $JB \sim \chi^2_2$

---

## Holding-period losses

For horizon `h`, compound each overlapping block from its original start.
For one observation use `L = -r` directly to retain tiny returns. Otherwise
use `L = 1 - product(1 + r)` in chronological order. Skip incomplete blocks.
A zero gross factor forces complete loss in an otherwise complete block.

With `m` valid windows and confidence `c`, the effective tail count is
`m × (1 − c)`. Rank losses from largest to smallest. Include the losses
strictly above the cutoff, then use just enough of the cutoff group to fill
the tail. Split that fraction proportionally to each tied scenario's weight.
Divide the included weighted loss by the included mass. With 243 windows at
95% confidence the result averages 12 full losses and 15% of the next.
If the count is less than one, ES equals the worst loss.

A single shock can affect many overlapping windows. Interpret the count as
weight in the empirical tail. It does not measure independent events.

## Exact Sharpe decisions

For `n ≥ 2`, let `S = sum(r)`, `Q = sum(r²)` and `D = nQ − S²`.
At zero risk-free rate the mean is `S/n` and the sample variance is
`D / (n(n−1))`. Constant observations have zero variance and no defined
Sharpe. For positive variance, annualized Sharpe has the sign of `S` and
its square is `252(n−1)S² / (nD)`.

At threshold zero, summing the returns suffices. Otherwise compare signs
first. For matching nonzero signs, compare `252(n−1)S²` with `nDt²` for
threshold `t`. Reverse the result when both signs are negative. The
implementation expresses each finite binary64 return in units of
`2⁻¹⁰⁷⁴` and uses integer arithmetic throughout. This common scale cancels
between `S²` and `D`. The threshold retains its exact rational value.

For 251 zeros and one return of 1/32, `D = 251/1024` and the ratio is
exactly 1. Computing a floating-point standard deviation and then dividing
can round below 1. The exact decision accepts the inclusive rule at 1 and
rejects the strict rule.

## Reverse stress

Let `q = 1 − confidence`. Assign probability `(1 − w)/m` to each of the
`m` complete baseline losses and `w/n` to each of the `n` complete stress
losses. At a cutoff `t`, let `A(t)` and `B(t)` be the two sample means
of `max(loss − t, 0)`. Then

```text
ES(w) = min_t [t + ((1 − w) A(t) + w B(t)) / q].
```

At a minimizing cutoff, at most `q` mass lies strictly above it and at
least `q` lies at or above it. This fills the tail with the appropriate
fraction of the tied group. It suffices to check the distinct observed
losses. For ES to reach the budget, every expression inside the minimum
must reach it. Each imposes a linear inequality on `w`. Intersecting
these with `[0, 1]` gives a closed interval, a single point or the empty
set. Checking only the endpoints can miss an interior interval.

After sorting, a descending scan maintains the sums and counts strictly
above each loss. The scan compares exact integer ratios for the binary64
window losses, confidence and budget. Interval boundaries are rounded to
binary64 only for output. The separate ES summaries use the usual
holding-period calculation. At a rounding boundary, the displayed figures
alone may be insufficient to reproduce the decision.

## Path replay

For each ordering, set starting wealth to 1 and compound simple returns in
order. At index `i`, divide wealth by the highest wealth through `i`, including
starting capital, then subtract 1. The deepest episode uses the first minimum
of this signed drawdown and the latest peak preceding that trough. A return to
the peak counts as recovery, including exact equality. The recovery duration
is the recovery index minus the trough index.

The longest underwater run counts consecutive negative drawdowns, including
an unfinished run through the last observation. It can belong to a shallower
episode. For example, `[0.125, -0.5, 1, -0.125, 0, 0]` recovers its deepest
loss in one period and ends three periods underwater.

### Bounded counterexample search

For a source at index `i` and budget `B`, examine final positions from
`i + 1` through `min(i + B, n - 1)`. Keep the remaining observations in
their original relative order. A candidate must satisfy
`abs(after - before) <= 1e-12 + 1e-9 * abs(before)` for each of the 24
daily metrics. Maximum drawdown is checked first. Passing it alone is
insufficient because a small change in depth can affect the Calmar ratio.

Choose the longest underwater run among accepted candidates, breaking
ties by earliest destination. Return a witness only if the duration
strictly exceeds the original. Recompute the winning order with the
[replay API](api/advanced.md#path_sensitivity) to check the duration and
report holding-period losses. The result applies only to the moves tried.

## Advanced Trading Metrics

### System Quality Number (SQN)

$$SQN = \sqrt{n} \cdot \frac{\bar{r}}{\sigma}$$

Where $n$ = Number of trades/periods

### Expectancy

$$E = p \cdot \bar{W} + (1-p) \cdot \bar{L}$$

Where:
- $p$ = Win rate
- $\bar{W}$ = Average win
- $\bar{L}$ = Average loss (negative)

### CPC Index

$$CPC = PF \times WR \times PR$$

Where:
- $PF$ = Profit Factor = $\frac{\sum \text{wins}}{|\sum \text{losses}|}$
- $WR$ = Win Rate
- $PR$ = Payoff Ratio = $\frac{|\bar{W}|}{|\bar{L}|}$

### Serenity Index

$$Serenity = \frac{\sum_{t=1}^{n} r_t - n \cdot r_f / k}{UI \cdot pitfall}, \qquad pitfall = \frac{-CVaR(DD)}{\sigma}$$

Where $CVaR(DD)$ is the CVaR of the drawdown series and $\sigma$ the standard deviation of
returns.

### Smart Sharpe (Autocorrelation Penalty)

Divides the Sharpe ratio by the QuantStats autocorrelation penalty:

$$SR_{smart} = \frac{SR}{\sqrt{1 + 2\sum_{j=1}^{n-1}\frac{n-j}{n}\,|\rho_1|^{j}}}$$

Where $\rho_1$ = Lag-1 autocorrelation of the returns

### K-Ratio

Measures consistency of the equity curve. Regress the cumulative sum of returns
$\sum_{s \leq t} r_s$ on $t = 0, \ldots, n-1$:

$$K = \frac{\hat{b}}{SE(\hat{b})}$$

the t-statistic of the slope.

### Risk of Ruin

$$RoR = \left(\frac{1 - p}{1 + p}\right)^{n}$$

Where:
- $p$ = Win rate
- $n$ = Number of periods

---

## Institutional Metrics

### Probabilistic Sharpe Ratio (PSR)

Probability that true Sharpe exceeds a benchmark:

$$PSR(\hat{SR}^*) = \Phi\left(\frac{(\hat{SR} - SR^*)\sqrt{n-1}}{\sqrt{1 - \hat{\gamma}_3 \hat{SR} + \frac{\hat{\gamma}_4 - 1}{4}\hat{SR}^2}}\right)$$

Where:
- $\hat{SR}$ = Observed Sharpe ratio
- $SR^*$ = Benchmark Sharpe ratio
- $\hat{\gamma}_3$ = Sample skewness
- $\hat{\gamma}_4$ = Sample kurtosis (non-excess; the code uses excess kurtosis $K$ and
  $1 + \frac{1}{2}\hat{SR}^2 - \hat{\gamma}_3\hat{SR} + \frac{K}{4}\hat{SR}^2$, which is the same)
- $n$ = Number of observations

$\hat{SR}$ is per period (not annualised); an annual benchmark $SR^*$ is divided by
$\sqrt{k}$ first.

**Reference:** Bailey, D. H., & López de Prado, M. (2012).

### Deflated Sharpe Ratio (DSR)

Adjusts PSR for multiple testing:

$$DSR = PSR(SR^*_0)$$

Where $SR^*_0$ is the expected maximum Sharpe of $N$ independent trials under the null
(`expected_max_sharpe`):

$$E[\max\{SR_1, ..., SR_N\}] \approx \sqrt{V[\{SR_k\}]} \cdot \left((1-\gamma)Z^{-1}\left(1-\frac{1}{N}\right) + \gamma Z^{-1}\left(1-\frac{1}{Ne}\right)\right)$$

$\gamma \approx 0.5772$ is the Euler-Mascheroni constant and $Z^{-1}$ the standard normal
quantile; the value is 0 for $N = 1$. $V[\{SR_k\}]$, the variance of the trials' annualised
Sharpe ratios, has no default and must be passed.

### Minimum Track Record Length

$$MinTRL = \left\lceil 1 + \left[1 - \hat{\gamma}_3 \hat{SR} + \frac{\hat{\gamma}_4-1}{4}\hat{SR}^2\right] \times \left(\frac{Z_\alpha}{\hat{SR} - SR^*}\right)^2 \right\rceil$$

In periods, with per-period Sharpe ratios as for PSR.

### GARCH(1,1) Model

Conditional variance model:

$$\sigma_t^2 = \omega + \alpha \epsilon_{t-1}^2 + \beta \sigma_{t-1}^2$$

Where:
- $\omega$ = Constant (long-run variance weight)
- $\alpha$ = ARCH coefficient (shock impact)
- $\beta$ = GARCH coefficient (persistence)
- $\epsilon_t = r_t - \mu$ = Return shock

**Persistence:** $\alpha + \beta$ (should be < 1 for stationarity)

**Long-run variance:** $\sigma^2_{LR} = \frac{\omega}{1 - \alpha - \beta}$

### Ledoit-Wolf Shrinkage

Shrunk covariance estimator:

$$\Sigma_{shrunk} = \delta \cdot F + (1-\delta) \cdot S$$

Where:
- $S$ = Sample covariance matrix
- $F$ = Structured target (e.g., diagonal)
- $\delta$ = Optimal shrinkage intensity

### Absorption Ratio

Systemic risk measure:

$$AR = \frac{\sum_{i=1}^{k}\lambda_i}{\sum_{j=1}^{n}\lambda_j}$$

Where:
- $\lambda_i$ = Eigenvalues from PCA of returns
- $k$ = Number of top principal components (e.g., 5)
- $n$ = Total number of assets

### Implementation Shortfall

$$IS = \text{Paper P\&L} - \text{Realized P\&L}$$

Decomposition:
- **Delay cost**: Price movement from decision to execution start
- **Market impact**: Price movement due to execution
- **Timing cost**: Residual costs

### Square-Root Market Impact Model

$$Impact = k \cdot \sigma \cdot \sqrt{\frac{V}{ADV}}$$

Where:
- $k$ = Market impact coefficient (~0.1-0.5)
- $\sigma$ = Volatility
- $V$ = Trade volume
- $ADV$ = Average daily volume

---

## Statistical Assumptions and Limitations

### Common Assumptions

Most financial metrics assume one or more of:

1. **Independent returns**: Each return is independent of previous returns
2. **Identically distributed**: All returns come from the same distribution
3. **Normal distribution**: Returns follow a Gaussian distribution
4. **Stationarity**: Statistical properties don't change over time

### Reality Check

**Financial returns typically exhibit:**

| Assumption | Reality |
|------------|---------|
| Independence | Autocorrelation (momentum, mean reversion) |
| Identical distribution | Time-varying volatility (GARCH effects) |
| Normal distribution | Fat tails (excess kurtosis), negative skew |
| Stationarity | Regime changes, structural breaks |

### Implications

1. **Parametric VaR** underestimates tail risk
2. **Sharpe ratio** may be inflated by autocorrelation
3. **Historical statistics** may not predict future behavior
4. **Backtests** often overfit to historical patterns

### Best Practices

1. **Test for normality** using Jarque-Bera or Shapiro-Wilk
2. **Test for ARCH effects** if modeling volatility
3. **Use robust metrics** (CVaR, Cornish-Fisher VaR, Smart Sharpe)
4. **Validate with PSR/DSR** to assess statistical significance
5. **Never rely on a single metric** - use multiple perspectives

---

## References

1. Sharpe, W. F. (1966). "Mutual Fund Performance." Journal of Business.
2. Sortino, F. A., & van der Meer, R. (1991). "Downside Risk." Journal of Portfolio Management.
3. Lo, A. W. (2002). "The Statistics of Sharpe Ratios." Financial Analysts Journal.
4. Bailey, D. H., & López de Prado, M. (2012). "The Sharpe Ratio Efficient Frontier." Journal of Risk.
5. Bailey, D. H., & López de Prado, M. (2014). "The Deflated Sharpe Ratio." Journal of Portfolio Management.
6. Ledoit, O., & Wolf, M. (2004). "A Well-Conditioned Estimator for Large-Dimensional Covariance Matrices."
7. Kritzman, M., et al. (2011). "Principal Components as a Measure of Systemic Risk." Journal of Portfolio Management.
8. Engle, R. F. (1982). "Autoregressive Conditional Heteroscedasticity with Estimates of the Variance of United Kingdom Inflation." Econometrica.

---

## See Also

- [API Reference](api/core.md)
- [Testing Methodology](testing.md)
- [Use Cases](use-cases.md)

---

## Technical Indicators

Indicators operate on prices `p_t`. Formulas, conventions and the platform-compatible
settings are documented in the [Indicators API Reference](api/indicators.md). The two
drawdown indicators differ in what they measure:

- **Max drawdown (window):** `max_{u in window} (P_u - p_u) / P_u`, where `P_u` is the
  running peak from the start of the window to `u`. It captures the worst decline that
  occurred anywhere in the window.
- **Current drawdown:** `(P - p_t) / P`, the distance from the peak (all-time or the
  trailing window's maximum) to today.

**RSI (Wilder):** with `d_t = p_t - p_{t-1}` (the first change taken as 0),
`G_t = (1-a) G_{t-1} + a max(d_t, 0)`, `L_t = (1-a) L_{t-1} + a max(-d_t, 0)`, `a = 1/n`,
and `RSI_t = 100 - 100 / (1 + G_t / L_t)`.
