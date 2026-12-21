# Core API Reference

> **Disclaimer**: NanuQuant is for educational and research purposes only. The metrics described here do **NOT** constitute financial advice. See [DISCLAIMER](https://github.com/launchstack-dev/nanuquant/blob/main/DISCLAIMER.md).

This document covers the core metrics modules in NanuQuant.

## Table of Contents

- [Returns Metrics](#returns-metrics)
- [Cash-Flow Returns](#cash-flow-returns)
- [Risk Metrics](#risk-metrics)
- [Performance Metrics](#performance-metrics)
- [Distribution Metrics](#distribution-metrics)
- [Rolling Metrics](#rolling-metrics)
- [Period Analysis](#period-analysis)
- [Timeseries Functions](#timeseries-functions)
- [Seasonal Adjustment, Exponential Volatility, and Event Studies](#seasonal-adjustment-exponential-volatility-and-event-studies)
  - [Event Calendars](#event-calendars)
- [Utility Functions](#utility-functions)

---

## Returns Metrics

Module: `nanuquant.core.returns`

### excess_returns

Returns minus the risk-free return, period by period.

```python
nq.excess_returns(
    returns: pl.Series,
    risk_free: float | pl.Series = 0.0,  # nq.RiskFree
    *,
    periods_per_year: int | None = None
) -> pl.Series
```

**Parameters:**
- `returns`: Series of period returns
- `risk_free`: An annual rate (de-annualised as `rate / periods_per_year`), or the per-period returns of a cash proxy such as BIL or SGOV, the same length as `returns`
- `periods_per_year`: For de-annualising a rate; defaults to the config (252)

**Returns:** Series the length of `returns`. A missing risk-free value (null or NaN, a day the cash proxy didn't print) takes the prior period's value, and leading gaps take the first available one; a missing return stays null. Raises `MetricsError` if a series `risk_free` has a different length or no values.

`sharpe`, `sortino`, `omega`, `rolling_sharpe` and `rolling_sortino` accept the same series as `risk_free_rate` and subtract it first, filling its gaps as above. `treynor_ratio` and `ulcer_performance_index` take a rate only (they apply it once to an annual figure); for a series, pass `nq.excess_returns(returns, bil)` with `risk_free_rate=0`.

**Example:**
```python
bil = pl.Series(bil_daily_returns)  # same dates as returns
nq.sharpe(returns, risk_free_rate=bil)
nq.sharpe(returns, risk_free_rate=0.05)  # a flat 5% a year
```

---

### comp

Calculate the total compounded return.

```python
nq.comp(returns: pl.Series) -> float
```

**Parameters:**
- `returns`: Series of period returns

**Returns:** Total compounded return as a decimal (e.g., 0.25 = 25%)

**Example:**
```python
returns = pl.Series([0.10, 0.05, -0.02])
total = nq.comp(returns)  # 0.1319 (13.19%)
```

---

### cagr

Compound Annual Growth Rate - the annualized geometric mean return.

```python
nq.cagr(returns: pl.Series, periods_per_year: int = 252) -> float
```

**Parameters:**
- `returns`: Series of period returns
- `periods_per_year`: Number of periods per year (252 for daily, 12 for monthly)

**Returns:** Annualized return as a decimal

**Example:**
```python
returns = pl.Series([0.0004] * 252)  # 252 daily returns of 0.04%
annual_return = nq.cagr(returns)  # ~10.6% annualized
```

---

### avg_return

Arithmetic mean of returns. Zero-return periods are treated as periods without a
position and excluded by default, as in QuantStats.

```python
nq.avg_return(returns: pl.Series, *, exclude_zeros: bool = True) -> float
```

**Parameters:**
- `returns`: Series of period returns
- `exclude_zeros`: If False, average every period

**Returns:** Mean return

---

### avg_win

Average of positive returns only.

```python
nq.avg_win(returns: pl.Series) -> float
```

**Parameters:**
- `returns`: Series of period returns

**Returns:** Mean of returns > 0

---

### avg_loss

Average of negative returns only.

```python
nq.avg_loss(returns: pl.Series) -> float
```

**Parameters:**
- `returns`: Series of period returns

**Returns:** Mean of returns < 0 (as a negative number)

---

### best

Maximum single-period return.

```python
nq.best(returns: pl.Series) -> float
```

**Parameters:**
- `returns`: Series of period returns

**Returns:** Highest individual return

---

### worst

Minimum single-period return.

```python
nq.worst(returns: pl.Series) -> float
```

**Parameters:**
- `returns`: Series of period returns

**Returns:** Lowest individual return

---

### win_rate

Percentage of positive returns among non-zero periods, as in QuantStats.

```python
nq.win_rate(returns: pl.Series, *, exclude_zeros: bool = True) -> float
```

**Parameters:**
- `returns`: Series of period returns
- `exclude_zeros`: If False, divide by all periods instead of the non-zero ones

**Returns:** Proportion of counted periods > 0 (e.g., 0.55 = 55%)

---

### payoff_ratio

Ratio of average win to average loss magnitude.

```python
nq.payoff_ratio(returns: pl.Series) -> float
```

**Parameters:**
- `returns`: Series of period returns

**Returns:** |avg_win| / |avg_loss|

---

### profit_factor

Ratio of gross profits to gross losses.

```python
nq.profit_factor(returns: pl.Series) -> float
```

**Parameters:**
- `returns`: Series of period returns

**Returns:** Sum of positive returns / |Sum of negative returns|

---

### consecutive_wins

Maximum consecutive positive return periods.

```python
nq.consecutive_wins(returns: pl.Series, *, zeros: Literal["break", "skip"] = "break") -> int
```

**Parameters:**
- `zeros`: `"break"` (default) ends a streak on a zero return. `"skip"` treats a zero as neutral: it neither extends nor ends a streak (the zeros are removed before counting).

---

### consecutive_losses

Maximum consecutive negative return periods.

```python
nq.consecutive_losses(returns: pl.Series, *, zeros: Literal["break", "skip"] = "break") -> int
```

**Parameters:**
- `zeros`: as in [consecutive_wins](#consecutive_wins).

---

### levered_returns

Returns of holding the strategy at `L` times exposure, net of financing, rebalanced to `L` every period.

```python
nq.levered_returns(
    returns: pl.Series,
    leverage: float | pl.Series,
    financing_rate: float | pl.Series = 0.0,  # nq.RiskFree
    *,
    periods_per_year: int | None = None
) -> pl.Series
```

`r_L = L * r - (L - 1) * f`, where `f` is the per-period financing rate. Above 1x the borrowed `L - 1` costs `f`; below 1x the uninvested `1 - L` earns it.

**Parameters:**
- `leverage`: A constant `>= 0`, or a series the length of `returns` for time-varying leverage (a missing value gives a missing result)
- `financing_rate`: An annual rate (de-annualised as `rate / periods_per_year`), or a cash proxy's per-period returns (BIL daily returns), gaps forward-filled, as in [excess_returns](#excess_returns)

**Returns:** Series the length of `returns`. **Ruin:** the first period whose levered return is -100% or worse returns exactly -1, and every later period returns 0, so wealth stays at 0 and the drawdown at -1. Raises `ValueError` for a negative or non-finite leverage, `MetricsError` for a series of the wrong length.

```python
nq.levered_returns(spy, 2.0, bil)                     # 2x SPY financed at the T-bill rate
nq.levered_returns(pl.Series([0.1, -0.6, 0.3]), 2.0)  # [0.2, -1.0, 0.0]: ruined in period 2
```

---

## Cash-Flow Returns

Module: `nanuquant.core.cashflow`

Returns of an account with deposits and withdrawals. The **time-weighted** return (TWR) measures the investments and removes the effect of the timing of flows; the **money-weighted** return (MWR, the internal rate of return) measures the investor's experience, flows included. The Dietz methods approximate the money-weighted return for one period without solving for a root.

### modified_dietz

```python
nq.modified_dietz(start_value, end_value, flows, flow_days, period_days) -> float
```

`(EMV - BMV - sum F_i) / (BMV + sum w_i F_i)`, with `w_i = (period_days - flow_days_i) / period_days`, the fraction of the period flow `i` was invested. Flows are into the account (deposits positive, withdrawals negative); `flow_days` counts days from the period start, in `[0, period_days]`.

**Returns:** The period's return, not annualised. NaN when the average capital (the denominator) is zero, negative, or negligible next to the values involved: the return is undefined then, not huge. Raises `ValueError` on mismatched lengths, a `flow_days` outside the period, `period_days <= 0`, or a non-finite input.

```python
nq.modified_dietz(1000, 1200, [100], [15], 30)  # 100 / 1050 = 0.0952...
```

---

### simple_dietz

```python
nq.simple_dietz(start_value, end_value, flows) -> float
```

Modified Dietz with every flow at mid-period (`w_i = 0.5`): `(EMV - BMV - sum F) / (BMV + 0.5 * sum F)`. NaN under the same conditions.

---

### annualize

```python
nq.annualize(total_return: float, days: float, days_per_year: float = 365.25) -> float
```

`(1 + R) ** (days_per_year / days) - 1`, computed as `expm1(log1p(R) * days_per_year / days)` so small returns keep their precision. A total return of -100% or worse gives -1.0; overflow gives `inf`. Raises `ValueError` if `days` or `days_per_year` is not positive.

**GIPS note:** the GIPS standards do not allow annualising a return for a period of less than a year; this function does not enforce that.

---

### twr

```python
nq.twr(values, transfers=None) -> float
```

`prod_t (V_t - F_t) / V_{t-1} - 1`, where `F_t` is the net transfer into the account at the end of period `t` (already in `V_t`). Geometric linking of the sub-period returns between flows, so flows do not count as performance.

**Returns:** The total (not annualised) return; pass it to `annualize` for a rate. 0.0 with fewer than two values or a first value that is not positive. A missing value (null, NaN, infinite) is linked across: the period runs from the last valid value to the next, and flows on the missing days count in it. A missing transfer (null or NaN) counts as 0; an infinite one raises `ValueError`. NaN when a growth factor `(V_t - F_t) / V_{t-1}` is negative or a value is negative (the flows do not fit the values). A value of 0 after a loss makes the result -1; periods starting from 0 have no capital and are skipped.

```python
nq.twr([100, 110, 115])                       # 0.15
nq.twr([100, 110, 220, 230], [0, 0, 100, 0])  # 0.2545...: 1.1 * (120 / 110) * (230 / 220) - 1; the deposit is not a gain
nq.twr([100, float("nan"), 110])            # 0.1: linked across the missing day
```

---

### mwr

```python
nq.mwr(amounts, dates, *, max_iterations=100, tolerance=1e-10) -> float
```

The annualised internal rate of return: `r` such that `sum_k CF_k (1 + r) ** -t_k = 0`, with `t_k` in years of 365.25 days after the earliest flow. Amounts are from the investor's side: an investment is negative, money received (a withdrawal, and the final account value) is positive. Dates are `date` or `datetime`, in any order.

**Method:** every IRR between -99.9999% and +1e8% a year is found and the one nearest 10% is returned (flows that change sign more than once can have several). In `u = log(1 + r)` the NPV is a sum of exponentials with at most as many roots as its flows have sign changes (Descartes' rule); when there are two or more, the extrema between roots are located first, from the roots of the derivative, so two roots in a narrow range are not missed. Each sign change is solved by Newton-Raphson with a bracketing safeguard (bisection when Newton leaves the bracket), so it always converges.

**Fallback:** the result is the **Modified Dietz** return of the flows over their span, annualised (-1.0 for a total loss, NaN when the average invested capital is not positive), exactly when no sign change of the NPV is found: it has no root in that range (every flow the same sign, nothing ever received, or an IRR above +1e8%), it only touches zero at a double root without evaluating to exactly 0, or its roots lie where the NPV overflows (rates near -100% over a long span).

**Returns:** 0.0 for fewer than two flows; when every flow is on one date, `received / invested - 1`; 0.0 when the flows cancel on every date (every rate is then an IRR). Raises `ValueError` on mismatched lengths or a non-finite amount.

```python
from datetime import date
nq.mwr([-100.0, -50.0, 165.0], [date(2023, 1, 1), date(2023, 7, 1), date(2024, 1, 1)])  # 0.1206
```

---

## Risk Metrics

Module: `nanuquant.core.risk`

### volatility

Annualized standard deviation of returns.

```python
nq.volatility(
    returns: pl.Series,
    periods_per_year: int = 252,
    ddof: int = 1
) -> float
```

**Parameters:**
- `returns`: Series of period returns
- `periods_per_year`: Annualization factor
- `ddof`: Degrees of freedom (1 for sample std dev)

**Returns:** Annualized volatility as a decimal (e.g., 0.20 = 20%)

---

### var

Parametric Value at Risk assuming normal distribution.

```python
nq.var(
    returns: pl.Series,
    confidence: float = 0.95
) -> float
```

**Parameters:**
- `returns`: Series of period returns
- `confidence`: Confidence level (0.90, 0.95, or 0.99)

**Returns:** VaR as a negative decimal representing the return at the given confidence level (e.g., -0.02 means 2% loss)

**Note:** Parametric VaR assumes normally distributed returns. Real market returns often exhibit fat tails, making this a potentially optimistic estimate.

---

### cvar

Conditional Value at Risk (Expected Shortfall).

```python
nq.cvar(
    returns: pl.Series,
    confidence: float = 0.95,
    *,
    strict: bool = False
) -> float
```

**Parameters:**
- `returns`: Series of period returns
- `confidence`: Confidence level
- `strict`: If True, average the returns strictly below the parametric VaR and return the VaR itself when none is. The default averages returns at or below it and falls back to the worst return.

**Returns:** Expected loss given that loss exceeds VaR

**Note:** CVaR is a coherent risk measure and generally preferred over VaR for risk management.

---

### max_drawdown

Maximum peak-to-trough decline.

```python
nq.max_drawdown(returns: pl.Series) -> float
```

**Parameters:**
- `returns`: Series of period returns

**Returns:** Maximum drawdown as a negative decimal (e.g., -0.25 = -25%)

Drawdown is measured from the starting capital: the running peak starts at 1.0, so a
series that has lost since its first period is in drawdown from the start. QuantStats
starts the peak at the first period's wealth; the two agree once the first return is
non-negative.

---

### to_drawdown_series

Convert returns to a drawdown series.

```python
nq.to_drawdown_series(returns: pl.Series) -> pl.Series
```

**Parameters:**
- `returns`: Series of period returns

**Returns:** Series named `drawdown`, the same length as `returns`: `wealth / peak - 1`,
where the peak is the running maximum of wealth including the starting capital (1.0).
Values are <= 0, null where the return is missing, and -1.0 from the first period at
which wealth reaches zero or below (ruin).

---

### ulcer_index

Measures depth and duration of drawdowns (Ulcer Index).

```python
nq.ulcer_index(returns: pl.Series) -> float
```

**Parameters:**
- `returns`: Series of period returns

**Returns:** Ulcer Index value (higher = worse drawdown profile)

---

### downside_deviation

Standard deviation of returns below the Minimum Acceptable Return (MAR).

```python
nq.downside_deviation(
    returns: pl.Series,
    mar: float = 0.0,
    periods_per_year: int = 252
) -> float
```

**Parameters:**
- `returns`: Series of period returns
- `mar`: Minimum Acceptable Return (default 0)
- `periods_per_year`: Annualization factor

**Returns:** Annualized downside deviation

---

## Performance Metrics

Module: `nanuquant.core.performance`

### sharpe

Sharpe Ratio - excess return per unit of total risk.

```python
nq.sharpe(
    returns: pl.Series,
    risk_free_rate: float | pl.Series = 0.0,
    periods_per_year: int = 252
) -> float
```

**Parameters:**
- `returns`: Series of period returns
- `risk_free_rate`: Annualized risk-free rate, or a cash proxy's per-period returns (see [excess_returns](#excess_returns))
- `periods_per_year`: Annualization factor

**Returns:** Sharpe ratio: mean over sample std of the excess returns, times `sqrt(periods_per_year)`

**Note:** The Sharpe ratio assumes normally distributed returns. For non-normal returns, consider using adjusted measures.

---

### sortino

Sortino Ratio - excess return per unit of downside risk.

```python
nq.sortino(
    returns: pl.Series,
    risk_free_rate: float | pl.Series = 0.0,
    mar: float = 0.0,
    periods_per_year: int = 252,
    ddof: int = 0
) -> float
```

**Parameters:**
- `returns`: Series of period returns
- `risk_free_rate`: Annualized risk-free rate, or a cash proxy's per-period returns (see [excess_returns](#excess_returns))
- `mar`: Minimum Acceptable Return
- `periods_per_year`: Annualization factor
- `ddof`: The downside deviation is `sqrt(sum(min(x, 0)^2) / (n - ddof))`. 0 (default) divides by `n`; 1 divides by `n - 1`, which scales the ratio by `sqrt((n - 1) / n)`. Returns 0.0 when `n <= ddof`.

**Returns:** Sortino ratio

---

### calmar

Calmar Ratio - CAGR divided by maximum drawdown.

```python
nq.calmar(
    returns: pl.Series,
    periods_per_year: int = 252
) -> float
```

**Parameters:**
- `returns`: Series of period returns
- `periods_per_year`: Annualization factor

**Returns:** Calmar ratio (positive value)

---

### omega

Omega Ratio - probability-weighted ratio of gains vs losses.

```python
nq.omega(
    returns: pl.Series,
    threshold: float = 0.0,
    risk_free_rate: float | pl.Series = 0.0
) -> float
```

**Parameters:**
- `returns`: Series of period returns
- `threshold`: Return threshold (default 0)
- `risk_free_rate`: Annualized risk-free rate, or a cash proxy's per-period returns (see [excess_returns](#excess_returns))

**Returns:** Omega ratio (>1 indicates gains outweigh losses)

---

### gain_to_pain_ratio

Total gains divided by total loss magnitude.

```python
nq.gain_to_pain_ratio(returns: pl.Series) -> float
```

**Parameters:**
- `returns`: Series of period returns

**Returns:** Gain to pain ratio

---

### ulcer_performance_index

Return divided by Ulcer Index.

```python
nq.ulcer_performance_index(
    returns: pl.Series,
    periods_per_year: int = 252
) -> float
```

---

### kelly_criterion

Optimal position sizing based on win rate and payoff ratio.

```python
nq.kelly_criterion(returns: pl.Series) -> float
```

**Parameters:**
- `returns`: Series of period returns

**Formula:** `(R * W - (1 - W)) / R`, with `W` the win rate and `R` the payoff ratio.

**Returns:** Kelly fraction (optimal bet size as fraction of capital). With no losing
periods it equals the win rate; with no winning periods it is `-inf`.

**Note:** Full Kelly sizing is often too aggressive in practice. Many practitioners use fractional Kelly (e.g., half-Kelly).

---

### tail_ratio

Ratio of right tail magnitude to left tail magnitude.

```python
nq.tail_ratio(
    returns: pl.Series,
    percentile: float = 0.95
) -> float
```

**Parameters:**
- `returns`: Series of period returns
- `percentile`: Percentile for tail measurement

**Returns:** Absolute 95th percentile / Absolute 5th percentile

---

### common_sense_ratio

Combines return, win rate, and downside risk.

```python
nq.common_sense_ratio(returns: pl.Series) -> float
```

---

### risk_return_ratio

Inverse of Sharpe (volatility / return).

```python
nq.risk_return_ratio(returns: pl.Series) -> float
```

---

### recovery_factor

Total profit divided by maximum drawdown.

```python
nq.recovery_factor(returns: pl.Series) -> float
```

---

### greeks

Calculate Alpha and Beta relative to benchmark.

```python
nq.greeks(
    returns: pl.Series,
    benchmark: pl.Series,
    periods_per_year: int = 252,
    alpha_method: Literal["mean", "cagr"] = "mean"
) -> tuple[float, float]
```

**Parameters:**
- `returns`: Strategy returns
- `benchmark`: Benchmark returns
- `periods_per_year`: Annualization factor
- `alpha_method`: `"mean"` (default) is `(mean(r) - beta * mean(b)) * periods_per_year`. `"cagr"` is `cagr(r) - beta * cagr(b)`, each CAGR over the aligned rows.

**Returns:** Tuple of (alpha, beta)

**Note:** Alpha and beta are estimated via linear regression. Past alpha does not guarantee future outperformance.

---

### information_ratio

Excess return over benchmark divided by tracking error.

```python
nq.information_ratio(
    returns: pl.Series,
    benchmark: pl.Series,
    *,
    annualize: bool = False,
    periods_per_year: int | None = None
) -> float
```

**Returns:** `mean(r - b) / std(r - b)` per period; with `annualize=True`, multiplied by `sqrt(periods_per_year)`.

---

### r_squared

Coefficient of determination with benchmark.

```python
nq.r_squared(
    returns: pl.Series,
    benchmark: pl.Series
) -> float
```

---

### treynor_ratio

CAGR divided by Beta.

```python
nq.treynor_ratio(
    returns: pl.Series,
    benchmark: pl.Series,
    periods_per_year: int = 252
) -> float
```

---

### benchmark_correlation

Pearson correlation with benchmark.

```python
nq.benchmark_correlation(
    returns: pl.Series,
    benchmark: pl.Series
) -> float
```

---

## Distribution Metrics

Module: `nanuquant.core.distribution`

### skewness

Measure of distribution asymmetry.

```python
nq.skewness(returns: pl.Series) -> float
```

**Returns:**
- Positive: Right tail longer (large gains more likely)
- Negative: Left tail longer (large losses more likely)
- Zero: Symmetric distribution

---

### kurtosis

Excess kurtosis - measure of tail heaviness.

```python
nq.kurtosis(returns: pl.Series) -> float
```

**Returns:**
- Positive: Fat tails (extreme events more likely than normal)
- Negative: Thin tails
- Zero: Normal distribution

**Note:** Financial returns typically exhibit positive excess kurtosis (fat tails).

---

### jarque_bera

Jarque-Bera test for normality.

```python
nq.jarque_bera(returns: pl.Series) -> tuple[float, float]
```

**Returns:** Tuple of (test statistic, p-value)

**Interpretation:** Low p-value (< 0.05) rejects normality hypothesis.

---

### shapiro_wilk

Shapiro-Wilk test for normality.

```python
nq.shapiro_wilk(returns: pl.Series) -> tuple[float, float]
```

**Returns:** Tuple of (test statistic, p-value)

---

### outlier_win_ratio

The `quantile` return of the whole series divided by the mean non-negative return
(QuantStats definition).

```python
nq.outlier_win_ratio(returns: pl.Series, quantile: float = 0.99) -> float
```

---

### outlier_loss_ratio

The `quantile` return of the whole series divided by the mean negative return
(QuantStats definition).

```python
nq.outlier_loss_ratio(returns: pl.Series, quantile: float = 0.01) -> float
```

---

### expected_return

Geometric mean return per period, `prod(1 + r) ** (1 / n) - 1` (QuantStats definition).
For the arithmetic mean use `avg_return(..., exclude_zeros=False)`.

```python
nq.expected_return(returns: pl.Series) -> float
```

---

### geometric_mean

Geometric mean of (1 + returns).

```python
nq.geometric_mean(returns: pl.Series) -> float
```

---

### outliers

Identify outliers using IQR method.

```python
nq.outliers(returns: pl.Series, multiplier: float = 1.5) -> pl.Series
```

---

### remove_outliers

Remove outliers from series.

```python
nq.remove_outliers(returns: pl.Series, multiplier: float = 1.5) -> pl.Series
```

---

### linear_regression

Least-squares line through the values against their position `0, 1, ..., n-1`.

```python
nq.linear_regression(values: pl.Series) -> LinearFit  # (slope, intercept, r_squared)
```

**Returns:** `LinearFit(slope, intercept, r_squared)`. Missing values are skipped and the others keep their original position. Fewer than two values give `(nan, nan, 0.0)`; a flat series gives slope 0 and `r_squared` 0.0.

**Example:**
```python
nq.linear_regression(pl.Series([1.0, 3.0, 5.0]))  # LinearFit(slope=2.0, intercept=1.0, r_squared=1.0)
```

---

## Rolling Metrics

Module: `nanuquant.core.rolling`

### rolling_volatility

Rolling annualized volatility.

```python
nq.rolling_volatility(
    returns: pl.Series,
    *,
    rolling_period: int | None = None,
    periods_per_year: int | None = None,
    annualize: bool = True
) -> pl.Series
```

All rolling metrics annualize with `periods_per_year` from the global config (252 by
default), like the core metrics; QuantStats' rolling functions default to 365, so pass
`periods_per_year=365` to reproduce them. The window defaults to the config's
`rolling_window` (126 periods). Output keeps the input length; any window
containing a missing return is null.

---

### rolling_sharpe

Rolling Sharpe ratio.

```python
nq.rolling_sharpe(
    returns: pl.Series,
    *,
    risk_free_rate: float | pl.Series = 0.0,
    rolling_period: int | None = None,
    periods_per_year: int | None = None,
    annualize: bool = True
) -> pl.Series
```

---

### rolling_sortino

Rolling Sortino ratio.

```python
nq.rolling_sortino(
    returns: pl.Series,
    *,
    risk_free_rate: float | pl.Series = 0.0,
    rolling_period: int | None = None,
    periods_per_year: int | None = None,
    annualize: bool = True
) -> pl.Series
```

---

### rolling_beta

Rolling Beta to benchmark.

```python
nq.rolling_beta(
    returns: pl.Series,
    benchmark: pl.Series,
    *,
    rolling_period: int | None = None
) -> pl.Series
```

---

### rolling_greeks

Rolling Alpha and Beta.

```python
nq.rolling_greeks(
    returns: pl.Series,
    benchmark: pl.Series,
    *,
    rolling_period: int | None = None,
    periods_per_year: int | None = None
) -> pl.DataFrame  # columns: rolling_alpha, rolling_beta
```

**Returns:** DataFrame with `rolling_alpha` (annualized) and `rolling_beta` columns

---

### rolling_cagr

Rolling compound annual growth rate.

```python
nq.rolling_cagr(
    returns: pl.Series,
    *,
    rolling_period: int | None = None,
    periods_per_year: int | None = None
) -> pl.Series
```

**Returns:** `prod(1 + r)^(periods_per_year / W) - 1` over each trailing window of `W` returns; -1 for a window holding a return of -100% or worse. Null until the window is full and for any window with a missing value.

---

### rolling_win_rate

Rolling share of positive returns.

```python
nq.rolling_win_rate(returns: pl.Series, *, rolling_period: int | None = None) -> pl.Series
```

**Returns:** `count(r > 0) / W` over each trailing window. A zero return counts in the denominator. Null until the window is full and for any window with a missing value.

---

### worst_periods

The worst non-overlapping windows of consecutive periods.

```python
nq.worst_periods(returns: pl.Series, window: int, k: int = 5) -> pl.DataFrame

nq.worst_periods(daily_returns, window=63)  # the 5 worst 63-day stretches
```

**Returns:** DataFrame with `start`, `end` (inclusive positions in the input, Int64) and
`return` (`prod(1 + r) - 1` over the window), worst first.

- Windows are taken greedily: worst first (the earlier one on a tie), skipping any that
  shares a period with one already taken. Fewer than `k` rows when fewer exist; no rows
  when the series is shorter than `window`.
- Positions are those of the input: a window holding a missing value is skipped, and a
  window with a return of -100% or worse is -1.
- `window` and `k` must be positive integers (`ValueError` otherwise).
- For every window's return (e.g. its percentiles), use
  `nq.rolling_cagr(returns, rolling_period=w, periods_per_year=w)`.

---

### rolling_correlation

Rolling Pearson correlation with a benchmark.

```python
nq.rolling_correlation(
    returns: pl.Series,
    benchmark: pl.Series,
    *,
    rolling_period: int | None = None
) -> pl.Series
```

**Returns:** `cov(r, b) / sqrt(var(r) var(b))` per window. NaN when either series is flat in the window; null until the window is full and for any window where either value is missing.

---

## Period Analysis

Module: `nanuquant.core.periods`

### monthly_returns

Month-by-year return matrix.

```python
nq.monthly_returns(returns: pl.Series, dates: pl.Series) -> pl.DataFrame
```

---

### yearly_returns

Annual compounded returns.

```python
nq.yearly_returns(returns: pl.Series, dates: pl.Series) -> pl.DataFrame
```

---

### quarterly_returns, weekly_returns

Returns compounded by calendar quarter (columns `year`, `quarter`, `return`) or by ISO
week (`year`, `week`, `return`, with the ISO year).

```python
nq.quarterly_returns(returns, *, dates=None, compounded=True) -> pl.DataFrame
nq.weekly_returns(returns, *, dates=None, compounded=True) -> pl.DataFrame
```

---

### period_stats

Statistics of the monthly, quarterly and yearly returns.

```python
nq.period_stats(returns: pl.Series, dates: pl.Series) -> dict[str, float]
```

Keys: `expected_month`, `expected_year` (geometric means), `best_month`, `worst_month`,
`best_year`, `worst_year`, `avg_up_month`, `avg_down_month`, `month_win_rate`,
`quarter_win_rate`, `year_win_rate`, `month_skew`, `month_kurtosis`.

- The month win rate is the share of positive months among months with a nonzero return; the quarter and year win rates divide by all quarters or years.
- Skewness and excess kurtosis are bias-corrected; NaN with fewer than 3 (4) months or
  no dispersion.

---

### trailing_returns

Trailing-window returns ending on the last date (on or before `as_of`).

```python
nq.trailing_returns(returns, dates, *, as_of=None) -> dict[str, float]
```

Keys: `mtd`, `ytd`, `m3`, `m6`, `y1`, `y3`, `y5`, `y10`.

- A window compounds the returns dated strictly after its base date, which is the end
  date minus the window, clamped to the month end (MTD: the previous month end; YTD:
  31 December of the previous year).
- `y3`, `y5` and `y10` are annualised.
- A window the history does not cover (first date after the base date) is NaN.

---

### distribution

Return distribution by period type.

```python
nq.distribution(
    returns: pl.Series,
    *,
    dates: pl.Series | None = None,
    compounded: bool = True,
    bins: int | None = None
) -> dict[str, dict]
```

**Returns:** a dict keyed `Daily`, `Weekly`, `Monthly`, `Quarterly`, `Yearly`. Each period
has `values`, `outliers` (IQR rule), `mean`, `std`, `min`, `max`, `count`, `median`, `p5`,
`p95`, `pct_positive`, `skew` and `kurtosis`.

- Quantiles use linear interpolation (numpy's default).
- `pct_positive` is the share of returns strictly above 0; zeros count in the denominator.
- `skew` and `kurtosis` are `nq.skewness` and `nq.kurtosis` of the period's values: 0.0
  below 3 and 4 values and for a period whose values are all equal.
- With `bins`, every period also has `histogram`, `nq.histogram(values, bins=bins)`. To
  compare two series on shared bins, call
  `nq.histogram(pl.Series(dist["Weekly"]["values"]), bins=20, range=(lo, hi))` on each.

---

## Timeseries Functions

Module: `nanuquant.core.timeseries`

### cumulative_returns

Cumulative return at each period, `prod(1 + r) - 1` (add 1 for the wealth factor).

```python
from nanuquant.core.timeseries import cumulative_returns

curve = cumulative_returns(returns)
```

---

### equity_curve

Same as `cumulative_returns`: the cumulative return, not the wealth factor.

```python
from nanuquant.core.timeseries import equity_curve

eq = equity_curve(returns)
```

---

### drawdown_details

Detailed information about each drawdown episode.

```python
from nanuquant.core.timeseries import drawdown_details

details = drawdown_details(returns)            # all episodes, deepest first
details = drawdown_details(returns, top_n=5)   # the 5 deepest
```

**Returns:** DataFrame of drawdown episodes, deepest first (all of them, or the `top_n`
deepest), with start, valley and end positions (or dates when `dates` is given), depth,
length, time_to_valley and recovery.

- **Start:** a drawdown that fell from the starting capital has a null `start`, the capital
  before the first period, and its `length` counts from there.
- **Positions and counts:** positions refer to the input series, while `length`,
  `time_to_valley` (periods from the peak to the valley) and recovery count observed
  (non-missing) periods.
- **Unrecovered episodes:** an episode still open at the end has a null `recovery`.

---

### drawdown_stats

Summary of the drawdown episodes.

```python
nq.drawdown_stats(returns: pl.Series) -> dict[str, float]
```

Keys: `max_dd`, `max_dd_days`, `longest_dd_days`, `avg_dd`, `avg_dd_days`, `current_dd`,
`current_dd_days`, `episodes`, `time_underwater`, `avg_underwater`.

- An episode runs from a peak in wealth (the starting capital counts) until the first
  period that sets a strictly new peak. A return to exactly the old peak does not end it.
- Days are periods: those after the peak, up to but not including the new peak. An
  episode still open at the end counts every period after its peak and is included in the
  averages.
- `max_dd_days` is the length of the deepest episode; `current_dd_days` is 0 unless the
  series ends in a drawdown.
- `time_underwater` is the share of periods with a drawdown strictly below 0, and
  `avg_underwater` the mean drawdown over all periods (0 at a peak); both 0.0 for an empty
  series. `time_underwater` is not the episode days over `n`, since episodes also count
  periods flat at the peak.

---

### drawdown_distribution

Distributions of the drawdown episodes' depths and durations.

```python
nq.drawdown_distribution(
    returns: pl.Series,
    *,
    min_depth: float = 0.0,
    bins: int | None = None
) -> dict
```

**Returns:** `episodes`, `unrecovered` (0 or 1) and four `summary_stats` dicts: `depth`,
`time_to_valley`, `recovery_time` and `duration`.

- Episodes are those of `drawdown_details`: from the first period below the peak (the
  starting capital counts as a peak) to the first period back at or above it. Ruin
  (wealth at or below zero) never recovers.
- Durations count observed periods. With the peak at `p` (-1 for the starting capital),
  the first deepest point at `v` and the recovery at `e`: time to valley `v - p`,
  recovery time `e - v`, duration `e - p`.
- `depth` and `time_to_valley` cover every kept episode, the open one included;
  `recovery_time` and `duration` the recovered ones only.
- `min_depth` keeps episodes with `depth <= -min_depth` (0 keeps all; must be in
  [0, 1]). `bins` is passed to every `summary_stats` call.
- With no episodes, `episodes` and `unrecovered` are 0 and the four dicts are the empty
  summary.

---

### summary_stats

Summary of a sample of numbers.

```python
nq.summary_stats(values: pl.Series | list[float], *, bins: int | None = None) -> dict
```

Keys: `mean`, `std`, `min`, `max`, `count`, `median`, `p5`, `p95`, `pct_positive`, `skew`,
`kurtosis`, and `histogram` when `bins` is given.

- Missing values (None, NaN) are dropped first.
- `std` uses ddof=1 (0.0 below 2 values); quantiles use linear interpolation (numpy's
  default); `pct_positive` is the share strictly above 0.
- `skew` and `kurtosis` are `nq.skewness` and `nq.kurtosis`: 0.0 below 3 and 4 values and
  when all values are equal.
- With no values, `count` is 0, every other number 0.0, and `histogram` is empty.
- `distribution` computes each period's fields with this function.

---

## Utility Functions

Module: `nanuquant.core.utils`

### log_returns

Convert prices to log returns.

```python
from nanuquant.core.utils import log_returns

log_rets = log_returns(prices)
```

---

### simple_returns

Convert prices to simple percentage returns.

```python
from nanuquant.core.utils import simple_returns

pct_rets = simple_returns(prices)
```

---

### compound_returns

Convert simple returns to compound returns.

```python
from nanuquant.core.utils import compound_returns

comp_rets = compound_returns(simple_rets)
```

---

### infer_frequency

Auto-detect data frequency from dates.

```python
from nanuquant.core.utils import infer_frequency

freq = infer_frequency(dates)  # Returns "D", "W", "M", etc.
```

---

## See Also

- [Advanced Trading Metrics](advanced.md)
- [Institutional Metrics](institutional.md)
- [Mathematical Formulas](../mathematics.md)

## Seasonal adjustment, exponential volatility, and event studies

These functions are available in both NanuQuant libraries.

| Python | TypeScript | Calculation |
|---|---|---|
| `seasonally_adjusted` | `seasonallyAdjusted` | Removes the repeating seasonal component |
| `trend` | `trend` | Centered moving-average trend |
| `winsorize` | `winsorize` | Clips at the sample mean ± a multiple of the sample standard deviation |
| `exponential_volatility` | `exponentialVolatility` | Annualized sample volatility of simple price returns, in percent |
| `exponential_spread_volatility` | `exponentialSpreadVolatility` | Annualized sample volatility of consecutive spread changes, in the original spread units |
| `event_study` | `eventStudy` | Abnormal returns and their cumulative sum in observation windows around events |

```python
nq.seasonally_adjusted(monthly_sales, dates=month_dates, freq="year", method="multiplicative")
nq.trend(monthly_sales, period=12)
nq.winsorize(returns, limit=2.5)
nq.exponential_volatility(prices, beta=0.75, periods_per_year=252)
nq.exponential_spread_volatility(spreads)
nq.event_study(returns, dates, announcement_dates, benchmark=benchmark_returns, before=5, after=10)
```

- **Seasonal decomposition** uses a centered moving average with half-weighted endpoints for even periods. It requires finite data and at least two full cycles. The multiplicative model requires positive values. Both functions return null at the edges and use future observations. Supply a period of at least two observations or pass dates and a cycle frequency. Dates must be strictly increasing on the UTC calendar. Inference supports daily and weekday data (weekly cycles of 7 and 5), weekly observations (month/quarter/year cycles of 4/13/52), monthly observations (quarter/year cycles of 3/12), and quarterly observations (year cycles of 4). Daily grids use 30/91/365 for month/quarter/year cycles. Daily gaps of up to seven days between observations are forward-filled for inference. Output positions always follow the original rows.
- **Winsorization** uses the full sample and preserves order, length, and missing positions. Fewer than two observations leave values unchanged.
- **Exponential volatility** defaults to `beta=0.75` and `periods_per_year=252`. Both functions use recursive weights and a sample variance correction. Missing levels leave a gap in the changes, age the weights, and carry the last estimate. Price volatility treats non-positive prices as missing. Two valid changes are required for the first estimate, and `beta=0` leaves it undefined.
- **Event windows** count observations before and after the nearest in-range UTC date for plain date inputs (14 each by default). Ties use the earlier observation, windows clip at the data boundaries, and duplicate event days are combined. The benchmark is optional and defaults to zero expected return. The result DataFrame contains `event_date`, `matched_date`, `date`, `offset`, `abnormal_return`, and `cumulative_abnormal_return`. The cumulative sum starts at the first row of each window and becomes null for the rest of that window after any missing return.

### Event calendars

`fomc_calendar()` includes published Federal Reserve policy statements from 2006 onward. Multi-day meetings use the statement date. Historical statements without a published time use same-day alignment. [Federal Reserve historical archive](https://www.federalreserve.gov/monetarypolicy/fomc_historical_year.htm)

`earnings_calendar()` covers the Magnificent Seven from 2010 or their first public releases. Pass `AAPL`, `AMZN`, `GOOGL`, `META`, `MSFT`, `NVDA`, or `TSLA`. `GOOG` resolves to Alphabet's `GOOGL` calendar. Both calendars accept inclusive `start` and `end` bounds. Earnings history matches quarterly filings with their SEC results releases. Issuer releases supply dates where the filing time differs. For other SEC-derived rows, the acceptance time in U.S. Eastern time is used as a proxy for release timing. [SEC EDGAR Submissions API](https://www.sec.gov/search-filings/edgar-application-programming-interfaces)

```python
from datetime import date

import nanuquant as nq

fed = nq.event_study(returns, dates, nq.fomc_calendar(), before=2, after=5)
earnings = nq.event_study(
    returns,
    dates,
    nq.earnings_calendar(symbols=["AAPL", "NVDA"]),
    benchmark=benchmark_returns,
    before=2,
    after=5,
)

calendar = nq.EventCalendar((
    nq.CalendarEvent(date(2026, 11, 2), "Earnings release", symbol="AAPL", after_close=True),
))
custom = nq.event_study(returns, dates, calendar)
```

Calendar studies use daily close-to-close observations. Pass each release as a date in the market's calendar. Day zero is the first observation on or after the release day, or strictly after it for an after-close release. An event outside the observation range or without an eligible observation is skipped. Separate events on the same date keep separate windows. Passing plain dates continues to use nearest-date matching.

Supply one close-to-close return per date, in strictly increasing date order. Align the optional `benchmark` series to the same dates before calling the study. Abnormal return is the input return minus the benchmark return. `cumulative_abnormal_return` adds those differences from the first observation in each window. Set `before=0` to start the cumulative calculation at day zero. A missing input or benchmark return leaves the rest of that window’s cumulative return as null.

Calendar DataFrames also contain `event_label`, `event_symbol`, `event_after_close`, and `event_source_url`. Use an `EventCalendar` with your own records for other tickers or markets.

The bundled calendar works offline. The GitHub Actions refresh is scheduled for 11:19 UTC each day. The shared feed becomes available after the workflow lands on the default branch and publishes its first snapshot to `calendar-data`. Fetch it once per analysis and pass it to either selector to use the latest published calendar without upgrading the package.

```python
snapshot = nq.fetch_event_calendar()
latest_big_tech = nq.earnings_calendar(symbols=["AMZN", "GOOGL", "META"], snapshot=snapshot)
latest_fed = nq.fomc_calendar(snapshot=snapshot)
```

The feed tracks confirmed releases. Earnings can arrive with a delay from EDGAR and the refresh schedule. If the fetch fails, `fetch_event_calendar()` raises an error. For a repeatable backtest, use the bundled snapshot or keep the exact snapshot used for the analysis. To regenerate the bundled historical snapshot, run `python scripts/refresh_event_calendars.py --backfill --seed nanuquant/core/event_calendars.json --output nanuquant/core/event_calendars.json` and sync it into the TypeScript checkout.
