# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- Added `strategy_replay` for strategies that react to their own equity,
  trades and past market data. Compare reruns with fixed decisions under
  delayed fills, leg-specific partial fills and higher execution costs.
- Added `strategy_fragility_report` for signed, rebalanced strategies and
  realized net returns. Test fill costs, execution delay, winning bars,
  drawdown duration and historical loss budgets across horizons.
- Added a [source-only scenario experiment](experiments/README.md) to verify
  model proposals against bounded search with the same movement limits.
- `counterexample_search` delays one return within a candidate budget to
  find longer underwater spells with unchanged daily metrics. It returns
  the search counts, winning permutation and verified replay.
- `sharpe_decision` compares annualized zero-rate Sharpe to a finite cutoff
  using exact binary64 inputs. `oos_sharpe_decisions` counts passing and
  undefined windows from their original returns.
- `reverse_stress_test(baseline, stress, horizon=10, loss_budget=0.05)`
  finds the full interval of mixture weights where expected shortfall
  reaches the budget. Set `offsets=True` to check non-overlapping windows.
- `horizon_risk(returns, horizons=[1, 5, 10, 21])` computes empirical expected
  shortfall with fractional cutoff weights and original window positions.
  Pass `horizons` to `path_sensitivity` for the same rows before and after replay.
- `path_sensitivity(returns, order)` compares the 24 daily metrics, deepest
  drawdown and longest underwater run before and after a supplied reordering.

## [0.17.0] - 2026-12-21

### Added

- Classical seasonal adjustment and trend with additive and multiplicative models,
  explicit periods, and date-based period inference.
- Sample-standard-deviation winsorization that preserves row alignment.
- Exponentially weighted, annualized sample volatility for price returns and spread changes.
- Benchmark-relative event studies with cumulative abnormal returns and observation windows.
  Calendar events retain source and issuer metadata. After-close events match the next session.
- Bundled FOMC statements from 2006 and Magnificent Seven earnings from 2010 or their first
  public releases. The nightly GitHub workflow publishes a shared snapshot that both libraries
  can fetch. The bundled snapshot works offline.

## [0.16.0] - 2026-12-19

### Removed

- **`MetricsConfig.frequency`**: nothing read it, so `MetricsConfig(frequency="W")` never changed a result. Annualization follows `periods_per_year`; set that instead. Passing `frequency` now raises `TypeError`, and positional arguments after `periods_per_year` move up one slot (`var_confidence` is now third); pass config fields by keyword. `FrequencyType`, `ANNUALIZATION_PERIODS`, `infer_frequency` and `get_annualization_factor(frequency=...)` are unchanged. `var_confidence` and `rolling_window` stay: they are the defaults for `compute_risk_metrics` / the report and for the rolling functions. The quickstart no longer shows `frequency=` in its config examples.

## [0.15.0] - 2026-12-18

### Added

- **`monte_carlo_calibration(returns, *, train, test, step=None, embargo=0, mode="rolling", n_sims=2000, method="stationary", block_length=None, seed=42)`**: are the `monte_carlo` bands honest? For each `walk_forward_windows` window it runs `monte_carlo` on the train slice with a horizon of the test length (seed `splitmix64(seed, w)` for window `w`) and places the realised test return, `prod(max(1 + r, 0)) - 1`, among the simulated finals. Returns the `windows`, per-window `realized`, `simulated_median`, `pit` (mid-rank share of finals below the realised return) and `block_lengths`, plus `coverage_50` / `coverage_90` (share of windows inside the simulated p25-p75 / p5-p95, linear quantiles), `mean_pit` and the Kolmogorov-Smirnov distance of the PIT values from Uniform(0, 1). Calibrated bands give PIT values near uniform; a `mean_pit` well below 0.5 means the simulation was too optimistic, coverage below nominal means bands too narrow. No p-value: overlapping test slices make the PIT values dependent. Missing values are dropped and windows are positions in what remains; when no window fits it raises `InsufficientDataError`.

## [0.14.0] - 2026-12-18

### Added

- **`summary_stats(values, bins=None)`**: `mean`, `std` (ddof=1, 0 below 2 values), `min`, `max`, `count`, `median`, `p5`, `p95` (linear interpolation), `pct_positive` (share strictly above 0), `skew` and `kurtosis` (the library's `skewness` and `kurtosis`; 0 below 3 / 4 values and when all values are equal) of a Series or list, missing values dropped. With `bins`, also `histogram(values, bins=bins)`. No values: count 0 and every other number 0.0. `distribution` now computes each period's stats with it; its output is unchanged, but its `bins` must now be a positive integer (`True` or a float raises `ValueError`).
- **`drawdown_distribution(returns, min_depth=0.0, bins=None)`**: `episodes`, `unrecovered`, and `summary_stats` of the drawdown episodes' `depth`, `time_to_valley` (peak to deepest point; every episode), `recovery_time` (deepest point to recovery) and `duration` (peak to recovery; both recovered episodes only). Episodes are those of `drawdown_details`, durations count observed periods, and `min_depth` keeps episodes with `depth <= -min_depth` (1e-12 slack for float rounding).
- **`drawdown_details`** has a **`time_to_valley`** column (Int64, after `length`): observed periods from the peak to the valley. The other columns are unchanged.

## [0.13.0] - 2026-12-18

### Added

- **`drawdown_stats`** has two more keys: **`time_underwater`**, the share of periods whose wealth is strictly under its running peak, and **`avg_underwater`**, the mean drawdown over all periods (periods at a peak count as 0). Both 0.0 for an empty series. `time_underwater` is not the episode durations over `n`: an episode's duration also counts periods flat at the peak.
- **`distribution`** reports, for every period, **`median`**, **`p5`**, **`p95`** (linear-interpolation quantiles, numpy's default), **`pct_positive`** (returns strictly above 0 over all periods) and **`skew`** / **`kurtosis`** (the library's `skewness` and `kurtosis`; 0 for a period whose values are all equal). The new **`bins`** option adds a **`histogram`** per period, `histogram(values, bins=bins)`; without it the output has no `histogram` key.
- **`worst_periods(returns, window, k=5)`**: the `k` worst non-overlapping windows of `window` consecutive periods, as a DataFrame of `start`, `end` (inclusive positions) and `return` (`prod(1 + r) - 1`), worst first. Windows holding a missing value are skipped and a window with a return of -100% or worse is -1. Picked greedily: worst first, the earlier window on a tie, skipping any that overlaps one already taken.

## [0.12.1] - 2026-12-18

0.12.0 was tagged but its release build failed on one test tolerance, so it was never published; 0.12.1 includes everything below.

### Fixed

- A test asserted an `mwr` root to 1e-11, tighter than the solver's own tolerance (1e-10 relative to `1 + r`); on Linux the root landed 1.2e-11 away. The assertion now checks the exact root to 1e-9. No library code changed.

## [0.12.0] - 2026-12-18 (not published)

### Added

- Returns of an account with deposits and withdrawals (`nanuquant.core.cashflow`, also at the top level):
  - **`twr(values, transfers=None)`**: time-weighted return, `prod (V_t - F_t) / V_{t-1} - 1`. A missing value is linked across (last valid value to the next, with the missing days' flows counted in that period); a missing transfer is 0; NaN when a growth factor or a value is negative.
  - **`mwr(amounts, dates)`**: money-weighted return, the annualised IRR on a 365.25-day year. Every root between -99.9999% and +1e8% is isolated (Descartes' rule for sums of exponentials, the extrema between roots located from the derivative's roots, so two close roots are not missed) and solved by safeguarded Newton-Raphson (bisection when Newton leaves the bracket); with several roots, the one nearest 10% is returned. With no sign change of the NPV, it falls back to the annualised Modified Dietz return of the flows.
  - **`modified_dietz(start_value, end_value, flows, flow_days, period_days)`**: `(EMV - BMV - sum F) / (BMV + sum w_i F_i)`, with `w_i = (period_days - flow_days_i) / period_days`. **`simple_dietz`** puts every flow at mid-period. NaN when the average capital is not positive.
  - **`annualize(total_return, days, days_per_year=365.25)`**: `expm1(log1p(R) * days_per_year / days)`; -1.0 for a total loss.
- **`levered_returns(returns, leverage, financing_rate=0.0)`**: `L r - (L - 1) f`, with a constant or time-varying leverage, and the financing rate as an annual rate or a cash proxy's returns (as `risk_free`). A levered loss of -100% or worse is ruin: -1 in that period, 0 after.
- **`churn(weights, asset_returns)`**: per-period one-way turnover against the weights drifted by the period's returns, cash leg included (`1 - sum(w)`, so going from 0% to 50% invested churns 0.5 and from 2x to 1x leverage 1.0), as a Series; the first period is 0.
- **`drawdown_correlation(returns_a, returns_b)`**: the Pearson correlation of the two drawdown series; NaN when either has no drawdown.
- Covariance and allocation (`nanuquant.institutional.allocation`):
  - **`sample_cov_matrix`**, **`shrink_cov_matrix(target="diagonal" | "constant_correlation")`** (the Ledoit-Wolf shrinkage intensity with the paper's `1/T` moments, including the constant-correlation target's full `rho` term from Appendix B of Ledoit & Wolf 2004; the matrix is scaled by `T / (T - 1)` to keep the `ddof = 1` variances) and **`ewma_cov_matrix(half_life=63)`**, the last two returning a `CovarianceResult` (matrix, correlation matrix, annualised volatilities, shrinkage intensity).
  - **`equal_weight(n)`** and **`inverse_volatility(vols)`**.

### Fixed
- `bootstrap_mean_difference` and `slice_growth_bootstrap` count a resample within 1e-12 of the p-value threshold as a tie, so a statistic that is 0 in exact arithmetic gives the same p-value whichever way it rounds.
- `monte_carlo` gives a path of constant returns a `return_to_vol` of 0 instead of dividing by summation residue (numpy's std of 252 copies of 0.1 is 1.4e-17).
- `slice_growth_bootstrap` draws its resamples in chunks, so memory no longer grows with `n_resamples * slices`.

## [0.11.0] - 2026-12-18

### Added

- **Resampling** (`nanuquant.advanced.resampling`, also at the top level). Every function is seeded: a seed (an int, reduced modulo 2^64) gives the same resample indices bit for bit on every platform and in the TypeScript port, and statistics computed from them agree to floating-point tolerance. Every p-value is `(1 + #{at least as extreme}) / (B + 1)`, so none is ever 0.
  - **`optimal_block_length(returns)`**: the Politis-White (2004) block length with the Patton-Politis-White (2009) correction, for the stationary and circular bootstraps, using the textbook sample autocovariances.
  - **`bootstrap_mean_difference(strategy, baseline)`**: a stationary-bootstrap test of the mean return difference. Returns a null-centred one-sided p-value and a percentile confidence interval.
  - **`reality_check`**, **`spa_test`**, **`romano_wolf`**: White's Reality Check, Hansen's SPA (lower, consistent and upper p-values) and Romano-Wolf stepdown adjusted p-values over many candidates, using the stationary bootstrap. SPA and Romano-Wolf studentise by a fixed full-sample long-run standard deviation; SPA floors its statistic at zero, as Hansen defines it; Romano-Wolf is fully centred and controls the family-wise error rate asymptotically.
  - **`monte_carlo(returns)`**: bootstrapped equity paths. The resampling method is `"stationary"` (default), `"circular"` or `"iid"`, with an automatic block length. Returns the final return, maximum drawdown and its duration, and return-to-volatility for each path, plus percentile bands. A return of -100% or worse is ruin and the path stays at -1. Paths are simulated in chunks: 10,000 × 1,260 paths hold a 100 MB result matrix and peak near 300 MB; 10,000 × 252 paths run in well under a second.
  - **`slice_growth_bootstrap`** and **`path_permutation_drawdown`**: diagnostics for walk-forward slices.
- Random numbers come from xoshiro128** by David Blackman and Sebastiano Vigna (2018, CC0), seeded through splitmix64 by Sebastiano Vigna (2015, public domain). Both are implemented in the library itself, so there are still no new runtime dependencies.

## [0.10.0] - 2026-12-18

### Added

- Indicators, as functions and on the `.ind` namespace. Multi-line indicators return a tuple of the input kind, named with a suffix (`close_upper`, ...):
  - **`bollinger_bands(prices, period=20, k=2.0)`**: `(middle, upper, lower)`, the SMA plus and minus `k` population standard deviations, as Bollinger defines them.
  - **`macd(prices, fast=12, slow=26, signal=9)`** and **`ppo(...)`**: `(line, signal, histogram)`. The EMAs are SMA-seeded; the PPO line is `(EMA_fast - EMA_slow) / EMA_slow * 100`; the signal is an SMA-seeded EMA of the line.
  - **`momentum_13612w(prices, dates)`** (`12 r1 + 4 r3 + 2 r6 + r12`, Keller & Keuning 2014), **`momentum_13612u(prices, dates)`** (the mean of the four) and **`sma12_momentum(prices, dates)`** (`13 P_0 / sum_{m=0..12} P_m - 1`), as fractions, or in percent with `percent=True`. `P_m` is the close on the latest date on or before `m` calendar months back (Mar 31 minus one month is Feb 28/29); null while the history is too short.
  - **`aroon(high, low, period=25)`**: `(up, down, oscillator)` over the last `period + 1` bars; on a tie the most recent bar wins.
- **`kde(returns, points=None, bandwidth="silverman")`**: Gaussian kernel density, returning `(points, density)`. Silverman's bandwidth `0.9 min(sd, IQR / 1.34) n^-0.2` (Silverman 1986) falls back to sd when the IQR is 0; a flat series has no bandwidth and gives NaN density. The default grid is 512 points from `min - 3h` to `max + 3h`, as R's `density()`.
- Out-of-sample evaluation, from `nanuquant.institutional` and the top level:
  - **`iota(is_values, oos_value, n_oos, *, method="auto", lower_is_better=False)`**: how many in-sample spreads the OOS metric sits from the in-sample median, weighted by `min(1, sqrt(n_oos / 252))`. Methods `standard` (std), `robust` (IQR / 1.35), `percentile` (normal quantile of the percentile rank) and `auto`, which needs 10 values and picks robust for skewed or fat-tailed values.
  - **`detect_distribution(values)`**, **`persistence_rating(iota)`** (`100 exp(iota / 2)` rounded half up, clamped to [1, 500]) and **`iota_confidence_interval(iota, n_oos, effective_n, z=1.96)`**.
  - **`walk_forward_windows(n, *, train, test, step=None, embargo=0, mode="rolling")`**: rolling or expanding `(train_start, train_end, test_start, test_end)` windows, end-exclusive.
  - **`purged_kfold(n, n_splits, *, embargo=0)`**: contiguous folds with `embargo` periods purged on both sides of each test block, a symmetric form of López de Prado's (2018) purge and embargo.
  - **`oos_aggregate(window_sharpes, window_returns=None, window_max_dd=None)`**: Sharpe percentiles, IQR, the median without the best window, the share of positive windows, and return and drawdown percentiles.
  - **`walk_forward_decay(train_metric, test_metric)`**: mean and median `test - train`, the share that decayed, and the slope and r² of test on train.
- **`tail_profile(returns, benchmark=None, *, quantile=0.95)`**: how much of the win rate and of the gains comes from the most extreme days, with a combined `tail_score`.
- **`fragility(win_rates, counts)`**: count-weighted coefficient of variation of win rates across a parameter grid, and **`fragility_band(score)`** to read it (and `tail_score`): robust, stable, moderate, fragile, very fragile.

### Changed

- `ema(seed="sma")` seeds the EMA with the mean of the first `period` prices instead of the first price.
- `rsi(seed="sma")` seeds Wilder's averages with the plain mean of the first `period` changes; the first value is at price `period`, the seed itself (Wilder 1978, as TA-Lib), and a window with no losses reads 100.
- The docstring examples for `skewness` and `kurtosis` now show the values the functions return.
- `histogram(range=(lo, hi))` spans the bins over a fixed range; values outside fall into the end bins. The default is unchanged.

## [0.9.1] - 2026-12-18

0.9.0 was tagged but its release build failed, so it was never published; 0.9.1 includes everything below.

### Fixed

- **`var` on a constant series returned NaN** wherever the standard deviation came out exactly 0 (any constant on Linux; some constants, such as 0.5, everywhere). It now returns the mean, the quantile of a zero-width normal. `cvar` inherited the NaN cutoff.

## [0.9.0] - 2026-12-18 (not published)

### Added

- **`newey_west_t_test(returns, *, lags=None)`**: t-statistic of the mean with a Bartlett-weighted (Newey-West) long-run variance, `long_run = gamma_0 + 2 sum_{j<=L} (1 - j/(L+1)) gamma_j`, `t = mean / sqrt(long_run / n)`, and the one-tailed `p = 1 - Phi(|t|)`. Default lag `floor(4 (n/100)^(2/9))`, clamped to `[0, n - 1]`. Returns `NeweyWestResult(t_stat, p_value, lags)`.
- **`benjamini_hochberg(p_values)`**: false-discovery-rate adjusted p-values, `min(1, min_{j>=k} p_(j) m / j)`, in input order. A missing p-value is left out of the family and returned as NaN.
- **`hhi(weights)`**, **`effective_holdings(weights)`** (`1 / hhi`) and **`turnover(new, old)`** (`0.5 sum |new - old|`), from `nanuquant.institutional` and the top level. Weights are used as given, not normalised.
- **`rolling_cagr`**, **`rolling_win_rate`** (`count(r > 0) / window`; a zero return counts as a period, not a win) and **`rolling_correlation`**, also on the `.metrics` namespace (`rolling_cagr`, `rolling_win_rate`). Rolling correlation is NaN where either series is constant over the window.
- **`linear_regression(values)`**: least-squares fit against the index `0..n-1`, returning `LinearFit(slope, intercept, r_squared)`.
- **`trend_clarity(prices, period)`** indicator: the r² of a straight-line fit to each window of prices (null for a flat window), also on the `.ind` namespace.
- Opt-in conventions; defaults are unchanged:
  - `sortino(ddof=1)` divides the downside sum of squares by `n - 1` instead of `n`.
  - `cvar(strict=True)` averages only returns strictly below the VaR cutoff, falling back to the cutoff when there are none.
  - `consecutive_wins` / `consecutive_losses(zeros="skip")`: a zero return neither extends nor breaks a streak (the default `"break"` ends it).
  - `information_ratio(annualize=True)` multiplies by `sqrt(periods_per_year)`.
  - `greeks(alpha_method="cagr")`: alpha is `CAGR(returns) - beta * CAGR(benchmark)` instead of the annualised mean form.

## [0.8.0] - 2026-12-18

### Added

- **`drawdown_stats(returns)`**: deepest, longest, average and current drawdown, their lengths in periods, and the episode count. An episode ends on the first period that sets a strictly new peak.
- **`period_stats(returns, dates)`**: expected (geometric), best, worst and average up/down month and year, monthly, quarterly and yearly win rates, and monthly skewness and kurtosis.
- **`trailing_returns(returns, dates, *, as_of=None)`**: MTD, YTD, 3M, 6M, 1Y, 3Y, 5Y and 10Y returns. 3Y and longer are annualised; a window the history does not cover is NaN; window starts are clamped to the month end.
- **`quarterly_returns`** and **`weekly_returns`** (ISO weeks), like `yearly_returns`.
- **`expected_max_sharpe(n_trials, var_sharpe)`**, exported at the top level and from `nanuquant.institutional`.
- **`serenity_index(cvar_method="empirical")`**: the pitfall's drawdown CVaR as the mean of the `floor(0.05 m) + 1` lowest drawdowns, with a leading 0 for inception (`m = n + 1`). The default stays `"parametric"`.

### Changed

- **`drawdown_details(top_n=None)` now returns every episode by default** (was the 5 deepest). Pass `top_n=5` for the old result.
- **`deflated_sharpe_ratio` requires `var_sharpe`** (was 1.0 by default, which made the result depend on an arbitrary scale).
- **The expected maximum Sharpe in the DSR uses the Bailey and López de Prado form**, `sqrt(V) * ((1 - g) Z(1 - 1/N) + g Z(1 - 1/(N e)))`. DSR values change. The private `_expected_max_sharpe` helper is removed.
- **`ulcer_performance_index` and `serenity_index` de-annualise the risk-free rate** (`rf / periods_per_year` per period), as `sharpe` does. Both gain a `periods_per_year` argument. Results with `rf = 0` are unchanged.
- **Rolling metrics read the window from `config.rolling_window`** when `rolling_period` is not given. The config default changes from 252 to 126, so default results are unchanged. A `rolling_window` you set now takes effect (nothing read it before).
- **The `.metrics` namespace reads the global config** for `periods_per_year`, `risk_free_rate`, `mar` and the rolling window instead of hard-coding 252, 0 and 126. Results change only if you changed the config.
- **The report passes the config to every metric**: `rar` uses `periods_per_year` and `serenity_index` the risk-free rate.

### Fixed

- A row with a missing date is dropped, as a missing return is, in `yearly_returns`, `monthly_returns`, `quarterly_returns`, `weekly_returns`, `period_stats` and `trailing_returns` (it used to form its own period or raise).
- Docstrings: `information_ratio` is per period, not annualised; `equity_curve` and `cumulative_returns` return the cumulative return `prod(1 + r) - 1`, not the wealth factor.
- `docs/mathematics.md` now matches the code: VaR, CVaR and Cornish-Fisher VaR (signed returns), Ulcer Index (`n - 1` denominator), Sharpe and Sortino (mean excess return, annualised by `sqrt(k)`), Omega (per-period threshold), Information Ratio (per period), alpha (no risk-free term), skewness and kurtosis (bias-corrected), Smart Sharpe (autocorrelation penalty), K-ratio (cumulative sum), Risk of Ruin, PSR and MinTRL (per-period Sharpe), and the new UPI, Serenity, drawdown-episode, trailing-return and expected-max-Sharpe formulas.

## [0.7.0] - 2026-12-18

### Added

- **`nanuquant.institutional.holdings_returns(returns_matrix, weights)`**: the returns the current holdings would have earned over the assets' history (historical simulation, constant weights). Pass it to `historical_var`, `cvar`, `volatility` or any other return metric to measure the current book rather than the strategy's past. Weights are position value / NAV, signed and not renormalised (leverage and cash count). Rows where an asset with a non-zero weight is missing are dropped; zero-weight assets never drop a row. nanuquant-ts 2.3.0 adds the same function as `holdingsReturns`.

## [0.6.1] - 2026-12-18

### Changed

- A missing (null or NaN) value in a risk-free series now takes the prior period's value, and leading gaps take the first available one, instead of dropping the period (point metrics) or nulling its windows (rolling metrics). A cash proxy that skips a day shouldn't cost you a return. A risk-free series with no values at all raises `MetricsError`.

## [0.6.0] - 2026-12-18

### Added

- **Risk-free as a per-period series.** `sharpe`, `sortino`, `omega`, `rolling_sharpe` and `rolling_sortino` (and their `.metrics` namespace forms) accept `risk_free_rate` as a `pl.Series` of a cash proxy's per-period returns (e.g. BIL or SGOV daily returns), aligned position by position with the returns, as well as the annual rate. A series of the wrong length raises `MetricsError`. The series is subtracted before missing values are handled, so a missing risk-free period is dropped by point metrics and nulls every rolling window that contains it. `treynor_ratio` and `ulcer_performance_index` stay rate-only (they apply the rate once to an annual figure); pass `excess_returns(returns, series)` with `risk_free_rate=0` instead.
- **`nanuquant.excess_returns(returns, risk_free=0.0, *, periods_per_year=None)`**: returns minus the risk-free return per period; a rate is de-annualised as `rate / periods_per_year`.
- **`nanuquant.RiskFree`** type alias (`float | pl.Series`).
- `nanuquant.stats` `sharpe`, `sortino`, `smart_sharpe`, `smart_sortino`, `adjusted_sortino` and `omega` accept `rf` as a series the way QuantStats does: annual rates by date (a pandas series is aligned on the returns' dates, gaps carried forward), each de-annualised as `(1 + rf) ** (1 / periods) - 1`. Matches QuantStats 0.0.86 at rtol 1e-9.

### Changed

- **The Sharpe ratio divides by the standard deviation of the excess returns** (point and rolling), as QuantStats does. For a float rate this equals the standard deviation of the raw returns, so float results are unchanged (to the last few ulps).

## [0.5.0] - 2026-12-18

### Added

- **`nanuquant.stats`: QuantStats-compatible API.** `import nanuquant as qs` then `qs.stats.sharpe(returns)` works on pandas Series and DataFrames (column by column) as well as Polars, numpy and lists, with QuantStats' function names, argument names and defaults (`rf`, `periods=252`, `annualize`, `smart`, `sigma`, `confidence`...). `rf` is converted to a per-period rate the QuantStats way. Series results come back on the input's index. `nanuquant.extend_pandas()` adds the functions as pandas methods. Unsupported arguments (`aggregate`, a non-default `cutoff`, `rf` where nanuquant has no risk-free adjustment) raise `NotImplementedError`. `cvar` / `conditional_value_at_risk` / `expected_shortfall` (with `method=`) and `serenity_index` follow QuantStats 0.0.86's normal expected shortfall; `confidence=95` means 0.95. Each metric in `tests/test_stats_compat.py`'s parity list matches QuantStats 0.0.86 at rtol 1e-9; `quantstats` is now a dev dependency alongside `quantstats-lumi`.
- **`nanuquant.Prices`: typed price input.** `qs.stats.sharpe(qs.Prices(close))` computes on the simple returns of any supported input (pandas keeps its dates). Nothing is auto-detected: unwrapped input that fits QuantStats' price test (none below 0, some above 1) raises `ValueError` instead of returning a wrong number; `nanuquant.Returns(...)` marks returns that legitimately fit it. README has an input matrix and a paste-in prompt for migrating a QuantStats codebase with a coding agent.

## [0.4.2] - 2026-12-18

### Added

- `benchmarks/run_benchmarks.py --ts-repo <path>` adds a nanuquant-ts (TypeScript port) column to the performance and accuracy tables; `docs/benchmarks.md` regenerated with it.

### Changed

- README: three-way performance table (NanuQuant, nanuquant-ts, QuantStats), links to nanuquant-ts, and docs links pointed at the repo's markdown (the docs site was offline).

## [0.4.1] - 2026-12-18

### Fixed

- **`entropic_var` returns the true infimum.** It searched z only in [0.01, 100], but on daily-scale returns the optimal z is about 1/volatility (around 120 at 2% volatility), so the bound clipped it and overstated EVaR by about 1.5%. It now bisects on the objective's derivative with no bounds on z. That is exact on any scale, never overflows, and returns the worst loss when `1 - confidence` is at most that loss's share of observations. The silent fallback to CVaR is gone.

## [0.4.0] - 2026-12-18

### Fixed

- **Drawdown is measured from the starting capital.** **Breaking** for series that start with a loss: the running peak starts at 1.0 instead of the first period's wealth (the QuantStats convention), so a series that has only lost since inception now shows its drawdown: two -5% days give -9.75%, where QuantStats reports -5%, and `[-10%, +5%]` gives -5.5% instead of 0. This affects `to_drawdown_series`, `max_drawdown`, `drawdown_details` and everything built on them (Calmar, recovery factor, ulcer index, ulcer performance index, serenity); from a non-negative first return the two conventions agree exactly. `drawdown_details` reports such an episode with a null `start` (the starting capital) and counts its `length` from there. Wealth at or below zero (a return below -100%) is ruin: the drawdown is -100% from then on.
- **One VaR sign convention.** `cornish_fisher_var`, `modified_var`, `historical_var`, `parametric_var` and `entropic_var` now return a signed return (a loss is negative), the same as `var`, `cvar` and QuantStats. They used to return a positive loss. **Breaking:** negate existing callers.
- **The risk-free rate is converted to a per-period rate arithmetically (`rf / periods`), not geometrically as in QuantStats.** Documented as a deliberate difference (Sharpe and Sortino with rf = 4% differ by about 1%) and pinned exactly in the parity tests.
- **Rolling metrics on a series shorter than the window return all-null output of the input's length** instead of an empty Series, so they work inside the `.metrics` expression namespace (`map_batches` needs the frame's height).
- **Rolling metrics annualize with the configured `periods_per_year` (252 by default)**, like the core metrics, so `rolling_sharpe` and `sharpe` are on the same scale. QuantStats' rolling default is 365; pass `periods_per_year=365` to reproduce it. Strict rolling parity tests were added.
- **`garch_volatility` no longer silently fakes an estimate.** Without the optional `arch` package it falls back to fixed alpha=0.10, beta=0.85; it now issues a `UserWarning`, and `GARCHResult.method` reports `"mle"` or `"variance_targeting"`. `GARCHResult` therefore has eight fields; code that unpacks it positionally into seven names must add one.
- **Portfolio and systemic functions drop incomplete rows instead of zero-filling them:** `marginal_contribution_to_risk`, `ledoit_wolf_covariance`, `portfolio_volatility`, `absorption_ratio`. Zero-filling biased covariances toward zero. They raise if fewer than two complete rows remain (`absorption_ratio`: fewer complete rows than assets).
- **Trade equity curves:**
  - with `prices`, the curve follows the price dates (trading days) of the traded symbols plus every trade entry and exit date, instead of every calendar day, and annualizes at 252, or 365 when its dates include weekends like a 7-day (crypto) feed (for both `aggregation="equity"` and `"D"`);
  - without prices, it stays on calendar days and now reports `periods_per_year=365` (it reported 252), as does a daily `aggregation="D"` series filled to every calendar day with `fill_gaps=True`;
  - price lookups use binary search instead of scanning every price for every position and day.
  - a price row without a date is ignored (it raised `TypeError`);
  - a missing close (null or NaN) values a position at the last known close; it used to fall back to the entry price for that day, booking a spurious loss and gain.
- The HTML report no longer crashes with `OverflowError` on an infinite metric (e.g. `profit_factor` with no losing period, `kelly_criterion` with no winning one); it prints `inf`.
- HTML report footer and `py.typed` still said "polars-metrics"/"polars_metrics".
- **`probabilistic_sharpe_ratio`, `deflated_sharpe_ratio` and `minimum_track_record_length` overstated significance.** The Bailey & López de Prado standard error is defined on the per-observation Sharpe ratio, but the annualized ratio was plugged in. On SPY this gave PSR = 1.0 and a minimum track record of 18 days; it is now 0.99987 and 1,677 observations (about 6.7 years). `benchmark_sr`, `target_sr` and `var_sharpe` remain **annualized** inputs and are documented as such. `minimum_track_record_length` now returns `float` (`inf` when the target can't be reached; a constant series takes its Sharpe ratio as +inf, -inf or 0 by the sign of its return instead of returning its own length), and is exported at the top level along with `newey_west_se`. Tests pin all three to an independent implementation of the papers.
- **Metrics documented as matching QuantStats now do, checked at `rtol=1e-9` on the full SPY, QQQ and BND histories** (`tests/test_quantstats_parity.py`). The previous integration tests allowed 3% error, and some only checked that the result was finite. **These change values:**
  - `win_rate`, `avg_return` and `kelly_criterion` exclude zero-return periods, like QuantStats. Pass `exclude_zeros=False` to `win_rate` or `avg_return` to count them.
  - `expected_return` is the geometric mean (it was the arithmetic mean).
  - `outlier_win_ratio` / `outlier_loss_ratio` use QuantStats' definition: a tail quantile of all returns over the mean up (down) return. `outlier_loss_ratio` now defaults to `quantile=0.01`.
  - `adjusted_sortino` is `sortino / sqrt(2)`. It was a skew/kurtosis adjustment that QuantStats does not use.
  - `cpc_index` is `profit_factor * win_rate * payoff_ratio`.
  - `serenity_index` is `(sum(r) - rf) / (ulcer_index * pitfall)`, and it takes `risk_free_rate`.
  - `smart_sharpe` / `smart_sortino` use QuantStats' full autocorrelation penalty, not a lag-1 `2*rho` approximation.
  - `risk_of_ruin` uses QuantStats' formula, computed in log space. It previously raised `OverflowError` on long losing series. Its `target_fraction` argument, which was never used, is removed.
- **Edge cases now report the mathematical limit instead of a masking value:**
  - `kelly_criterion` with no winning periods is `-inf`;
  - `omega` with no losses is `inf`;
  - `geometric_mean` / `ghpr` after a total loss are `-1`, and `NaN` for wealth below zero. All of these were `0.0`. They are computed from the mean log growth, so a long series no longer underflows to a spurious total loss (or overflows to `inf`).
- Docstrings corrected where nanuquant deliberately differs from QuantStats, with tests pinning each relationship:
  - `treynor_ratio` uses annualized return (QuantStats divides total return by beta);
  - `exposure` is exact (QuantStats rounds up to 2 decimals);
  - `cagr` and `rar` count periods (QuantStats uses calendar dates).
- **Missing data is now handled consistently, and never as a zero return.** A missing observation is a Polars `null` or a float `NaN`. Previously most metrics called `validate_returns()` and discarded its cleaned result, so nulls were still counted by `len()`, fed to numpy and scipy, and broke `win_rate`, `cagr`, `sortino`, `skewness`, `kurtosis`, `geometric_mean`, VaR and others. QuantStats, for comparison, fills missing returns with 0. Now:
  - single-series metrics drop missing observations;
  - paired metrics (`greeks`, `information_ratio`, `r_squared`, `treynor_ratio`, `benchmark_correlation`, the tail-dependence and regime correlations, `compare`) use only the rows where both series are present (`align_pair`);
  - dated outputs (`yearly_returns`, `monthly_returns`, `distribution`, `drawdown_details`) drop a missing return together with its date (`align_dates`), and reject a `dates` series of a different length. Without `dates`, each return keeps its own position: the synthetic daily dates are assigned before missing returns are dropped, and `drawdown_details` reports indices into the input series;
  - positional outputs (`to_drawdown_series`, `cumulative_returns` / `equity_curve` / `compound_returns`, rolling metrics) keep their length and are null where the input is missing. For rolling metrics, any window containing a missing value is null; a cumulative curve compounds on past the gap (a `NaN` used to turn the rest of the curve into `NaN`);
  - a series with no value at all (dtype `Null`) is all-missing rather than a `TypeError`.
- `newey_west_se` now validates its input.
- `drawdown_details` uses `to_drawdown_series`, so a total loss in the first period is reported as a -100% drawdown (it was skipped as NaN).
- `distribution()`, `monthly_returns()`, `yearly_returns()` and `drawdown_details()` return periods in a deterministic, chronological order (an unordered `group_by` made them random between calls).
- `distribution()` keys weekly buckets by ISO year, so the last days of December that fall in ISO week 1 of the next year are no longer merged into the first week of their own year (a 9-day "week").
- `parametric_var` and `cornish_fisher_var` of a zero-volatility series are the constant return itself (it was 0.0, which read as "no loss" under the signed convention).
- `probabilistic_sharpe_ratio` and `deflated_sharpe_ratio` treat a constant series as zero volatility even when rounding leaves a tiny nonzero standard deviation (they returned NaN), as `minimum_track_record_length` already did.

### Added

- **`indicators.rsi(..., seed="first_change")`** seeds Wilder smoothing from the first real change, as pandas-ta does; RSI at the first price is null. The default, `seed="zero"`, is unchanged: it counts the first price's change as zero. The two converge as the seed decays but can differ by several RSI points for about `3 * period` observations, which is most of a two-year history at RSI-200.
- **Indicators subpackage** (`nanuquant.indicators`) — price indicators as Polars expressions: `current_price`, `sma`, `ema`, `rsi` (Wilder), `cumulative_return`, `max_drawdown` (worst-in-window), `current_drawdown` (all-time or rolling peak), `std_dev_return`, `moving_average_return`. Each accepts a `pl.Series` or `pl.Expr` and returns the same kind; platform conventions (`percent=`, `annualize=`, peak window) are explicit arguments
- **`.ind` expression namespace** — `pl.col("SPY").ind.rsi(10)` alongside the existing `.metrics` namespace
- **Indicators API docs** (`docs/api/indicators.md`), including the platform-compatible settings
- Differential tests pinning every indicator to a frozen reference implementation on SPY/QQQ/BND history and synthetic inception-gap and flat-window series
- **Benchmark suite** (`benchmarks/run_benchmarks.py`) — automated performance and accuracy comparison against QuantStats
- **Benchmark documentation** (`docs/benchmarks.md`) — full timing tables and calculation audit results across synthetic and real market data
- **CONTRIBUTING.md** — development setup, coding standards, PR guidelines
- Benchmarks page added to MkDocs navigation

### Changed

- **Minimum Polars version raised to 1.21** — the indicators use the `min_samples` window argument introduced in Polars 1.21
- **README.md** — rewritten for open-source readiness with benchmark highlights, accuracy audit tables, and cleaner structure
- **docs/index.md** — added performance highlights and benchmarks section
- Updated copyright year range to 2024-2026

## [0.1.0] - 2024-01-18

### Added

- **Core Metrics Module** — 21 fundamental quantitative finance metrics
  - Returns: `cagr`, `total_return`, `avg_return`, `win_rate`, `best`, `worst`
  - Risk: `volatility`, `max_drawdown`, `var`, `cvar`
  - Performance: `sharpe`, `sortino`, `calmar`, `omega`, `gain_to_pain_ratio`, `tail_ratio`, `common_sense_ratio`, `cpc_index`, `outlier_win_ratio`, `outlier_loss_ratio`
  - Distribution: `skewness`, `kurtosis`
  - Rolling: `rolling_sharpe`, `rolling_sortino`, `rolling_volatility`, `rolling_beta`

- **Advanced Trading Metrics** — 12 trading-specific metrics
  - `sqn` — System Quality Number
  - `expectancy` — Average expected return per trade
  - `k_ratio` — Equity curve consistency
  - `profit_factor` — Gross profit / gross loss ratio
  - `payoff_ratio` — Average win / average loss
  - `exposure` — Time in market
  - `risk_of_ruin` — Probability of account depletion
  - And more

- **Institutional Robustness Metrics**
  - `probabilistic_sharpe_ratio` (PSR) — Statistical significance of Sharpe ratio
  - `deflated_sharpe_ratio` (DSR) — Multiple testing adjusted Sharpe ratio

- **Reports Module**
  - `compute_stats` — Aggregate all metrics into a dictionary
  - `generate_tearsheet` — HTML tearsheet report generation
  - Customizable metric selection and formatting

- **Configuration System**
  - Global defaults for risk-free rate, periods per year, and more
  - Context manager for temporary configuration changes

- **Full Type Hint Support**
  - PEP 561 compliant with `py.typed` marker
  - Strict mypy configuration

### Technical Details

- Native Polars implementation with zero pandas dependency in production
- Lazy evaluation support for large datasets
- Comprehensive test suite with differential tests against QuantStats
- Python 3.10+ required
