# NanuQuant

### Institutional quantitative analytics at Polars speed.

[![PyPI](https://img.shields.io/pypi/v/nanuquant)](https://pypi.org/project/nanuquant/)
[![Documentation](https://img.shields.io/badge/docs-latest-brightgreen.svg)](docs/index.md)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![CI](https://github.com/launchstack-dev/nanuquant/actions/workflows/ci.yml/badge.svg)](https://github.com/launchstack-dev/nanuquant/actions/workflows/ci.yml)

---

> **DISCLAIMER**: NanuQuant is for **educational and research purposes only**. Nothing in this library constitutes financial advice. Past performance does not guarantee future results. See [DISCLAIMER.md](DISCLAIMER.md) for full legal notices.

---

## About the Name

In Inuktitut, the language of the Inuit people, **"nanuq"** means **polar bear**. Since NanuQuant is built entirely on [Polars](https://pola.rs/) for maximum speed and efficiency, we chose this name to honor the Inuit people while celebrating our foundation on the Polars ecosystem.

---

## Why NanuQuant?

NanuQuant is a drop-in replacement for the QuantStats `stats` API, built natively on Polars: change `import quantstats as qs` to `import nanuquant as qs` and `qs.stats.sharpe(returns)` keeps working on the same pandas Series, with the same arguments and the same numbers (pinned against QuantStats 0.0.86 at rtol 1e-9), only ~30x faster. Zero Pandas dependency in production, missing data handled as missing rather than as zero, and institutional-grade metrics that go well beyond standard libraries.

Need it outside Python? [**nanuquant-ts**](https://github.com/orloworks/nanuquant-ts) is the TypeScript port ([npm](https://www.npmjs.com/package/nanuquant-ts): `npm install nanuquant-ts`): zero dependencies, the same numbers, and it runs anywhere JavaScript does: Node 18+, Bun, Deno, browsers and Cloudflare Workers.

[**NanuQuant Blood**](https://github.com/orloworks/nanuquant-blood#install) computes 24 metrics in one `report24` call using native Blood on Linux x86-64 (Python 3.10+, glibc 2.36+). This optional package uses a pre-alpha compiler. Install [nanuquant-blood on PyPI](https://pypi.org/project/nanuquant-blood/) alongside `nanuquant` with `python -m pip install nanuquant-blood`, then use `import nanuquant_blood as nq`.

**[Strategy-aware replay](docs/api/advanced.md#strategy-aware-replay)** runs the trading
  algorithm again after execution changes. Compare its decisions with the
  original ones under the same delay, trading fees and partial fills.

**[Strategy Fragility Report](docs/api/advanced.md#strategy-fragility-report)** ·
Pass net strategy returns and fills or signed positions at each bar to
`nq.strategy_fragility_report`. Estimate how much additional execution cost
would erase a gain and replay a one-bar delay with fresh turnover and borrow.

### Performance: ~30x Median Speedup Over QuantStats

Benchmarked on 24 metrics on real market data (SPY, 8,298 observations):

| Metric | NanuQuant | nanuquant-ts | QuantStats | NanuQuant speedup | nanuquant-ts speedup |
|--------|----------:|-------------:|-----------:|------------------:|---------------------:|
| avg_return | 0.011 ms | 0.038 ms | 0.400 ms | **36x** | **11x** |
| volatility | 0.007 ms | 0.021 ms | 0.308 ms | **43x** | **15x** |
| sharpe | 0.011 ms | 0.050 ms | 0.326 ms | **31x** | **7x** |
| sortino | 0.084 ms | 0.239 ms | 0.439 ms | **5x** | **2x** |
| max_drawdown | 0.208 ms | 0.164 ms | 0.511 ms | **2.5x** | **3x** |
| kelly_criterion | 0.038 ms | 0.382 ms | 2.002 ms | **53x** | **5x** |
| gain_to_pain | 0.011 ms | 0.117 ms | 0.751 ms | **68x** | **6x** |

> Median across the 24 metrics: NanuQuant **30x** faster than QuantStats (2x to 105x), nanuquant-ts **5x** (27x on 1,000 periods). Apple M1 Pro; Python 3.11 with Polars 1.37, Node 26. Timings vary by hardware; see the [full benchmark results](docs/benchmarks.md), and `python benchmarks/run_benchmarks.py --ts-repo <path>` to include the TypeScript port.

### Calculation Accuracy: Verified Against QuantStats

Every metric that is meant to match QuantStats is checked against [quantstats-lumi](https://github.com/Lumiwealth/quantstats_lumi) at a relative tolerance of **1e-9**:

- **Data:** the full SPY (1993–2026, 8,298 days), QQQ and BND histories, plus SPY with every seventh day flat, so zero-return handling is exercised.
- **Coverage:**
  - 38 single-series metrics, from `comp` and `sharpe` to `serenity_index`, `cpc_index`, `smart_sortino` and `risk_of_ruin`;
  - alpha, beta, information ratio and R² against QQQ;
  - rolling volatility, Sharpe and Sortino.
- **Deliberate differences** (below) are pinned to their exact relationship with QuantStats rather than skipped. For example, drawdown metrics on a series that starts with a loss must equal QuantStats run with the starting capital as an explicit first point.

| Metric (SPY) | NanuQuant | QuantStats |
|--------|----------:|----------:|
| sharpe | 0.639751 | 0.639751 |
| sortino | 0.910049 | 0.910049 |
| volatility | 0.186220 | 0.186220 |
| max_drawdown | -0.551894 | -0.551894 |
| var (95%) | -0.018823 | -0.018823 |
| skewness | -0.010854 | -0.010854 |
| kurtosis | 11.8540 | 11.8540 |

**Missing data is missing, never zero.** QuantStats fills missing returns with 0, which reads a missing day as a flat day. In NanuQuant:
- a metric on a series with gaps equals the metric on the series with the gaps removed;
- a paired metric uses only the periods where both series are present;
- a positional output (drawdown series, rolling metrics) keeps its length and is null at the gap.

This is pinned by its own test suite (`tests/test_missing_data.py`).

### Beyond QuantStats

NanuQuant includes 15+ institutional-grade metrics not available in QuantStats:

- **Probabilistic Sharpe Ratio** — Is your Sharpe statistically significant, or just noise?
- **Deflated Sharpe Ratio** — Adjust for multiple strategy testing (data snooping)
- **GARCH(1,1) Volatility** — Model volatility clustering and regime changes
- **Cornish-Fisher VaR** — Skewness/kurtosis-adjusted Value at Risk
- **Ledoit-Wolf Covariance** — Shrinkage estimator for portfolio optimization
- **Absorption Ratio** — Systemic risk measurement
- **Implementation Shortfall** — Execution quality analysis

---

## Installation

```bash
pip install nanuquant
```

```bash
# With HTML report generation
pip install nanuquant[reports]

# For development/testing
pip install nanuquant[dev]

# Everything
pip install nanuquant[all]
```

---

## Coming from QuantStats

```python
import nanuquant as qs            # was: import quantstats as qs

qs.stats.sharpe(returns)          # pandas Series or DataFrame, as before
qs.stats.sortino(returns, rf=0.04, periods=252)
qs.stats.greeks(returns, benchmark)["beta"]
qs.stats.sharpe(qs.Prices(df["close"]))   # prices: typed, never guessed

qs.extend_pandas()                # returns.sharpe(), returns.max_drawdown(), ...
```

`nanuquant.stats` has QuantStats' function names, argument names and defaults for its 58 return-based metrics. `tests/test_stats_compat.py` runs each metric through both libraries and requires the same number as QuantStats 0.0.86 at rtol 1e-9; the remaining gaps are the [known differences](#known-differences-from-quantstats). Not covered: `qs.plots`, `qs.reports` (see `nanuquant.generate_html_report`), `aggregate=` resampling and benchmark tickers; an argument nanuquant does not implement raises `NotImplementedError` rather than being ignored.

### Inputs: returns or prices

QuantStats guesses whether a series is prices (no value below 0 and some above 1) and converts it silently. NanuQuant asks you to say so: wrap prices in `qs.Prices(...)`. Unwrapped input is read as returns. If it fits QuantStats' price test it raises `ValueError` instead of giving a wrong number; wrap it in `qs.Returns(...)` if it really is returns (no loss and a gain above 100%).

| Input | Returns (decimal, 0.01 = 1%) | Prices (close, NAV, equity curve) |
|-------|------------------------------|-----------------------------------|
| pandas Series | `qs.stats.sharpe(r)` | `qs.stats.sharpe(qs.Prices(px))` |
| pandas DataFrame | `qs.stats.sharpe(df)`: one value per column | `qs.stats.sharpe(qs.Prices(df))` |
| Polars Series | `qs.stats.sharpe(r)`, or core `nq.sharpe(r)` | `qs.stats.sharpe(qs.Prices(px))` |
| numpy array, list | `qs.stats.sharpe(r)` | `qs.stats.sharpe(qs.Prices(px))` |
| benchmark (`greeks`, `information_ratio`, `r_squared`, `treynor_ratio`) | `qs.stats.greeks(r, bench)` | `qs.stats.greeks(qs.Prices(px), qs.Prices(bench_px))` |

Prices become simple returns `p[t] / p[t-1] - 1`; the first row has no return and is dropped (pandas keeps the dates), so drawdown metrics on prices can differ slightly from QuantStats, which keeps that first date. `qs.Prices(px).returns()` gives you the returns themselves. The price test is a safety net, not detection: a NAV that starts at 1.0 and never rises above it, or a series with negative values, passes as returns, so mark prices where they enter. The core API (`nq.sharpe` and the rest) always takes a Polars Series of returns.

### Migrating with an agent

Paste this into your coding agent to move a QuantStats codebase over:

```text
Migrate this codebase from QuantStats to nanuquant (pip install nanuquant).

1. Replace `import quantstats as qs` (or quantstats_lumi) with `import nanuquant as qs`.
   qs.stats.* keeps QuantStats' names, arguments and defaults, and accepts pandas
   Series/DataFrames, Polars, numpy and lists.
2. Find every place prices (closes, NAV, equity curves) reach qs.stats. QuantStats
   converted them silently; nanuquant needs them wrapped: qs.stats.sharpe(qs.Prices(px)).
   Returns stay unwrapped. Find prices by where the data comes from (closes, NAV, equity),
   not by running the code: typical closes passed unwrapped raise ValueError, but a NAV
   that starts at 1.0 and stays below it, or integer prices in a Polars Series, do not.
3. quantstats_lumi defaults to periods=365; nanuquant (like the original QuantStats)
   defaults to 252. If the code relied on lumi's default, pass periods=365 explicitly.
4. qs.plots and qs.reports are not provided. Replace qs.reports.html(...) with
   nanuquant.generate_html_report(polars_returns, benchmark) and write the returned string
   to a file; drop or reimplement plots.
5. An argument nanuquant does not implement (aggregate=, a non-default cutoff, rf= on a
   metric that ignores it) raises NotImplementedError. Remove the argument or compute
   that piece another way; do not catch the error.
6. Do not move to the core API (nq.sharpe(pl.Series), keyword-only risk_free_rate= and
   periods_per_year=, greeks returning (alpha, beta)) unless asked: its rf convention is
   rf / periods rather than QuantStats' (1 + rf) ** (1 / periods) - 1.
7. Run the test suite. Expected number changes: exposure (not rounded up), treynor_ratio
   (annualized), drawdown metrics on series with missing values, paired metrics when the
   benchmark's dates differ, and, coming from quantstats_lumi, cvar (QuantStats 0.0.86's
   normal expected shortfall). See "Known Differences from QuantStats" in the nanuquant
   README.
```

New code can use the Polars-native API below directly.

---

## Quick Start

```python
import polars as pl
import nanuquant as nq

# Create or load return data
returns = pl.Series("returns", [0.01, -0.02, 0.03, 0.01, -0.01, 0.02])

# Core metrics
print(f"Sharpe:       {nq.sharpe(returns):.4f}")
print(f"Sortino:      {nq.sortino(returns):.4f}")
print(f"Max Drawdown: {nq.max_drawdown(returns):.4%}")
print(f"Volatility:   {nq.volatility(returns):.4%}")
print(f"Win Rate:     {nq.win_rate(returns):.2%}")

# Risk-free: an annual rate, or a cash proxy's per-period returns (e.g. BIL daily)
bil = pl.Series("bil", [0.0002, 0.0002, 0.0001, 0.0002, 0.0002, 0.0001])
print(f"Sharpe vs 4%: {nq.sharpe(returns, risk_free_rate=0.04):.4f}")
print(f"Sharpe vs BIL: {nq.sharpe(returns, risk_free_rate=bil):.4f}")
```

### Earnings and FOMC Event Studies

Compare close-to-close returns around a release with a same-date benchmark. The bundled calendars include FOMC statements from 2006 and Magnificent Seven earnings from 2010 or each issuer’s first public release.

```python
from datetime import date

import nanuquant as nq
import polars as pl

# Synthetic returns for the sessions around Microsoft's January 2026 release.
dates = pl.Series([date(2026, 1, day) for day in (27, 28, 29)])
returns = pl.Series([0.002, -0.004, 0.01])
benchmark = pl.Series([0.001, -0.002, 0.004])

rows = nq.event_study(
    returns, dates, nq.earnings_calendar(symbols="MSFT"),
    benchmark=benchmark, before=1, after=0,
)
# The Jan 28 after-close release matches the Jan 29 observation at offset 0.
```

Use `nq.fomc_calendar()` for policy statements. The bundled snapshot works offline. Once the nightly feed is published, `nq.fetch_event_calendar()` loads the shared snapshot for both libraries. [Event calendar API](docs/api/core.md#event-calendars)

### Polars Namespace Integration

```python
import polars as pl
import nanuquant as nq  # Registers .metrics namespace

df = pl.DataFrame({"returns": [0.01, -0.02, 0.015, -0.01, 0.02] * 50})

# Compute multiple metrics in one pass
metrics = df.select([
    pl.col("returns").metrics.sharpe().alias("sharpe"),
    pl.col("returns").metrics.sortino().alias("sortino"),
    pl.col("returns").metrics.max_drawdown().alias("max_dd"),
])

# Rolling metrics
df_rolling = df.with_columns([
    pl.col("returns").metrics.rolling_volatility().alias("rolling_vol"),
    pl.col("returns").metrics.rolling_sharpe().alias("rolling_sharpe"),
])
```

### Institutional Analysis

```python
from nanuquant import institutional

# Is your Sharpe ratio statistically significant?
psr = institutional.probabilistic_sharpe_ratio(returns, benchmark_sr=0.0)
print(f"Probability Sharpe > 0: {psr.psr:.2%}")

# Adjust for multiple strategy testing
# var_sharpe: variance of the 100 trials' annualized Sharpe ratios
dsr = institutional.deflated_sharpe_ratio(returns, n_trials=100, var_sharpe=0.25)
print(f"Deflated Sharpe p-value: {dsr:.4f}")

# Detect volatility clustering
arch = institutional.arch_effect_test(returns)
if arch.has_arch_effects:
    garch = institutional.garch_volatility(returns)
    print(f"GARCH persistence: {garch.persistence:.4f}")
```

---

## Available Metrics (60+)

### Core

| Category | Metrics |
|----------|---------|
| **Returns** | `comp`, `cagr`, `avg_return`, `avg_win`, `avg_loss`, `best`, `worst`, `win_rate`, `payoff_ratio`, `profit_factor`, `consecutive_wins`, `consecutive_losses` |
| **Risk** | `volatility`, `var`, `cvar`, `max_drawdown`, `to_drawdown_series`, `drawdown_details`, `drawdown_stats`, `drawdown_distribution`, `ulcer_index`, `downside_deviation` |
| **Performance** | `sharpe`, `sortino`, `calmar`, `omega`, `gain_to_pain_ratio`, `ulcer_performance_index`, `kelly_criterion`, `tail_ratio`, `common_sense_ratio`, `risk_return_ratio`, `recovery_factor`, `greeks`, `information_ratio`, `r_squared`, `treynor_ratio`, `benchmark_correlation` |
| **Distribution** | `skewness`, `kurtosis`, `jarque_bera`, `shapiro_wilk`, `outlier_win_ratio`, `outlier_loss_ratio`, `expected_return`, `geometric_mean`, `summary_stats` |
| **Rolling** | `rolling_volatility`, `rolling_sharpe`, `rolling_sortino`, `rolling_beta`, `rolling_greeks` |
| **Periods** | `monthly_returns`, `quarterly_returns`, `weekly_returns`, `yearly_returns`, `period_stats`, `trailing_returns` (MTD, YTD, 3M to 10Y) |
| **Event studies** | `event_study`, `fomc_calendar`, `earnings_calendar` |

### Advanced Trading

`exposure`, `ghpr`, `rar`, `cpc_index`, `serenity_index`, `risk_of_ruin`, `adjusted_sortino`, `smart_sharpe`, `smart_sortino`, `sqn`, `expectancy`, `k_ratio`

### Institutional

`probabilistic_sharpe_ratio`, `deflated_sharpe_ratio`, `expected_max_sharpe`, `minimum_track_record_length`, `arch_effect_test`, `garch_volatility`, `cornish_fisher_var`, `modified_var`, `entropic_var`, `marginal_contribution_to_risk`, `ledoit_wolf_covariance`, `absorption_ratio`, `lower_tail_dependence`, `implementation_shortfall`, `market_impact_estimate`

### Indicators

`nanuquant.indicators`: price indicators as Polars expressions. Each one takes a `pl.Series` or a `pl.Expr` (any number of columns, lazily), and there is a `.ind` namespace:
- `current_price`, `sma`, `ema`, `rsi`;
- `cumulative_return`, `max_drawdown`, `current_drawdown`;
- `std_dev_return`, `moving_average_return`.

Platform conventions are explicit arguments (`percent=`, `annualize=`, `rsi(seed=)`), so a strategy engine can pin a platform's.

---

## Known Differences from QuantStats

NanuQuant intentionally differs from QuantStats where we believe the alternative is more correct or more general. Each difference is pinned in `tests/test_quantstats_parity.py` by its exact relationship to QuantStats:

| Aspect | NanuQuant | QuantStats |
|--------|-----------|------------|
| **Missing data** | Null/NaN dropped (pairwise for two series; positional outputs are null at the gap) | quantstats-lumi fills with 0, so a missing day reads as a flat one. QuantStats 0.0.86 keeps NaN; its drawdown metrics differ at the gap |
| **Drawdown** (and Calmar, recovery factor, ulcer index/UPI, serenity) | Measured from the starting capital | quantstats-lumi: peak starts at the first period's wealth, so a series that has only lost since inception shows no drawdown (identical once the first return is non-negative). QuantStats 0.0.86 matches NanuQuant |
| **CAGR, Calmar, RAR** | Years = periods / `periods_per_year` | quantstats-lumi: years from the date index (within 0.3% on daily data). QuantStats 0.0.86 matches NanuQuant |
| **Treynor ratio** | CAGR / beta | Total multi-year return / beta |
| **Price input** | Typed: `qs.Prices(px)`; unwrapped prices raise `ValueError` | Guessed from the values and converted silently |
| **Benchmark alignment** (`nanuquant.stats`) | Benchmark aligned to the returns' dates; rows missing on either side are dropped | When the dates differ, the benchmark is back-filled onto the returns' dates, so its returns compound across the gap |
| **CVaR** | Core `nq.cvar`: mean of returns below the parametric VaR (quantstats-lumi's estimator). `qs.stats.cvar`: QuantStats 0.0.86's normal expected shortfall, with `method="historical"` | 0.0.86: normal expected shortfall; lumi: as core |
| **Exposure** | Exact share of non-zero periods | Rounded up to a whole percent |
| **Risk-free rate** | Per period = `rf / periods`; a series `risk_free_rate` is a cash proxy's per-period returns (BIL, SGOV), subtracted as is | `(1 + rf)^(1/periods) - 1`; about 1% apart on Sharpe at rf = 4%. A series `rf` is annual rates by date (`qs.stats` follows QuantStats here) |
| **Rolling metrics** | Annualize with `periods_per_year` (252), like the core metrics | quantstats-lumi defaults to 365; pass `periods_per_year=365` to reproduce. QuantStats 0.0.86 uses 252 |
| **Omega** | QuantStats' formula; +inf with no losses | quantstats-lumi's `omega` fails on a Series |
| **Kelly criterion** | -inf with no winning periods, 0 with no non-zero periods | NaN |

---

## Documentation

| Document | Description |
|----------|-------------|
| [Installation](docs/installation.md) | Setup and configuration |
| [Quick Start](docs/quickstart.md) | Get started in minutes |
| [Core API](docs/api/core.md) | Returns, risk, performance metrics |
| [Advanced API](docs/api/advanced.md) | Trading system metrics |
| [Institutional API](docs/api/institutional.md) | PSR, DSR, GARCH, VaR extensions |
| [Indicators API](docs/api/indicators.md) | Price indicators as Polars expressions |
| [Benchmarks](docs/benchmarks.md) | Performance and accuracy vs QuantStats |
| [Mathematics](docs/mathematics.md) | Formulas and theory |
| [Testing](docs/testing.md) | Validation methodology |
| [nanuquant-ts](https://github.com/orloworks/nanuquant-ts) ([npm](https://www.npmjs.com/package/nanuquant-ts)) | TypeScript port for Node, Bun, Deno, browsers and Cloudflare Workers |

---

## Development

```bash
git clone https://github.com/launchstack-dev/nanuquant.git
cd nanuquant
pip install -e ".[dev]"

# Run tests
pytest

# Type check
mypy nanuquant

# Lint
ruff check nanuquant

# Run benchmarks
python benchmarks/run_benchmarks.py
```

See [CONTRIBUTING.md](CONTRIBUTING.md) for detailed guidelines.

---

## Important Notices

NanuQuant is designed for **educational purposes** and **research**. It is NOT designed for automated trading without human oversight, as the sole basis for investment decisions, or for regulatory compliance calculations. Past performance does not predict future results. Always consult a qualified financial professional. See [DISCLAIMER.md](DISCLAIMER.md).

---

## Acknowledgments

NanuQuant owes a debt of gratitude to [QuantStats](https://github.com/ranaroussi/quantstats) by Ran Aroussi, which pioneered accessible quantitative analytics in Python. NanuQuant's API design, metric definitions, and differential test suite are all built on the foundation QuantStats established. Our benchmarks run against [quantstats-lumi](https://github.com/Lumiwealth/quantstats_lumi), the actively maintained community fork by Lumiwealth. We benchmark against these libraries not as criticism, but as respect — you can't improve on something you don't deeply understand.

---

## License

MIT License. See [LICENSE](LICENSE).
