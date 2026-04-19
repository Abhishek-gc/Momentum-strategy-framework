# Momentum Strategy Framework — Design Spec
**Date:** 2026-04-19  
**Status:** Approved

---

## Overview

A modular Python framework that selects the top 20 momentum stocks from the Nifty 200 index, rebalances monthly, backtests historically from 2020, and generates live signals going forward.

---

## Project Structure

```
momentum-strategy-framework/
├── config.py                        # weights, lookbacks, top-N, paths, credentials
├── data/
│   ├── loader.py                    # loads CSV, detects last date, fetches delta from Upstox, saves back
│   ├── upstox_client.py             # thin wrapper around Upstox API
│   └── nifty200_historical_2020.csv # historical price data (2020–Jan 2026), updated incrementally
├── universe/
│   └── index_composition.py        # loads monthly Nifty 200 constituent lists
├── signals/
│   └── momentum.py                 # computes weighted momentum scores per rebalance date
├── backtest/
│   └── engine.py                   # simulates monthly rebalancing, tracks portfolio value
├── reporting/
│   ├── visualizations.py           # equity curve, drawdown, rolling Sharpe charts
│   └── excel_export.py             # writes backtest results + live signals to Excel
├── live/
│   └── signals.py                  # generates current month's top 20 + diff vs last month
├── output/                         # generated reports and exports
└── main.py                         # CLI entry point
```

---

## Data Pipeline

### Historical Data
- Source: `nifty200_historical_2020.csv` (already present at project root; will be moved to `data/` during setup)
- Schema: `date, close, symbol`
- Coverage: 2020-01-01 to 2026-01-23, ~281k rows

### Incremental Update (Upstox)
1. Load CSV → read latest date
2. If latest date < today → call Upstox Historical Data API v2 for missing date range only
3. Append new rows, deduplicate, sort by date, save back to CSV
- Authentication: OAuth2 access token via `UPSTOX_ACCESS_TOKEN` environment variable
- Rate limiting: small delay between per-symbol API calls

### Nifty 200 Index Composition
- File: `universe/nifty200_composition.csv`
- Schema: `date` (month start), `symbol`
- Source: NSE India publishes index changes on their website; user compiles this into the CSV manually or via a one-time script
- Read by framework to filter valid universe per rebalance date
- Prevents survivorship bias in backtesting

### Benchmark Data
- Nifty 200 index-level data fetched via `jugaad-data` library
- Used for buy-and-hold benchmark comparison in backtest

---

## Momentum Scoring

**Formula:**
```
score = 0.7 × return(3m) + 0.2 × return(6m) + 0.1 × return(12m)
```

- Returns: `(price_today - price_N_months_ago) / price_N_months_ago`
- Only stocks in that month's Nifty 200 composition are scored
- Top 20 selected by score; ties broken by 3-month return
- All weights and lookback periods configurable in `config.py` for backtesting experimentation

---

## Backtesting Engine

- Iterates month by month across the full date range
- Rebalance trigger: last trading day of each month
- Portfolio: equal weight across top 20 stocks
- Starting capital: ₹1,00,000
- Transaction costs: configurable (default 0.1% per side), applied on each rebalance
- Benchmark: Nifty 200 index buy-and-hold over same period via jugaad-data

**Output metrics:**
- CAGR, monthly returns, cumulative returns
- Max drawdown
- Sharpe ratio (annualised)
- Win rate (months portfolio beats benchmark)
- Monthly holdings log (which 20 stocks, entries and exits each month)

---

## Reporting

### Visualizations (PNG + interactive)
- Equity curve: portfolio vs Nifty 200
- Monthly returns heatmap (calendar view)
- Drawdown chart
- Rolling 12-month Sharpe ratio

### Excel Export (`output/backtest_YYYY-MM-DD.xlsx`)
- Sheet 1: Summary metrics (CAGR, Sharpe, max drawdown, win rate)
- Sheet 2: Monthly returns table (portfolio vs benchmark)
- Sheet 3: Monthly holdings log
- Sheet 4: Live signals (current top 20 + entries/exits vs prior month)

---

## Live Signals

**Command:** `python main.py --mode live`

1. Run incremental Upstox update to get latest prices
2. Score current Nifty 200 universe
3. Select top 20 by momentum score
4. Diff vs previous month: **Enter** (new), **Exit** (dropped), **Hold** (unchanged)
5. Print to terminal + write to Excel Sheet 4

---

## CLI Entry Points

```bash
# Run full backtest
python main.py --mode backtest --start 2020-01-01 --end 2026-01-23

# Generate live signals for current month
python main.py --mode live
```

---

## Configuration (`config.py`)

```python
MOMENTUM_WEIGHTS = {"3m": 0.7, "6m": 0.2, "12m": 0.1}
TOP_N = 20
TRANSACTION_COST = 0.001  # 0.1% per side
INITIAL_CAPITAL = 100000  # ₹1,00,000
DATA_PATH = "data/nifty200_historical_2020.csv"
COMPOSITION_PATH = "universe/nifty200_composition.csv"
OUTPUT_DIR = "output/"
```

---

## Future Scope (not in current build)
- Email alerts for live signals
- Jupyter notebook companion for weight tuning exploration
