# Momentum Strategy Framework

Selects the top 20 momentum stocks from the Nifty 200, rebalances monthly, and supports historical backtesting + live signal generation.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Data Files

- `data/nifty200_historical_2020.csv` — historical prices (date, close, symbol), 2020 onward
- `universe/nifty200_composition.csv` — **user-supplied**, monthly Nifty 200 constituents (date, symbol)

## Live Data Updates (Optional)

Set your Upstox access token to pull fresh data incrementally:

```bash
export UPSTOX_ACCESS_TOKEN=<your-token>
```

## Usage

```bash
# Full backtest from 2020 to present
python main.py --mode backtest --start 2020-01-01

# Current-month signals (top 20 + enter/hold/exit vs previous month)
python main.py --mode live
```

Outputs go to `output/` as PNG charts + Excel workbook.

## Configuration

All parameters live in `config.py`:

- `MOMENTUM_WEIGHTS` — weight per lookback (default 0.7 × 3m, 0.2 × 6m, 0.1 × 12m)
- `TOP_N` — portfolio size (default 20)
- `TRANSACTION_COST` — per-side (default 0.1%)
- `INITIAL_CAPITAL` — default ₹1,00,000

## Tests

```bash
pytest -v
```
