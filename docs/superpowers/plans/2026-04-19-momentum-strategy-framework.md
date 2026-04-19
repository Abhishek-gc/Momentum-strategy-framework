# Momentum Strategy Framework Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a modular Python framework that selects top 20 momentum stocks from Nifty 200, rebalances monthly, runs historical backtests from 2020, and generates live signals.

**Architecture:** Modular pipeline with separate concerns — data loading (CSV + Upstox incremental), universe filtering (monthly Nifty 200 composition), momentum scoring (weighted 3m/6m/12m returns), backtesting engine, reporting (charts + Excel), and live signal generation. All parameters configurable via `config.py`.

**Tech Stack:** Python 3.10+, pandas, numpy, requests (Upstox API v2), jugaad-data (Nifty 200 benchmark), matplotlib, seaborn, openpyxl, pytest.

---

## File Structure

```
momentum-strategy-framework/
├── config.py
├── requirements.txt
├── main.py
├── data/
│   ├── __init__.py
│   ├── loader.py
│   ├── upstox_client.py
│   └── nifty200_historical_2020.csv   (moved from root)
├── universe/
│   ├── __init__.py
│   ├── index_composition.py
│   └── nifty200_composition.csv        (user-supplied)
├── signals/
│   ├── __init__.py
│   └── momentum.py
├── backtest/
│   ├── __init__.py
│   ├── engine.py
│   └── benchmark.py
├── reporting/
│   ├── __init__.py
│   ├── visualizations.py
│   └── excel_export.py
├── live/
│   ├── __init__.py
│   └── signals.py
├── output/                             (created at runtime)
└── tests/
    ├── __init__.py
    ├── test_loader.py
    ├── test_composition.py
    ├── test_momentum.py
    ├── test_engine.py
    └── test_live.py
```

---

## Task 1: Project Scaffold

**Files:**
- Create: `requirements.txt`
- Create: `config.py`
- Create: `data/__init__.py`, `universe/__init__.py`, `signals/__init__.py`, `backtest/__init__.py`, `reporting/__init__.py`, `live/__init__.py`, `tests/__init__.py`
- Move: `nifty200_historical_2020.csv` → `data/nifty200_historical_2020.csv`
- Create: `.gitignore`

- [ ] **Step 1: Create `requirements.txt`**

```
pandas>=2.0.0
numpy>=1.24.0
requests>=2.31.0
jugaad-data>=0.26
matplotlib>=3.7.0
seaborn>=0.12.0
openpyxl>=3.1.0
pytest>=7.4.0
python-dateutil>=2.8.2
```

- [ ] **Step 2: Create `config.py`**

```python
"""Central configuration for the Momentum Strategy Framework."""
import os
from pathlib import Path

# Project paths
PROJECT_ROOT = Path(__file__).parent
DATA_PATH = PROJECT_ROOT / "data" / "nifty200_historical_2020.csv"
COMPOSITION_PATH = PROJECT_ROOT / "universe" / "nifty200_composition.csv"
OUTPUT_DIR = PROJECT_ROOT / "output"

# Momentum scoring
MOMENTUM_WEIGHTS = {"3m": 0.7, "6m": 0.2, "12m": 0.1}
LOOKBACK_MONTHS = {"3m": 3, "6m": 6, "12m": 12}

# Portfolio
TOP_N = 20
INITIAL_CAPITAL = 100_000  # ₹1,00,000
TRANSACTION_COST = 0.001   # 0.1% per side
RISK_FREE_RATE_ANNUAL = 0.06  # 6% for Sharpe ratio

# Upstox API
UPSTOX_ACCESS_TOKEN = os.environ.get("UPSTOX_ACCESS_TOKEN", "")
UPSTOX_BASE_URL = "https://api.upstox.com/v2"
UPSTOX_INSTRUMENTS_URL = "https://assets.upstox.com/market-quote/instruments/exchange/NSE.csv.gz"
UPSTOX_RATE_LIMIT_DELAY = 0.25  # seconds between per-symbol calls
```

- [ ] **Step 3: Create all `__init__.py` files (empty)**

```bash
touch data/__init__.py universe/__init__.py signals/__init__.py backtest/__init__.py reporting/__init__.py live/__init__.py tests/__init__.py
```

- [ ] **Step 4: Move historical CSV into `data/`**

```bash
mkdir -p data
mv nifty200_historical_2020.csv data/nifty200_historical_2020.csv
```

- [ ] **Step 5: Create `.gitignore`**

```
__pycache__/
*.pyc
.pytest_cache/
output/
.env
*.xlsx
.venv/
venv/
.DS_Store
```

- [ ] **Step 6: Create and populate a Python virtual environment**

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```
Expected: all packages install without error.

- [ ] **Step 7: Commit**

```bash
git init
git add .
git commit -m "chore: project scaffold with config, requirements, directory structure"
```

---

## Task 2: Data Loader — CSV Core

**Files:**
- Create: `data/loader.py`
- Create: `tests/test_loader.py`

- [ ] **Step 1: Write failing tests for CSV loader**

Create `tests/test_loader.py`:

```python
"""Tests for data.loader module."""
import pandas as pd
import pytest
from pathlib import Path

from data.loader import load_prices, last_date_in_csv, save_prices


@pytest.fixture
def sample_csv(tmp_path):
    path = tmp_path / "prices.csv"
    df = pd.DataFrame({
        "date": ["2020-01-01", "2020-01-02", "2020-01-01"],
        "close": [100.0, 101.0, 200.0],
        "symbol": ["RELIANCE", "RELIANCE", "TCS"],
    })
    df.to_csv(path, index=False)
    return path


def test_load_prices_returns_dataframe_with_parsed_dates(sample_csv):
    df = load_prices(sample_csv)
    assert isinstance(df, pd.DataFrame)
    assert set(df.columns) == {"date", "close", "symbol"}
    assert df["date"].dtype == "datetime64[ns]"
    assert len(df) == 3


def test_last_date_in_csv_returns_max_date(sample_csv):
    last = last_date_in_csv(sample_csv)
    assert last == pd.Timestamp("2020-01-02")


def test_save_prices_deduplicates_and_sorts(tmp_path):
    path = tmp_path / "out.csv"
    df = pd.DataFrame({
        "date": pd.to_datetime(["2020-01-02", "2020-01-01", "2020-01-01"]),
        "close": [101.0, 100.0, 100.0],
        "symbol": ["RELIANCE", "RELIANCE", "RELIANCE"],
    })
    save_prices(df, path)
    reloaded = pd.read_csv(path, parse_dates=["date"])
    assert len(reloaded) == 2  # duplicate dropped
    assert reloaded["date"].is_monotonic_increasing
```

- [ ] **Step 2: Run tests, verify they fail**

Run: `pytest tests/test_loader.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'data.loader'`

- [ ] **Step 3: Implement `data/loader.py`**

```python
"""CSV-based price data loader with incremental update support."""
from pathlib import Path
from typing import Union

import pandas as pd


def load_prices(path: Union[str, Path]) -> pd.DataFrame:
    """Load prices CSV with columns [date, close, symbol]."""
    df = pd.read_csv(path, parse_dates=["date"])
    df = df[["date", "close", "symbol"]]
    return df


def last_date_in_csv(path: Union[str, Path]) -> pd.Timestamp:
    """Return the latest date present in the prices CSV."""
    df = load_prices(path)
    return df["date"].max()


def save_prices(df: pd.DataFrame, path: Union[str, Path]) -> None:
    """Save prices, deduplicating on (date, symbol) and sorting by date."""
    df = df.drop_duplicates(subset=["date", "symbol"])
    df = df.sort_values(["date", "symbol"]).reset_index(drop=True)
    df.to_csv(path, index=False)
```

- [ ] **Step 4: Run tests, verify they pass**

Run: `pytest tests/test_loader.py -v`
Expected: 3 passed

- [ ] **Step 5: Commit**

```bash
git add data/loader.py tests/test_loader.py
git commit -m "feat(data): CSV loader with parse/save/last-date helpers"
```

---

## Task 3: Upstox Client

**Files:**
- Create: `data/upstox_client.py`
- Create: `tests/test_upstox_client.py`

- [ ] **Step 1: Write failing tests for Upstox client**

Create `tests/test_upstox_client.py`:

```python
"""Tests for data.upstox_client module."""
from unittest.mock import patch, MagicMock

import pandas as pd
import pytest

from data.upstox_client import (
    UpstoxClient,
    parse_candle_response,
)


def test_parse_candle_response_returns_dataframe():
    # Upstox v2 candle response format: [[timestamp, open, high, low, close, volume, oi], ...]
    response = {
        "status": "success",
        "data": {
            "candles": [
                ["2026-01-23T00:00:00+05:30", 2500.0, 2550.0, 2490.0, 2530.0, 1000000, 0],
                ["2026-01-22T00:00:00+05:30", 2480.0, 2510.0, 2475.0, 2500.0, 900000, 0],
            ]
        }
    }
    df = parse_candle_response(response, symbol="RELIANCE")
    assert list(df.columns) == ["date", "close", "symbol"]
    assert len(df) == 2
    assert df["symbol"].unique().tolist() == ["RELIANCE"]
    # Dates should be sorted ascending
    assert df["date"].is_monotonic_increasing


def test_upstox_client_fetch_candles_calls_correct_url():
    client = UpstoxClient(access_token="dummy-token")
    mock_response = MagicMock()
    mock_response.json.return_value = {
        "status": "success",
        "data": {"candles": []}
    }
    mock_response.raise_for_status = MagicMock()

    with patch("data.upstox_client.requests.get", return_value=mock_response) as mock_get:
        client.fetch_candles(
            instrument_key="NSE_EQ|INE002A01018",
            from_date="2026-01-01",
            to_date="2026-01-23",
        )
        called_url = mock_get.call_args[0][0]
        assert "NSE_EQ%7CINE002A01018" in called_url or "NSE_EQ|INE002A01018" in called_url
        assert "2026-01-23" in called_url
        assert "2026-01-01" in called_url


def test_upstox_client_auth_header():
    client = UpstoxClient(access_token="my-token")
    headers = client._headers()
    assert headers["Authorization"] == "Bearer my-token"
    assert headers["Accept"] == "application/json"
```

- [ ] **Step 2: Run tests, verify they fail**

Run: `pytest tests/test_upstox_client.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'data.upstox_client'`

- [ ] **Step 3: Implement `data/upstox_client.py`**

```python
"""Thin wrapper around Upstox Historical Data API v2."""
from typing import Dict, List, Optional
from urllib.parse import quote

import pandas as pd
import requests

from config import UPSTOX_BASE_URL, UPSTOX_INSTRUMENTS_URL


def parse_candle_response(response: dict, symbol: str) -> pd.DataFrame:
    """Convert Upstox candle JSON into a [date, close, symbol] DataFrame."""
    candles = response.get("data", {}).get("candles", [])
    if not candles:
        return pd.DataFrame(columns=["date", "close", "symbol"])

    rows = []
    for candle in candles:
        # Upstox v2: [timestamp, open, high, low, close, volume, oi]
        timestamp = pd.to_datetime(candle[0]).normalize().tz_localize(None)
        close = float(candle[4])
        rows.append({"date": timestamp, "close": close, "symbol": symbol})

    df = pd.DataFrame(rows)
    df = df.sort_values("date").reset_index(drop=True)
    return df


class UpstoxClient:
    """Minimal Upstox v2 client for historical candle data and instrument lookup."""

    def __init__(self, access_token: str):
        if not access_token:
            raise ValueError(
                "Upstox access token required. "
                "Set UPSTOX_ACCESS_TOKEN environment variable."
            )
        self.access_token = access_token

    def _headers(self) -> Dict[str, str]:
        return {
            "Authorization": f"Bearer {self.access_token}",
            "Accept": "application/json",
        }

    def fetch_candles(
        self,
        instrument_key: str,
        from_date: str,
        to_date: str,
        unit: str = "day",
    ) -> dict:
        """Fetch historical candles between from_date and to_date (YYYY-MM-DD)."""
        encoded_key = quote(instrument_key, safe="")
        url = (
            f"{UPSTOX_BASE_URL}/historical-candle/"
            f"{encoded_key}/{unit}/{to_date}/{from_date}"
        )
        response = requests.get(url, headers=self._headers(), timeout=30)
        response.raise_for_status()
        return response.json()

    def fetch_candles_df(
        self,
        symbol: str,
        instrument_key: str,
        from_date: str,
        to_date: str,
    ) -> pd.DataFrame:
        """Fetch candles and return as [date, close, symbol] DataFrame."""
        response = self.fetch_candles(instrument_key, from_date, to_date)
        return parse_candle_response(response, symbol)


def download_instrument_map() -> pd.DataFrame:
    """Download Upstox NSE instrument list; return symbol → instrument_key mapping.

    Returns a DataFrame with columns [tradingsymbol, instrument_key].
    """
    df = pd.read_csv(UPSTOX_INSTRUMENTS_URL, compression="gzip")
    # Keep equity instruments only
    df = df[df["segment"] == "NSE_EQ"]
    df = df[["tradingsymbol", "instrument_key"]].drop_duplicates()
    return df.reset_index(drop=True)
```

- [ ] **Step 4: Run tests, verify they pass**

Run: `pytest tests/test_upstox_client.py -v`
Expected: 3 passed

- [ ] **Step 5: Commit**

```bash
git add data/upstox_client.py tests/test_upstox_client.py
git commit -m "feat(data): Upstox v2 API client with candle parsing"
```

---

## Task 4: Incremental Data Update Pipeline

**Files:**
- Modify: `data/loader.py` (add `update_prices` function)
- Modify: `tests/test_loader.py` (add update tests)

- [ ] **Step 1: Add failing tests for incremental update**

Append to `tests/test_loader.py`:

```python
from unittest.mock import patch, MagicMock
from datetime import datetime
from data.loader import update_prices


def test_update_prices_no_op_when_csv_is_current(tmp_path):
    """If CSV is already up to date, no Upstox calls are made."""
    csv_path = tmp_path / "prices.csv"
    today = pd.Timestamp.today().normalize()
    df = pd.DataFrame({
        "date": [today],
        "close": [100.0],
        "symbol": ["RELIANCE"],
    })
    df.to_csv(csv_path, index=False)

    mock_client = MagicMock()
    instrument_map = pd.DataFrame({
        "tradingsymbol": ["RELIANCE"],
        "instrument_key": ["NSE_EQ|INE002A01018"],
    })

    update_prices(csv_path, mock_client, instrument_map)

    mock_client.fetch_candles_df.assert_not_called()


def test_update_prices_fetches_delta_and_appends(tmp_path):
    """Fetches only data after the last CSV date, merges into CSV."""
    csv_path = tmp_path / "prices.csv"
    existing = pd.DataFrame({
        "date": pd.to_datetime(["2026-01-20", "2026-01-21"]),
        "close": [100.0, 101.0],
        "symbol": ["RELIANCE", "RELIANCE"],
    })
    existing.to_csv(csv_path, index=False)

    mock_client = MagicMock()
    mock_client.fetch_candles_df.return_value = pd.DataFrame({
        "date": pd.to_datetime(["2026-01-22", "2026-01-23"]),
        "close": [102.0, 103.0],
        "symbol": ["RELIANCE", "RELIANCE"],
    })

    instrument_map = pd.DataFrame({
        "tradingsymbol": ["RELIANCE"],
        "instrument_key": ["NSE_EQ|INE002A01018"],
    })

    update_prices(csv_path, mock_client, instrument_map, end_date="2026-01-23")

    reloaded = pd.read_csv(csv_path, parse_dates=["date"])
    assert len(reloaded) == 4
    assert reloaded["date"].max() == pd.Timestamp("2026-01-23")
    mock_client.fetch_candles_df.assert_called_once()
```

- [ ] **Step 2: Run new tests, verify they fail**

Run: `pytest tests/test_loader.py -v`
Expected: 2 NEW failures with `ImportError: cannot import name 'update_prices'`

- [ ] **Step 3: Implement `update_prices` in `data/loader.py`**

Append to `data/loader.py`:

```python
import time
from datetime import datetime, timedelta
from typing import Optional

from config import UPSTOX_RATE_LIMIT_DELAY


def update_prices(
    csv_path: Union[str, Path],
    upstox_client,
    instrument_map: pd.DataFrame,
    end_date: Optional[str] = None,
) -> pd.DataFrame:
    """Fetch missing daily data from Upstox and merge into the CSV.

    For each symbol present in the CSV, fetch candles from (last_date + 1 day)
    to end_date (default: today). Append new rows, deduplicate, save, return.
    """
    existing = load_prices(csv_path)
    last_date = existing["date"].max()

    if end_date is None:
        end_date_ts = pd.Timestamp.today().normalize()
    else:
        end_date_ts = pd.Timestamp(end_date).normalize()

    if last_date >= end_date_ts:
        return existing

    from_date = (last_date + timedelta(days=1)).strftime("%Y-%m-%d")
    to_date = end_date_ts.strftime("%Y-%m-%d")

    symbols = sorted(existing["symbol"].unique())
    key_lookup = dict(
        zip(instrument_map["tradingsymbol"], instrument_map["instrument_key"])
    )

    new_frames = []
    for symbol in symbols:
        instrument_key = key_lookup.get(symbol)
        if not instrument_key:
            print(f"[warn] No instrument_key for {symbol}, skipping")
            continue
        try:
            df = upstox_client.fetch_candles_df(
                symbol=symbol,
                instrument_key=instrument_key,
                from_date=from_date,
                to_date=to_date,
            )
            if not df.empty:
                new_frames.append(df)
        except Exception as exc:
            print(f"[warn] {symbol}: {exc}")
        time.sleep(UPSTOX_RATE_LIMIT_DELAY)

    if not new_frames:
        return existing

    combined = pd.concat([existing] + new_frames, ignore_index=True)
    save_prices(combined, csv_path)
    return load_prices(csv_path)
```

- [ ] **Step 4: Run tests, verify all pass**

Run: `pytest tests/test_loader.py -v`
Expected: 5 passed

- [ ] **Step 5: Commit**

```bash
git add data/loader.py tests/test_loader.py
git commit -m "feat(data): incremental Upstox update pipeline for price CSV"
```

---

## Task 5: Index Composition Module

**Files:**
- Create: `universe/index_composition.py`
- Create: `universe/nifty200_composition.csv` (stub with current constituents)
- Create: `tests/test_composition.py`

- [ ] **Step 1: Create stub composition CSV**

Create `universe/nifty200_composition.csv` with header and a few sample rows (user will populate fully):

```csv
date,symbol
2020-01-01,RELIANCE
2020-01-01,TCS
2020-01-01,HDFCBANK
2020-02-01,RELIANCE
2020-02-01,TCS
2020-02-01,HDFCBANK
```

- [ ] **Step 2: Write failing tests**

Create `tests/test_composition.py`:

```python
"""Tests for universe.index_composition module."""
import pandas as pd
import pytest

from universe.index_composition import (
    load_composition,
    get_universe_for_date,
)


@pytest.fixture
def composition_csv(tmp_path):
    path = tmp_path / "composition.csv"
    df = pd.DataFrame({
        "date": ["2020-01-01", "2020-01-01", "2020-02-01", "2020-02-01", "2020-03-01"],
        "symbol": ["RELIANCE", "TCS", "RELIANCE", "INFY", "HDFCBANK"],
    })
    df.to_csv(path, index=False)
    return path


def test_load_composition_parses_dates(composition_csv):
    df = load_composition(composition_csv)
    assert df["date"].dtype == "datetime64[ns]"
    assert len(df) == 5


def test_get_universe_for_date_exact_match(composition_csv):
    universe = get_universe_for_date(composition_csv, pd.Timestamp("2020-01-01"))
    assert set(universe) == {"RELIANCE", "TCS"}


def test_get_universe_for_date_uses_latest_available(composition_csv):
    """For 2020-01-20 (between Jan and Feb), use Jan composition."""
    universe = get_universe_for_date(composition_csv, pd.Timestamp("2020-01-20"))
    assert set(universe) == {"RELIANCE", "TCS"}


def test_get_universe_for_date_future_uses_last_known(composition_csv):
    """For a date after all composition entries, use the most recent."""
    universe = get_universe_for_date(composition_csv, pd.Timestamp("2020-12-31"))
    assert set(universe) == {"HDFCBANK"}


def test_get_universe_for_date_before_all_entries_raises(composition_csv):
    with pytest.raises(ValueError, match="No composition data"):
        get_universe_for_date(composition_csv, pd.Timestamp("2019-12-31"))
```

- [ ] **Step 3: Run tests, verify they fail**

Run: `pytest tests/test_composition.py -v`
Expected: FAIL with `ModuleNotFoundError`

- [ ] **Step 4: Implement `universe/index_composition.py`**

```python
"""Load and query Nifty 200 monthly index composition."""
from pathlib import Path
from typing import List, Union

import pandas as pd


def load_composition(path: Union[str, Path]) -> pd.DataFrame:
    """Load composition CSV with columns [date, symbol]."""
    df = pd.read_csv(path, parse_dates=["date"])
    df = df[["date", "symbol"]]
    return df


def get_universe_for_date(
    path: Union[str, Path],
    as_of: pd.Timestamp,
) -> List[str]:
    """Return the list of Nifty 200 constituents valid on `as_of`.

    Uses the most recent composition entry with date <= as_of.
    """
    df = load_composition(path)
    valid_dates = df[df["date"] <= as_of]["date"].unique()
    if len(valid_dates) == 0:
        raise ValueError(
            f"No composition data on or before {as_of.date()}"
        )
    latest_date = max(valid_dates)
    symbols = df[df["date"] == latest_date]["symbol"].tolist()
    return symbols
```

- [ ] **Step 5: Run tests, verify they pass**

Run: `pytest tests/test_composition.py -v`
Expected: 5 passed

- [ ] **Step 6: Commit**

```bash
git add universe/ tests/test_composition.py
git commit -m "feat(universe): Nifty 200 composition loader with date-aware lookup"
```

---

## Task 6: Momentum Scoring

**Files:**
- Create: `signals/momentum.py`
- Create: `tests/test_momentum.py`

- [ ] **Step 1: Write failing tests**

Create `tests/test_momentum.py`:

```python
"""Tests for signals.momentum module."""
import pandas as pd
import pytest

from signals.momentum import (
    lookback_return,
    compute_momentum_scores,
    select_top_n,
)


@pytest.fixture
def price_panel():
    """Price panel: one year of monthly data for 3 symbols."""
    dates = pd.date_range("2019-01-01", "2020-12-31", freq="MS")
    rows = []
    for symbol, growth in [("A", 1.10), ("B", 1.05), ("C", 0.95)]:
        price = 100.0
        for d in dates:
            rows.append({"date": d, "close": price, "symbol": symbol})
            price *= growth
    return pd.DataFrame(rows)


def test_lookback_return_approx_3_months(price_panel):
    # For symbol A growing 10%/month: 3m return ≈ 1.10^3 - 1 = 0.331
    r = lookback_return(
        price_panel, symbol="A", as_of=pd.Timestamp("2020-06-01"), months=3
    )
    assert r == pytest.approx(0.331, abs=0.01)


def test_lookback_return_negative_for_declining_stock(price_panel):
    r = lookback_return(
        price_panel, symbol="C", as_of=pd.Timestamp("2020-06-01"), months=3
    )
    assert r < 0


def test_compute_momentum_scores_for_multiple_symbols(price_panel):
    scores = compute_momentum_scores(
        price_panel,
        symbols=["A", "B", "C"],
        as_of=pd.Timestamp("2020-06-01"),
        weights={"3m": 0.7, "6m": 0.2, "12m": 0.1},
        lookbacks={"3m": 3, "6m": 6, "12m": 12},
    )
    assert set(scores.keys()) == {"A", "B", "C"}
    assert scores["A"] > scores["B"] > scores["C"]


def test_select_top_n_returns_highest_scores():
    scores = {"A": 0.5, "B": 0.3, "C": 0.1, "D": 0.4, "E": 0.2}
    top = select_top_n(scores, n=3)
    assert top == ["A", "D", "B"]


def test_select_top_n_handles_missing_scores_gracefully():
    """Symbols with insufficient history (None score) are excluded."""
    scores = {"A": 0.5, "B": None, "C": 0.1}
    top = select_top_n(scores, n=5)
    assert top == ["A", "C"]
```

- [ ] **Step 2: Run tests, verify they fail**

Run: `pytest tests/test_momentum.py -v`
Expected: FAIL with `ModuleNotFoundError`

- [ ] **Step 3: Implement `signals/momentum.py`**

```python
"""Weighted momentum score calculation for stock selection."""
from typing import Dict, List, Optional

import pandas as pd
from dateutil.relativedelta import relativedelta


def _closest_price_on_or_before(
    df_symbol: pd.DataFrame, target_date: pd.Timestamp
) -> Optional[float]:
    """Return close price from the row with date <= target_date (latest such row)."""
    subset = df_symbol[df_symbol["date"] <= target_date]
    if subset.empty:
        return None
    return float(subset.iloc[-1]["close"])


def lookback_return(
    prices: pd.DataFrame,
    symbol: str,
    as_of: pd.Timestamp,
    months: int,
) -> Optional[float]:
    """Return (current_price / price_N_months_ago) - 1, or None if insufficient data."""
    df_symbol = prices[prices["symbol"] == symbol].sort_values("date")
    if df_symbol.empty:
        return None

    current = _closest_price_on_or_before(df_symbol, as_of)
    past_date = as_of - relativedelta(months=months)
    past = _closest_price_on_or_before(df_symbol, past_date)

    if current is None or past is None or past == 0:
        return None
    return (current / past) - 1.0


def compute_momentum_scores(
    prices: pd.DataFrame,
    symbols: List[str],
    as_of: pd.Timestamp,
    weights: Dict[str, float],
    lookbacks: Dict[str, int],
) -> Dict[str, Optional[float]]:
    """Return {symbol: weighted momentum score or None if any lookback is missing}."""
    scores: Dict[str, Optional[float]] = {}
    for symbol in symbols:
        parts = []
        missing = False
        for key, weight in weights.items():
            r = lookback_return(prices, symbol, as_of, lookbacks[key])
            if r is None:
                missing = True
                break
            parts.append(weight * r)
        scores[symbol] = None if missing else sum(parts)
    return scores


def select_top_n(scores: Dict[str, Optional[float]], n: int) -> List[str]:
    """Return top N symbols by score, excluding None values."""
    valid = [(sym, s) for sym, s in scores.items() if s is not None]
    valid.sort(key=lambda x: x[1], reverse=True)
    return [sym for sym, _ in valid[:n]]
```

- [ ] **Step 4: Run tests, verify they pass**

Run: `pytest tests/test_momentum.py -v`
Expected: 5 passed

- [ ] **Step 5: Commit**

```bash
git add signals/momentum.py tests/test_momentum.py
git commit -m "feat(signals): weighted momentum scoring with lookback returns"
```

---

## Task 7: Benchmark Data (Nifty 200 via jugaad-data)

**Files:**
- Create: `backtest/benchmark.py`
- Create: `tests/test_benchmark.py`

- [ ] **Step 1: Write failing tests**

Create `tests/test_benchmark.py`:

```python
"""Tests for backtest.benchmark module."""
from unittest.mock import patch, MagicMock
from datetime import date

import pandas as pd
import pytest

from backtest.benchmark import fetch_nifty200_benchmark, compute_benchmark_returns


def test_fetch_nifty200_benchmark_returns_dataframe():
    with patch("backtest.benchmark.NSEIndexData") as MockIdx:
        mock_instance = MockIdx.return_value
        mock_instance.index_data.return_value = pd.DataFrame({
            "HistoricalDate": pd.to_datetime(["2020-01-01", "2020-01-02"]),
            "CLOSE": [8000.0, 8050.0],
        })

        df = fetch_nifty200_benchmark(date(2020, 1, 1), date(2020, 1, 2))
        assert set(df.columns) == {"date", "close"}
        assert len(df) == 2


def test_compute_benchmark_returns_monthly():
    df = pd.DataFrame({
        "date": pd.to_datetime([
            "2020-01-31", "2020-02-28", "2020-03-31", "2020-04-30"
        ]),
        "close": [10000.0, 10500.0, 10300.0, 10815.0],
    })
    returns = compute_benchmark_returns(df)
    assert returns.iloc[1] == pytest.approx(0.05, abs=1e-4)
    assert returns.iloc[2] == pytest.approx(-0.01905, abs=1e-3)
```

- [ ] **Step 2: Run tests, verify they fail**

Run: `pytest tests/test_benchmark.py -v`
Expected: FAIL with `ModuleNotFoundError`

- [ ] **Step 3: Implement `backtest/benchmark.py`**

```python
"""Fetch Nifty 200 benchmark data via jugaad-data."""
from datetime import date
from typing import Union

import pandas as pd

try:
    from jugaad_data.nse import NSEIndexData
except ImportError:
    NSEIndexData = None


def fetch_nifty200_benchmark(
    from_date: Union[date, pd.Timestamp],
    to_date: Union[date, pd.Timestamp],
    symbol: str = "NIFTY 200",
) -> pd.DataFrame:
    """Fetch Nifty 200 daily index data from NSE via jugaad-data.

    Returns DataFrame with [date, close].
    """
    if NSEIndexData is None:
        raise ImportError(
            "jugaad-data not installed. Run `pip install jugaad-data`."
        )

    if isinstance(from_date, pd.Timestamp):
        from_date = from_date.date()
    if isinstance(to_date, pd.Timestamp):
        to_date = to_date.date()

    idx = NSEIndexData()
    df = idx.index_data(symbol=symbol, from_date=from_date, to_date=to_date)

    df = df.rename(columns={"HistoricalDate": "date", "CLOSE": "close"})
    df["date"] = pd.to_datetime(df["date"])
    df = df[["date", "close"]].sort_values("date").reset_index(drop=True)
    return df


def compute_benchmark_returns(df: pd.DataFrame) -> pd.Series:
    """Monthly returns series (index: date, values: pct change)."""
    series = df.set_index("date")["close"].sort_index()
    return series.pct_change().fillna(0.0)
```

- [ ] **Step 4: Run tests, verify they pass**

Run: `pytest tests/test_benchmark.py -v`
Expected: 2 passed

- [ ] **Step 5: Commit**

```bash
git add backtest/benchmark.py tests/test_benchmark.py
git commit -m "feat(backtest): Nifty 200 benchmark fetcher via jugaad-data"
```

---

## Task 8: Backtesting Engine

**Files:**
- Create: `backtest/engine.py`
- Create: `tests/test_engine.py`

- [ ] **Step 1: Write failing tests**

Create `tests/test_engine.py`:

```python
"""Tests for backtest.engine module."""
import pandas as pd
import numpy as np
import pytest

from backtest.engine import (
    last_trading_day_of_month,
    monthly_rebalance_dates,
    compute_portfolio_return,
    run_backtest,
    compute_metrics,
)


def test_last_trading_day_of_month_finds_latest_available():
    dates = pd.to_datetime([
        "2020-01-28", "2020-01-29", "2020-01-30", "2020-01-31",
        "2020-02-03", "2020-02-28",
    ])
    result = last_trading_day_of_month(dates, year=2020, month=1)
    assert result == pd.Timestamp("2020-01-31")


def test_monthly_rebalance_dates_covers_range():
    dates = pd.date_range("2020-01-01", "2020-06-30", freq="B")
    rebalance = monthly_rebalance_dates(dates, "2020-01-01", "2020-06-30")
    # 6 last-trading-days of the month
    assert len(rebalance) == 6
    assert rebalance[0] == pd.Timestamp("2020-01-31")


def test_compute_portfolio_return_equal_weight():
    """Equal-weight return of 4 stocks each returning 10%, 20%, -5%, 5% = 7.5%."""
    prices_start = {"A": 100.0, "B": 100.0, "C": 100.0, "D": 100.0}
    prices_end = {"A": 110.0, "B": 120.0, "C": 95.0, "D": 105.0}
    ret = compute_portfolio_return(
        holdings=["A", "B", "C", "D"],
        prices_start=prices_start,
        prices_end=prices_end,
    )
    assert ret == pytest.approx(0.075, abs=1e-6)


def test_compute_metrics_basic():
    returns = pd.Series([0.01, 0.02, -0.01, 0.03, 0.00, 0.02])
    metrics = compute_metrics(returns, risk_free_annual=0.06)
    assert "cagr" in metrics
    assert "sharpe" in metrics
    assert "max_drawdown" in metrics
    assert metrics["max_drawdown"] <= 0
```

- [ ] **Step 2: Run tests, verify they fail**

Run: `pytest tests/test_engine.py -v`
Expected: FAIL with `ModuleNotFoundError`

- [ ] **Step 3: Implement `backtest/engine.py`**

```python
"""Monthly momentum rebalancing backtest engine."""
from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from config import (
    INITIAL_CAPITAL,
    TRANSACTION_COST,
    TOP_N,
    MOMENTUM_WEIGHTS,
    LOOKBACK_MONTHS,
)
from signals.momentum import compute_momentum_scores, select_top_n
from universe.index_composition import get_universe_for_date


def last_trading_day_of_month(
    trading_dates: pd.DatetimeIndex, year: int, month: int
) -> Optional[pd.Timestamp]:
    """Return latest trading date in (year, month), or None if no trading day exists."""
    subset = [
        d for d in trading_dates
        if d.year == year and d.month == month
    ]
    if not subset:
        return None
    return max(subset)


def monthly_rebalance_dates(
    trading_dates: pd.DatetimeIndex,
    start: str,
    end: str,
) -> List[pd.Timestamp]:
    """Return a list of last-trading-day-of-month dates in [start, end]."""
    start_ts = pd.Timestamp(start)
    end_ts = pd.Timestamp(end)
    filtered = [d for d in trading_dates if start_ts <= d <= end_ts]
    if not filtered:
        return []

    result = []
    seen_months = set()
    for d in sorted(filtered, reverse=True):
        key = (d.year, d.month)
        if key in seen_months:
            continue
        seen_months.add(key)
        result.append(d)
    return sorted(result)


def compute_portfolio_return(
    holdings: List[str],
    prices_start: Dict[str, float],
    prices_end: Dict[str, float],
) -> float:
    """Equal-weight portfolio return over a single period."""
    if not holdings:
        return 0.0
    stock_returns = []
    for sym in holdings:
        p0 = prices_start.get(sym)
        p1 = prices_end.get(sym)
        if p0 is None or p1 is None or p0 == 0:
            continue
        stock_returns.append((p1 / p0) - 1.0)
    if not stock_returns:
        return 0.0
    return float(np.mean(stock_returns))


def _prices_at(prices: pd.DataFrame, date: pd.Timestamp) -> Dict[str, float]:
    """Return {symbol: close} for the given date."""
    sub = prices[prices["date"] == date]
    return dict(zip(sub["symbol"], sub["close"]))


def _turnover(prev: List[str], curr: List[str]) -> float:
    """Fraction of the portfolio that changed between prev and curr holdings."""
    if not prev:
        return 1.0
    prev_set = set(prev)
    curr_set = set(curr)
    changed = len(prev_set.symmetric_difference(curr_set)) / 2
    return changed / len(curr) if curr else 0.0


@dataclass
class BacktestResult:
    equity_curve: pd.Series      # date -> portfolio value
    monthly_returns: pd.Series   # date -> monthly pct return
    holdings_log: pd.DataFrame   # date, symbols, entries, exits
    metrics: Dict[str, float]


def run_backtest(
    prices: pd.DataFrame,
    composition_path,
    start: str,
    end: str,
    weights: Dict[str, float] = None,
    lookbacks: Dict[str, int] = None,
    top_n: int = TOP_N,
    initial_capital: float = INITIAL_CAPITAL,
    transaction_cost: float = TRANSACTION_COST,
) -> BacktestResult:
    """Run monthly-rebalanced momentum backtest. Returns equity curve, returns, metrics."""
    weights = weights or MOMENTUM_WEIGHTS
    lookbacks = lookbacks or LOOKBACK_MONTHS

    trading_dates = pd.DatetimeIndex(sorted(prices["date"].unique()))
    rebalance_dates = monthly_rebalance_dates(trading_dates, start, end)

    portfolio_value = initial_capital
    current_holdings: List[str] = []

    equity = {}
    monthly_returns = {}
    holdings_rows = []

    for i, rebal_date in enumerate(rebalance_dates):
        # Score universe as of this rebalance date
        universe = get_universe_for_date(composition_path, rebal_date)
        scores = compute_momentum_scores(
            prices, universe, rebal_date, weights, lookbacks
        )
        new_holdings = select_top_n(scores, top_n)

        # Compute return for the period from prev rebalance → this rebalance
        if i > 0 and current_holdings:
            prev_date = rebalance_dates[i - 1]
            prices_start = _prices_at(prices, prev_date)
            prices_end = _prices_at(prices, rebal_date)
            period_return = compute_portfolio_return(
                current_holdings, prices_start, prices_end
            )
            # Apply transaction costs for the rebalance transition
            cost = _turnover(current_holdings, new_holdings) * transaction_cost * 2
            net_return = period_return - cost
            portfolio_value *= (1.0 + net_return)
            monthly_returns[rebal_date] = net_return

        equity[rebal_date] = portfolio_value

        entries = sorted(set(new_holdings) - set(current_holdings))
        exits = sorted(set(current_holdings) - set(new_holdings))
        holdings_rows.append({
            "date": rebal_date,
            "holdings": ",".join(sorted(new_holdings)),
            "entries": ",".join(entries),
            "exits": ",".join(exits),
        })

        current_holdings = new_holdings

    equity_series = pd.Series(equity).sort_index()
    returns_series = pd.Series(monthly_returns).sort_index()
    holdings_df = pd.DataFrame(holdings_rows)
    metrics = compute_metrics(returns_series)

    return BacktestResult(
        equity_curve=equity_series,
        monthly_returns=returns_series,
        holdings_log=holdings_df,
        metrics=metrics,
    )


def compute_metrics(
    monthly_returns: pd.Series,
    risk_free_annual: float = 0.06,
) -> Dict[str, float]:
    """Standard portfolio performance metrics."""
    if monthly_returns.empty:
        return {"cagr": 0.0, "sharpe": 0.0, "max_drawdown": 0.0, "win_rate": 0.0}

    rf_monthly = risk_free_annual / 12
    excess = monthly_returns - rf_monthly
    mean_m = monthly_returns.mean()
    std_m = monthly_returns.std()

    sharpe = (
        (excess.mean() / std_m) * np.sqrt(12) if std_m > 0 else 0.0
    )

    n_months = len(monthly_returns)
    cum = (1 + monthly_returns).prod()
    cagr = cum ** (12 / n_months) - 1 if n_months > 0 else 0.0

    cumulative = (1 + monthly_returns).cumprod()
    running_max = cumulative.cummax()
    drawdowns = (cumulative - running_max) / running_max
    max_dd = float(drawdowns.min()) if not drawdowns.empty else 0.0

    win_rate = float((monthly_returns > 0).sum() / n_months)

    return {
        "cagr": float(cagr),
        "sharpe": float(sharpe),
        "max_drawdown": max_dd,
        "win_rate": win_rate,
        "total_return": float(cum - 1),
        "n_months": n_months,
    }
```

- [ ] **Step 4: Run tests, verify they pass**

Run: `pytest tests/test_engine.py -v`
Expected: 4 passed

- [ ] **Step 5: Commit**

```bash
git add backtest/engine.py tests/test_engine.py
git commit -m "feat(backtest): monthly rebalancing engine with metrics"
```

---

## Task 9: Visualizations

**Files:**
- Create: `reporting/visualizations.py`

Note: Visualization functions are tested via smoke runs (create figure → save → verify file exists), not unit tests on pixel output.

- [ ] **Step 1: Implement `reporting/visualizations.py`**

```python
"""Matplotlib-based charts for backtest reporting."""
from pathlib import Path
from typing import Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


def plot_equity_curve(
    equity: pd.Series,
    benchmark: Optional[pd.Series] = None,
    output_path: Optional[Path] = None,
) -> None:
    """Plot portfolio equity curve vs optional benchmark."""
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.plot(equity.index, equity.values, label="Portfolio", linewidth=2)
    if benchmark is not None and not benchmark.empty:
        scaled = benchmark / benchmark.iloc[0] * equity.iloc[0]
        ax.plot(scaled.index, scaled.values, label="Nifty 200", linewidth=2, alpha=0.7)
    ax.set_title("Equity Curve — Portfolio vs Nifty 200")
    ax.set_xlabel("Date")
    ax.set_ylabel("Portfolio Value (₹)")
    ax.legend()
    ax.grid(True, alpha=0.3)
    if output_path:
        fig.savefig(output_path, dpi=120, bbox_inches="tight")
    plt.close(fig)


def plot_monthly_returns_heatmap(
    monthly_returns: pd.Series, output_path: Optional[Path] = None
) -> None:
    """Heatmap: rows = year, columns = month, values = return %."""
    df = monthly_returns.to_frame("return")
    df["year"] = df.index.year
    df["month"] = df.index.month
    pivot = df.pivot(index="year", columns="month", values="return")

    fig, ax = plt.subplots(figsize=(12, 6))
    sns.heatmap(
        pivot * 100, annot=True, fmt=".1f", cmap="RdYlGn",
        center=0, cbar_kws={"label": "Return %"}, ax=ax,
    )
    ax.set_title("Monthly Returns Heatmap (%)")
    if output_path:
        fig.savefig(output_path, dpi=120, bbox_inches="tight")
    plt.close(fig)


def plot_drawdown(
    monthly_returns: pd.Series, output_path: Optional[Path] = None
) -> None:
    """Drawdown chart (underwater plot)."""
    cumulative = (1 + monthly_returns).cumprod()
    running_max = cumulative.cummax()
    dd = (cumulative - running_max) / running_max

    fig, ax = plt.subplots(figsize=(12, 4))
    ax.fill_between(dd.index, dd.values * 100, 0, color="red", alpha=0.4)
    ax.set_title("Drawdown (%)")
    ax.set_xlabel("Date")
    ax.set_ylabel("Drawdown %")
    ax.grid(True, alpha=0.3)
    if output_path:
        fig.savefig(output_path, dpi=120, bbox_inches="tight")
    plt.close(fig)


def plot_rolling_sharpe(
    monthly_returns: pd.Series,
    window_months: int = 12,
    risk_free_annual: float = 0.06,
    output_path: Optional[Path] = None,
) -> None:
    """Rolling 12-month annualised Sharpe ratio."""
    rf_monthly = risk_free_annual / 12
    excess = monthly_returns - rf_monthly
    rolling_mean = excess.rolling(window_months).mean()
    rolling_std = monthly_returns.rolling(window_months).std()
    rolling_sharpe = (rolling_mean / rolling_std) * np.sqrt(12)

    fig, ax = plt.subplots(figsize=(12, 4))
    ax.plot(rolling_sharpe.index, rolling_sharpe.values, linewidth=2)
    ax.axhline(0, color="black", linewidth=0.5)
    ax.set_title(f"Rolling {window_months}-Month Sharpe Ratio")
    ax.set_xlabel("Date")
    ax.set_ylabel("Sharpe")
    ax.grid(True, alpha=0.3)
    if output_path:
        fig.savefig(output_path, dpi=120, bbox_inches="tight")
    plt.close(fig)
```

- [ ] **Step 2: Smoke-test the visualizations interactively**

Run a quick Python check to verify charts render without error:

```bash
python -c "
import pandas as pd
from reporting.visualizations import plot_equity_curve, plot_monthly_returns_heatmap, plot_drawdown, plot_rolling_sharpe
from pathlib import Path

dates = pd.date_range('2020-01-31', periods=36, freq='ME')
equity = pd.Series(100000 * (1.01 ** range(36)), index=dates)
returns = equity.pct_change().fillna(0)
out = Path('/tmp/viz_test')
out.mkdir(exist_ok=True)
plot_equity_curve(equity, output_path=out/'eq.png')
plot_monthly_returns_heatmap(returns, output_path=out/'hm.png')
plot_drawdown(returns, output_path=out/'dd.png')
plot_rolling_sharpe(returns, output_path=out/'sr.png')
print('OK')
print(list(out.iterdir()))
"
```
Expected: prints `OK` and lists 4 PNG files.

- [ ] **Step 3: Commit**

```bash
git add reporting/visualizations.py
git commit -m "feat(reporting): matplotlib charts for equity, returns, drawdown, Sharpe"
```

---

## Task 10: Excel Export

**Files:**
- Create: `reporting/excel_export.py`
- Create: `tests/test_excel_export.py`

- [ ] **Step 1: Write failing test**

Create `tests/test_excel_export.py`:

```python
"""Tests for reporting.excel_export module."""
from pathlib import Path

import pandas as pd
from openpyxl import load_workbook

from reporting.excel_export import write_backtest_excel


def test_write_backtest_excel_creates_expected_sheets(tmp_path):
    output_path = tmp_path / "backtest.xlsx"

    metrics = {"cagr": 0.15, "sharpe": 1.2, "max_drawdown": -0.18, "win_rate": 0.58}
    monthly_returns = pd.Series(
        [0.01, 0.02, -0.01],
        index=pd.to_datetime(["2020-01-31", "2020-02-29", "2020-03-31"]),
    )
    benchmark_returns = pd.Series(
        [0.005, 0.015, -0.005],
        index=pd.to_datetime(["2020-01-31", "2020-02-29", "2020-03-31"]),
    )
    holdings_log = pd.DataFrame({
        "date": pd.to_datetime(["2020-01-31"]),
        "holdings": ["A,B,C"],
        "entries": ["A,B,C"],
        "exits": [""],
    })
    live_signals = pd.DataFrame({
        "symbol": ["RELIANCE", "TCS"],
        "score": [0.35, 0.30],
        "action": ["HOLD", "ENTER"],
    })

    write_backtest_excel(
        output_path=output_path,
        metrics=metrics,
        monthly_returns=monthly_returns,
        benchmark_returns=benchmark_returns,
        holdings_log=holdings_log,
        live_signals=live_signals,
    )

    assert output_path.exists()
    wb = load_workbook(output_path)
    assert set(wb.sheetnames) == {"Summary", "Monthly Returns", "Holdings", "Live Signals"}
```

- [ ] **Step 2: Run test, verify it fails**

Run: `pytest tests/test_excel_export.py -v`
Expected: FAIL with `ModuleNotFoundError`

- [ ] **Step 3: Implement `reporting/excel_export.py`**

```python
"""Multi-sheet Excel export for backtest results and live signals."""
from pathlib import Path
from typing import Dict, Optional

import pandas as pd


def write_backtest_excel(
    output_path: Path,
    metrics: Dict[str, float],
    monthly_returns: pd.Series,
    benchmark_returns: Optional[pd.Series],
    holdings_log: pd.DataFrame,
    live_signals: Optional[pd.DataFrame] = None,
) -> None:
    """Write backtest results to a 4-sheet Excel workbook."""
    with pd.ExcelWriter(output_path, engine="openpyxl") as writer:
        # Sheet 1: Summary
        summary_df = pd.DataFrame(
            [{"metric": k, "value": v} for k, v in metrics.items()]
        )
        summary_df.to_excel(writer, sheet_name="Summary", index=False)

        # Sheet 2: Monthly Returns
        mr = monthly_returns.to_frame("portfolio_return")
        if benchmark_returns is not None and not benchmark_returns.empty:
            aligned = benchmark_returns.reindex(mr.index).fillna(0)
            mr["benchmark_return"] = aligned
            mr["excess_return"] = mr["portfolio_return"] - mr["benchmark_return"]
        mr.index.name = "date"
        mr.reset_index().to_excel(writer, sheet_name="Monthly Returns", index=False)

        # Sheet 3: Holdings
        holdings_log.to_excel(writer, sheet_name="Holdings", index=False)

        # Sheet 4: Live Signals
        if live_signals is not None:
            live_signals.to_excel(writer, sheet_name="Live Signals", index=False)
        else:
            pd.DataFrame().to_excel(writer, sheet_name="Live Signals", index=False)
```

- [ ] **Step 4: Run test, verify it passes**

Run: `pytest tests/test_excel_export.py -v`
Expected: 1 passed

- [ ] **Step 5: Commit**

```bash
git add reporting/excel_export.py tests/test_excel_export.py
git commit -m "feat(reporting): 4-sheet Excel export for backtest and live signals"
```

---

## Task 11: Live Signals

**Files:**
- Create: `live/signals.py`
- Create: `tests/test_live.py`

- [ ] **Step 1: Write failing tests**

Create `tests/test_live.py`:

```python
"""Tests for live.signals module."""
import pandas as pd
import pytest

from live.signals import diff_holdings, build_signals_frame


def test_diff_holdings_classifies_enter_exit_hold():
    prev = ["A", "B", "C", "D"]
    curr = ["B", "C", "E", "F"]
    result = diff_holdings(prev, curr)
    assert set(result["enter"]) == {"E", "F"}
    assert set(result["exit"]) == {"A", "D"}
    assert set(result["hold"]) == {"B", "C"}


def test_diff_holdings_empty_prev_all_enter():
    result = diff_holdings([], ["A", "B"])
    assert set(result["enter"]) == {"A", "B"}
    assert result["exit"] == []
    assert result["hold"] == []


def test_build_signals_frame_labels_correctly():
    scores = {"A": 0.5, "B": 0.3, "E": 0.2}
    prev = ["A", "C"]
    df = build_signals_frame(scores, prev, top_n=3)
    df = df.sort_values("symbol").reset_index(drop=True)
    actions = dict(zip(df["symbol"], df["action"]))
    assert actions["A"] == "HOLD"
    assert actions["B"] == "ENTER"
    assert actions["E"] == "ENTER"
```

- [ ] **Step 2: Run tests, verify they fail**

Run: `pytest tests/test_live.py -v`
Expected: FAIL with `ModuleNotFoundError`

- [ ] **Step 3: Implement `live/signals.py`**

```python
"""Live momentum signal generation (current top 20 + diff vs prior month)."""
from typing import Dict, List, Optional

import pandas as pd

from signals.momentum import select_top_n


def diff_holdings(prev: List[str], curr: List[str]) -> Dict[str, List[str]]:
    """Classify symbols as enter / exit / hold relative to prev holdings."""
    prev_set, curr_set = set(prev), set(curr)
    return {
        "enter": sorted(curr_set - prev_set),
        "exit": sorted(prev_set - curr_set),
        "hold": sorted(curr_set & prev_set),
    }


def build_signals_frame(
    scores: Dict[str, Optional[float]],
    prev_holdings: List[str],
    top_n: int,
) -> pd.DataFrame:
    """Build a signals DataFrame: top N current + any exits from prev holdings."""
    curr = select_top_n(scores, top_n)
    diff = diff_holdings(prev_holdings, curr)

    rows = []
    for sym in curr:
        action = "ENTER" if sym in diff["enter"] else "HOLD"
        rows.append({
            "symbol": sym,
            "score": scores.get(sym),
            "action": action,
        })
    for sym in diff["exit"]:
        rows.append({
            "symbol": sym,
            "score": scores.get(sym),
            "action": "EXIT",
        })

    df = pd.DataFrame(rows)
    # Sort: ENTER and HOLD first (by score desc), then EXIT
    order = {"ENTER": 0, "HOLD": 0, "EXIT": 1}
    df["_order"] = df["action"].map(order)
    df = df.sort_values(
        ["_order", "score"], ascending=[True, False]
    ).drop(columns="_order").reset_index(drop=True)
    return df
```

- [ ] **Step 4: Run tests, verify they pass**

Run: `pytest tests/test_live.py -v`
Expected: 3 passed

- [ ] **Step 5: Commit**

```bash
git add live/signals.py tests/test_live.py
git commit -m "feat(live): top-20 signal generation with enter/hold/exit diff"
```

---

## Task 12: CLI Entry Point (`main.py`)

**Files:**
- Create: `main.py`

- [ ] **Step 1: Implement `main.py`**

```python
"""CLI for the Momentum Strategy Framework.

Usage:
    python main.py --mode backtest --start 2020-01-01 --end 2026-01-23
    python main.py --mode live
"""
import argparse
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd

import config
from data.loader import load_prices, update_prices
from data.upstox_client import UpstoxClient, download_instrument_map
from universe.index_composition import get_universe_for_date
from signals.momentum import compute_momentum_scores
from backtest.engine import run_backtest
from backtest.benchmark import fetch_nifty200_benchmark, compute_benchmark_returns
from reporting.visualizations import (
    plot_equity_curve,
    plot_monthly_returns_heatmap,
    plot_drawdown,
    plot_rolling_sharpe,
)
from reporting.excel_export import write_backtest_excel
from live.signals import build_signals_frame


def ensure_output_dir() -> Path:
    config.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    return config.OUTPUT_DIR


def update_data_if_possible() -> None:
    """Attempt to pull fresh prices via Upstox. Skip silently if no token."""
    if not config.UPSTOX_ACCESS_TOKEN:
        print("[info] UPSTOX_ACCESS_TOKEN not set; skipping data refresh.")
        return
    try:
        client = UpstoxClient(access_token=config.UPSTOX_ACCESS_TOKEN)
        instrument_map = download_instrument_map()
        update_prices(config.DATA_PATH, client, instrument_map)
        print("[info] Prices updated from Upstox.")
    except Exception as exc:
        print(f"[warn] Upstox update failed: {exc}")


def run_backtest_mode(start: str, end: str) -> None:
    update_data_if_possible()
    output_dir = ensure_output_dir()

    prices = load_prices(config.DATA_PATH)
    print(f"[info] Loaded {len(prices)} price rows, "
          f"{prices['symbol'].nunique()} symbols.")

    result = run_backtest(
        prices=prices,
        composition_path=config.COMPOSITION_PATH,
        start=start,
        end=end,
    )

    try:
        bench = fetch_nifty200_benchmark(pd.Timestamp(start), pd.Timestamp(end))
        bench_returns = compute_benchmark_returns(bench)
        bench_equity = bench.set_index("date")["close"]
    except Exception as exc:
        print(f"[warn] Benchmark fetch failed: {exc}")
        bench_returns = pd.Series(dtype=float)
        bench_equity = pd.Series(dtype=float)

    stamp = datetime.now().strftime("%Y-%m-%d")
    plot_equity_curve(
        result.equity_curve, bench_equity, output_dir / f"equity_{stamp}.png"
    )
    plot_monthly_returns_heatmap(
        result.monthly_returns, output_dir / f"heatmap_{stamp}.png"
    )
    plot_drawdown(result.monthly_returns, output_dir / f"drawdown_{stamp}.png")
    plot_rolling_sharpe(
        result.monthly_returns, output_path=output_dir / f"sharpe_{stamp}.png"
    )

    write_backtest_excel(
        output_path=output_dir / f"backtest_{stamp}.xlsx",
        metrics=result.metrics,
        monthly_returns=result.monthly_returns,
        benchmark_returns=bench_returns,
        holdings_log=result.holdings_log,
        live_signals=None,
    )

    print("\n=== Backtest Results ===")
    for k, v in result.metrics.items():
        print(f"  {k}: {v}")
    print(f"\nOutputs written to {output_dir}")


def run_live_mode() -> None:
    update_data_if_possible()
    output_dir = ensure_output_dir()

    prices = load_prices(config.DATA_PATH)
    today = pd.Timestamp.today().normalize()

    # Use the most recent trading day present in data as the score date
    last_date = prices["date"].max()

    universe = get_universe_for_date(config.COMPOSITION_PATH, last_date)
    scores = compute_momentum_scores(
        prices, universe, last_date,
        config.MOMENTUM_WEIGHTS, config.LOOKBACK_MONTHS,
    )

    # Determine previous month's holdings (prior last-trading-day)
    # For simplicity, re-run one backtest step to get prev holdings
    prev_month = (last_date - pd.DateOffset(months=1)).to_period("M").to_timestamp()
    prev_dates = [d for d in prices["date"].unique()
                  if pd.Timestamp(d).month == prev_month.month
                  and pd.Timestamp(d).year == prev_month.year]
    if prev_dates:
        prev_rebal = max(prev_dates)
        prev_universe = get_universe_for_date(config.COMPOSITION_PATH, prev_rebal)
        prev_scores = compute_momentum_scores(
            prices, prev_universe, prev_rebal,
            config.MOMENTUM_WEIGHTS, config.LOOKBACK_MONTHS,
        )
        from signals.momentum import select_top_n
        prev_holdings = select_top_n(prev_scores, config.TOP_N)
    else:
        prev_holdings = []

    signals_df = build_signals_frame(scores, prev_holdings, config.TOP_N)

    stamp = datetime.now().strftime("%Y-%m-%d")
    out = output_dir / f"live_signals_{stamp}.xlsx"
    with pd.ExcelWriter(out, engine="openpyxl") as w:
        signals_df.to_excel(w, sheet_name="Live Signals", index=False)

    print("\n=== Live Signals ===")
    print(signals_df.to_string(index=False))
    print(f"\nWritten to {out}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Momentum Strategy Framework")
    parser.add_argument(
        "--mode", required=True, choices=["backtest", "live"],
        help="Run a historical backtest or generate live signals.",
    )
    parser.add_argument("--start", default="2020-01-01", help="Backtest start date (YYYY-MM-DD)")
    parser.add_argument("--end", default=None, help="Backtest end date (YYYY-MM-DD)")
    args = parser.parse_args()

    if args.mode == "backtest":
        end = args.end or datetime.now().strftime("%Y-%m-%d")
        run_backtest_mode(args.start, end)
    else:
        run_live_mode()
    return 0


if __name__ == "__main__":
    sys.exit(main())
```

- [ ] **Step 2: Smoke-test CLI help**

Run: `python main.py --help`
Expected: usage message listing `--mode`, `--start`, `--end`.

- [ ] **Step 3: Run full backtest (end-to-end smoke test)**

Run: `python main.py --mode backtest --start 2021-01-01 --end 2026-01-23`

Expected: metrics printed to terminal, PNG charts and Excel file written to `output/`.

Note: Requires `universe/nifty200_composition.csv` to be populated with monthly composition data covering the date range. If missing, the backtest will raise `ValueError: No composition data on or before <date>`.

- [ ] **Step 4: Run full test suite**

Run: `pytest -v`
Expected: all tests pass (loader, upstox, composition, momentum, benchmark, engine, excel, live).

- [ ] **Step 5: Commit**

```bash
git add main.py
git commit -m "feat: CLI entry point for backtest and live signal modes"
```

---

## Task 13: README

**Files:**
- Create: `README.md`

- [ ] **Step 1: Write README**

Create `README.md`:

````markdown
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
````

- [ ] **Step 2: Commit**

```bash
git add README.md
git commit -m "docs: README with setup and usage"
```

---

## Self-Review Checklist

**Spec coverage:**
- ✅ Modular structure (Task 1)
- ✅ CSV + Upstox incremental pipeline (Tasks 2–4)
- ✅ Historical Nifty 200 composition (Task 5)
- ✅ Weighted momentum scoring with configurable weights (Task 6)
- ✅ Jugaad-data benchmark (Task 7)
- ✅ Backtesting engine with rebalancing, transaction costs, equal weights, ₹1,00,000 capital (Task 8)
- ✅ Visualizations: equity curve, heatmap, drawdown, rolling Sharpe (Task 9)
- ✅ Excel export with 4 sheets (Task 10)
- ✅ Live signals with enter/hold/exit diff (Task 11)
- ✅ CLI entry with backtest/live modes (Task 12)
- ✅ Documentation (Task 13)

**Placeholder scan:** None — all steps have concrete code.

**Type consistency:** `select_top_n`, `compute_momentum_scores`, `get_universe_for_date` signatures match across tasks. `BacktestResult` attributes consumed correctly in main.py.
