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
