"""Fetch Nifty 200 benchmark data via jugaad-data."""
from datetime import date
from typing import Union

import pandas as pd

try:
    from jugaad_data.nse import NSEIndexHistory
except ImportError:
    NSEIndexHistory = None


def fetch_nifty200_benchmark(
    from_date: Union[date, pd.Timestamp],
    to_date: Union[date, pd.Timestamp],
    symbol: str = "Nifty 200",
) -> pd.DataFrame:
    """Fetch Nifty 200 daily index data from NSE via jugaad-data.

    Returns DataFrame with [date, close].
    """
    if NSEIndexHistory is None:
        raise ImportError(
            "jugaad-data not installed. Run `pip install jugaad-data`."
        )

    if isinstance(from_date, pd.Timestamp):
        from_date = from_date.date()
    if isinstance(to_date, pd.Timestamp):
        to_date = to_date.date()

    idx = NSEIndexHistory()
    raw_data = idx.index_raw(symbol=symbol, from_date=from_date, to_date=to_date)

    # Convert raw data to DataFrame
    df = pd.DataFrame(raw_data)
    
    # Rename and clean columns
    df = df.rename(columns={"HistoricalDate": "date", "CLOSE": "close"})
    
    # Convert date and close to appropriate types
    df["date"] = pd.to_datetime(df["date"], format="%d-%b-%Y")
    df["close"] = pd.to_numeric(df["close"], errors="coerce")
    
    df = df[["date", "close"]].sort_values("date").reset_index(drop=True)
    return df


def compute_benchmark_returns(df: pd.DataFrame) -> pd.Series:
    """Monthly returns series (index: date, values: pct change)."""
    series = df.set_index("date")["close"].sort_index()
    return series.pct_change().fillna(0.0)


def resample_benchmark_monthly(df: pd.DataFrame) -> pd.Series:
    """Resample daily benchmark prices to monthly (last price of month) and return pct change."""
    series = df.set_index("date")["close"].sort_index()
    monthly = series.resample("ME").last().dropna()
    return monthly.pct_change().fillna(0.0)
