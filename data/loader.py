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
