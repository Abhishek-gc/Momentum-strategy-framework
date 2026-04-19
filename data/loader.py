"""CSV-based price data loader with incremental update support."""
import time
from datetime import timedelta
from pathlib import Path
from typing import Union, Optional

import pandas as pd

from config import UPSTOX_RATE_LIMIT_DELAY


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


def update_prices(
    csv_path: Union[str, Path],
    upstox_client,
    instrument_map: "pd.DataFrame",
    end_date: Optional[str] = None,
) -> "pd.DataFrame":
    """Fetch missing daily data from Upstox and merge into the CSV.

    Fetches from (last_date + 1 day) to end_date for each symbol in the CSV.
    Appends new rows, deduplicates, saves, returns updated DataFrame.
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
