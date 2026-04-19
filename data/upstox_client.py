"""Thin wrapper around Upstox Historical Data API v2."""
from typing import Dict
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
