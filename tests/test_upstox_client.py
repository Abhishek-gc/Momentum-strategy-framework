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
