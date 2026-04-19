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


from unittest.mock import patch, MagicMock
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
