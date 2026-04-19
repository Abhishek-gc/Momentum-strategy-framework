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
