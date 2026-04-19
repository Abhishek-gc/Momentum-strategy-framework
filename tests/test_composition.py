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
