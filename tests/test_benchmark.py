"""Tests for backtest.benchmark module."""
from unittest.mock import patch, MagicMock
from datetime import date

import pandas as pd
import pytest

from backtest.benchmark import fetch_nifty200_benchmark, compute_benchmark_returns


def test_fetch_nifty200_benchmark_returns_dataframe():
    with patch("backtest.benchmark.NSEIndexHistory") as MockIdx:
        mock_instance = MockIdx.return_value
        mock_instance.index_raw.return_value = [
            {
                "HistoricalDate": "01-Jan-2020",
                "CLOSE": "8000.00",
            },
            {
                "HistoricalDate": "02-Jan-2020",
                "CLOSE": "8050.00",
            },
        ]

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
