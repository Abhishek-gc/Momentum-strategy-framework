"""Tests for reporting.excel_export module."""
from pathlib import Path

import pandas as pd
from openpyxl import load_workbook

from reporting.excel_export import write_backtest_excel


def test_write_backtest_excel_creates_expected_sheets(tmp_path):
    output_path = tmp_path / "backtest.xlsx"

    metrics = {"cagr": 0.15, "sharpe": 1.2, "max_drawdown": -0.18, "win_rate": 0.58}
    monthly_returns = pd.Series(
        [0.01, 0.02, -0.01],
        index=pd.to_datetime(["2020-01-31", "2020-02-29", "2020-03-31"]),
    )
    benchmark_returns = pd.Series(
        [0.005, 0.015, -0.005],
        index=pd.to_datetime(["2020-01-31", "2020-02-29", "2020-03-31"]),
    )
    holdings_log = pd.DataFrame({
        "date": pd.to_datetime(["2020-01-31"]),
        "holdings": ["A,B,C"],
        "entries": ["A,B,C"],
        "exits": [""],
    })
    live_signals = pd.DataFrame({
        "symbol": ["RELIANCE", "TCS"],
        "score": [0.35, 0.30],
        "action": ["HOLD", "ENTER"],
    })

    write_backtest_excel(
        output_path=output_path,
        metrics=metrics,
        monthly_returns=monthly_returns,
        benchmark_returns=benchmark_returns,
        holdings_log=holdings_log,
        live_signals=live_signals,
    )

    assert output_path.exists()
    wb = load_workbook(output_path)
    assert set(wb.sheetnames) == {"Summary", "Monthly Returns", "Holdings", "Live Signals"}
