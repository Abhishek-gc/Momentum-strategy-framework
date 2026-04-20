"""Tests for backtest.engine module."""
import pandas as pd
import numpy as np
import pytest

from backtest.engine import (
    last_trading_day_of_month,
    monthly_rebalance_dates,
    compute_portfolio_return,
    run_backtest,
    compute_metrics,
)


def test_last_trading_day_of_month_finds_latest_available():
    dates = pd.to_datetime([
        "2020-01-28", "2020-01-29", "2020-01-30", "2020-01-31",
        "2020-02-03", "2020-02-28",
    ])
    result = last_trading_day_of_month(dates, year=2020, month=1)
    assert result == pd.Timestamp("2020-01-31")


def test_monthly_rebalance_dates_covers_range():
    dates = pd.date_range("2020-01-01", "2020-06-30", freq="B")
    rebalance = monthly_rebalance_dates(dates, "2020-01-01", "2020-06-30")
    assert len(rebalance) == 6
    assert rebalance[0] == pd.Timestamp("2020-01-31")


def test_compute_portfolio_return_equal_weight():
    """Equal-weight return of 4 stocks each returning 10%, 20%, -5%, 5% = 7.5%."""
    prices_start = {"A": 100.0, "B": 100.0, "C": 100.0, "D": 100.0}
    prices_end = {"A": 110.0, "B": 120.0, "C": 95.0, "D": 105.0}
    ret = compute_portfolio_return(
        holdings=["A", "B", "C", "D"],
        prices_start=prices_start,
        prices_end=prices_end,
    )
    assert ret == pytest.approx(0.075, abs=1e-6)


def test_compute_metrics_basic():
    returns = pd.Series([0.01, 0.02, -0.01, 0.03, 0.00, 0.02])
    metrics = compute_metrics(returns, risk_free_annual=0.06)
    assert "cagr" in metrics
    assert "sharpe" in metrics
    assert "max_drawdown" in metrics
    assert metrics["max_drawdown"] <= 0
