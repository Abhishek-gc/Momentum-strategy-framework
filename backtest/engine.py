"""Monthly momentum rebalancing backtest engine."""
from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from config import (
    INITIAL_CAPITAL,
    TRANSACTION_COST,
    TOP_N,
    MOMENTUM_WEIGHTS,
    LOOKBACK_MONTHS,
)
from signals.momentum import compute_momentum_scores, select_top_n
from universe.index_composition import get_universe_for_date


def last_trading_day_of_month(
    trading_dates: pd.DatetimeIndex, year: int, month: int
) -> Optional[pd.Timestamp]:
    """Return latest trading date in (year, month), or None if no trading day exists."""
    subset = [
        d for d in trading_dates
        if d.year == year and d.month == month
    ]
    if not subset:
        return None
    return max(subset)


def monthly_rebalance_dates(
    trading_dates: pd.DatetimeIndex,
    start: str,
    end: str,
) -> List[pd.Timestamp]:
    """Return a list of last-trading-day-of-month dates in [start, end]."""
    start_ts = pd.Timestamp(start)
    end_ts = pd.Timestamp(end)
    filtered = [d for d in trading_dates if start_ts <= d <= end_ts]
    if not filtered:
        return []

    result = []
    seen_months = set()
    for d in sorted(filtered, reverse=True):
        key = (d.year, d.month)
        if key in seen_months:
            continue
        seen_months.add(key)
        result.append(d)
    return sorted(result)


def compute_portfolio_return(
    holdings: List[str],
    prices_start: Dict[str, float],
    prices_end: Dict[str, float],
) -> float:
    """Equal-weight portfolio return over a single period."""
    if not holdings:
        return 0.0
    stock_returns = []
    for sym in holdings:
        p0 = prices_start.get(sym)
        p1 = prices_end.get(sym)
        if p0 is None or p1 is None or p0 == 0:
            continue
        stock_returns.append((p1 / p0) - 1.0)
    if not stock_returns:
        return 0.0
    return float(np.mean(stock_returns))


def _prices_at(prices: pd.DataFrame, date: pd.Timestamp) -> Dict[str, float]:
    """Return {symbol: close} for the given date."""
    sub = prices[prices["date"] == date]
    return dict(zip(sub["symbol"], sub["close"]))


def _turnover(prev: List[str], curr: List[str]) -> float:
    """Fraction of the portfolio that changed between prev and curr holdings."""
    if not prev:
        return 1.0
    prev_set = set(prev)
    curr_set = set(curr)
    changed = len(prev_set.symmetric_difference(curr_set)) / 2
    return changed / len(curr) if curr else 0.0


@dataclass
class BacktestResult:
    equity_curve: pd.Series
    monthly_returns: pd.Series
    holdings_log: pd.DataFrame
    metrics: Dict[str, float]


def run_backtest(
    prices: pd.DataFrame,
    composition_path,
    start: str,
    end: str,
    weights: Dict[str, float] = None,
    lookbacks: Dict[str, int] = None,
    top_n: int = TOP_N,
    initial_capital: float = INITIAL_CAPITAL,
    transaction_cost: float = TRANSACTION_COST,
) -> BacktestResult:
    """Run monthly-rebalanced momentum backtest."""
    weights = weights or MOMENTUM_WEIGHTS
    lookbacks = lookbacks or LOOKBACK_MONTHS

    trading_dates = pd.DatetimeIndex(sorted(prices["date"].unique()))
    rebalance_dates = monthly_rebalance_dates(trading_dates, start, end)

    portfolio_value = initial_capital
    current_holdings: List[str] = []

    equity = {}
    monthly_returns = {}
    holdings_rows = []

    for i, rebal_date in enumerate(rebalance_dates):
        universe = get_universe_for_date(composition_path, rebal_date)
        scores = compute_momentum_scores(
            prices, universe, rebal_date, weights, lookbacks
        )
        new_holdings = select_top_n(scores, top_n)

        if i > 0 and current_holdings:
            prev_date = rebalance_dates[i - 1]
            prices_start = _prices_at(prices, prev_date)
            prices_end = _prices_at(prices, rebal_date)
            period_return = compute_portfolio_return(
                current_holdings, prices_start, prices_end
            )
            cost = _turnover(current_holdings, new_holdings) * transaction_cost * 2
            net_return = period_return - cost
            portfolio_value *= (1.0 + net_return)
            monthly_returns[rebal_date] = net_return

        equity[rebal_date] = portfolio_value

        entries = sorted(set(new_holdings) - set(current_holdings))
        exits = sorted(set(current_holdings) - set(new_holdings))
        holdings_rows.append({
            "date": rebal_date,
            "holdings": ",".join(sorted(new_holdings)),
            "entries": ",".join(entries),
            "exits": ",".join(exits),
        })

        current_holdings = new_holdings

    equity_series = pd.Series(equity).sort_index()
    returns_series = pd.Series(monthly_returns).sort_index()
    holdings_df = pd.DataFrame(holdings_rows)
    metrics = compute_metrics(returns_series)

    return BacktestResult(
        equity_curve=equity_series,
        monthly_returns=returns_series,
        holdings_log=holdings_df,
        metrics=metrics,
    )


def compute_metrics(
    monthly_returns: pd.Series,
    risk_free_annual: float = 0.06,
    benchmark_returns: Optional[pd.Series] = None,
) -> Dict[str, float]:
    """Standard portfolio performance metrics."""
    if monthly_returns.empty:
        return {"cagr": 0.0, "sharpe": 0.0, "max_drawdown": 0.0, "win_rate": 0.0}

    rf_monthly = risk_free_annual / 12
    excess = monthly_returns - rf_monthly
    std_m = monthly_returns.std()

    sharpe = (
        (excess.mean() / std_m) * np.sqrt(12) if std_m > 0 else 0.0
    )

    n_months = len(monthly_returns)
    cum = (1 + monthly_returns).prod()
    cagr = cum ** (12 / n_months) - 1 if n_months > 0 else 0.0

    cumulative = (1 + monthly_returns).cumprod()
    running_max = cumulative.cummax()
    drawdowns = (cumulative - running_max) / running_max
    max_dd = float(drawdowns.min()) if not drawdowns.empty else 0.0

    if benchmark_returns is not None and not benchmark_returns.empty:
        aligned_bench = benchmark_returns.reindex(monthly_returns.index).fillna(0)
        win_rate = float((monthly_returns > aligned_bench).sum() / n_months)
    else:
        win_rate = float((monthly_returns > 0).sum() / n_months)

    return {
        "cagr": float(cagr),
        "sharpe": float(sharpe),
        "max_drawdown": max_dd,
        "win_rate": win_rate,
        "total_return": float(cum - 1),
        "n_months": n_months,
    }
