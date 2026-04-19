"""Weighted momentum score calculation for stock selection."""
from typing import Dict, List, Optional

import pandas as pd
from dateutil.relativedelta import relativedelta


def _closest_price_on_or_before(
    df_symbol: pd.DataFrame, target_date: pd.Timestamp
) -> Optional[float]:
    """Return close price from the row with date <= target_date (latest such row)."""
    subset = df_symbol[df_symbol["date"] <= target_date]
    if subset.empty:
        return None
    return float(subset.iloc[-1]["close"])


def lookback_return(
    prices: pd.DataFrame,
    symbol: str,
    as_of: pd.Timestamp,
    months: int,
) -> Optional[float]:
    """Return (current_price / price_N_months_ago) - 1, or None if insufficient data."""
    df_symbol = prices[prices["symbol"] == symbol].sort_values("date")
    if df_symbol.empty:
        return None

    current = _closest_price_on_or_before(df_symbol, as_of)
    past_date = as_of - relativedelta(months=months)
    past = _closest_price_on_or_before(df_symbol, past_date)

    if current is None or past is None or past == 0:
        return None
    return (current / past) - 1.0


def compute_momentum_scores(
    prices: pd.DataFrame,
    symbols: List[str],
    as_of: pd.Timestamp,
    weights: Dict[str, float],
    lookbacks: Dict[str, int],
) -> Dict[str, Optional[float]]:
    """Return {symbol: weighted momentum score or None if any lookback is missing}."""
    scores: Dict[str, Optional[float]] = {}
    for symbol in symbols:
        parts = []
        missing = False
        for key, weight in weights.items():
            r = lookback_return(prices, symbol, as_of, lookbacks[key])
            if r is None:
                missing = True
                break
            parts.append(weight * r)
        scores[symbol] = None if missing else sum(parts)
    return scores


def select_top_n(scores: Dict[str, Optional[float]], n: int) -> List[str]:
    """Return top N symbols by score, excluding None values."""
    valid = [(sym, s) for sym, s in scores.items() if s is not None]
    valid.sort(key=lambda x: x[1], reverse=True)
    return [sym for sym, _ in valid[:n]]
