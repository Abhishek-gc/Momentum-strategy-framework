"""Tests for signals.momentum module."""
import pandas as pd
import pytest

from signals.momentum import (
    lookback_return,
    compute_momentum_scores,
    select_top_n,
)


@pytest.fixture
def price_panel():
    """Price panel: one year of monthly data for 3 symbols."""
    dates = pd.date_range("2019-01-01", "2020-12-31", freq="MS")
    rows = []
    for symbol, growth in [("A", 1.10), ("B", 1.05), ("C", 0.95)]:
        price = 100.0
        for d in dates:
            rows.append({"date": d, "close": price, "symbol": symbol})
            price *= growth
    return pd.DataFrame(rows)


def test_lookback_return_approx_3_months(price_panel):
    # For symbol A growing 10%/month: 3m return ≈ 1.10^3 - 1 = 0.331
    r = lookback_return(
        price_panel, symbol="A", as_of=pd.Timestamp("2020-06-01"), months=3
    )
    assert r == pytest.approx(0.331, abs=0.01)


def test_lookback_return_negative_for_declining_stock(price_panel):
    r = lookback_return(
        price_panel, symbol="C", as_of=pd.Timestamp("2020-06-01"), months=3
    )
    assert r < 0


def test_compute_momentum_scores_for_multiple_symbols(price_panel):
    scores = compute_momentum_scores(
        price_panel,
        symbols=["A", "B", "C"],
        as_of=pd.Timestamp("2020-06-01"),
        weights={"3m": 0.7, "6m": 0.2, "12m": 0.1},
        lookbacks={"3m": 3, "6m": 6, "12m": 12},
    )
    assert set(scores.keys()) == {"A", "B", "C"}
    assert scores["A"] > scores["B"] > scores["C"]


def test_select_top_n_returns_highest_scores():
    scores = {"A": 0.5, "B": 0.3, "C": 0.1, "D": 0.4, "E": 0.2}
    top = select_top_n(scores, n=3)
    assert top == ["A", "D", "B"]


def test_select_top_n_handles_missing_scores_gracefully():
    """Symbols with insufficient history (None score) are excluded."""
    scores = {"A": 0.5, "B": None, "C": 0.1}
    top = select_top_n(scores, n=5)
    assert top == ["A", "C"]
