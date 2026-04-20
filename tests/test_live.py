"""Tests for live.signals module."""
import pandas as pd
import pytest

from live.signals import diff_holdings, build_signals_frame


def test_diff_holdings_classifies_enter_exit_hold():
    prev = ["A", "B", "C", "D"]
    curr = ["B", "C", "E", "F"]
    result = diff_holdings(prev, curr)
    assert set(result["enter"]) == {"E", "F"}
    assert set(result["exit"]) == {"A", "D"}
    assert set(result["hold"]) == {"B", "C"}


def test_diff_holdings_empty_prev_all_enter():
    result = diff_holdings([], ["A", "B"])
    assert set(result["enter"]) == {"A", "B"}
    assert result["exit"] == []
    assert result["hold"] == []


def test_build_signals_frame_labels_correctly():
    scores = {"A": 0.5, "B": 0.3, "E": 0.2}
    prev = ["A", "C"]
    df = build_signals_frame(scores, prev, top_n=3)
    df = df.sort_values("symbol").reset_index(drop=True)
    actions = dict(zip(df["symbol"], df["action"]))
    assert actions["A"] == "HOLD"
    assert actions["B"] == "ENTER"
    assert actions["E"] == "ENTER"
