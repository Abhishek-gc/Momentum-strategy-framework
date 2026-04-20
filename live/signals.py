"""Live momentum signal generation (current top 20 + diff vs prior month)."""
from typing import Dict, List, Optional

import pandas as pd

from signals.momentum import select_top_n


def diff_holdings(prev: List[str], curr: List[str]) -> Dict[str, List[str]]:
    """Classify symbols as enter / exit / hold relative to prev holdings."""
    prev_set, curr_set = set(prev), set(curr)
    return {
        "enter": sorted(curr_set - prev_set),
        "exit": sorted(prev_set - curr_set),
        "hold": sorted(curr_set & prev_set),
    }


def build_signals_frame(
    scores: Dict[str, Optional[float]],
    prev_holdings: List[str],
    top_n: int,
) -> pd.DataFrame:
    """Build a signals DataFrame: top N current + any exits from prev holdings."""
    curr = select_top_n(scores, top_n)
    diff = diff_holdings(prev_holdings, curr)

    rows = []
    for sym in curr:
        action = "ENTER" if sym in diff["enter"] else "HOLD"
        rows.append({
            "symbol": sym,
            "score": scores.get(sym),
            "action": action,
        })
    for sym in diff["exit"]:
        rows.append({
            "symbol": sym,
            "score": scores.get(sym),
            "action": "EXIT",
        })

    df = pd.DataFrame(rows)
    # Sort: ENTER and HOLD first (by score desc), then EXIT
    order = {"ENTER": 0, "HOLD": 0, "EXIT": 1}
    df["_order"] = df["action"].map(order)
    df = df.sort_values(
        ["_order", "score"], ascending=[True, False]
    ).drop(columns="_order").reset_index(drop=True)
    return df
