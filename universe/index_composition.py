"""Load and query Nifty 200 monthly index composition."""
from pathlib import Path
from typing import List, Union

import pandas as pd


def load_composition(path: Union[str, Path]) -> pd.DataFrame:
    """Load composition CSV with columns [date, symbol]."""
    df = pd.read_csv(path, parse_dates=["date"])
    df = df[["date", "symbol"]]
    return df


def get_universe_for_date(
    path: Union[str, Path],
    as_of: pd.Timestamp,
) -> List[str]:
    """Return the list of Nifty 200 constituents valid on `as_of`.

    Uses the most recent composition entry with date <= as_of.
    """
    df = load_composition(path)
    valid_dates = df[df["date"] <= as_of]["date"].unique()
    if len(valid_dates) == 0:
        raise ValueError(
            f"No composition data on or before {as_of.date()}"
        )
    latest_date = max(valid_dates)
    symbols = df[df["date"] == latest_date]["symbol"].tolist()
    return symbols
