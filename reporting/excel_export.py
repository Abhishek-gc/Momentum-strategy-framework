"""Multi-sheet Excel export for backtest results and live signals."""
from pathlib import Path
from typing import Dict, Optional

import pandas as pd


def write_backtest_excel(
    output_path: Path,
    metrics: Dict[str, float],
    monthly_returns: pd.Series,
    benchmark_returns: Optional[pd.Series],
    holdings_log: pd.DataFrame,
    live_signals: Optional[pd.DataFrame] = None,
) -> None:
    """Write backtest results to a 4-sheet Excel workbook."""
    with pd.ExcelWriter(output_path, engine="openpyxl") as writer:
        # Sheet 1: Summary
        summary_df = pd.DataFrame(
            [{"metric": k, "value": v} for k, v in metrics.items()]
        )
        summary_df.to_excel(writer, sheet_name="Summary", index=False)

        # Sheet 2: Monthly Returns
        mr = monthly_returns.to_frame("portfolio_return")
        if benchmark_returns is not None and not benchmark_returns.empty:
            aligned = benchmark_returns.reindex(mr.index).fillna(0)
            mr["benchmark_return"] = aligned
            mr["excess_return"] = mr["portfolio_return"] - mr["benchmark_return"]
        mr.index.name = "date"
        mr.reset_index().to_excel(writer, sheet_name="Monthly Returns", index=False)

        # Sheet 3: Holdings
        holdings_log.to_excel(writer, sheet_name="Holdings", index=False)

        # Sheet 4: Live Signals
        if live_signals is not None:
            live_signals.to_excel(writer, sheet_name="Live Signals", index=False)
        else:
            pd.DataFrame().to_excel(writer, sheet_name="Live Signals", index=False)
