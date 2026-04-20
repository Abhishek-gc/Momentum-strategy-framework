"""CLI for the Momentum Strategy Framework.

Usage:
    python main.py --mode backtest --start 2020-01-01 --end 2026-01-23
    python main.py --mode live
"""
import argparse
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd

import config
from data.loader import load_prices, update_prices
from data.upstox_client import UpstoxClient, download_instrument_map
from universe.index_composition import get_universe_for_date
from signals.momentum import compute_momentum_scores, select_top_n
from backtest.engine import run_backtest
from backtest.benchmark import fetch_nifty200_benchmark, compute_benchmark_returns, resample_benchmark_monthly
from reporting.visualizations import (
    plot_equity_curve,
    plot_monthly_returns_heatmap,
    plot_drawdown,
    plot_rolling_sharpe,
)
from reporting.excel_export import write_backtest_excel
from live.signals import build_signals_frame


def ensure_output_dir() -> Path:
    config.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    return config.OUTPUT_DIR


def update_data_if_possible() -> None:
    """Attempt to pull fresh prices via Upstox. Skip silently if no token."""
    if not config.UPSTOX_ACCESS_TOKEN:
        print("[info] UPSTOX_ACCESS_TOKEN not set; skipping data refresh.")
        return
    try:
        client = UpstoxClient(access_token=config.UPSTOX_ACCESS_TOKEN)
        instrument_map = download_instrument_map()
        update_prices(config.DATA_PATH, client, instrument_map)
        print("[info] Prices updated from Upstox.")
    except Exception as exc:
        print(f"[warn] Upstox update failed: {exc}")


def _generate_live_signals(prices: pd.DataFrame) -> pd.DataFrame:
    """Generate current month live signals for the backtest Excel Sheet 4."""
    last_date = prices["date"].max()
    try:
        universe = get_universe_for_date(config.COMPOSITION_PATH, last_date)
        scores = compute_momentum_scores(
            prices, universe, last_date,
            config.MOMENTUM_WEIGHTS, config.LOOKBACK_MONTHS,
        )
        prev_month = (last_date - pd.DateOffset(months=1)).to_period("M").to_timestamp()
        prev_dates = [d for d in prices["date"].unique()
                      if pd.Timestamp(d).month == prev_month.month
                      and pd.Timestamp(d).year == prev_month.year]
        if prev_dates:
            prev_rebal = max(prev_dates)
            prev_universe = get_universe_for_date(config.COMPOSITION_PATH, prev_rebal)
            prev_scores = compute_momentum_scores(
                prices, prev_universe, prev_rebal,
                config.MOMENTUM_WEIGHTS, config.LOOKBACK_MONTHS,
            )
            prev_holdings = select_top_n(prev_scores, config.TOP_N)
        else:
            prev_holdings = []
        return build_signals_frame(scores, prev_holdings, config.TOP_N)
    except Exception as exc:
        print(f"[warn] Could not generate live signals for Excel: {exc}")
        return pd.DataFrame()


def run_backtest_mode(start: str, end: str) -> None:
    update_data_if_possible()
    output_dir = ensure_output_dir()

    prices = load_prices(config.DATA_PATH)
    print(f"[info] Loaded {len(prices)} price rows, "
          f"{prices['symbol'].nunique()} symbols.")

    result = run_backtest(
        prices=prices,
        composition_path=config.COMPOSITION_PATH,
        start=start,
        end=end,
    )

    try:
        bench = fetch_nifty200_benchmark(pd.Timestamp(start), pd.Timestamp(end))
        bench_returns = resample_benchmark_monthly(bench)
        bench_equity = bench.set_index("date")["close"]
    except Exception as exc:
        print(f"[warn] Benchmark fetch failed: {exc}")
        bench_returns = pd.Series(dtype=float)
        bench_equity = pd.Series(dtype=float)

    # Re-compute metrics with benchmark for accurate win_rate
    if not bench_returns.empty:
        from backtest.engine import compute_metrics
        result.metrics = compute_metrics(result.monthly_returns, benchmark_returns=bench_returns)

    stamp = datetime.now().strftime("%Y-%m-%d")
    plot_equity_curve(
        result.equity_curve, bench_equity, output_dir / f"equity_{stamp}.png"
    )
    plot_monthly_returns_heatmap(
        result.monthly_returns, output_dir / f"heatmap_{stamp}.png"
    )
    plot_drawdown(result.monthly_returns, output_dir / f"drawdown_{stamp}.png")
    plot_rolling_sharpe(
        result.monthly_returns, output_path=output_dir / f"sharpe_{stamp}.png"
    )

    # Generate live signals for Sheet 4
    live_signals_df = _generate_live_signals(prices)

    write_backtest_excel(
        output_path=output_dir / f"backtest_{stamp}.xlsx",
        metrics=result.metrics,
        monthly_returns=result.monthly_returns,
        benchmark_returns=bench_returns,
        holdings_log=result.holdings_log,
        live_signals=live_signals_df,
    )

    print("\n=== Backtest Results ===")
    for k, v in result.metrics.items():
        print(f"  {k}: {v}")
    print(f"\nOutputs written to {output_dir}")


def run_live_mode() -> None:
    update_data_if_possible()
    output_dir = ensure_output_dir()

    prices = load_prices(config.DATA_PATH)
    last_date = prices["date"].max()

    universe = get_universe_for_date(config.COMPOSITION_PATH, last_date)
    scores = compute_momentum_scores(
        prices, universe, last_date,
        config.MOMENTUM_WEIGHTS, config.LOOKBACK_MONTHS,
    )

    # Determine previous month's holdings
    prev_month = (last_date - pd.DateOffset(months=1)).to_period("M").to_timestamp()
    prev_dates = [d for d in prices["date"].unique()
                  if pd.Timestamp(d).month == prev_month.month
                  and pd.Timestamp(d).year == prev_month.year]
    if prev_dates:
        prev_rebal = max(prev_dates)
        prev_universe = get_universe_for_date(config.COMPOSITION_PATH, prev_rebal)
        prev_scores = compute_momentum_scores(
            prices, prev_universe, prev_rebal,
            config.MOMENTUM_WEIGHTS, config.LOOKBACK_MONTHS,
        )
        prev_holdings = select_top_n(prev_scores, config.TOP_N)
    else:
        prev_holdings = []

    signals_df = build_signals_frame(scores, prev_holdings, config.TOP_N)

    stamp = datetime.now().strftime("%Y-%m-%d")
    out = output_dir / f"live_signals_{stamp}.xlsx"
    with pd.ExcelWriter(out, engine="openpyxl") as w:
        signals_df.to_excel(w, sheet_name="Live Signals", index=False)

    print("\n=== Live Signals ===")
    print(signals_df.to_string(index=False))
    print(f"\nWritten to {out}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Momentum Strategy Framework")
    parser.add_argument(
        "--mode", required=True, choices=["backtest", "live"],
        help="Run a historical backtest or generate live signals.",
    )
    parser.add_argument("--start", default="2020-01-01", help="Backtest start date (YYYY-MM-DD)")
    parser.add_argument("--end", default=None, help="Backtest end date (YYYY-MM-DD)")
    args = parser.parse_args()

    if args.mode == "backtest":
        end = args.end or datetime.now().strftime("%Y-%m-%d")
        run_backtest_mode(args.start, end)
    else:
        run_live_mode()
    return 0


if __name__ == "__main__":
    sys.exit(main())
