"""Matplotlib-based charts for backtest reporting."""
from pathlib import Path
from typing import Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


def plot_equity_curve(
    equity: pd.Series,
    benchmark: Optional[pd.Series] = None,
    output_path: Optional[Path] = None,
) -> None:
    """Plot portfolio equity curve vs optional benchmark."""
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.plot(equity.index, equity.values, label="Portfolio", linewidth=2)
    if benchmark is not None and not benchmark.empty:
        scaled = benchmark / benchmark.iloc[0] * equity.iloc[0]
        ax.plot(scaled.index, scaled.values, label="Nifty 200", linewidth=2, alpha=0.7)
    ax.set_title("Equity Curve — Portfolio vs Nifty 200")
    ax.set_xlabel("Date")
    ax.set_ylabel("Portfolio Value (₹)")
    ax.legend()
    ax.grid(True, alpha=0.3)
    if output_path:
        fig.savefig(output_path, dpi=120, bbox_inches="tight")
    plt.close(fig)


def plot_monthly_returns_heatmap(
    monthly_returns: pd.Series, output_path: Optional[Path] = None
) -> None:
    """Heatmap: rows = year, columns = month, values = return %."""
    df = monthly_returns.to_frame("return")
    df["year"] = df.index.year
    df["month"] = df.index.month
    pivot = df.pivot(index="year", columns="month", values="return")

    fig, ax = plt.subplots(figsize=(12, 6))
    sns.heatmap(
        pivot * 100, annot=True, fmt=".1f", cmap="RdYlGn",
        center=0, cbar_kws={"label": "Return %"}, ax=ax,
    )
    ax.set_title("Monthly Returns Heatmap (%)")
    if output_path:
        fig.savefig(output_path, dpi=120, bbox_inches="tight")
    plt.close(fig)


def plot_drawdown(
    monthly_returns: pd.Series, output_path: Optional[Path] = None
) -> None:
    """Drawdown chart (underwater plot)."""
    cumulative = (1 + monthly_returns).cumprod()
    running_max = cumulative.cummax()
    dd = (cumulative - running_max) / running_max

    fig, ax = plt.subplots(figsize=(12, 4))
    ax.fill_between(dd.index, dd.values * 100, 0, color="red", alpha=0.4)
    ax.set_title("Drawdown (%)")
    ax.set_xlabel("Date")
    ax.set_ylabel("Drawdown %")
    ax.grid(True, alpha=0.3)
    if output_path:
        fig.savefig(output_path, dpi=120, bbox_inches="tight")
    plt.close(fig)


def plot_rolling_sharpe(
    monthly_returns: pd.Series,
    window_months: int = 12,
    risk_free_annual: float = 0.06,
    output_path: Optional[Path] = None,
) -> None:
    """Rolling 12-month annualised Sharpe ratio."""
    rf_monthly = risk_free_annual / 12
    excess = monthly_returns - rf_monthly
    rolling_mean = excess.rolling(window_months).mean()
    rolling_std = monthly_returns.rolling(window_months).std()
    rolling_sharpe = (rolling_mean / rolling_std) * np.sqrt(12)

    fig, ax = plt.subplots(figsize=(12, 4))
    ax.plot(rolling_sharpe.index, rolling_sharpe.values, linewidth=2)
    ax.axhline(0, color="black", linewidth=0.5)
    ax.set_title(f"Rolling {window_months}-Month Sharpe Ratio")
    ax.set_xlabel("Date")
    ax.set_ylabel("Sharpe")
    ax.grid(True, alpha=0.3)
    if output_path:
        fig.savefig(output_path, dpi=120, bbox_inches="tight")
    plt.close(fig)
