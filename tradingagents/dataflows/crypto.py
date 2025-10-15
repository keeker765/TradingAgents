"""Utility functions optimized for cryptocurrency market data."""

from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path
from typing import Annotated

import numpy as np
import pandas as pd
import yfinance as yf


OFFLINE_CRYPTO_DIR = Path(__file__).resolve().parents[2] / "assets" / "offline_crypto"


def _ensure_datetime(date_str: str) -> datetime:
    """Convert an ISO formatted string to ``datetime``.

    Raises:
        ValueError: If the date string cannot be parsed.
    """

    return datetime.strptime(date_str, "%Y-%m-%d")


def _format_markdown_table(df: pd.DataFrame) -> str:
    """Format a dataframe as a Markdown table with rounded values."""

    rounded = df.copy()
    for column in rounded.select_dtypes(include=[np.number]):
        rounded[column] = rounded[column].map(lambda x: round(x, 4))

    headers = list(rounded.columns)
    header_row = " | ".join(headers)
    separator = " | ".join(["---"] * len(headers))

    data_rows = []
    for _, row in rounded.iterrows():
        data_rows.append(" | ".join(str(item) for item in row.values))

    return "\n".join([header_row, separator, *data_rows])


def _calculate_realized_volatility(returns: pd.Series, periods_per_year: int) -> float:
    """Return annualised realized volatility from a series of log returns."""

    if returns.empty:
        return float("nan")
    return returns.std() * np.sqrt(periods_per_year)


def _format_summary_line(label: str, value: float, suffix: str = "") -> str:
    if pd.isna(value):
        return f"- {label}: N/A"
    return f"- {label}: {value:.2f}{suffix}"


def get_crypto_market_profile(
    symbol: Annotated[str, "Crypto symbol or pair, e.g. BTC-USD"],
    end_date: Annotated[str, "End date in yyyy-mm-dd format"],
    look_back_days: Annotated[int, "Number of days to analyse"],
    interval: Annotated[str, "YFinance interval such as 1h or 4h"] = "1h",
) -> str:
    """Generate a compact market profile for a crypto asset.

    The profile includes realised volatility, drawdown statistics, volume trends
    and a short performance breakdown so the language model can reason about
    the behaviour of 24/7 markets without overwhelming the context window.
    """

    end_dt = _ensure_datetime(end_date)
    start_dt = end_dt - timedelta(days=look_back_days)

    ticker = yf.Ticker(symbol)
    try:
        data = ticker.history(start=start_dt, end=end_dt + timedelta(days=1), interval=interval)
    except Exception:
        data = pd.DataFrame()

    if data.empty:
        offline_path = OFFLINE_CRYPTO_DIR / f"{symbol.replace('/', '-')}.csv"
        if not offline_path.exists():
            return (
                f"No crypto market data available for {symbol} between "
                f"{start_dt.date()} and {end_dt.date()} using interval {interval}."
            )
        offline = pd.read_csv(offline_path, parse_dates=["Date"], index_col="Date")
        data = offline.loc[start_dt:end_dt]
        if data.empty:
            return (
                f"Offline crypto market data for {symbol} does not cover "
                f"{start_dt.date()} to {end_dt.date()}."
            )

    data = data.tz_localize(None)
    data = data.rename(columns=str.title)

    data["Return"] = np.log(data["Close"].ffill() / data["Close"].ffill().shift(1))
    data.dropna(inplace=True)

    # Performance metrics
    total_return = (data["Close"].iloc[-1] / data["Close"].iloc[0] - 1) * 100
    max_close = data["Close"].cummax()
    drawdowns = (data["Close"] / max_close - 1) * 100
    max_drawdown = drawdowns.min()
    daily_returns = data["Close"].resample("1D").last().pct_change().dropna()
    weekly_returns = data["Close"].resample("1W").last().pct_change().dropna()

    realised_vol_hourly = _calculate_realized_volatility(data["Return"], 24 * 365)
    realised_vol_daily = _calculate_realized_volatility(np.log(1 + daily_returns), 365)

    avg_volume = data["Volume"].mean()
    volume_spike_ratio = (
        data["Volume"].tail(int(len(data) * 0.1)).mean() / avg_volume if avg_volume else float("nan")
    )

    # Construct compact trend snapshot table
    recent_close = data["Close"].resample("1D").last().tail(5)
    change_pct = recent_close.pct_change().fillna(0) * 100
    trend_df = pd.DataFrame(
        {
            "Date": recent_close.index.strftime("%Y-%m-%d"),
            "Close": recent_close.values,
            "% Change": change_pct.round(2).values,
        }
    )

    summary_lines = [
        f"Crypto Market Profile for {symbol} ({start_dt.date()} → {end_dt.date()})",
        _format_summary_line("Total return", total_return, "%"),
        _format_summary_line("Maximum drawdown", max_drawdown, "%"),
        _format_summary_line("Hourly realised volatility", realised_vol_hourly * 100, "%"),
        _format_summary_line("Daily realised volatility", realised_vol_daily * 100, "%"),
        _format_summary_line("Average volume", avg_volume, " units"),
        _format_summary_line("Latest volume spike ratio", volume_spike_ratio),
        _format_summary_line("7-day compounded return", (1 + daily_returns.tail(7)).prod() - 1, "%"),
        _format_summary_line("4-week compounded return", (1 + weekly_returns.tail(4)).prod() - 1, "%"),
    ]

    markdown_table = _format_markdown_table(trend_df)

    return "\n".join(summary_lines) + "\n\nRecent daily closes:\n" + markdown_table

