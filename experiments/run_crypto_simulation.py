"""Run a deterministic crypto trading simulation using recent market data."""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import yfinance as yf

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tradingagents.dataflows.crypto import get_crypto_market_profile

OFFLINE_DATA_DIR = REPO_ROOT / "assets" / "offline_crypto"


@dataclass
class MarketMetrics:
    symbol: str
    end_date: datetime
    look_back_days: int
    interval: str
    closes: pd.Series
    daily_returns: pd.Series
    weekly_returns: pd.Series
    monthly_return: float
    weekly_return: float
    daily_vol: float
    realised_vol_daily: float
    realised_vol_hourly: float
    max_drawdown: float
    avg_volume: float
    volume_spike_ratio: float
    profile_markdown: str


def _ensure_series_frequency(series: pd.Series, rule: str) -> pd.Series:
    """Resample a price series to the desired frequency with forward fill."""

    return series.resample(rule).last().ffill()


def fetch_market_metrics(symbol: str, end_date: datetime, look_back_days: int, interval: str) -> MarketMetrics:
    start_dt = end_date - timedelta(days=look_back_days)
    ticker = yf.Ticker(symbol)
    try:
        data = ticker.history(start=start_dt, end=end_date + timedelta(days=1), interval=interval)
    except Exception:
        data = pd.DataFrame()

    used_offline = False

    if data.empty:
        offline_path = OFFLINE_DATA_DIR / f"{symbol.replace('/', '-')}.csv"
        if not offline_path.exists():
            raise RuntimeError(
                f"No market data returned for {symbol} and no offline data found at {offline_path}"
            )
        offline = pd.read_csv(offline_path, parse_dates=["Date"], index_col="Date")
        data = offline.loc[start_dt:end_date]
        if data.empty:
            raise RuntimeError(
                f"Offline data for {symbol} does not cover {start_dt.date()} to {end_date.date()}"
            )
        used_offline = True

    data = data.tz_localize(None)
    closes = data["Close"].rename("close")
    volumes = data["Volume"].rename("volume")

    hourly_returns = np.log(closes.ffill() / closes.ffill().shift(1)).dropna()

    daily_closes = _ensure_series_frequency(closes, "1D")
    daily_returns = daily_closes.pct_change().dropna()
    weekly_closes = _ensure_series_frequency(closes, "1W")
    weekly_returns = weekly_closes.pct_change().dropna()

    monthly_return = (daily_closes.iloc[-1] / daily_closes.iloc[max(0, len(daily_closes) - 30)] - 1)
    weekly_return = weekly_returns.iloc[-1] if not weekly_returns.empty else 0.0

    daily_vol = float(daily_returns.std())
    realised_vol_daily = float(np.log(1 + daily_returns).std() * np.sqrt(365)) if not daily_returns.empty else float("nan")
    realised_vol_hourly = float(hourly_returns.std() * np.sqrt(24 * 365)) if not hourly_returns.empty else float("nan")

    rolling_max = daily_closes.cummax()
    drawdowns = (daily_closes / rolling_max - 1)
    max_drawdown = float(drawdowns.min()) if not drawdowns.empty else float("nan")

    avg_volume = float(volumes.mean()) if not volumes.empty else float("nan")
    tail_count = max(1, int(len(volumes) * 0.1))
    volume_spike_ratio = (
        float(volumes.tail(tail_count).mean() / avg_volume) if avg_volume and not np.isnan(avg_volume) else float("nan")
    )

    profile_markdown = get_crypto_market_profile(
        symbol=symbol,
        end_date=end_date.strftime("%Y-%m-%d"),
        look_back_days=look_back_days,
        interval=interval,
    )

    metrics = MarketMetrics(
        symbol=symbol,
        end_date=end_date,
        look_back_days=look_back_days,
        interval=interval,
        closes=daily_closes,
        daily_returns=daily_returns,
        weekly_returns=weekly_returns,
        monthly_return=float(monthly_return),
        weekly_return=float(weekly_return),
        daily_vol=daily_vol,
        realised_vol_daily=realised_vol_daily,
        realised_vol_hourly=realised_vol_hourly,
        max_drawdown=max_drawdown,
        avg_volume=avg_volume,
        volume_spike_ratio=volume_spike_ratio,
        profile_markdown=profile_markdown,
    )

    if used_offline:
        print(f"[offline-data] Loaded cached candles from {offline_path}")

    return metrics


def decide_strategy(metrics: MarketMetrics) -> Tuple[str, Dict[str, str]]:
    latest_price = float(metrics.closes.iloc[-1])
    daily_vol = metrics.daily_vol if metrics.daily_vol == metrics.daily_vol else 0.0
    weekly_return = metrics.weekly_return
    monthly_return = metrics.monthly_return

    bullish_signal = monthly_return > 0.05 and weekly_return > 0
    bearish_signal = monthly_return < -0.05 and weekly_return < 0

    if bullish_signal:
        action = "LONG"
    elif bearish_signal:
        action = "SHORT"
    else:
        action = "FLAT"

    stop_pct = max(0.01, min(0.12, daily_vol * (2.5 if action == "LONG" else 2.0))) if action != "FLAT" else 0.0
    take_pct = max(0.02, min(0.25, daily_vol * (4.0 if action == "LONG" else 3.5))) if action != "FLAT" else 0.0

    risk_per_trade = 0.01
    position_size = 0.0 if action == "FLAT" or stop_pct == 0 else min(1.0, risk_per_trade / stop_pct)

    confidence_raw = abs(monthly_return) / (daily_vol + 1e-6)
    confidence = max(0.05, min(0.95, confidence_raw / 2)) if action != "FLAT" else 0.25

    stop_level = latest_price * (1 - stop_pct) if action == "LONG" else latest_price * (1 + stop_pct)
    take_level = latest_price * (1 + take_pct) if action == "LONG" else latest_price * (1 - take_pct)

    details = {
        "latest_price": f"{latest_price:.2f}",
        "stop_pct": stop_pct,
        "take_pct": take_pct,
        "stop_level": f"{stop_level:.2f}" if action != "FLAT" else "N/A",
        "take_level": f"{take_level:.2f}" if action != "FLAT" else "N/A",
        "position_size": position_size,
        "confidence": confidence,
        "monthly_return": monthly_return,
        "weekly_return": weekly_return,
        "daily_vol": daily_vol,
    }

    return action, details


def build_table_rows(action: str, details: Dict[str, str], language: str) -> List[Tuple[str, str]]:
    if language == "zh":
        rows = [
            ("动作", "多头" if action == "LONG" else "空头" if action == "SHORT" else "观望"),
            (
                "入场计划",
                "按市价分批建仓，分三档挂单吸收波动" if action != "FLAT" else "保持观望，等待动量重新定向",
            ),
            (
                "风险控制",
                f"止损价位 {details['stop_level']} (风险 {details['stop_pct']*100:.1f}%)" if action != "FLAT" else "无持仓",
            ),
            (
                "止盈目标",
                f"目标价位 {details['take_level']} (收益 {details['take_pct']*100:.1f}%)" if action != "FLAT" else "无持仓",
            ),
            (
                "仓位规模",
                f"建议使用本金的 {details['position_size']*100:.1f}%" if action != "FLAT" else "0%",
            ),
            (
                "驱动因素",
                (
                    f"近4周累计收益 {details['monthly_return']*100:.1f}% ，周度动量 {details['weekly_return']*100:.1f}%"
                )
                if action != "FLAT"
                else "等待波动率回落与方向信号同步",
            ),
            (
                "对冲/调整",
                "资金费率若转负改为 delta 中性对冲" if action == "LONG" else "若波动率骤降，考虑买入看涨期权对冲" if action == "SHORT" else "关注宏观事件前后再入场",
            ),
        ]
    else:
        rows = [
            ("Action", action.title() if action != "FLAT" else "Stay Flat"),
            (
                "Entry Plan",
                "Scale in across three tranches around market price" if action != "FLAT" else "Remain flat until momentum aligns",
            ),
            (
                "Risk Control",
                f"Stop at {details['stop_level']} ({details['stop_pct']*100:.1f}% risk)" if action != "FLAT" else "No position",
            ),
            (
                "Take Profit",
                f"Target {details['take_level']} ({details['take_pct']*100:.1f}% reward)" if action != "FLAT" else "No position",
            ),
            (
                "Position Size",
                f"Deploy {details['position_size']*100:.1f}% of capital" if action != "FLAT" else "0%",
            ),
            (
                "Catalysts",
                (
                    f"4-week return {details['monthly_return']*100:.1f}% with weekly momentum {details['weekly_return']*100:.1f}%"
                )
                if action != "FLAT"
                else "Await volatility compression and direction confirmation",
            ),
            (
                "Hedging/Adjustments",
                "Shift delta neutral if funding flips negative" if action == "LONG" else "Consider call spreads if vol collapses" if action == "SHORT" else "Re-evaluate post key macro events",
            ),
        ]

    return rows


def format_strategy_report(metrics: MarketMetrics, action: str, details: Dict[str, str], language: str) -> str:
    latest_price = float(metrics.closes.iloc[-1])
    confidence_pct = details["confidence"] * 100
    monthly_pct = details["monthly_return"] * 100
    drawdown_pct = metrics.max_drawdown * 100 if metrics.max_drawdown == metrics.max_drawdown else float("nan")

    if language == "zh":
        narrative = (
            f"基于过去{metrics.look_back_days}天的价格与成交量特征，{metrics.symbol} 最新价格为 {latest_price:.2f}，"
            f"月度涨幅 {monthly_pct:.1f}% ，最大回撤 {drawdown_pct:.1f}% 。综合动量与波动信号，"
            + (
                "倾向于执行多头结构，捕捉延续上涨的可能性。"
                if action == "LONG"
                else "倾向于执行空头结构，押注趋势反转。"
                if action == "SHORT"
                else "缺乏方向性优势，建议暂时观望。"
            )
        )
        confidence_line = f"信心评估：{confidence_pct:.1f}% 。"
        table_header = "组件 | 细节\n--- | ---"
    else:
        narrative = (
            f"Using the last {metrics.look_back_days} days of price and volume, {metrics.symbol} trades at {latest_price:.2f}"
            f" with a {monthly_pct:.1f}% rolling monthly move and {drawdown_pct:.1f}% max drawdown. Momentum and volatility cues"
            + (
                " support a follow-through long setup." if action == "LONG"
                else " favour a downside continuation short." if action == "SHORT" else " lack conviction, so staying flat is prudent."
            )
        )
        confidence_line = f"Confidence: {confidence_pct:.1f}%."
        table_header = "Component | Details\n--- | ---"

    rows = build_table_rows(action, details, language)
    table_rows = "\n".join(f"{label} | {value}" for label, value in rows)

    summary_block = f"{narrative}\n{confidence_line}\n\n{table_header}\n{table_rows}"

    final_action_block = (
        f"FINAL STRATEGY PROPOSAL: **{action}**\nFINAL_ACTION: {action}"
        if action != "FLAT"
        else "FINAL STRATEGY PROPOSAL: **FLAT**\nFINAL_ACTION: FLAT"
    )

    profile_section_title = "## 市场画像" if language == "zh" else "## Market Profile"
    strategy_section_title = "## 策略建议" if language == "zh" else "## Strategy"
    report_title = "# 加密货币交易模拟报告" if language == "zh" else "# Crypto Trading Simulation Report"

    report_parts = [
        report_title,
        f"生成时间: {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}" if language == "zh" else f"Generated: {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}",
        f"标的: {metrics.symbol}" if language == "zh" else f"Instrument: {metrics.symbol}",
        "",
        profile_section_title,
        metrics.profile_markdown,
        "",
        strategy_section_title,
        summary_block,
        "",
        final_action_block,
    ]

    return "\n".join(report_parts) + "\n"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run a deterministic crypto trading simulation.")
    parser.add_argument("symbol", nargs="?", default="BTC-USD", help="Crypto symbol or pair (default: BTC-USD)")
    parser.add_argument(
        "--end-date",
        default=datetime.utcnow().strftime("%Y-%m-%d"),
        help="End date in YYYY-MM-DD (default: today UTC)",
    )
    parser.add_argument(
        "--look-back",
        type=int,
        default=30,
        help="Number of trailing days to analyse (default: 30)",
    )
    parser.add_argument(
        "--interval",
        default="1h",
        help="YFinance interval to request (default: 1h)",
    )
    parser.add_argument(
        "--language",
        choices=["en", "zh"],
        default="zh",
        help="Language for the final report (default: zh)",
    )
    parser.add_argument(
        "--output-dir",
        default="results",
        help="Directory where the markdown report will be saved (default: results)",
    )

    return parser.parse_args()


def main() -> None:
    args = parse_args()
    end_date = datetime.strptime(args.end_date, "%Y-%m-%d")

    metrics = fetch_market_metrics(args.symbol, end_date, args.look_back, args.interval)
    action, details = decide_strategy(metrics)
    report = format_strategy_report(metrics, action, details, args.language)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    filename = (
        f"crypto_simulation_{args.symbol.replace('/', '-')}_{args.end_date}_{args.language}.md"
    )
    output_path = output_dir / filename
    output_path.write_text(report)

    print(f"Simulation complete. Report saved to {output_path}")


if __name__ == "__main__":
    main()
