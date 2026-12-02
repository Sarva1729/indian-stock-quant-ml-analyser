"""Automated CLI scanner for daily NSE EOD reports & optional Telegram alerts."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import requests

# Ensure project root on sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.analysis.news_sentiment import analyze_stock_news
from src.analysis.scoring import scan_universe
from src.config import DEFAULT_UNIVERSE_NAME, STRATEGY_PRESETS
from src.data.market_data import fetch_benchmarks, fetch_ohlcv_batch
from src.data.news import fetch_news_batch
from src.data.universe import load_universe


def send_telegram_message(text: str) -> bool:
    token = os.environ.get("TELEGRAM_BOT_TOKEN", "").strip()
    chat_id = os.environ.get("TELEGRAM_CHAT_ID", "").strip()
    if not token or not chat_id:
        return False
    try:
        r = requests.post(
            f"https://api.telegram.org/bot{token}/sendMessage",
            json={"chat_id": chat_id, "text": text, "parse_mode": "Markdown"},
            timeout=10,
        )
        return r.status_code == 200
    except Exception:
        return False


def main() -> None:
    parser = argparse.ArgumentParser(description="Run daily NSE quant + news scan.")
    parser.add_argument("--universe", default=DEFAULT_UNIVERSE_NAME, help="Universe name from src.config.UNIVERSES")
    parser.add_argument("--preset", default="Balanced Quant (All-Rounder)", help="Strategy preset")
    parser.add_argument("--top", type=int, default=10, help="Number of top picks to output")
    parser.add_argument("--with-news", action="store_true", help="Scan live news for top 25 technical picks")
    parser.add_argument("--telegram", action="store_true", help="Send summary via TELEGRAM_BOT_TOKEN & TELEGRAM_CHAT_ID")
    args = parser.parse_args()

    uni_df, src = load_universe(args.universe)
    bm = fetch_benchmarks()
    ohlcv = fetch_ohlcv_batch(uni_df["symbol"].tolist())
    weights = STRATEGY_PRESETS.get(args.preset, STRATEGY_PRESETS["Balanced Quant (All-Rounder)"])["weights"]

    board = scan_universe(uni_df, ohlcv, benchmark_df=bm.get("NIFTY_50"), weights=weights)
    if args.with_news and not board.empty:
        top_syms = board["Symbol"].head(25).tolist()
        name_map = dict(zip(uni_df["symbol"], uni_df["company_name"]))
        raw_news = fetch_news_batch([(s, name_map.get(s, s)) for s in top_syms], force_refresh=True)
        news_map = {s: analyze_stock_news(items) for s, items in raw_news.items()}
        board = scan_universe(uni_df, ohlcv, benchmark_df=bm.get("NIFTY_50"), weights=weights, news_map=news_map)

    top_df = board.head(args.top)
    cols = ["Rank", "Symbol", "Price", "1D %", "Quant Score", "Rating", "RSI(14)", "News", "Catalysts", "Red Flags"]
    print(f"\n=== Daily Scan ({args.universe} | source={src} | preset={args.preset}) ===")
    print(top_df[cols].to_string(index=False))

    if args.telegram and not top_df.empty:
        lines = [f"*NSE Daily Top Picks ({args.preset})*"]
        for r in top_df.to_dict("records"):
            lines.append(f"{r['Rank']}. `{r['Symbol']}` ₹{r['Price']} | Score {r['Quant Score']} ({r['Rating']})")
        sent = send_telegram_message("\n".join(lines))
        print("Telegram alert sent:", sent)


if __name__ == "__main__":
    main()
