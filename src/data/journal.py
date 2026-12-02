"""Persistent Paper Trading Journal for tracking simulated swing trades and discipline."""

from __future__ import annotations

import json
import uuid
from datetime import datetime
from typing import Any, Dict, List, Optional

import pandas as pd

from src.config import JOURNAL_FILE


def load_paper_trades() -> List[Dict[str, Any]]:
    if not JOURNAL_FILE.exists():
        return []
    try:
        with open(JOURNAL_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, list) else []
    except Exception:
        return []


def save_paper_trades(trades: List[Dict[str, Any]]) -> None:
    JOURNAL_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(JOURNAL_FILE, "w", encoding="utf-8") as f:
        json.dump(trades, f, indent=2)


def open_paper_trade(
    symbol: str,
    entry_price: float,
    shares: int,
    stop_loss: float,
    target_1: float,
    notes: str = "",
) -> Dict[str, Any]:
    trades = load_paper_trades()
    trade = {
        "id": str(uuid.uuid4())[:8],
        "symbol": symbol.strip().upper(),
        "status": "OPEN",
        "entry_date": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "entry_price": round(float(entry_price), 2),
        "shares": int(max(1, shares)),
        "stop_loss": round(float(stop_loss), 2),
        "target_1": round(float(target_1), 2),
        "exit_date": None,
        "exit_price": None,
        "notes": notes,
    }
    trades.append(trade)
    save_paper_trades(trades)
    return trade


def close_paper_trade(trade_id: str, exit_price: float) -> Optional[Dict[str, Any]]:
    trades = load_paper_trades()
    updated = None
    for t in trades:
        if t.get("id") == trade_id and t.get("status") == "OPEN":
            t["status"] = "CLOSED"
            t["exit_date"] = datetime.now().strftime("%Y-%m-%d %H:%M")
            t["exit_price"] = round(float(exit_price), 2)
            updated = t
            break
    if updated is not None:
        save_paper_trades(trades)
    return updated


def compute_paper_portfolio_summary(ohlcv_map: Dict[str, pd.DataFrame]) -> Dict[str, Any]:
    """Compute live MTM P&L for open trades and realized stats for closed trades."""
    trades = load_paper_trades()
    open_rows: List[Dict[str, Any]] = []
    closed_rows: List[Dict[str, Any]] = []

    for t in trades:
        sym = t["symbol"]
        qty = int(t["shares"])
        entry = float(t["entry_price"])
        if t.get("status") == "OPEN":
            curr = float(ohlcv_map[sym]["Close"].iloc[-1]) if sym in ohlcv_map and not ohlcv_map[sym].empty else entry
            pnl = (curr - entry) * qty
            pnl_pct = ((curr / entry) - 1.0) * 100.0 if entry > 0 else 0.0
            sl_hit = curr <= float(t["stop_loss"])
            tp_hit = curr >= float(t["target_1"])
            alert = "STOP HIT" if sl_hit else ("TARGET HIT" if tp_hit else "ACTIVE")
            open_rows.append(
                {
                    "ID": t["id"],
                    "Symbol": sym,
                    "Entry Date": t["entry_date"],
                    "Qty": qty,
                    "Entry (₹)": entry,
                    "Current (₹)": round(curr, 2),
                    "Stop (₹)": t["stop_loss"],
                    "Target (₹)": t["target_1"],
                    "MTM P&L (₹)": round(pnl, 2),
                    "MTM %": round(pnl_pct, 2),
                    "Status": alert,
                }
            )
        else:
            exit_px = float(t.get("exit_price") or entry)
            pnl = (exit_px - entry) * qty
            pnl_pct = ((exit_px / entry) - 1.0) * 100.0 if entry > 0 else 0.0
            closed_rows.append(
                {
                    "ID": t["id"],
                    "Symbol": sym,
                    "Entry Date": t["entry_date"],
                    "Exit Date": t.get("exit_date"),
                    "Qty": qty,
                    "Entry (₹)": entry,
                    "Exit (₹)": exit_px,
                    "Realized P&L (₹)": round(pnl, 2),
                    "Return %": round(pnl_pct, 2),
                }
            )

    open_df = pd.DataFrame(open_rows)
    closed_df = pd.DataFrame(closed_rows)
    mtm_total = float(open_df["MTM P&L (₹)"].sum()) if not open_df.empty else 0.0
    realized_total = float(closed_df["Realized P&L (₹)"].sum()) if not closed_df.empty else 0.0
    win_rate = (
        float((closed_df["Realized P&L (₹)"] > 0).mean() * 100.0) if not closed_df.empty else 0.0
    )

    return {
        "open_df": open_df,
        "closed_df": closed_df,
        "open_mtm_inr": round(mtm_total, 2),
        "realized_pnl_inr": round(realized_total, 2),
        "closed_win_rate_pct": round(win_rate, 1),
    }
