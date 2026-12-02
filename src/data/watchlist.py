"""Persistent user watchlist management stored in local JSON."""

from __future__ import annotations

import json
from datetime import datetime
from typing import Any, Dict, List

from src.config import WATCHLIST_FILE


def load_watchlist() -> List[Dict[str, Any]]:
    if not WATCHLIST_FILE.exists():
        return [
            {"symbol": "RELIANCE", "notes": "Core large-cap energy & telecom leader", "added_at": "default"},
            {"symbol": "TCS", "notes": "IT bellwether", "added_at": "default"},
            {"symbol": "HDFCBANK", "notes": "Banking heavyweight", "added_at": "default"},
            {"symbol": "TRENT", "notes": "High-momentum retail", "added_at": "default"},
            {"symbol": "BEL", "notes": "Defence & PSU momentum", "added_at": "default"},
        ]
    try:
        with open(WATCHLIST_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, list) else []
    except Exception:
        return []


def save_watchlist(items: List[Dict[str, Any]]) -> None:
    WATCHLIST_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(WATCHLIST_FILE, "w", encoding="utf-8") as f:
        json.dump(items, f, indent=2)


def add_to_watchlist(symbol: str, notes: str = "") -> List[Dict[str, Any]]:
    sym = symbol.strip().upper()
    items = load_watchlist()
    for item in items:
        if item.get("symbol") == sym:
            item["notes"] = notes or item.get("notes", "")
            save_watchlist(items)
            return items
    items.append(
        {
            "symbol": sym,
            "notes": notes,
            "added_at": datetime.now().strftime("%Y-%m-%d %H:%M"),
        }
    )
    save_watchlist(items)
    return items


def remove_from_watchlist(symbol: str) -> List[Dict[str, Any]]:
    sym = symbol.strip().upper()
    items = [item for item in load_watchlist() if item.get("symbol") != sym]
    save_watchlist(items)
    return items
