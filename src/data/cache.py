"""Disk caching utilities for OHLCV market data and fundamentals."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, Optional

import pandas as pd

from src.config import (
    FUNDAMENTALS_CACHE_FILE,
    FUNDAMENTALS_TTL_SECONDS,
    OHLCV_CACHE_DIR,
    OHLCV_TTL_SECONDS,
)


def _safe_filename(symbol: str) -> str:
    return symbol.replace("^", "IDX_").replace("/", "_").replace(".", "_")


def is_ohlcv_fresh(yf_symbol: str, ttl_seconds: int = OHLCV_TTL_SECONDS) -> bool:
    path = OHLCV_CACHE_DIR / f"{_safe_filename(yf_symbol)}.parquet"
    if not path.exists():
        return False
    return (time.time() - path.stat().st_mtime) < ttl_seconds


def save_ohlcv(yf_symbol: str, df: pd.DataFrame) -> None:
    if df is None or df.empty:
        return
    path = OHLCV_CACHE_DIR / f"{_safe_filename(yf_symbol)}.parquet"
    out = df.copy()
    if not isinstance(out.index, pd.DatetimeIndex):
        out.index = pd.to_datetime(out.index)
    out.index.name = "Date"
    out.to_parquet(path, index=True)


def load_ohlcv(yf_symbol: str) -> Optional[pd.DataFrame]:
    path = OHLCV_CACHE_DIR / f"{_safe_filename(yf_symbol)}.parquet"
    if not path.exists():
        return None
    try:
        df = pd.read_parquet(path)
        if not isinstance(df.index, pd.DatetimeIndex):
            df.index = pd.to_datetime(df.index)
        return df.sort_index()
    except Exception:
        return None


def load_fundamentals_cache() -> Dict[str, Dict[str, Any]]:
    if not FUNDAMENTALS_CACHE_FILE.exists():
        return {}
    try:
        with open(FUNDAMENTALS_CACHE_FILE, "r", encoding="utf-8") as f:
            payload = json.load(f)
        return payload if isinstance(payload, dict) else {}
    except Exception:
        return {}


def save_fundamentals_cache(data: Dict[str, Dict[str, Any]]) -> None:
    FUNDAMENTALS_CACHE_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(FUNDAMENTALS_CACHE_FILE, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, default=str)


def is_fundamental_fresh(entry: Optional[Dict[str, Any]], ttl_seconds: int = FUNDAMENTALS_TTL_SECONDS) -> bool:
    if not entry or "_cached_at" not in entry:
        return False
    return (time.time() - float(entry["_cached_at"])) < ttl_seconds


def clear_all_cache() -> int:
    """Remove all cached OHLCV parquet files and fundamentals JSON. Returns deleted count."""
    removed = 0
    for p in OHLCV_CACHE_DIR.glob("*.parquet"):
        p.unlink(missing_ok=True)
        removed += 1
    if FUNDAMENTALS_CACHE_FILE.exists():
        FUNDAMENTALS_CACHE_FILE.unlink(missing_ok=True)
        removed += 1
    return removed


def get_cache_stats() -> Dict[str, Any]:
    parquet_files = list(OHLCV_CACHE_DIR.glob("*.parquet"))
    total_bytes = sum(p.stat().st_size for p in parquet_files)
    latest_mtime = max((p.stat().st_mtime for p in parquet_files), default=0.0)
    fund_cache = load_fundamentals_cache()
    return {
        "ohlcv_files": len(parquet_files),
        "fundamentals_entries": len(fund_cache),
        "size_mb": round(total_bytes / (1024 * 1024), 2),
        "latest_update_epoch": latest_mtime,
    }
