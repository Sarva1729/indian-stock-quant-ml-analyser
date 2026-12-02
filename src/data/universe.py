"""Multi-universe NSE constituent loader (Nifty 50/200/500/Midcap/Smallcap/Total750 + Custom tickers)."""

from __future__ import annotations

import io
import json
import logging
import time
from typing import List, Tuple

import pandas as pd
import requests

from src.config import (
    BUNDLED_NIFTY200_FILE,
    BUNDLED_NIFTY500_FILE,
    CUSTOM_TICKERS_FILE,
    DEFAULT_UNIVERSE_NAME,
    UNIVERSE_TTL_SECONDS,
    UNIVERSES,
)

logger = logging.getLogger(__name__)

_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
    ),
    "Accept": "text/csv,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
}


def _normalize_constituents(df: pd.DataFrame) -> pd.DataFrame:
    """Standardize constituent DataFrame columns and build Yahoo Finance symbols."""
    df = df.copy()
    df.columns = [str(c).strip() for c in df.columns]

    col_map = {}
    for col in df.columns:
        low = col.lower()
        if "company" in low:
            col_map[col] = "company_name"
        elif "industry" in low or "sector" in low:
            col_map[col] = "sector"
        elif low == "symbol":
            col_map[col] = "symbol"
        elif "isin" in low:
            col_map[col] = "isin"
        elif "series" in low:
            col_map[col] = "series"

    df = df.rename(columns=col_map)
    if "symbol" not in df.columns:
        raise ValueError("Constituent CSV missing required 'Symbol' column.")

    df["symbol"] = df["symbol"].astype(str).str.strip().str.upper()
    df = df[df["symbol"].ne("") & df["symbol"].ne("NAN") & ~df["symbol"].str.startswith("DUMMY")]
    if "series" in df.columns:
        df = df[df["series"].astype(str).str.strip().isin(["EQ", "BE", "BZ", ""])]

    if "company_name" not in df.columns:
        df["company_name"] = df["symbol"]
    if "sector" not in df.columns:
        df["sector"] = "Unknown"
    if "isin" not in df.columns:
        df["isin"] = ""

    df["yf_symbol"] = df["symbol"] + ".NS"
    df = df.drop_duplicates(subset=["symbol"]).sort_values("symbol").reset_index(drop=True)
    return df[["symbol", "yf_symbol", "company_name", "sector", "isin"]]


def _is_cache_fresh(path, ttl_seconds: int) -> bool:
    if not path.exists():
        return False
    return (time.time() - path.stat().st_mtime) < ttl_seconds


def load_custom_tickers() -> List[dict]:
    if not CUSTOM_TICKERS_FILE.exists():
        return []
    try:
        with open(CUSTOM_TICKERS_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, list) else []
    except Exception:
        return []


def add_custom_ticker(symbol: str, company_name: str = "", sector: str = "Custom") -> List[dict]:
    sym = symbol.strip().upper().replace(".NS", "")
    if not sym:
        return load_custom_tickers()
    items = load_custom_tickers()
    if not any(i.get("symbol") == sym for i in items):
        items.append(
            {
                "symbol": sym,
                "yf_symbol": f"{sym}.NS",
                "company_name": company_name or sym,
                "sector": sector or "Custom",
                "isin": "",
            }
        )
        CUSTOM_TICKERS_FILE.parent.mkdir(parents=True, exist_ok=True)
        with open(CUSTOM_TICKERS_FILE, "w", encoding="utf-8") as f:
            json.dump(items, f, indent=2)
    return items


def remove_custom_ticker(symbol: str) -> List[dict]:
    sym = symbol.strip().upper().replace(".NS", "")
    items = [i for i in load_custom_tickers() if i.get("symbol") != sym]
    with open(CUSTOM_TICKERS_FILE, "w", encoding="utf-8") as f:
        json.dump(items, f, indent=2)
    return items


def _merge_custom_tickers(df: pd.DataFrame) -> pd.DataFrame:
    custom = load_custom_tickers()
    if not custom:
        return df
    cdf = pd.DataFrame(custom)
    merged = pd.concat([df, cdf], ignore_index=True)
    return merged.drop_duplicates(subset=["symbol"]).sort_values("symbol").reset_index(drop=True)


def load_universe(
    universe_name: str = DEFAULT_UNIVERSE_NAME,
    force_refresh: bool = False,
    allow_network: bool = True,
) -> Tuple[pd.DataFrame, str]:
    """Load any supported NSE index universe with live fetch, disk cache, and bundled fallback."""
    cfg = UNIVERSES.get(universe_name, UNIVERSES[DEFAULT_UNIVERSE_NAME])
    cache_file = cfg["cache_file"]
    url = cfg["url"]
    fallback_file = cfg["fallback"]

    if not force_refresh and _is_cache_fresh(cache_file, UNIVERSE_TTL_SECONDS):
        try:
            df = pd.read_csv(cache_file)
            return _merge_custom_tickers(_normalize_constituents(df)), f"cache:{cfg['key']}"
        except Exception as exc:
            logger.warning("Failed reading universe cache (%s): %s", cfg["key"], exc)

    if allow_network:
        try:
            resp = requests.get(url, headers=_HEADERS, timeout=12)
            resp.raise_for_status()
            raw_df = pd.read_csv(io.StringIO(resp.text))
            norm_df = _normalize_constituents(raw_df)
            if len(norm_df) >= 40:
                cache_file.parent.mkdir(parents=True, exist_ok=True)
                raw_df.to_csv(cache_file, index=False)
                return _merge_custom_tickers(norm_df), f"live:{cfg['key']}"
        except Exception as exc:
            logger.warning("Live fetch failed for %s: %s", universe_name, exc)

    for fb in (fallback_file, BUNDLED_NIFTY500_FILE, BUNDLED_NIFTY200_FILE):
        if fb.exists():
            df = pd.read_csv(fb)
            norm_df = _normalize_constituents(df)
            if cfg["key"] == "nifty50" and len(norm_df) > 50:
                norm_df = norm_df.head(50).reset_index(drop=True)
            elif cfg["key"] == "nifty200" and len(norm_df) > 200 and fb == BUNDLED_NIFTY500_FILE:
                if BUNDLED_NIFTY200_FILE.exists():
                    norm_df = _normalize_constituents(pd.read_csv(BUNDLED_NIFTY200_FILE))
            return _merge_custom_tickers(norm_df), f"bundled:{cfg['key']}"

    raise FileNotFoundError(f"No constituent source available for {universe_name}.")


def load_nifty200_universe(force_refresh: bool = False, allow_network: bool = True) -> Tuple[pd.DataFrame, str]:
    """Backward-compatible wrapper returning the Nifty 200 universe."""
    return load_universe(DEFAULT_UNIVERSE_NAME, force_refresh=force_refresh, allow_network=allow_network)
