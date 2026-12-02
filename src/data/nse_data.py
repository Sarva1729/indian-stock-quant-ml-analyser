"""NSE India microstructure data: Delivery %, FII/DII flows, and F&O/Ban status with caching."""

from __future__ import annotations

import json
import logging
import time
from typing import Any, Dict, Optional

import requests

from src.config import NSE_META_CACHE_FILE, NSE_META_TTL_SECONDS

logger = logging.getLogger(__name__)

_NSE_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
    ),
    "Accept": "application/json, text/plain, */*",
    "Accept-Language": "en-US,en;q=0.9",
    "Referer": "https://www.nseindia.com/",
}


def _load_nse_cache() -> Dict[str, Any]:
    if not NSE_META_CACHE_FILE.exists():
        return {}
    try:
        with open(NSE_META_CACHE_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _save_nse_cache(data: Dict[str, Any]) -> None:
    NSE_META_CACHE_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(NSE_META_CACHE_FILE, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, default=str)


def _create_nse_session() -> requests.Session:
    sess = requests.Session()
    sess.headers.update(_NSE_HEADERS)
    sess.get("https://www.nseindia.com", timeout=8)
    return sess


def fetch_nse_symbol_microstructure(symbol: str, force_refresh: bool = False) -> Dict[str, Any]:
    """Fetch live NSE Delivery % and VWAP for a single stock (graceful fallback if NSE blocks)."""
    sym = symbol.strip().upper()
    cache = _load_nse_cache()
    stocks_cache = cache.setdefault("stocks", {})

    entry = stocks_cache.get(sym)
    if not force_refresh and entry and (time.time() - float(entry.get("_ts", 0))) < NSE_META_TTL_SECONDS:
        return entry

    try:
        sess = _create_nse_session()
        r = sess.get(f"https://www.nseindia.com/api/quote-equity?symbol={sym}&section=trade_info", timeout=8)
        r.raise_for_status()
        payload = r.json()
        dp = payload.get("securityWiseDP", {}) or {}
        mkt_dept = payload.get("marketDeptOrderBook", {}) or {}
        trade_info = mkt_dept.get("tradeInfo", {}) or {}

        result = {
            "symbol": sym,
            "delivery_pct": dp.get("deliveryToTradedQuantity"),
            "delivery_qty": dp.get("deliveryQuantity"),
            "traded_qty": dp.get("quantityTraded"),
            "total_mkt_cap_cr": trade_info.get("totalMarketCap"),
            "impact_cost": trade_info.get("impactCost"),
            "source": "nse_live",
            "_ts": time.time(),
        }
        stocks_cache[sym] = result
        _save_nse_cache(cache)
        return result
    except Exception as exc:
        logger.debug("NSE trade_info unavailable for %s: %s", sym, exc)
        return entry or {"symbol": sym, "delivery_pct": None, "source": "unavailable"}


def fetch_fii_dii_activity(force_refresh: bool = False) -> Optional[Dict[str, Any]]:
    """Fetch latest FII/DII cash market buy/sell/net activity (in INR Crores) from NSE."""
    cache = _load_nse_cache()
    fii_entry = cache.get("fii_dii")
    if not force_refresh and fii_entry and (time.time() - float(fii_entry.get("_ts", 0))) < NSE_META_TTL_SECONDS:
        return fii_entry

    try:
        sess = _create_nse_session()
        r = sess.get("https://www.nseindia.com/api/fiidiiTradeReact", timeout=8)
        r.raise_for_status()
        rows = r.json()
        parsed: Dict[str, Any] = {"_ts": time.time(), "source": "nse_live"}
        for row in rows:
            cat = str(row.get("category", "")).upper()
            if "FII" in cat or "FPI" in cat:
                parsed["fii_date"] = row.get("date")
                parsed["fii_net_cr"] = float(row.get("netValue", 0.0))
                parsed["fii_buy_cr"] = float(row.get("buyValue", 0.0))
                parsed["fii_sell_cr"] = float(row.get("sellValue", 0.0))
            elif "DII" in cat:
                parsed["dii_date"] = row.get("date")
                parsed["dii_net_cr"] = float(row.get("netValue", 0.0))
                parsed["dii_buy_cr"] = float(row.get("buyValue", 0.0))
                parsed["dii_sell_cr"] = float(row.get("sellValue", 0.0))
        if "fii_net_cr" in parsed or "dii_net_cr" in parsed:
            cache["fii_dii"] = parsed
            _save_nse_cache(cache)
            return parsed
    except Exception as exc:
        logger.debug("FII/DII fetch failed: %s", exc)
    return fii_entry
