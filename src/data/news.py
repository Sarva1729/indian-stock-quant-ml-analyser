"""Live Indian stock news fetcher using Yahoo Finance and Google News India RSS."""

from __future__ import annotations

import json
import logging
import re
import time
import urllib.parse
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from typing import Any, Callable, Dict, Iterable, List, Optional

import pandas as pd
import requests
import yfinance as yf

from src.config import NEWS_CACHE_FILE, NEWS_TTL_SECONDS

logger = logging.getLogger(__name__)

_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
    )
}


def _load_news_cache() -> Dict[str, Any]:
    if not NEWS_CACHE_FILE.exists():
        return {}
    try:
        with open(NEWS_CACHE_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _save_news_cache(cache: Dict[str, Any]) -> None:
    NEWS_CACHE_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(NEWS_CACHE_FILE, "w", encoding="utf-8") as f:
        json.dump(cache, f, indent=2, default=str)


def _parse_yf_news(symbol: str) -> List[Dict[str, Any]]:
    items: List[Dict[str, Any]] = []
    try:
        raw_list = yf.Ticker(f"{symbol}.NS").news or []
        for entry in raw_list[:10]:
            if "content" in entry and isinstance(entry["content"], dict):
                c = entry["content"]
                title = str(c.get("title", "")).strip()
                pub = (c.get("provider") or {}).get("displayName", "Yahoo Finance")
                pub_date = c.get("pubDate", "")
                link = ((c.get("canonicalUrl") or {}).get("url")) or ((c.get("clickThroughUrl") or {}).get("url")) or ""
                try:
                    ts = datetime.fromisoformat(str(pub_date).replace("Z", "+00:00")).timestamp()
                except Exception:
                    ts = time.time()
            else:
                title = str(entry.get("title", "")).strip()
                pub = str(entry.get("publisher", "Yahoo Finance"))
                ts = float(entry.get("providerPublishTime") or time.time())
                link = str(entry.get("link", ""))

            if title:
                items.append(
                    {
                        "title": title,
                        "publisher": pub,
                        "link": link,
                        "published_ts": ts,
                        "published_str": datetime.fromtimestamp(ts, tz=timezone.utc).strftime("%Y-%m-%d %H:%M"),
                        "source": "yfinance",
                    }
                )
    except Exception as exc:
        logger.debug("YF news failed for %s: %s", symbol, exc)
    return items


def _parse_google_news_rss(query: str, max_items: int = 10) -> List[Dict[str, Any]]:
    encoded = urllib.parse.quote_plus(query)
    url = f"https://news.google.com/rss/search?q={encoded}&hl=en-IN&gl=IN&ceid=IN:en"
    items: List[Dict[str, Any]] = []
    try:
        resp = requests.get(url, headers=_HEADERS, timeout=8)
        resp.raise_for_status()
        root = ET.fromstring(resp.text)
        for item in root.findall("./channel/item")[:max_items]:
            title_raw = (item.findtext("title") or "").strip()
            link = (item.findtext("link") or "").strip()
            pub_date_str = (item.findtext("pubDate") or "").strip()
            source_el = item.find("source")
            publisher = source_el.text.strip() if source_el is not None and source_el.text else "Google News India"
            # Strip trailing " - Publisher" from Google News titles
            title = re.sub(r"\s+-\s+[^-]+$", "", title_raw).strip() or title_raw
            try:
                ts = parsedate_to_datetime(pub_date_str).timestamp()
            except Exception:
                ts = time.time()
            if title:
                items.append(
                    {
                        "title": title,
                        "publisher": publisher,
                        "link": link,
                        "published_ts": ts,
                        "published_str": datetime.fromtimestamp(ts, tz=timezone.utc).strftime("%Y-%m-%d %H:%M"),
                        "source": "google_news_in",
                    }
                )
    except Exception as exc:
        logger.debug("Google News RSS failed for query '%s': %s", query, exc)
    return items


def fetch_stock_news(
    symbol: str,
    company_name: str = "",
    force_refresh: bool = False,
    allow_network: bool = True,
) -> List[Dict[str, Any]]:
    """Fetch deduplicated recent news for an NSE stock from Yahoo Finance & Google News India."""
    sym = symbol.strip().upper()
    cache = _load_news_cache()
    stock_cache = cache.setdefault("stocks", {})
    entry = stock_cache.get(sym)

    if not force_refresh and entry and (time.time() - float(entry.get("_ts", 0))) < NEWS_TTL_SECONDS:
        return entry.get("items", [])

    if not allow_network:
        return entry.get("items", []) if entry else []

    clean_co = re.sub(r"\b(Ltd\.?|Limited|India|Industries)\b", "", company_name or sym, flags=re.I).strip()
    query = f"{clean_co or sym} NSE stock"

    combined = _parse_yf_news(sym) + _parse_google_news_rss(query, max_items=10)

    # Deduplicate by normalized title prefix
    seen = set()
    deduped: List[Dict[str, Any]] = []
    for item in sorted(combined, key=lambda x: float(x.get("published_ts", 0)), reverse=True):
        key = re.sub(r"[^a-z0-9]", "", item["title"].lower())[:45]
        if key and key not in seen:
            seen.add(key)
            deduped.append(item)

    deduped = deduped[:15]
    if deduped:
        stock_cache[sym] = {"_ts": time.time(), "items": deduped}
        _save_news_cache(cache)
    return deduped


def fetch_news_batch(
    symbols_with_names: Iterable[tuple[str, str]],
    force_refresh: bool = False,
    max_workers: int = 8,
    progress_callback: Optional[Callable[[float, str], None]] = None,
) -> Dict[str, List[Dict[str, Any]]]:
    """Fetch news concurrently for a list of (symbol, company_name) pairs."""
    pairs = list(dict.fromkeys((s.strip().upper(), n) for s, n in symbols_with_names if s.strip()))
    cache = _load_news_cache()
    stock_cache = cache.setdefault("stocks", {})
    results: Dict[str, List[Dict[str, Any]]] = {}
    to_fetch: List[tuple[str, str]] = []

    for sym, name in pairs:
        entry = stock_cache.get(sym)
        if not force_refresh and entry and (time.time() - float(entry.get("_ts", 0))) < NEWS_TTL_SECONDS:
            results[sym] = entry.get("items", [])
        else:
            to_fetch.append((sym, name))

    if not to_fetch:
        return results

    total = len(to_fetch)
    done = 0

    def _worker(sym: str, name: str) -> tuple[str, List[Dict[str, Any]]]:
        clean_co = re.sub(r"\b(Ltd\.?|Limited|India|Industries)\b", "", name or sym, flags=re.I).strip()
        items = _parse_yf_news(sym) + _parse_google_news_rss(f"{clean_co or sym} NSE stock", max_items=8)
        seen = set()
        deduped = []
        for it in sorted(items, key=lambda x: float(x.get("published_ts", 0)), reverse=True):
            k = re.sub(r"[^a-z0-9]", "", it["title"].lower())[:45]
            if k and k not in seen:
                seen.add(k)
                deduped.append(it)
        return sym, deduped[:12]

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futs = {pool.submit(_worker, sym, name): sym for sym, name in to_fetch}
        for fut in as_completed(futs):
            sym = futs[fut]
            try:
                s, items = fut.result()
                results[s] = items
                if items:
                    stock_cache[s] = {"_ts": time.time(), "items": items}
            except Exception:
                results[sym] = []
            done += 1
            if progress_callback and (done % 5 == 0 or done == total):
                progress_callback(done / total, f"Scanning Indian market news {done}/{total}...")

    _save_news_cache(cache)
    return results


def fetch_india_market_headlines(
    universe_df: Optional[pd.DataFrame] = None,
    force_refresh: bool = False,
    allow_network: bool = True,
) -> List[Dict[str, Any]]:
    """Fetch top India equity market news and tag any matching universe symbols."""
    cache = _load_news_cache()
    mkt = cache.get("market_headlines")
    if not force_refresh and mkt and (time.time() - float(mkt.get("_ts", 0))) < NEWS_TTL_SECONDS:
        return mkt.get("items", [])

    if not allow_network:
        return mkt.get("items", []) if mkt else []

    raw_items = _parse_google_news_rss("Nifty 50 NSE Indian stock market today", max_items=15)
    raw_items += _parse_google_news_rss("NSE stock breakout earnings order win India", max_items=15)

    # Map headlines to universe symbols if provided
    lookup: List[tuple[str, str]] = []
    if universe_df is not None and not universe_df.empty:
        for r in universe_df.itertuples(index=False):
            co_short = re.sub(r"\b(Ltd\.?|Limited|India)\b", "", str(r.company_name), flags=re.I).strip()
            if len(co_short) >= 4:
                lookup.append((str(r.symbol), co_short.lower()))

    seen = set()
    cleaned: List[Dict[str, Any]] = []
    for item in sorted(raw_items, key=lambda x: float(x.get("published_ts", 0)), reverse=True):
        k = re.sub(r"[^a-z0-9]", "", item["title"].lower())[:45]
        if k in seen:
            continue
        seen.add(k)
        low_t = item["title"].lower()
        matched_syms = [sym for sym, co in lookup if co in low_t][:3]
        item["matched_symbols"] = matched_syms
        cleaned.append(item)

    cleaned = cleaned[:20]
    cache["market_headlines"] = {"_ts": time.time(), "items": cleaned}
    _save_news_cache(cache)
    return cleaned
