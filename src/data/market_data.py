"""Market data & fundamentals fetcher with incremental Parquet OHLCV updates."""

from __future__ import annotations

import logging
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import timedelta
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple

import pandas as pd
import yfinance as yf

from src.config import BENCHMARK_TICKERS, DEFAULT_HISTORY_PERIOD
from src.data.cache import (
    is_fundamental_fresh,
    is_ohlcv_fresh,
    load_fundamentals_cache,
    load_ohlcv,
    save_fundamentals_cache,
    save_ohlcv,
)

logger = logging.getLogger(__name__)

_REQUIRED_COLS = ["Open", "High", "Low", "Close", "Volume"]


def _clean_ohlcv_df(df: pd.DataFrame) -> Optional[pd.DataFrame]:
    """Normalize OHLCV DataFrame columns, index, and drop invalid rows."""
    if df is None or df.empty:
        return None
    out = df.copy()
    if isinstance(out.columns, pd.MultiIndex):
        if out.columns.nlevels == 2:
            out.columns = out.columns.get_level_values(-1)
    out.columns = [str(c).strip().title() for c in out.columns]
    if not all(c in out.columns for c in _REQUIRED_COLS):
        return None
    out = out[_REQUIRED_COLS].copy()
    out.index = pd.to_datetime(out.index).tz_localize(None)
    out = out.dropna(subset=["Close"]).sort_index()
    out = out[out["Close"] > 0]
    out = out[~out.index.duplicated(keep="last")]
    if len(out) < 5:
        return None
    return out


def _merge_ohlcv(existing: pd.DataFrame, delta: pd.DataFrame) -> pd.DataFrame:
    merged = pd.concat([existing, delta], axis=0)
    merged = merged[~merged.index.duplicated(keep="last")].sort_index()
    return merged


def fetch_ohlcv_batch(
    symbols: Iterable[str],
    period: str = DEFAULT_HISTORY_PERIOD,
    force_refresh: bool = False,
    chunk_size: int = 50,
    progress_callback: Optional[Callable[[float, str], None]] = None,
) -> Dict[str, pd.DataFrame]:
    """Fetch adjusted daily OHLCV using incremental delta downloads when stale cache exists."""
    clean_symbols = list(dict.fromkeys(str(s).strip().upper() for s in symbols if str(s).strip()))
    results: Dict[str, pd.DataFrame] = {}
    full_fetch: List[str] = []
    incremental_fetch: Dict[str, pd.DataFrame] = {}

    for sym in clean_symbols:
        yf_sym = f"{sym}.NS" if not sym.startswith("^") else sym
        cached = load_ohlcv(yf_sym)
        if not force_refresh and is_ohlcv_fresh(yf_sym) and cached is not None and len(cached) >= 60:
            results[sym] = cached
        elif not force_refresh and cached is not None and len(cached) >= 120:
            incremental_fetch[sym] = cached
        else:
            full_fetch.append(sym)

    if incremental_fetch:
        inc_syms = list(incremental_fetch.keys())
        min_last_dt = min(df.index[-1] for df in incremental_fetch.values())
        start_str = (min_last_dt - timedelta(days=5)).strftime("%Y-%m-%d")
        inc_chunks = [inc_syms[i : i + chunk_size] for i in range(0, len(inc_syms), chunk_size)]
        for idx, chunk in enumerate(inc_chunks):
            if progress_callback:
                progress_callback(
                    0.1 + 0.35 * (idx / max(len(inc_chunks), 1)),
                    f"Incremental update batch {idx + 1}/{len(inc_chunks)} ({len(chunk)} stocks)...",
                )
            yf_tickers = [f"{s}.NS" if not s.startswith("^") else s for s in chunk]
            try:
                raw = yf.download(
                    tickers=yf_tickers,
                    start=start_str,
                    interval="1d",
                    group_by="ticker",
                    auto_adjust=True,
                    threads=True,
                    progress=False,
                )
            except Exception as exc:
                logger.warning("Incremental download failed: %s", exc)
                raw = None

            if raw is not None and not raw.empty:
                if isinstance(raw.columns, pd.MultiIndex):
                    avail = set(raw.columns.get_level_values(0))
                    for sym, yf_sym in zip(chunk, yf_tickers):
                        base_df = incremental_fetch[sym]
                        if yf_sym in avail:
                            delta = _clean_ohlcv_df(raw[yf_sym])
                            if delta is not None:
                                base_df = _merge_ohlcv(base_df, delta)
                                save_ohlcv(yf_sym, base_df)
                        results[sym] = base_df
                elif len(chunk) == 1:
                    sym = chunk[0]
                    yf_sym = yf_tickers[0]
                    base_df = incremental_fetch[sym]
                    delta = _clean_ohlcv_df(raw)
                    if delta is not None:
                        base_df = _merge_ohlcv(base_df, delta)
                        save_ohlcv(yf_sym, base_df)
                    results[sym] = base_df
            else:
                for sym in chunk:
                    results[sym] = incremental_fetch[sym]

    if full_fetch:
        chunks = [full_fetch[i : i + chunk_size] for i in range(0, len(full_fetch), chunk_size)]
        total_chunks = len(chunks)
        for idx, chunk in enumerate(chunks):
            if progress_callback:
                progress_callback(
                    0.45 + 0.55 * (idx / max(total_chunks, 1)),
                    f"Downloading full history batch {idx + 1}/{total_chunks} ({len(chunk)} stocks)...",
                )
            yf_tickers = [f"{s}.NS" if not s.startswith("^") else s for s in chunk]
            try:
                raw = yf.download(
                    tickers=yf_tickers,
                    period=period,
                    interval="1d",
                    group_by="ticker",
                    auto_adjust=True,
                    threads=True,
                    progress=False,
                )
            except Exception as exc:
                logger.warning("Batch yf.download failed for chunk %d: %s", idx, exc)
                continue

            if raw is None or raw.empty:
                continue

            if isinstance(raw.columns, pd.MultiIndex):
                avail = set(raw.columns.get_level_values(0))
                for sym, yf_sym in zip(chunk, yf_tickers):
                    if yf_sym in avail:
                        cleaned = _clean_ohlcv_df(raw[yf_sym])
                        if cleaned is not None and len(cleaned) >= 30:
                            results[sym] = cleaned
                            save_ohlcv(yf_sym, cleaned)
            elif len(chunk) == 1:
                cleaned = _clean_ohlcv_df(raw)
                if cleaned is not None and len(cleaned) >= 30:
                    sym = chunk[0]
                    yf_sym = yf_tickers[0]
                    results[sym] = cleaned
                    save_ohlcv(yf_sym, cleaned)

    if progress_callback:
        progress_callback(1.0, f"Ready: {len(results)}/{len(clean_symbols)} symbols loaded.")
    return results


def fetch_benchmarks(
    period: str = DEFAULT_HISTORY_PERIOD,
    force_refresh: bool = False,
) -> Dict[str, pd.DataFrame]:
    """Fetch Nifty 50, Nifty 200, Nifty 500, and India VIX daily OHLCV."""
    benchmarks: Dict[str, pd.DataFrame] = {}
    missing_keys: List[Tuple[str, str]] = []

    for key, yf_sym in BENCHMARK_TICKERS.items():
        if not force_refresh and is_ohlcv_fresh(yf_sym):
            cached = load_ohlcv(yf_sym)
            if cached is not None and not cached.empty:
                benchmarks[key] = cached
                continue
        missing_keys.append((key, yf_sym))

    if missing_keys:
        tickers = [yf_sym for _, yf_sym in missing_keys]
        try:
            raw = yf.download(
                tickers=tickers,
                period=period,
                interval="1d",
                group_by="ticker",
                auto_adjust=True,
                threads=True,
                progress=False,
            )
            if raw is not None and not raw.empty:
                if isinstance(raw.columns, pd.MultiIndex):
                    avail = set(raw.columns.get_level_values(0))
                    for key, yf_sym in missing_keys:
                        if yf_sym in avail:
                            cleaned = _clean_ohlcv_df(raw[yf_sym])
                            if cleaned is not None:
                                benchmarks[key] = cleaned
                                save_ohlcv(yf_sym, cleaned)
                elif len(missing_keys) == 1:
                    key, yf_sym = missing_keys[0]
                    cleaned = _clean_ohlcv_df(raw)
                    if cleaned is not None:
                        benchmarks[key] = cleaned
                        save_ohlcv(yf_sym, cleaned)
        except Exception as exc:
            logger.warning("Benchmark download error: %s", exc)

    for key, yf_sym in BENCHMARK_TICKERS.items():
        if key not in benchmarks:
            cached = load_ohlcv(yf_sym)
            if cached is not None:
                benchmarks[key] = cached

    return benchmarks


def fetch_single_fundamental(symbol: str) -> Dict[str, Any]:
    """Fetch fundamental, valuation, and upcoming earnings date for a single NSE symbol."""
    yf_sym = f"{symbol}.NS"
    try:
        tk = yf.Ticker(yf_sym)
        info = tk.info or {}
        earnings_ts = info.get("earningsTimestamp") or info.get("earningsTimestampStart")
        return {
            "symbol": symbol,
            "trailingPE": info.get("trailingPE"),
            "forwardPE": info.get("forwardPE"),
            "priceToBook": info.get("priceToBook"),
            "returnOnEquity": info.get("returnOnEquity"),
            "returnOnAssets": info.get("returnOnAssets"),
            "profitMargins": info.get("profitMargins"),
            "debtToEquity": info.get("debtToEquity"),
            "revenueGrowth": info.get("revenueGrowth"),
            "earningsGrowth": info.get("earningsGrowth"),
            "dividendYield": info.get("dividendYield"),
            "marketCap": info.get("marketCap"),
            "beta": info.get("beta"),
            "targetMeanPrice": info.get("targetMeanPrice"),
            "fiftyTwoWeekHigh": info.get("fiftyTwoWeekHigh"),
            "fiftyTwoWeekLow": info.get("fiftyTwoWeekLow"),
            "earningsTimestamp": earnings_ts,
            "sector": info.get("sector"),
            "industry": info.get("industry"),
            "_cached_at": time.time(),
        }
    except Exception as exc:
        logger.debug("Fundamentals fetch failed for %s: %s", symbol, exc)
        return {"symbol": symbol, "_cached_at": time.time()}


def fetch_fundamentals_batch(
    symbols: Iterable[str],
    force_refresh: bool = False,
    max_workers: int = 10,
    progress_callback: Optional[Callable[[float, str], None]] = None,
) -> Dict[str, Dict[str, Any]]:
    """Fetch fundamentals concurrently with JSON disk caching."""
    clean_symbols = list(dict.fromkeys(str(s).strip().upper() for s in symbols if str(s).strip()))
    cache = load_fundamentals_cache()
    results: Dict[str, Dict[str, Any]] = {}
    to_fetch: List[str] = []

    for sym in clean_symbols:
        entry = cache.get(sym)
        if not force_refresh and is_fundamental_fresh(entry):
            results[sym] = entry
        else:
            to_fetch.append(sym)

    if not to_fetch:
        return results

    total = len(to_fetch)
    completed = 0
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = {pool.submit(fetch_single_fundamental, sym): sym for sym in to_fetch}
        for fut in as_completed(futures):
            sym = futures[fut]
            try:
                data = fut.result()
                results[sym] = data
                cache[sym] = data
            except Exception:
                pass
            completed += 1
            if progress_callback and (completed % 10 == 0 or completed == total):
                progress_callback(completed / total, f"Fetching fundamentals {completed}/{total}...")

    save_fundamentals_cache(cache)
    return results


def fetch_intraday_ohlcv(symbol: str, interval: str = "1h", period: str = "3mo") -> Optional[pd.DataFrame]:
    """Fetch intraday OHLCV for a single symbol."""
    yf_sym = f"{symbol}.NS"
    try:
        raw = yf.download(yf_sym, period=period, interval=interval, auto_adjust=True, progress=False)
        return _clean_ohlcv_df(raw)
    except Exception as exc:
        logger.warning("Intraday fetch failed for %s: %s", symbol, exc)
        return None
