"""Deterministic synthetic Indian equity data generator for offline demo & testing."""

from __future__ import annotations

import hashlib
from typing import Any, Dict, Optional, Tuple

import numpy as np
import pandas as pd


def _seed_from_symbol(symbol: str) -> int:
    digest = hashlib.sha256(symbol.encode("utf-8")).hexdigest()
    return int(digest[:8], 16)


def generate_synthetic_ohlcv(
    symbol: str,
    periods: int = 750,
    end_date: Optional[str] = None,
    market_returns: Optional[np.ndarray] = None,
) -> pd.DataFrame:
    """Generate realistic OHLCV series with trend regimes, volatility clustering, and volume."""
    seed = _seed_from_symbol(symbol)
    rng = np.random.default_rng(seed)

    end_ts = pd.Timestamp.today().normalize() if end_date is None else pd.Timestamp(end_date)
    dates = pd.bdate_range(end=end_ts, periods=periods)

    # Stock-specific drift, beta, and base volatility
    annual_drift = rng.uniform(0.04, 0.28)
    daily_drift = annual_drift / 252.0
    beta = rng.uniform(0.65, 1.35)
    idio_vol = rng.uniform(0.011, 0.024)

    # Periodic regime shifts (sine + stochastic volatility)
    t = np.linspace(0, 4 * np.pi, periods) + rng.uniform(0, 2 * np.pi)
    regime_wave = 0.0005 * np.sin(t)
    vol_cluster = idio_vol * (0.8 + 0.4 * np.abs(np.cos(0.7 * t)))

    idio_shocks = rng.normal(0.0, vol_cluster)
    if market_returns is not None and len(market_returns) == periods:
        mkt = np.asarray(market_returns, dtype=float)
    else:
        mkt = rng.normal(0.0004, 0.009, size=periods)

    log_ret = daily_drift + regime_wave + beta * mkt + idio_shocks
    start_price = rng.uniform(180.0, 4200.0)
    close = start_price * np.exp(np.cumsum(log_ret))

    # Realistic intraday range (High/Low/Open)
    spread = np.abs(rng.normal(0.012, 0.006, size=periods))
    open_px = close * np.exp(rng.normal(0.0, 0.005, size=periods))
    high = np.maximum(open_px, close) * (1.0 + spread * rng.uniform(0.3, 1.0, size=periods))
    low = np.minimum(open_px, close) * (1.0 - spread * rng.uniform(0.3, 1.0, size=periods))

    base_vol = rng.uniform(4e5, 8e6)
    vol_mult = np.exp(rng.normal(0.0, 0.45, size=periods)) * (1.0 + 18.0 * np.abs(log_ret))
    volume = np.maximum(10_000, (base_vol * vol_mult).astype(int))

    return pd.DataFrame(
        {
            "Open": np.round(open_px, 2),
            "High": np.round(high, 2),
            "Low": np.round(low, 2),
            "Close": np.round(close, 2),
            "Volume": volume,
        },
        index=dates,
    )


def generate_synthetic_fundamentals(symbol: str, last_close: float, sector: str = "Financial Services") -> Dict[str, Any]:
    """Generate realistic fundamental metrics consistent with Indian large/mid-cap equities."""
    rng = np.random.default_rng(_seed_from_symbol(f"FUND_{symbol}"))
    pe = float(np.round(rng.uniform(11.0, 58.0), 2))
    fwd_pe = float(np.round(pe * rng.uniform(0.78, 1.05), 2))
    pb = float(np.round(rng.uniform(1.4, 9.5), 2))
    roe = float(np.round(rng.uniform(0.08, 0.32), 4))
    margin = float(np.round(rng.uniform(0.06, 0.26), 4))
    de = None if "financial" in sector.lower() else float(np.round(rng.uniform(0.02, 1.15), 2))
    rev_growth = float(np.round(rng.uniform(-0.02, 0.28), 4))
    earn_growth = float(np.round(rng.uniform(-0.05, 0.35), 4))
    mcap = float(np.round(rng.uniform(18_000, 950_000) * 1e7, 0))  # 18k Cr to 9.5L Cr INR
    target_upside = rng.uniform(-0.05, 0.28)
    return {
        "symbol": symbol,
        "trailingPE": pe,
        "forwardPE": fwd_pe,
        "priceToBook": pb,
        "returnOnEquity": roe,
        "profitMargins": margin,
        "debtToEquity": de,
        "revenueGrowth": rev_growth,
        "earningsGrowth": earn_growth,
        "dividendYield": float(np.round(rng.uniform(0.0, 0.035), 4)),
        "marketCap": mcap,
        "beta": float(np.round(rng.uniform(0.7, 1.3), 2)),
        "targetMeanPrice": float(np.round(last_close * (1.0 + target_upside), 2)),
        "sector": sector,
        "is_synthetic": True,
    }


def generate_synthetic_universe_data(
    universe_df: pd.DataFrame,
    periods: int = 750,
) -> Tuple[Dict[str, pd.DataFrame], Dict[str, pd.DataFrame], Dict[str, Dict[str, Any]]]:
    """Generate synchronized synthetic Nifty 50/200/VIX benchmarks + stock OHLCV + fundamentals."""
    rng = np.random.default_rng(42)
    dates = pd.bdate_range(end=pd.Timestamp.today().normalize(), periods=periods)
    mkt_ret = rng.normal(0.0005, 0.0085, size=periods)
    nifty_close = 22000.0 * np.exp(np.cumsum(mkt_ret))
    nifty_df = pd.DataFrame(
        {
            "Open": np.round(nifty_close * 0.998, 2),
            "High": np.round(nifty_close * 1.006, 2),
            "Low": np.round(nifty_close * 0.994, 2),
            "Close": np.round(nifty_close, 2),
            "Volume": np.full(periods, 250_000_000, dtype=int),
        },
        index=dates,
    )
    vix_vals = np.clip(14.5 + np.cumsum(rng.normal(0, 0.35, size=periods)), 10.5, 28.0)
    vix_df = pd.DataFrame(
        {
            "Open": vix_vals,
            "High": vix_vals * 1.03,
            "Low": vix_vals * 0.97,
            "Close": vix_vals,
            "Volume": np.zeros(periods, dtype=int),
        },
        index=dates,
    )
    benchmarks = {
        "NIFTY_50": nifty_df,
        "NIFTY_200": nifty_df.copy(),
        "INDIA_VIX": vix_df,
    }

    ohlcv_map: Dict[str, pd.DataFrame] = {}
    fund_map: Dict[str, Dict[str, Any]] = {}
    for row in universe_df.itertuples(index=False):
        df = generate_synthetic_ohlcv(row.symbol, periods=periods, market_returns=mkt_ret)
        ohlcv_map[row.symbol] = df
        fund_map[row.symbol] = generate_synthetic_fundamentals(
            row.symbol, last_close=float(df["Close"].iloc[-1]), sector=str(row.sector)
        )
    return ohlcv_map, benchmarks, fund_map
