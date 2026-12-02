"""Vectorized technical indicator library for Indian equity analysis."""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd


def _wilder_ema(series: pd.Series, period: int) -> pd.Series:
    return series.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()


def compute_supertrend(df: pd.DataFrame, period: int = 10, multiplier: float = 3.0) -> Tuple[pd.Series, pd.Series]:
    """Compute SuperTrend line and direction (+1 bullish, -1 bearish)."""
    high = df["High"].to_numpy(dtype=float)
    low = df["Low"].to_numpy(dtype=float)
    close = df["Close"].to_numpy(dtype=float)

    prev_close = np.roll(close, 1)
    prev_close[0] = close[0]
    tr = np.maximum(high - low, np.maximum(np.abs(high - prev_close), np.abs(low - prev_close)))
    atr = pd.Series(tr, index=df.index).ewm(alpha=1.0 / period, adjust=False).mean().to_numpy()

    hl2 = (high + low) / 2.0
    upper_basic = hl2 + multiplier * atr
    lower_basic = hl2 - multiplier * atr

    n = len(close)
    final_upper = np.copy(upper_basic)
    final_lower = np.copy(lower_basic)
    st = np.full(n, np.nan)
    direction = np.ones(n, dtype=int)

    for i in range(1, n):
        if upper_basic[i] < final_upper[i - 1] or close[i - 1] > final_upper[i - 1]:
            final_upper[i] = upper_basic[i]
        else:
            final_upper[i] = final_upper[i - 1]

        if lower_basic[i] > final_lower[i - 1] or close[i - 1] < final_lower[i - 1]:
            final_lower[i] = lower_basic[i]
        else:
            final_lower[i] = final_lower[i - 1]

        if direction[i - 1] == 1:
            if close[i] < final_lower[i]:
                direction[i] = -1
                st[i] = final_upper[i]
            else:
                direction[i] = 1
                st[i] = final_lower[i]
        else:
            if close[i] > final_upper[i]:
                direction[i] = 1
                st[i] = final_lower[i]
            else:
                direction[i] = -1
                st[i] = final_upper[i]

    return pd.Series(st, index=df.index), pd.Series(direction, index=df.index)


def compute_indicators(
    df: pd.DataFrame,
    benchmark_df: Optional[pd.DataFrame] = None,
) -> pd.DataFrame:
    """Attach full suite of trend, momentum, mean-reversion, volume, and volatility indicators."""
    out = df.copy()
    close = out["Close"].astype(float)
    high = out["High"].astype(float)
    low = out["Low"].astype(float)
    open_px = out["Open"].astype(float)
    vol = out["Volume"].astype(float)

    # Moving Averages
    for p in (9, 21, 50, 200):
        out[f"EMA_{p}"] = close.ewm(span=p, adjust=False).mean()
    out["SMA_20"] = close.rolling(20).mean()
    out["SMA_50"] = close.rolling(50).mean()
    out["SMA_200"] = close.rolling(200).mean()

    # True Range & ATR(14)
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    out["ATR_14"] = _wilder_ema(tr, 14)
    out["ATR_Pct"] = (out["ATR_14"] / close.replace(0, np.nan)) * 100.0

    # RSI(14)
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    avg_gain = _wilder_ema(gain, 14)
    avg_loss = _wilder_ema(loss, 14)
    rs = avg_gain / avg_loss.replace(0, np.nan)
    out["RSI_14"] = 100.0 - (100.0 / (1.0 + rs))
    out["RSI_14"] = out["RSI_14"].fillna(50.0)

    # Stochastic RSI (14, 3, 3)
    rsi_min = out["RSI_14"].rolling(14).min()
    rsi_max = out["RSI_14"].rolling(14).max()
    stoch_rsi = (out["RSI_14"] - rsi_min) / (rsi_max - rsi_min).replace(0, np.nan)
    out["StochRSI_K"] = stoch_rsi.rolling(3).mean() * 100.0
    out["StochRSI_D"] = out["StochRSI_K"].rolling(3).mean()

    # MACD (12, 26, 9)
    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    out["MACD"] = ema12 - ema26
    out["MACD_Signal"] = out["MACD"].ewm(span=9, adjust=False).mean()
    out["MACD_Hist"] = out["MACD"] - out["MACD_Signal"]

    # Bollinger Bands (20, 2)
    bb_mid = out["SMA_20"]
    bb_std = close.rolling(20).std()
    out["BB_Mid"] = bb_mid
    out["BB_Upper"] = bb_mid + 2.0 * bb_std
    out["BB_Lower"] = bb_mid - 2.0 * bb_std
    bb_range = (out["BB_Upper"] - out["BB_Lower"]).replace(0, np.nan)
    out["BB_PctB"] = (close - out["BB_Lower"]) / bb_range
    out["BB_Width"] = bb_range / bb_mid.replace(0, np.nan)
    out["ZScore_20"] = (close - bb_mid) / bb_std.replace(0, np.nan)

    # Keltner Channels (20, 1.5*ATR20) & TTM Volatility Squeeze
    atr20 = _wilder_ema(tr, 20)
    kc_mid = close.ewm(span=20, adjust=False).mean()
    out["KC_Upper"] = kc_mid + 1.5 * atr20
    out["KC_Lower"] = kc_mid - 1.5 * atr20
    out["Squeeze_On"] = (out["BB_Upper"] < out["KC_Upper"]) & (out["BB_Lower"] > out["KC_Lower"])

    # ADX(14) & Directional Movement
    up_move = high.diff()
    down_move = -low.diff()
    plus_dm = np.where((up_move > down_move) & (up_move > 0), up_move, 0.0)
    minus_dm = np.where((down_move > up_move) & (down_move > 0), down_move, 0.0)
    tr14 = _wilder_ema(tr, 14).replace(0, np.nan)
    out["Plus_DI"] = 100.0 * _wilder_ema(pd.Series(plus_dm, index=df.index), 14) / tr14
    out["Minus_DI"] = 100.0 * _wilder_ema(pd.Series(minus_dm, index=df.index), 14) / tr14
    dx = 100.0 * (out["Plus_DI"] - out["Minus_DI"]).abs() / (out["Plus_DI"] + out["Minus_DI"]).replace(0, np.nan)
    out["ADX_14"] = _wilder_ema(dx, 14)

    # CCI(20)
    tp = (high + low + close) / 3.0
    tp_sma = tp.rolling(20).mean()
    mad = tp.rolling(20).apply(lambda x: np.mean(np.abs(x - np.mean(x))), raw=True).replace(0, np.nan)
    out["CCI_20"] = (tp - tp_sma) / (0.015 * mad)

    # SuperTrend(10, 3)
    st_line, st_dir = compute_supertrend(out, period=10, multiplier=3.0)
    out["SuperTrend"] = st_line
    out["SuperTrend_Dir"] = st_dir

    # Volume & Money Flow
    vol_sma20 = vol.rolling(20).mean().replace(0, np.nan)
    out["Vol_SMA_20"] = vol_sma20
    out["RVOL_20"] = vol / vol_sma20

    obv_dir = np.sign(close.diff()).fillna(0.0)
    out["OBV"] = (obv_dir * vol).cumsum()
    obv_std = out["OBV"].rolling(20).std().replace(0, np.nan)
    out["OBV_Z_20"] = (out["OBV"] - out["OBV"].rolling(20).mean()) / obv_std

    hl_span = (high - low).replace(0, np.nan)
    mfm = ((close - low) - (high - close)) / hl_span
    mfv = mfm.fillna(0.0) * vol
    out["CMF_20"] = mfv.rolling(20).sum() / vol.rolling(20).sum().replace(0, np.nan)

    # Rolling Returns & 52W High/Low Proximity
    out["Ret_1D"] = close.pct_change(1) * 100.0
    out["Ret_5D"] = close.pct_change(5) * 100.0
    out["Ret_21D"] = close.pct_change(21) * 100.0
    out["Ret_63D"] = close.pct_change(63) * 100.0
    out["Ret_126D"] = close.pct_change(126) * 100.0

    high_252 = high.rolling(252, min_periods=60).max()
    low_252 = low.rolling(252, min_periods=60).min()
    out["High_52W"] = high_252
    out["Low_52W"] = low_252
    out["Pct_From_52W_High"] = ((close / high_252) - 1.0) * 100.0
    out["Pct_From_52W_Low"] = ((close / low_252) - 1.0) * 100.0

    # Daily log return & rolling Sharpe (6M = 126 trading days)
    log_ret = np.log(close / close.shift(1))
    roll_mean = log_ret.rolling(126, min_periods=60).mean()
    roll_std = log_ret.rolling(126, min_periods=60).std().replace(0, np.nan)
    out["Sharpe_6M"] = ((roll_mean * 252.0) - 0.065) / (roll_std * np.sqrt(252.0))

    # Mansfield Relative Strength vs Benchmark (Nifty 50)
    if benchmark_df is not None and not benchmark_df.empty and "Close" in benchmark_df.columns:
        bench_close = benchmark_df["Close"].reindex(out.index).ffill()
        rs_line = close / bench_close.replace(0, np.nan)
        rs_sma = rs_line.rolling(252, min_periods=60).mean()
        out["Mansfield_RS"] = ((rs_line / rs_sma) - 1.0) * 100.0
        out["RS_21D_Excess"] = out["Ret_21D"] - (bench_close.pct_change(21) * 100.0)
    else:
        out["Mansfield_RS"] = 0.0
        out["RS_21D_Excess"] = out["Ret_21D"]

    # Candle body metadata & liquidity turnover (INR Crores)
    out["Body_Pct"] = ((close - open_px) / open_px.replace(0, np.nan)) * 100.0
    out["Avg_Turnover_Cr"] = (close * vol).rolling(20, min_periods=5).mean() / 1e7
    out["Dist_EMA21_Pct"] = ((close / out["EMA_21"].replace(0, np.nan)) - 1.0) * 100.0

    # Anchored VWAP from recent 52W low (or available low)
    if len(out) >= 30:
        tail_idx = min(len(out), 252)
        low_pos = int(np.argmin(low.tail(tail_idx).to_numpy()))
        anchor_slice = out.iloc[len(out) - tail_idx + low_pos :]
        tp_anc = (anchor_slice["High"] + anchor_slice["Low"] + anchor_slice["Close"]) / 3.0
        cum_pv = (tp_anc * anchor_slice["Volume"]).cumsum()
        cum_v = anchor_slice["Volume"].cumsum().replace(0, np.nan)
        avwap = cum_pv / cum_v
        out["AVWAP_52W_Low"] = avwap.reindex(out.index)
    else:
        out["AVWAP_52W_Low"] = np.nan

    # Weekly Multi-Timeframe (MTF) Confluence
    if isinstance(out.index, pd.DatetimeIndex) and len(out) >= 60:
        wk = out.resample("W-FRI").agg(
            {"Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum"}
        ).dropna()
        if len(wk) >= 15:
            wk_close = wk["Close"]
            wk_ema20 = wk_close.ewm(span=20, adjust=False).mean()
            wk_ema50 = wk_close.ewm(span=50, adjust=False).mean()
            wk_delta = wk_close.diff()
            wk_gain = _wilder_ema(wk_delta.clip(lower=0.0), 14)
            wk_loss = _wilder_ema((-wk_delta).clip(lower=0.0), 14)
            wk_rs = wk_gain / wk_loss.replace(0, np.nan)
            wk_rsi = (100.0 - (100.0 / (1.0 + wk_rs))).fillna(50.0)
            _, wk_st_dir = compute_supertrend(wk, period=10, multiplier=3.0)

            wk_sig = np.where(
                (wk_close > wk_ema20) & (wk_ema20 >= wk_ema50) & (wk_st_dir == 1),
                "BULL",
                np.where((wk_close < wk_ema20) & (wk_st_dir == -1), "BEAR", "NEUTRAL"),
            )
            wk_df = pd.DataFrame(
                {
                    "Weekly_Trend": wk_sig,
                    "Weekly_RSI": wk_rsi.to_numpy(),
                    "Weekly_EMA20": wk_ema20.to_numpy(),
                },
                index=wk.index,
            )
            mapped = wk_df.reindex(out.index, method="ffill")
            out["Weekly_Trend"] = mapped["Weekly_Trend"].fillna("NEUTRAL")
            out["Weekly_RSI"] = mapped["Weekly_RSI"].fillna(50.0)
            out["Weekly_EMA20"] = mapped["Weekly_EMA20"].fillna(out["EMA_50"])
        else:
            out["Weekly_Trend"] = "NEUTRAL"
            out["Weekly_RSI"] = 50.0
            out["Weekly_EMA20"] = out["EMA_50"]
    else:
        out["Weekly_Trend"] = "NEUTRAL"
        out["Weekly_RSI"] = 50.0
        out["Weekly_EMA20"] = out["EMA_50"]

    return out


def compute_volume_profile_poc(df: pd.DataFrame, lookback: int = 160, bins: int = 24) -> Optional[float]:
    """Compute Volume-by-Price Point of Control (price level with heaviest traded volume)."""
    sub = df.tail(lookback)
    if len(sub) < 20:
        return None
    prices = sub["Close"].to_numpy(dtype=float)
    vols = sub["Volume"].to_numpy(dtype=float)
    p_min, p_max = float(np.min(prices)), float(np.max(prices))
    if p_max <= p_min:
        return round(p_min, 2)
    hist, edges = np.histogram(prices, bins=bins, weights=vols)
    idx = int(np.argmax(hist))
    poc = (edges[idx] + edges[idx + 1]) / 2.0
    return round(float(poc), 2)


def find_support_resistance(
    df: pd.DataFrame,
    lookback: int = 160,
    window: int = 5,
    max_levels: int = 3,
) -> Dict[str, List[float]]:
    """Identify clustered pivot support & resistance levels around current price."""
    sub = df.tail(lookback)
    if len(sub) < window * 3:
        return {"supports": [], "resistances": []}

    highs = sub["High"].to_numpy(dtype=float)
    lows = sub["Low"].to_numpy(dtype=float)
    last_close = float(sub["Close"].iloc[-1])

    pivot_highs: List[float] = []
    pivot_lows: List[float] = []

    for i in range(window, len(sub) - window):
        if highs[i] == np.max(highs[i - window : i + window + 1]):
            pivot_highs.append(float(highs[i]))
        if lows[i] == np.min(lows[i - window : i + window + 1]):
            pivot_lows.append(float(lows[i]))

    def _cluster(levels: List[float], tol: float = 0.018) -> List[float]:
        if not levels:
            return []
        sorted_lvls = sorted(levels)
        clusters: List[List[float]] = [[sorted_lvls[0]]]
        for lvl in sorted_lvls[1:]:
            if abs(lvl - np.mean(clusters[-1])) / max(np.mean(clusters[-1]), 1e-6) <= tol:
                clusters[-1].append(lvl)
            else:
                clusters.append([lvl])
        # Sort by cluster strength (count) and proximity to price
        clustered = [(float(np.mean(c)), len(c)) for c in clusters]
        clustered.sort(key=lambda x: (-x[1], abs(x[0] - last_close)))
        return [round(lvl, 2) for lvl, _ in clustered]

    all_levels = _cluster(pivot_highs + pivot_lows)
    supports = sorted([lvl for lvl in all_levels if lvl < last_close], reverse=True)[:max_levels]
    resistances = sorted([lvl for lvl in all_levels if lvl > last_close])[:max_levels]
    return {"supports": supports, "resistances": resistances}
