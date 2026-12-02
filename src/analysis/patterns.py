"""Automated chart pattern, price-action, and regime signal detector."""

from __future__ import annotations

from typing import List, Tuple

import numpy as np
import pandas as pd


def detect_signals(ind_df: pd.DataFrame) -> Tuple[List[str], List[str]]:
    """Detect active bullish and bearish signals on the latest bar.

    Returns:
        (bullish_tags, bearish_tags)
    """
    if ind_df is None or len(ind_df) < 30:
        return [], []

    curr = ind_df.iloc[-1]
    prev = ind_df.iloc[-2]
    recent = ind_df.tail(6)

    bullish: List[str] = []
    bearish: List[str] = []

    close = float(curr["Close"])
    ema9 = float(curr["EMA_9"])
    ema21 = float(curr["EMA_21"])
    ema50 = float(curr["EMA_50"])
    ema200 = float(curr["EMA_200"])
    rsi = float(curr["RSI_14"])
    rvol = float(curr["RVOL_20"]) if pd.notna(curr["RVOL_20"]) else 1.0
    cmf = float(curr["CMF_20"]) if pd.notna(curr["CMF_20"]) else 0.0
    adx = float(curr["ADX_14"]) if pd.notna(curr["ADX_14"]) else 0.0

    # 1. EMA Stack & Golden/Death Cross
    if close > ema9 > ema21 > ema50 > ema200:
        bullish.append("FULL UPTREND STACK")
    if prev["EMA_50"] <= prev["EMA_200"] and ema50 > ema200:
        bullish.append("GOLDEN CROSS")
    elif prev["EMA_50"] >= prev["EMA_200"] and ema50 < ema200:
        bearish.append("DEATH CROSS")

    # 2. 52W High Breakout / Proximity
    pct_52h = float(curr["Pct_From_52W_High"]) if pd.notna(curr["Pct_From_52W_High"]) else -50.0
    if pct_52h >= -1.5 and rvol >= 1.3:
        bullish.append("52W HIGH BREAKOUT")
    elif pct_52h >= -3.0:
        bullish.append("NEAR 52W HIGH")

    # 3. Volatility Squeeze & Squeeze Release
    was_squeezed = bool(recent["Squeeze_On"].iloc[:-1].any())
    is_squeezed = bool(curr["Squeeze_On"])
    if is_squeezed:
        bullish.append("VOLATILITY SQUEEZE")
    elif was_squeezed and close > float(curr["BB_Upper"]) and rvol >= 1.2:
        bullish.append("SQUEEZE BREAKOUT")

    # 4. Swing Pullback to EMA21 in Primary Uptrend
    if close > ema50 > ema200 and abs(close - ema21) / max(ema21, 1.0) <= 0.02 and 36.0 <= rsi <= 54.0:
        bullish.append("EMA21 PULLBACK")

    # 5. SuperTrend Flip
    if int(prev["SuperTrend_Dir"]) == -1 and int(curr["SuperTrend_Dir"]) == 1:
        bullish.append("SUPERTREND BUY FLIP")
    elif int(prev["SuperTrend_Dir"]) == 1 and int(curr["SuperTrend_Dir"]) == -1:
        bearish.append("SUPERTREND SELL FLIP")

    # 6. Volume Accumulation / Distribution
    if rvol >= 1.6 and float(curr["Ret_1D"]) > 1.2:
        bullish.append("HIGH VOL SURGE")
    if cmf >= 0.12:
        bullish.append("INSTITUTIONAL ACCUM")
    elif cmf <= -0.15:
        bearish.append("DISTRIBUTION")

    # 7. RSI Extremes & Divergence
    if rsi <= 30.0:
        bullish.append("RSI OVERSOLD")
    elif rsi >= 76.0 and adx < 25.0:
        bearish.append("OVERBOUGHT EXHAUSTION")

    # Simple bullish RSI divergence over last 20 bars
    if len(ind_df) >= 25:
        win = ind_df.tail(22)
        first_half = win.iloc[:11]
        second_half = win.iloc[11:]
        if (
            float(second_half["Low"].min()) < float(first_half["Low"].min())
            and float(second_half["RSI_14"].min()) > float(first_half["RSI_14"].min()) + 3.0
            and rsi < 48.0
        ):
            bullish.append("BULLISH RSI DIV")

    # 8. Candlestick Triggers (Bullish Engulfing / Hammer)
    c_open, c_close, c_high, c_low = float(curr["Open"]), close, float(curr["High"]), float(curr["Low"])
    p_open, p_close = float(prev["Open"]), float(prev["Close"])
    body = abs(c_close - c_open)
    lower_wick = min(c_open, c_close) - c_low
    upper_wick = c_high - max(c_open, c_close)

    if p_close < p_open and c_close > c_open and c_open <= p_close and c_close >= p_open:
        bullish.append("BULLISH ENGULFING")
    if body > 0 and lower_wick >= 2.0 * body and upper_wick <= 0.4 * body and rsi < 45.0:
        bullish.append("HAMMER REVERSAL")
    if p_close > p_open and c_close < c_open and c_open >= p_close and c_close <= p_open:
        bearish.append("BEARISH ENGULFING")

    if close < ema50 < ema200:
        bearish.append("PRIMARY DOWNTREND")

    return bullish, bearish
