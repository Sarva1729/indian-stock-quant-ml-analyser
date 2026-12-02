"""Actionable ATR-based trade plan and position sizing calculator."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from src.analysis.indicators import find_support_resistance


def build_trade_plan(
    ind_df: pd.DataFrame,
    capital_inr: float = 500_000.0,
    risk_pct: float = 1.0,
    atr_stop_mult: float = 1.5,
    ml_target_price: Optional[float] = None,
) -> Dict[str, Any]:
    """Generate swing trade entry, stop-loss, targets, R:R, and share quantity."""
    last = ind_df.iloc[-1]
    price = float(last["Close"])
    atr = float(last["ATR_14"]) if pd.notna(last["ATR_14"]) else price * 0.02
    ema21 = float(last["EMA_21"])
    supertrend = float(last["SuperTrend"]) if pd.notna(last["SuperTrend"]) else price - atr_stop_mult * atr

    sr = find_support_resistance(ind_df)
    supports = sr["supports"]
    resistances = sr["resistances"]

    # Entry zone: current price or pullback toward EMA21
    entry_low = round(min(price, max(ema21, price - 0.5 * atr)), 2)
    entry_high = round(price * 1.005, 2)
    entry_ref = round(price, 2)

    # Stop loss: max of ATR-based stop and nearest structural support buffer (capped safely)
    atr_stop = price - atr_stop_mult * atr
    if int(last["SuperTrend_Dir"]) == 1 and supertrend < price and (price - supertrend) <= 3.0 * atr:
        stop_loss = max(atr_stop, supertrend * 0.995)
    elif supports and (price - supports[0]) <= 2.5 * atr:
        stop_loss = min(atr_stop, supports[0] * 0.992)
    else:
        stop_loss = atr_stop

    stop_loss = round(max(stop_loss, price * 0.85), 2)
    risk_per_share = max(entry_ref - stop_loss, price * 0.005)

    target_1 = round(entry_ref + 2.0 * risk_per_share, 2)
    target_2 = round(entry_ref + 3.0 * risk_per_share, 2)
    if resistances:
        if resistances[0] > entry_ref + 1.2 * risk_per_share:
            target_1 = round(resistances[0], 2)
        if len(resistances) > 1 and resistances[1] > target_1:
            target_2 = round(resistances[1], 2)

    if ml_target_price is not None and ml_target_price > target_1:
        target_2 = round(max(target_2, ml_target_price), 2)

    rr_t1 = round((target_1 - entry_ref) / risk_per_share, 2)
    rr_t2 = round((target_2 - entry_ref) / risk_per_share, 2)

    max_risk_inr = capital_inr * (risk_pct / 100.0)
    shares = int(max_risk_inr // risk_per_share)
    # Cap position at 25% of total capital for prudent portfolio concentration
    max_shares_by_cap = int((capital_inr * 0.25) // entry_ref) if entry_ref > 0 else 0
    shares = max(0, min(shares, max_shares_by_cap))
    position_value = round(shares * entry_ref, 2)

    return {
        "entry_ref": entry_ref,
        "entry_zone": f"₹{entry_low:,.2f} – ₹{entry_high:,.2f}",
        "stop_loss": stop_loss,
        "stop_loss_pct": round(((stop_loss / entry_ref) - 1.0) * 100.0, 2),
        "target_1": target_1,
        "target_1_pct": round(((target_1 / entry_ref) - 1.0) * 100.0, 2),
        "target_2": target_2,
        "target_2_pct": round(((target_2 / entry_ref) - 1.0) * 100.0, 2),
        "rr_t1": rr_t1,
        "rr_t2": rr_t2,
        "atr_14": round(atr, 2),
        "supports": supports,
        "resistances": resistances,
        "suggested_shares": shares,
        "position_value_inr": position_value,
        "max_loss_inr": round(shares * risk_per_share, 2),
        "capital_alloc_pct": round((position_value / capital_inr) * 100.0, 1) if capital_inr > 0 else 0.0,
    }


def check_portfolio_correlation(
    candidate_symbol: str,
    held_symbols: List[str],
    ohlcv_map: Dict[str, pd.DataFrame],
    lookback: int = 60,
) -> Dict[str, Any]:
    """Check 60-day return correlation between a candidate stock and existing holdings."""
    others = [s for s in held_symbols if s != candidate_symbol and s in ohlcv_map]
    if not others or candidate_symbol not in ohlcv_map:
        return {"max_corr": 0.0, "most_correlated": None, "warning": False}

    cand_ret = ohlcv_map[candidate_symbol]["Close"].pct_change().tail(lookback)
    max_corr = -1.0
    most_sym = None
    for s in others:
        other_ret = ohlcv_map[s]["Close"].pct_change().tail(lookback)
        aligned = pd.concat([cand_ret, other_ret], axis=1).dropna()
        if len(aligned) >= 20:
            corr = float(aligned.iloc[:, 0].corr(aligned.iloc[:, 1]))
            if np.isfinite(corr) and corr > max_corr:
                max_corr = corr
                most_sym = s

    if most_sym is None:
        return {"max_corr": 0.0, "most_correlated": None, "warning": False}

    return {
        "max_corr": round(max_corr, 2),
        "most_correlated": most_sym,
        "warning": max_corr >= 0.72,
    }
