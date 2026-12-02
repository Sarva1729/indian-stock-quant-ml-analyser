"""Multi-technique 6-pillar stock scoring, sector-relative normalization, and beginner guardrails."""

from __future__ import annotations

import time
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from src.analysis.indicators import compute_indicators
from src.analysis.patterns import detect_signals
from src.config import STRATEGY_PRESETS


def _clip_score(val: float) -> float:
    return float(np.clip(val, 0.0, 100.0))


def _safe_float(val: Any, default: Optional[float] = None) -> Optional[float]:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return default
    try:
        v = float(val)
        return default if np.isnan(v) else v
    except (TypeError, ValueError):
        return default


def score_trend_momentum(ind_df: pd.DataFrame) -> float:
    """Pillar 1: Daily + Weekly MTF trend alignment, ADX, SuperTrend, RS & 52W proximity."""
    c = ind_df.iloc[-1]
    close = float(c["Close"])
    ema9, ema21, ema50, ema200 = float(c["EMA_9"]), float(c["EMA_21"]), float(c["EMA_50"]), float(c["EMA_200"])

    score = 0.0
    # Daily EMA Alignment (max 24)
    if close > ema200:
        score += 8.0
    if ema50 > ema200:
        score += 6.0
    if close > ema50:
        score += 4.0
    if close > ema21 > ema50:
        score += 4.0
    if ema9 > ema21:
        score += 2.0

    # Weekly MTF Confluence (max 12)
    wk_trend = str(c.get("Weekly_Trend", "NEUTRAL"))
    if wk_trend == "BULL":
        score += 12.0
    elif wk_trend == "NEUTRAL":
        score += 5.0
    else:
        score += 0.0

    # SuperTrend & ADX (max 22)
    if int(c["SuperTrend_Dir"]) == 1:
        score += 11.0
    adx = _safe_float(c["ADX_14"], 15.0)
    plus_di = _safe_float(c["Plus_DI"], 15.0)
    minus_di = _safe_float(c["Minus_DI"], 15.0)
    if plus_di > minus_di:
        score += min(11.0, max(3.0, (adx - 10.0) * 0.4))

    # Multi-horizon momentum & Mansfield RS vs Nifty 50 (max 28)
    mrs = _safe_float(c["Mansfield_RS"], 0.0)
    score += np.clip((mrs + 10.0) * 0.60, 0.0, 14.0)

    ret21 = _safe_float(c["Ret_21D"], 0.0)
    ret63 = _safe_float(c["Ret_63D"], 0.0)
    mom_pts = np.clip((ret21 + 5.0) * 0.45, 0.0, 7.0) + np.clip((ret63 + 10.0) * 0.22, 0.0, 7.0)
    score += mom_pts

    # 52W High Proximity (max 14)
    pct_52h = _safe_float(c["Pct_From_52W_High"], -25.0)
    score += np.clip((pct_52h + 30.0) * 0.46, 0.0, 14.0)

    return _clip_score(score)


def score_mean_reversion(ind_df: pd.DataFrame) -> float:
    """Pillar 2: Swing entry timing (healthy pullbacks, RSI, BB %B, MACD turn, Squeeze)."""
    c = ind_df.iloc[-1]
    prev = ind_df.iloc[-2]
    rsi = _safe_float(c["RSI_14"], 50.0)
    bb_pct = _safe_float(c["BB_PctB"], 0.5)
    z20 = _safe_float(c["ZScore_20"], 0.0)
    macd_hist = _safe_float(c["MACD_Hist"], 0.0)
    prev_hist = _safe_float(prev["MACD_Hist"], 0.0)
    in_uptrend = float(c["Close"]) > float(c["EMA_200"])

    score = 0.0
    if in_uptrend:
        if 42.0 <= rsi <= 58.0:
            score += 34.0
        elif 32.0 <= rsi < 42.0:
            score += 30.0
        elif 58.0 < rsi <= 68.0:
            score += 24.0
        elif rsi < 32.0:
            score += 22.0
        else:
            score += max(6.0, 20.0 - (rsi - 68.0) * 0.8)
    else:
        if rsi <= 30.0:
            score += 28.0
        elif 30.0 < rsi <= 42.0:
            score += 20.0
        else:
            score += 10.0

    if 0.15 <= bb_pct <= 0.65:
        score += 26.0
    elif bb_pct < 0.15:
        score += 22.0 if in_uptrend else 16.0
    elif 0.65 < bb_pct <= 0.90:
        score += 18.0
    else:
        score += 8.0

    if -1.5 <= z20 <= 0.5:
        score += 4.0

    if macd_hist > 0 and macd_hist > prev_hist:
        score += 20.0
    elif macd_hist > prev_hist:
        score += 14.0
    elif macd_hist > 0:
        score += 10.0
    else:
        score += 3.0

    if bool(c["Squeeze_On"]):
        score += 15.0
    elif bool(ind_df["Squeeze_On"].tail(5).any()):
        score += 10.0
    else:
        score += 4.0

    return _clip_score(score)


def score_volume_flow(ind_df: pd.DataFrame, delivery_pct: Optional[float] = None) -> float:
    """Pillar 3: Institutional volume flow (RVOL, CMF, OBV Z-score, Delivery %) & 6M Sharpe."""
    c = ind_df.iloc[-1]
    rvol = _safe_float(c["RVOL_20"], 1.0)
    cmf = _safe_float(c["CMF_20"], 0.0)
    obv_z = _safe_float(c["OBV_Z_20"], 0.0)
    sharpe = _safe_float(c["Sharpe_6M"], 0.0)
    ret_1d = _safe_float(c["Ret_1D"], 0.0)

    score = 0.0
    if rvol >= 1.2 and ret_1d >= 0:
        score += min(25.0, 14.0 + (rvol - 1.0) * 8.0)
    elif rvol >= 1.5 and ret_1d < -1.0:
        score += 5.0
    else:
        score += 12.0

    score += np.clip((cmf + 0.25) / 0.50 * 25.0, 0.0, 25.0)
    score += np.clip((obv_z + 2.0) / 4.0 * 25.0, 0.0, 25.0)
    score += np.clip((sharpe + 0.5) / 3.0 * 25.0, 0.0, 25.0)

    # NSE Delivery % institutional confirmation adjustment (-6 to +8)
    if delivery_pct is not None:
        if delivery_pct >= 55.0 and ret_1d >= 0:
            score += 8.0
        elif delivery_pct >= 45.0:
            score += 4.0
        elif delivery_pct < 22.0 and rvol >= 1.5:
            score -= 6.0  # Intraday speculative churn warning

    return _clip_score(score)


def _compute_sector_baselines(
    fundamentals_map: Dict[str, Dict[str, Any]],
    universe_df: pd.DataFrame,
) -> Dict[str, Dict[str, float]]:
    """Compute sector median P/E and ROE for sector-relative valuation scoring."""
    sec_map = dict(zip(universe_df["symbol"], universe_df["sector"]))
    buckets: Dict[str, Dict[str, List[float]]] = {}
    for sym, entry in fundamentals_map.items():
        if not entry:
            continue
        sec = str(sec_map.get(sym) or entry.get("sector") or "Unknown")
        b = buckets.setdefault(sec, {"pe": [], "roe": []})
        pe = _safe_float(entry.get("forwardPE")) or _safe_float(entry.get("trailingPE"))
        roe = _safe_float(entry.get("returnOnEquity"))
        if pe is not None and 2.0 < pe < 150.0:
            b["pe"].append(pe)
        if roe is not None and -0.5 < roe < 1.5:
            b["roe"].append(roe)

    baselines: Dict[str, Dict[str, float]] = {}
    for sec, vals in buckets.items():
        baselines[sec] = {
            "median_pe": float(np.median(vals["pe"])) if len(vals["pe"]) >= 3 else 26.0,
            "median_roe": float(np.median(vals["roe"])) if len(vals["roe"]) >= 3 else 0.15,
        }
    return baselines


def score_fundamentals(
    fund: Optional[Dict[str, Any]],
    last_close: float,
    sector_baseline: Optional[Dict[str, float]] = None,
) -> float:
    """Pillar 4: Sector-relative valuation, ROE, margins, leverage, growth & analyst upside."""
    if not fund:
        return 50.0

    pe = _safe_float(fund.get("trailingPE"))
    fwd_pe = _safe_float(fund.get("forwardPE"))
    roe = _safe_float(fund.get("returnOnEquity"))
    margin = _safe_float(fund.get("profitMargins"))
    de = _safe_float(fund.get("debtToEquity"))
    rev_g = _safe_float(fund.get("revenueGrowth"))
    earn_g = _safe_float(fund.get("earningsGrowth"))
    target = _safe_float(fund.get("targetMeanPrice"))

    med_pe = sector_baseline.get("median_pe", 26.0) if sector_baseline else 26.0
    med_roe = sector_baseline.get("median_roe", 0.15) if sector_baseline else 0.15

    parts: List[float] = []

    use_pe = fwd_pe if (fwd_pe is not None and fwd_pe > 0) else pe
    if use_pe is not None:
        if use_pe <= 0:
            parts.append(15.0)
        else:
            # Sector-relative P/E ratio (1.0 = sector median -> ~65 pts, 0.7x median -> ~85 pts)
            rel_pe = use_pe / max(med_pe, 8.0)
            parts.append(float(np.clip(110.0 - rel_pe * 42.0, 15.0, 95.0)))

    if roe is not None:
        rel_roe = roe / max(med_roe, 0.08)
        parts.append(float(np.clip(35.0 + rel_roe * 40.0, 10.0, 100.0)))

    if margin is not None:
        parts.append(float(np.clip((margin + 0.05) / 0.25 * 90.0, 10.0, 100.0)))

    if de is not None:
        de_ratio = de / 100.0 if de > 10.0 else de
        parts.append(float(np.clip(100.0 - de_ratio * 40.0, 15.0, 100.0)))

    growth_vals = [g for g in (rev_g, earn_g) if g is not None]
    if growth_vals:
        avg_g = float(np.mean(growth_vals))
        parts.append(float(np.clip((avg_g + 0.10) / 0.40 * 95.0, 10.0, 100.0)))

    if target is not None and last_close > 0:
        upside = (target / last_close) - 1.0
        parts.append(float(np.clip((upside + 0.10) / 0.35 * 95.0, 15.0, 100.0)))

    if not parts:
        return 50.0
    return _clip_score(float(np.mean(parts)))


def score_patterns(bullish_tags: List[str], bearish_tags: List[str]) -> float:
    """Pillar 5: Price-action and chart pattern conviction."""
    base = 50.0
    base += len(bullish_tags) * 11.0
    base -= len(bearish_tags) * 14.0
    return _clip_score(base)


def compute_red_flags(
    ind_df: pd.DataFrame,
    fundamental: Optional[Dict[str, Any]] = None,
    news_score: float = 50.0,
) -> List[str]:
    """Identify beginner risk & trap warnings (chasing, falling knives, illiquidity, earnings)."""
    c = ind_df.iloc[-1]
    flags: List[str] = []

    dist_ema21 = _safe_float(c.get("Dist_EMA21_Pct"), 0.0)
    rsi = _safe_float(c["RSI_14"], 50.0)
    atr_pct = _safe_float(c["ATR_Pct"], 2.0)
    turnover_cr = _safe_float(c.get("Avg_Turnover_Cr"), 50.0)
    above_200 = float(c["Close"]) > float(c["EMA_200"])
    wk_trend = str(c.get("Weekly_Trend", "NEUTRAL"))

    if dist_ema21 > 10.5 or rsi >= 76.0:
        flags.append("EXTENDED / CHASE RISK")
    if not above_200 and int(c["SuperTrend_Dir"]) == -1 and wk_trend == "BEAR":
        flags.append("FALLING KNIFE")
    if turnover_cr < 10.0:
        flags.append("LOW LIQUIDITY (<₹10Cr/d)")
    if atr_pct >= 4.5:
        flags.append("HIGH VOLATILITY")
    if news_score <= 36.0:
        flags.append("NEGATIVE NEWS RISK")

    if fundamental and fundamental.get("earningsTimestamp"):
        try:
            e_ts = float(fundamental["earningsTimestamp"])
            days_to_earn = (e_ts - time.time()) / 86400.0
            if 0.0 <= days_to_earn <= 5.0:
                flags.append("EARNINGS IN <=5D")
        except Exception:
            pass

    return flags


def classify_conviction(
    composite_score: float,
    pillar_scores: List[float],
    red_flags: List[str],
) -> str:
    """Multi-pillar confluence gate so isolated spikes cannot produce false STRONG BUY."""
    pillars_ok = sum(1 for s in pillar_scores if s >= 55.0)
    severe_risk = any(f in red_flags for f in ("FALLING KNIFE", "LOW LIQUIDITY (<₹10Cr/d)"))

    if composite_score >= 73.0 and pillars_ok >= 3 and not severe_risk:
        return "STRONG BUY"
    if composite_score >= 62.0 and pillars_ok >= 2 and "FALLING KNIFE" not in red_flags:
        return "BUY"
    if composite_score >= 47.0:
        return "WATCH / HOLD"
    if composite_score >= 35.0:
        return "WEAK"
    return "AVOID"


def build_beginner_verdict(detail: Dict[str, Any]) -> List[str]:
    """Generate 3 plain-English explanation bullets for new traders."""
    bullets: List[str] = []
    sym = detail["Symbol"]
    wk = detail.get("Weekly Trend", "NEUTRAL")
    rs = detail.get("RS vs Nifty", 0.0)
    rsi = detail.get("RSI(14)", 50.0)
    rvol = detail.get("RVOL", 1.0)
    red_flags = detail.get("Red Flags", "None")

    if detail["Above 200DMA"] and wk == "BULL":
        bullets.append(
            f"**Trend (Green)**: {sym} is in a healthy long-term and weekly uptrend, outperforming Nifty 50 by {rs:+.1f} relative points."
        )
    elif detail["Above 200DMA"]:
        bullets.append(
            f"**Trend (Mixed)**: {sym} is above its 200-day average, though its weekly trend is {wk}. Wait for clear momentum."
        )
    else:
        bullets.append(
            f"**Trend (Red)**: {sym} is below its 200-day average ({wk} weekly trend) — higher risk of overhead selling pressure."
        )

    if 40.0 <= rsi <= 60.0 and detail["Above 200DMA"]:
        bullets.append(
            f"**Entry Timing (Sweet Spot)**: RSI is {rsi:.1f} (not overbought), offering a calm entry zone with {rvol:.2f}x volume activity."
        )
    elif rsi > 72.0:
        bullets.append(
            f"**Entry Timing (Stretched)**: RSI is {rsi:.1f} — price has already rallied fast; consider waiting for a pullback toward EMA-21."
        )
    else:
        bullets.append(
            f"**Entry Timing**: RSI is {rsi:.1f} with {rvol:.2f}x normal volume (`{detail.get('SuperTrend')}` SuperTrend)."
        )

    news_lbl = detail.get("News Sentiment", "NEUTRAL")
    if red_flags != "None":
        bullets.append(f"**Risk Guardrail**: Watch out for `{red_flags}`. News status: `{news_lbl}`.")
    else:
        bullets.append(f"**Risk & News**: No red-flag entry warnings triggered. News status: `{news_lbl}`.")

    return bullets


def score_single_stock(
    symbol: str,
    ohlcv_df: pd.DataFrame,
    benchmark_df: Optional[pd.DataFrame] = None,
    fundamental: Optional[Dict[str, Any]] = None,
    weights: Optional[Dict[str, float]] = None,
    company_name: str = "",
    sector: str = "",
    news_info: Optional[Dict[str, Any]] = None,
    nse_meta: Optional[Dict[str, Any]] = None,
    sector_baseline: Optional[Dict[str, float]] = None,
) -> Optional[Dict[str, Any]]:
    """Compute indicators, 6-pillar scores, MTF status, signals, and red-flag guardrails."""
    if ohlcv_df is None or len(ohlcv_df) < 60:
        return None

    w = weights or STRATEGY_PRESETS["Balanced Quant (All-Rounder)"]["weights"]
    w_sum = sum(w.values()) or 1.0
    norm_w = {k: v / w_sum for k, v in w.items()}

    ind_df = compute_indicators(ohlcv_df, benchmark_df=benchmark_df)
    last = ind_df.iloc[-1]
    last_close = float(last["Close"])

    bullish_tags, bearish_tags = detect_signals(ind_df)
    delivery_pct = _safe_float(nse_meta.get("delivery_pct")) if nse_meta else None
    news_score = _safe_float(news_info.get("news_score"), 50.0) if news_info else 50.0
    news_label = str(news_info.get("sentiment_label", "NO RECENT NEWS")) if news_info else "NO RECENT NEWS"
    news_cats = news_info.get("catalysts", []) if news_info else []

    s_trend = score_trend_momentum(ind_df)
    s_mr = score_mean_reversion(ind_df)
    s_vol = score_volume_flow(ind_df, delivery_pct=delivery_pct)
    s_fund = score_fundamentals(fundamental, last_close, sector_baseline=sector_baseline)
    s_pat = score_patterns(bullish_tags, bearish_tags)
    s_news = _clip_score(news_score)

    composite = (
        s_trend * norm_w.get("trend_momentum", 0.26)
        + s_mr * norm_w.get("mean_reversion", 0.14)
        + s_vol * norm_w.get("volume_flow", 0.18)
        + s_fund * norm_w.get("fundamentals", 0.18)
        + s_pat * norm_w.get("patterns", 0.12)
        + s_news * norm_w.get("news_catalyst", 0.12)
    )
    composite = _clip_score(composite)

    red_flags = compute_red_flags(ind_df, fundamental=fundamental, news_score=s_news)
    rating = classify_conviction(composite, [s_trend, s_mr, s_vol, s_fund, s_pat, s_news], red_flags)

    pe = _safe_float(fundamental.get("trailingPE")) if fundamental else None
    roe = _safe_float(fundamental.get("returnOnEquity")) if fundamental else None
    mcap = _safe_float(fundamental.get("marketCap")) if fundamental else None
    target = _safe_float(fundamental.get("targetMeanPrice")) if fundamental else None
    upside_pct = ((target / last_close) - 1.0) * 100.0 if (target and last_close > 0) else None

    return {
        "Symbol": symbol,
        "Company": company_name or symbol,
        "Sector": sector or (fundamental.get("sector") if fundamental else "Unknown") or "Unknown",
        "Price": round(last_close, 2),
        "1D %": round(_safe_float(last["Ret_1D"], 0.0), 2),
        "1W %": round(_safe_float(last["Ret_5D"], 0.0), 2),
        "1M %": round(_safe_float(last["Ret_21D"], 0.0), 2),
        "3M %": round(_safe_float(last["Ret_63D"], 0.0), 2),
        "Quant Score": round(composite, 1),
        "Rating": rating,
        "Trend": round(s_trend, 1),
        "Timing": round(s_mr, 1),
        "Volume/Flow": round(s_vol, 1),
        "Fundamentals": round(s_fund, 1),
        "Patterns": round(s_pat, 1),
        "News": round(s_news, 1),
        "News Sentiment": news_label,
        "Catalysts": ", ".join(news_cats) if news_cats else "-",
        "RSI(14)": round(_safe_float(last["RSI_14"], 50.0), 1),
        "ADX(14)": round(_safe_float(last["ADX_14"], 0.0), 1),
        "RVOL": round(_safe_float(last["RVOL_20"], 1.0), 2),
        "Turnover (Cr)": round(_safe_float(last.get("Avg_Turnover_Cr"), 0.0), 1),
        "ATR %": round(_safe_float(last["ATR_Pct"], 0.0), 2),
        "RS vs Nifty": round(_safe_float(last["Mansfield_RS"], 0.0), 2),
        "52W High %": round(_safe_float(last["Pct_From_52W_High"], 0.0), 2),
        "SuperTrend": "BULL" if int(last["SuperTrend_Dir"]) == 1 else "BEAR",
        "Weekly Trend": str(last.get("Weekly_Trend", "NEUTRAL")),
        "Squeeze": bool(last["Squeeze_On"]),
        "Above 50DMA": bool(last_close > float(last["EMA_50"])),
        "Above 200DMA": bool(last_close > float(last["EMA_200"])),
        "Delivery %": round(delivery_pct, 1) if delivery_pct is not None else np.nan,
        "P/E": round(pe, 1) if pe is not None else np.nan,
        "ROE %": round(roe * 100.0, 1) if roe is not None else np.nan,
        "MCap (Cr)": round(mcap / 1e7, 0) if mcap is not None else np.nan,
        "Target Upside %": round(upside_pct, 1) if upside_pct is not None else np.nan,
        "Bullish Signals": ", ".join(bullish_tags) if bullish_tags else "-",
        "Bearish Alerts": ", ".join(bearish_tags) if bearish_tags else "-",
        "Red Flags": ", ".join(red_flags) if red_flags else "None",
        "_ind_df": ind_df,
    }


def scan_universe(
    universe_df: pd.DataFrame,
    ohlcv_map: Dict[str, pd.DataFrame],
    benchmark_df: Optional[pd.DataFrame] = None,
    fundamentals_map: Optional[Dict[str, Dict[str, Any]]] = None,
    weights: Optional[Dict[str, float]] = None,
    news_map: Optional[Dict[str, Dict[str, Any]]] = None,
    nse_meta_map: Optional[Dict[str, Dict[str, Any]]] = None,
) -> pd.DataFrame:
    """Score and rank the selected NSE universe with sector-relative baselines."""
    rows: List[Dict[str, Any]] = []
    fundamentals_map = fundamentals_map or {}
    news_map = news_map or {}
    nse_meta_map = nse_meta_map or {}

    sector_baselines = _compute_sector_baselines(fundamentals_map, universe_df)

    for rec in universe_df.itertuples(index=False):
        sym = str(rec.symbol)
        df = ohlcv_map.get(sym)
        if df is None:
            continue
        sec = str(getattr(rec, "sector", "Unknown"))
        res = score_single_stock(
            symbol=sym,
            ohlcv_df=df,
            benchmark_df=benchmark_df,
            fundamental=fundamentals_map.get(sym),
            weights=weights,
            company_name=str(getattr(rec, "company_name", sym)),
            sector=sec,
            news_info=news_map.get(sym),
            nse_meta=nse_meta_map.get(sym),
            sector_baseline=sector_baselines.get(sec),
        )
        if res is not None:
            res.pop("_ind_df", None)
            rows.append(res)

    if not rows:
        return pd.DataFrame()
    out = pd.DataFrame(rows).sort_values("Quant Score", ascending=False).reset_index(drop=True)
    out.insert(0, "Rank", np.arange(1, len(out) + 1))
    return out
