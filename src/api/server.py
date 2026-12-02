"""Decoupled FastAPI REST service for NSE Quant, News, ML & Alerts."""

from __future__ import annotations

import os
from contextlib import asynccontextmanager
from typing import Any, Dict, Optional

from fastapi import FastAPI, HTTPException, Query

from src.alerts.notifier import evaluate_and_dispatch_alerts, get_recent_alerts
from src.analysis.indicators import find_support_resistance
from src.analysis.news_sentiment import analyze_stock_news
from src.analysis.scoring import build_beginner_verdict, scan_universe, score_single_stock
from src.analysis.trade_plan import build_trade_plan
from src.api.scheduler import ISTBackgroundScheduler
from src.config import DEFAULT_UNIVERSE_NAME, STRATEGY_PRESETS
from src.data.cache import get_cache_stats, load_fundamentals_cache
from src.data.market_data import fetch_benchmarks, fetch_ohlcv_batch
from src.data.news import fetch_stock_news
from src.data.store import init_db, list_job_runs
from src.data.synthetic import generate_synthetic_universe_data
from src.data.universe import load_universe
from src.ml.predictor import train_and_predict
from src.ml.regime import detect_market_regime

scheduler = ISTBackgroundScheduler()


def _load_data_bundle(universe_name: str = DEFAULT_UNIVERSE_NAME, force_refresh: bool = False) -> Dict[str, Any]:
    demo = os.environ.get("NIFTY_ANALYSER_DEMO") == "1"
    uni_df, src = load_universe(universe_name, allow_network=not demo)
    if demo:
        ohlcv_map, benchmarks, fund_map = generate_synthetic_universe_data(uni_df, periods=500)
        return {"universe_df": uni_df, "source": f"{src}:demo", "ohlcv": ohlcv_map, "benchmarks": benchmarks, "fundamentals": fund_map}

    benchmarks = fetch_benchmarks(force_refresh=force_refresh)
    ohlcv_map = fetch_ohlcv_batch(uni_df["symbol"].tolist(), force_refresh=force_refresh)
    fund_map = load_fundamentals_cache()
    if not ohlcv_map:
        ohlcv_map, benchmarks, fund_map = generate_synthetic_universe_data(uni_df, periods=500)
        src = f"{src}:fallback_demo"
    return {"universe_df": uni_df, "source": src, "ohlcv": ohlcv_map, "benchmarks": benchmarks, "fundamentals": fund_map}


def _scheduled_market_refresh_job() -> str:
    bundle = _load_data_bundle(DEFAULT_UNIVERSE_NAME, force_refresh=True)
    board = scan_universe(
        bundle["universe_df"],
        bundle["ohlcv"],
        benchmark_df=bundle["benchmarks"].get("NIFTY_50"),
        fundamentals_map=bundle["fundamentals"],
    )
    alerts = evaluate_and_dispatch_alerts(board, bundle["ohlcv"], dispatch_external=True)
    return f"Refreshed {len(bundle['ohlcv'])} stocks; triggered {len(alerts)} alerts."


@asynccontextmanager
async def lifespan(_app: FastAPI):
    init_db()
    if os.environ.get("ENABLE_IST_SCHEDULER", "1") == "1":
        scheduler.register_daily_ist_job("pre_market_refresh", "09:05", _scheduled_market_refresh_job)
        scheduler.register_daily_ist_job("post_market_eod_scan", "16:00", _scheduled_market_refresh_job)
        scheduler.start()
    try:
        yield
    finally:
        scheduler.stop()


app = FastAPI(
    title="NSE Quant, News & ML Stock Analyser API",
    version="2.1.0",
    description="Decoupled REST backend for universe screening, GMM market regime detection, ML forecasts, and alerts.",
    lifespan=lifespan,
)


@app.get("/health")
def health() -> Dict[str, Any]:
    return {
        "status": "ok",
        "cache": get_cache_stats(),
        "recent_jobs": list_job_runs(limit=5),
    }


@app.get("/regime")
def get_market_regime() -> Dict[str, Any]:
    bundle = _load_data_bundle()
    bm = bundle["benchmarks"]
    res = detect_market_regime(bm.get("NIFTY_50"), bm.get("INDIA_VIX"))
    return {
        "current_regime": res.current_regime,
        "regime_probs": res.regime_probs,
        "position_size_mult": res.position_size_mult,
        "risk_mode": res.risk_mode,
        "summary": res.summary,
    }


@app.get("/screener")
def get_screener(
    universe: str = Query(DEFAULT_UNIVERSE_NAME),
    preset: str = Query("Balanced Quant (All-Rounder)"),
    min_score: float = Query(0.0),
    hide_red_flags: bool = Query(False),
    limit: int = Query(50, ge=1, le=750),
) -> Dict[str, Any]:
    bundle = _load_data_bundle(universe)
    weights = STRATEGY_PRESETS.get(preset, STRATEGY_PRESETS["Balanced Quant (All-Rounder)"])["weights"]
    board = scan_universe(
        bundle["universe_df"],
        bundle["ohlcv"],
        benchmark_df=bundle["benchmarks"].get("NIFTY_50"),
        fundamentals_map=bundle["fundamentals"],
        weights=weights,
    )
    if board.empty:
        return {"count": 0, "results": []}
    filt = board[board["Quant Score"] >= min_score]
    if hide_red_flags:
        filt = filt[filt["Red Flags"] == "None"]
    top_slice = filt.head(limit).copy()
    records = top_slice.astype(object).where(top_slice.notna(), None).to_dict("records")
    return {
        "universe": universe,
        "source": bundle["source"],
        "count": int(len(filt)),
        "results": records,
    }


@app.get("/stock/{symbol}")
def get_stock_analysis(symbol: str, capital_inr: float = 500_000.0, risk_pct: float = 1.0) -> Dict[str, Any]:
    sym = symbol.strip().upper()
    bundle = _load_data_bundle()
    ohlcv = bundle["ohlcv"].get(sym)
    if ohlcv is None:
        raise HTTPException(status_code=404, detail=f"Symbol '{sym}' not found in loaded universe.")

    uni = bundle["universe_df"]
    row = uni[uni["symbol"] == sym]
    co_name = str(row.iloc[0]["company_name"]) if not row.empty else sym
    sector = str(row.iloc[0]["sector"]) if not row.empty else "Unknown"

    allow_net = os.environ.get("NIFTY_ANALYSER_DEMO") != "1"
    news_items = fetch_stock_news(sym, company_name=co_name, allow_network=allow_net)
    news_summary = analyze_stock_news(news_items)

    detail = score_single_stock(
        symbol=sym,
        ohlcv_df=ohlcv,
        benchmark_df=bundle["benchmarks"].get("NIFTY_50"),
        fundamental=bundle["fundamentals"].get(sym),
        company_name=co_name,
        sector=sector,
        news_info=news_summary,
    )
    ind_df = detail.pop("_ind_df")
    plan = build_trade_plan(ind_df, capital_inr=capital_inr, risk_pct=risk_pct)
    sr = find_support_resistance(ind_df)
    verdict = build_beginner_verdict(detail)

    return {
        "summary": detail,
        "trade_plan": plan,
        "support_resistance": sr,
        "beginner_verdict": verdict,
        "news": news_summary,
    }


@app.get("/ml/predict/{symbol}")
def get_ml_prediction(symbol: str, horizon: int = Query(10, ge=3, le=30)) -> Dict[str, Any]:
    sym = symbol.strip().upper()
    bundle = _load_data_bundle()
    ohlcv = bundle["ohlcv"].get(sym)
    if ohlcv is None:
        raise HTTPException(status_code=404, detail=f"Symbol '{sym}' not found.")

    bm = bundle["benchmarks"]
    res = train_and_predict(
        symbol=sym,
        ohlcv_df=ohlcv,
        benchmark_df=bm.get("NIFTY_50"),
        vix_df=bm.get("INDIA_VIX"),
        horizon=horizon,
    )
    return {
        "symbol": res.symbol,
        "horizon": res.horizon,
        "current_price": res.current_price,
        "predicted_price": res.predicted_price,
        "predicted_return_pct": res.predicted_return_pct,
        "prob_up_pct": res.prob_up_pct,
        "band_80": [res.lower_80_price, res.upper_80_price],
        "band_95": [res.lower_95_price, res.upper_95_price],
        "signal_label": res.signal_label,
        "oos_metrics": res.oos_metrics,
        "shap_contributions": res.shap_contributions.to_dict("records"),
    }


@app.post("/alerts/evaluate")
def run_alerts_endpoint(dispatch_external: bool = False) -> Dict[str, Any]:
    bundle = _load_data_bundle()
    board = scan_universe(
        bundle["universe_df"],
        bundle["ohlcv"],
        benchmark_df=bundle["benchmarks"].get("NIFTY_50"),
        fundamentals_map=bundle["fundamentals"],
    )
    triggered = evaluate_and_dispatch_alerts(board, bundle["ohlcv"], dispatch_external=dispatch_external)
    return {"triggered_count": len(triggered), "alerts": triggered}


@app.get("/alerts/history")
def alerts_history(limit: int = Query(50, ge=1, le=200)) -> Dict[str, Any]:
    return {"alerts": get_recent_alerts(limit=limit)}
