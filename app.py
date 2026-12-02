"""Indian Stock Quant, News & ML Analyser — Interactive Streamlit Trading Terminal."""

from __future__ import annotations

import os
from datetime import datetime
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from src.alerts.notifier import evaluate_and_dispatch_alerts, get_recent_alerts
from src.analysis.ai_analyst import generate_ai_stock_analysis, get_available_ai_backends
from src.analysis.indicators import compute_indicators, compute_volume_profile_poc, find_support_resistance
from src.analysis.news_sentiment import analyze_stock_news
from src.analysis.patterns import detect_signals
from src.analysis.scoring import build_beginner_verdict, scan_universe, score_single_stock
from src.analysis.trade_plan import build_trade_plan, check_portfolio_correlation
from src.config import DEFAULT_TRANSACTION_COST_BPS, DEFAULT_UNIVERSE_NAME, STRATEGY_PRESETS, UNIVERSES
from src.data.cache import clear_all_cache, get_cache_stats, load_fundamentals_cache
from src.data.journal import (
    close_paper_trade,
    compute_paper_portfolio_summary,
    load_paper_trades,
    open_paper_trade,
)
from src.data.market_data import (
    fetch_benchmarks,
    fetch_fundamentals_batch,
    fetch_intraday_ohlcv,
    fetch_ohlcv_batch,
    fetch_single_fundamental,
)
from src.data.news import fetch_india_market_headlines, fetch_news_batch, fetch_stock_news
from src.data.nse_data import fetch_fii_dii_activity, fetch_nse_symbol_microstructure
from src.data.synthetic import generate_synthetic_universe_data
from src.data.universe import add_custom_ticker, load_universe
from src.data.watchlist import add_to_watchlist, load_watchlist, remove_from_watchlist
from src.ml.backtester import (
    compute_nse_statutory_bps,
    run_portfolio_rotation_backtest,
    run_quant_score_portfolio_backtest,
    run_single_stock_backtest,
)
from src.ml.panel_model import load_prediction_audit, log_ml_prediction, train_panel_ranker
from src.ml.predictor import scan_ml_candidates, train_and_predict
from src.ml.regime import detect_market_regime
from src.ui.charts import (
    plot_backtest_equity,
    plot_candlestick_analysis,
    plot_feature_importance,
    plot_ml_forecast_fan,
    plot_peer_comparison,
    plot_pillar_radar,
    plot_sector_rotation,
    plot_sector_rrg,
    plot_shap_waterfall,
)

st.set_page_config(
    page_title="NSE Quant, News & ML Stock Analyser",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .block-container { padding-top: 1.1rem; padding-bottom: 2rem; }
    .metric-card {
        background: linear-gradient(135deg, #121826 0%, #161F33 100%);
        border: 1px solid rgba(255,255,255,0.08);
        border-radius: 10px;
        padding: 13px 15px;
        margin-bottom: 8px;
    }
    .metric-label { font-size: 0.76rem; color: #94A3B8; text-transform: uppercase; letter-spacing: 0.04em; }
    .metric-val { font-size: 1.40rem; font-weight: 700; color: #F8FAFC; margin-top: 2px; }
    .metric-delta-pos { font-size: 0.84rem; color: #00D4AA; font-weight: 600; }
    .metric-delta-neg { font-size: 0.84rem; color: #FF5A6E; font-weight: 600; }
    .pill-bull {
        display: inline-block; padding: 3px 9px; margin: 2px 4px 2px 0;
        border-radius: 999px; font-size: 0.74rem; font-weight: 600;
        background: rgba(0, 212, 170, 0.14); color: #00D4AA; border: 1px solid rgba(0, 212, 170, 0.35);
    }
    .pill-bear {
        display: inline-block; padding: 3px 9px; margin: 2px 4px 2px 0;
        border-radius: 999px; font-size: 0.74rem; font-weight: 600;
        background: rgba(255, 90, 110, 0.14); color: #FF5A6E; border: 1px solid rgba(255, 90, 110, 0.35);
    }
    .pill-warn {
        display: inline-block; padding: 3px 9px; margin: 2px 4px 2px 0;
        border-radius: 999px; font-size: 0.74rem; font-weight: 600;
        background: rgba(255, 176, 32, 0.16); color: #FFB020; border: 1px solid rgba(255, 176, 32, 0.40);
    }
    .grade-badge {
        display: inline-block; padding: 5px 14px; border-radius: 8px; font-weight: 700; font-size: 0.95rem;
    }
    .beginner-box {
        background: rgba(0, 212, 170, 0.07);
        border: 1px solid rgba(0, 212, 170, 0.28);
        border-radius: 10px;
        padding: 14px 18px;
        margin-bottom: 12px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def _render_kpi_card(label: str, value: str, delta_text: str = "", positive: Optional[bool] = None) -> None:
    delta_cls = "metric-delta-pos" if positive else ("metric-delta-neg" if positive is False else "metric-label")
    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-label">{label}</div>
            <div class="metric-val">{value}</div>
            <div class="{delta_cls}">{delta_text}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _grade_html(rating: str) -> str:
    colors = {
        "STRONG BUY": ("rgba(0,212,170,0.2)", "#00D4AA"),
        "BUY": ("rgba(77,166,255,0.2)", "#4DA6FF"),
        "WATCH / HOLD": ("rgba(255,176,32,0.2)", "#FFB020"),
        "WEAK": ("rgba(255,130,80,0.2)", "#FF8250"),
        "AVOID": ("rgba(255,90,110,0.2)", "#FF5A6E"),
    }
    bg, fg = colors.get(rating, ("rgba(148,163,184,0.2)", "#E6EDF3"))
    return f'<span class="grade-badge" style="background:{bg};color:{fg};border:1px solid {fg};">{rating}</span>'


@st.cache_data(ttl=3600, show_spinner=False)
def get_universe_cached(universe_name: str, allow_network: bool) -> tuple[pd.DataFrame, str]:
    return load_universe(universe_name=universe_name, allow_network=allow_network)


@st.cache_data(ttl=900, show_spinner=False)
def run_cached_universe_scan(
    cache_key: str,
    _universe_df: pd.DataFrame,
    _ohlcv_map: Dict[str, pd.DataFrame],
    _benchmark_df: Optional[pd.DataFrame],
    _fundamentals_map: Dict[str, Dict[str, Any]],
    weights_tuple: tuple,
    _news_map: Dict[str, Dict[str, Any]],
    _nse_meta_map: Dict[str, Dict[str, Any]],
) -> pd.DataFrame:
    weights = dict(weights_tuple)
    return scan_universe(
        universe_df=_universe_df,
        ohlcv_map=_ohlcv_map,
        benchmark_df=_benchmark_df,
        fundamentals_map=_fundamentals_map,
        weights=weights,
        news_map=_news_map,
        nse_meta_map=_nse_meta_map,
    )


def load_market_state(universe_name: str, data_mode: str, force_refresh: bool = False) -> Dict[str, Any]:
    is_demo = data_mode == "Offline Demo (Synthetic)"
    universe_df, uni_source = get_universe_cached(universe_name, allow_network=not is_demo)

    if is_demo:
        ohlcv_map, benchmarks, fund_map = generate_synthetic_universe_data(universe_df, periods=750)
        return {
            "universe_name": universe_name,
            "universe_df": universe_df,
            "uni_source": f"{uni_source} (Synthetic)",
            "ohlcv_map": ohlcv_map,
            "benchmarks": benchmarks,
            "fundamentals": fund_map,
            "news_map": {},
            "nse_meta": {},
            "fii_dii": None,
            "loaded_ts": datetime.now().isoformat(),
            "is_demo": True,
        }

    progress_bar = st.progress(0.0, text=f"Loading {universe_name} market data...")
    try:
        benchmarks = fetch_benchmarks(force_refresh=force_refresh)
        symbols = universe_df["symbol"].tolist()
        ohlcv_map = fetch_ohlcv_batch(
            symbols,
            force_refresh=force_refresh,
            progress_callback=lambda p, msg: progress_bar.progress(min(max(p, 0.0), 1.0), text=msg),
        )
        fund_map = load_fundamentals_cache()
        fii_dii = fetch_fii_dii_activity(force_refresh=force_refresh)
    finally:
        progress_bar.empty()

    return {
        "universe_name": universe_name,
        "universe_df": universe_df,
        "uni_source": uni_source,
        "ohlcv_map": ohlcv_map,
        "benchmarks": benchmarks,
        "fundamentals": fund_map,
        "news_map": {},
        "nse_meta": {},
        "fii_dii": fii_dii,
        "loaded_ts": datetime.now().isoformat(),
        "is_demo": False,
    }


def _clear_derived_caches(symbol: Optional[str] = None) -> None:
    """Clear Streamlit data caches and stale ML/AI session results after a refresh."""
    run_cached_universe_scan.clear()
    if symbol is None:
        get_universe_cached.clear()
        prefixes = ("ml_res_", "ai_memo_", "panel_ml_res", "ml_batch_scan", "last_bt_res", "last_port_bt")
        for k in list(st.session_state.keys()):
            if k.startswith(prefixes):
                st.session_state.pop(k, None)
    else:
        for k in list(st.session_state.keys()):
            if k.startswith(f"ml_res_{symbol}_") or k == f"ai_memo_{symbol}":
                st.session_state.pop(k, None)


def main() -> None:
    hdr_left, hdr_right = st.columns([3.2, 1.3])
    with hdr_left:
        st.title("📈 NSE Quant, News & ML Stock Analyser")
        st.caption(
            "Multi-universe Indian equity platform (Nifty 50 → Nifty 750) combining 6-pillar quant scoring, live news catalysts, free AI analysis, panel ML forecasting & paper trading."
        )
    with hdr_right:
        st.markdown("<div style='height:12px;'></div>", unsafe_allow_html=True)
        if st.button("🔄 Refresh Latest Stock Updates", key="top_refresh_all", type="primary", width="stretch"):
            st.session_state["pending_full_refresh"] = True
            st.rerun()

    # ---------------- SIDEBAR ----------------
    with st.sidebar:
        st.header("⚙️ Terminal Controls")
        ui_mode = st.radio(
            "Experience Mode",
            ["🌱 Beginner Guided Mode", "⚡ Pro Quant Mode"],
            index=0,
            help="Beginner Mode adds plain-English explanations, red-flag mistake warnings, and step-by-step checklists.",
        )
        beginner_mode = ui_mode.startswith("🌱")

        universe_names = list(UNIVERSES.keys())
        default_uni_idx = universe_names.index(DEFAULT_UNIVERSE_NAME)
        selected_universe = st.selectbox("🌐 Stock Universe", universe_names, index=default_uni_idx)

        default_mode_idx = 1 if os.environ.get("NIFTY_ANALYSER_DEMO") == "1" else 0
        data_mode = st.radio(
            "Data Source",
            ["Live NSE / Yahoo Finance", "Offline Demo (Synthetic)"],
            index=default_mode_idx,
        )

        col_r1, col_r2, col_r3 = st.columns(3)
        refresh_clicked = col_r1.button("🔄 Prices", width="stretch", help="Incremental/Full price refresh")
        news_scan_clicked = col_r2.button("📰 News", width="stretch", help="Scan live India news for top 35 stocks")
        reload_fund_clicked = col_r3.button("📊 Fund.", width="stretch", help="Fetch P/E, ROE & Growth")

        full_refresh = refresh_clicked or bool(st.session_state.pop("pending_full_refresh", False))
        if full_refresh:
            _clear_derived_caches()

        state_invalid = (
            "market_state" not in st.session_state
            or st.session_state.get("active_data_mode") != data_mode
            or st.session_state.get("active_universe") != selected_universe
            or full_refresh
        )
        if state_invalid:
            st.session_state["market_state"] = load_market_state(
                selected_universe, data_mode, force_refresh=full_refresh
            )
            st.session_state["active_data_mode"] = data_mode
            st.session_state["active_universe"] = selected_universe
            if full_refresh:
                if not st.session_state["market_state"]["is_demo"]:
                    fetch_india_market_headlines(
                        universe_df=st.session_state["market_state"]["universe_df"],
                        force_refresh=True,
                        allow_network=True,
                    )
                st.session_state["refresh_notice"] = (
                    f"Latest stock prices, benchmarks & market news updated at {datetime.now().strftime('%H:%M:%S')}."
                )

        state = st.session_state["market_state"]
        universe_df: pd.DataFrame = state["universe_df"]
        ohlcv_map: Dict[str, pd.DataFrame] = state["ohlcv_map"]
        benchmarks: Dict[str, pd.DataFrame] = state["benchmarks"]
        fundamentals: Dict[str, Dict[str, Any]] = state["fundamentals"]
        news_map: Dict[str, Dict[str, Any]] = state["news_map"]
        nse_meta_map: Dict[str, Dict[str, Any]] = state["nse_meta"]

        if not ohlcv_map and data_mode == "Live NSE / Yahoo Finance":
            st.warning("Live download returned 0 stocks (offline?). Switching to Offline Demo mode.")
            st.session_state["market_state"] = load_market_state(selected_universe, "Offline Demo (Synthetic)")
            state = st.session_state["market_state"]
            ohlcv_map = state["ohlcv_map"]
            benchmarks = state["benchmarks"]
            fundamentals = state["fundamentals"]

        if reload_fund_clicked and not state["is_demo"]:
            pbar = st.progress(0.0, text="Fetching fundamentals...")
            fetched = fetch_fundamentals_batch(
                list(ohlcv_map.keys())[:250],
                force_refresh=True,
                progress_callback=lambda p, msg: pbar.progress(p, text=msg),
            )
            pbar.empty()
            state["fundamentals"].update(fetched)
            state["loaded_ts"] = datetime.now().isoformat()
            fundamentals = state["fundamentals"]
            st.success(f"Updated fundamentals for {len(fetched)} stocks.")

        if news_scan_clicked and not state["is_demo"]:
            # Scan top 35 technical picks + watchlist for news catalysts
            quick_board = scan_universe(universe_df, ohlcv_map, benchmark_df=benchmarks.get("NIFTY_50"))
            wl_syms = [w["symbol"] for w in load_watchlist()]
            scan_syms = list(dict.fromkeys(quick_board["Symbol"].head(35).tolist() + wl_syms))
            name_lookup = dict(zip(universe_df["symbol"], universe_df["company_name"]))
            pbar = st.progress(0.0, text="Scanning Indian news catalysts...")
            raw_news = fetch_news_batch(
                [(s, name_lookup.get(s, s)) for s in scan_syms],
                force_refresh=True,
                progress_callback=lambda p, msg: pbar.progress(p, text=msg),
            )
            pbar.empty()
            for s, items in raw_news.items():
                news_map[s] = analyze_stock_news(items)
            state["loaded_ts"] = datetime.now().isoformat()
            st.success(f"Scanned news & catalysts for {len(raw_news)} stocks.")

        st.divider()
        st.subheader("🎯 Strategy & 6-Pillar Weights")
        preset_name = st.selectbox("Strategy Preset", list(STRATEGY_PRESETS.keys()))
        preset = STRATEGY_PRESETS[preset_name]
        st.caption(preset["description"])

        with st.expander("Customize Pillar Weights", expanded=False):
            w_trend = st.slider("Trend & Weekly MTF", 0.0, 1.0, float(preset["weights"]["trend_momentum"]), 0.05)
            w_mr = st.slider("Timing / Mean Reversion", 0.0, 1.0, float(preset["weights"]["mean_reversion"]), 0.05)
            w_vol = st.slider("Volume, Flow & Delivery", 0.0, 1.0, float(preset["weights"]["volume_flow"]), 0.05)
            w_fund = st.slider("Fundamentals (Sector-Rel)", 0.0, 1.0, float(preset["weights"]["fundamentals"]), 0.05)
            w_pat = st.slider("Chart Patterns", 0.0, 1.0, float(preset["weights"]["patterns"]), 0.05)
            w_news = st.slider("News & Catalysts", 0.0, 1.0, float(preset["weights"]["news_catalyst"]), 0.05)
            weights = {
                "trend_momentum": w_trend,
                "mean_reversion": w_mr,
                "volume_flow": w_vol,
                "fundamentals": w_fund,
                "patterns": w_pat,
                "news_catalyst": w_news,
            }

        st.divider()
        st.subheader("🤖 Free AI / LLM Analyst")
        ai_env = get_available_ai_backends()
        backend_choices = [
            "Built-in Quant & News Synthesizer (Free)",
            "Ollama (Local Free LLM)",
            "Google Gemini (Free Tier API)",
            "Groq (Free Tier API)",
            "OpenRouter (Free Models)",
        ]
        default_ai_idx = 1 if ai_env["ollama_running"] else 0
        ai_backend = st.selectbox("AI Engine", backend_choices, index=default_ai_idx)
        ai_model_name = ""
        ai_api_key = ""
        if ai_backend == "Ollama (Local Free LLM)":
            if ai_env["ollama_models"]:
                ai_model_name = st.selectbox("Ollama Model", ai_env["ollama_models"])
            else:
                ai_model_name = st.text_input("Ollama Model", value="llama3.2", help="Start Ollama desktop app to auto-detect models.")
        elif ai_backend != "Built-in Quant & News Synthesizer (Free)":
            with st.expander("Free API Key (Optional)", expanded=True):
                ai_api_key = st.text_input("API Key (or set env var)", type="password")
                default_mod = (
                    "auto"
                    if "Gemini" in ai_backend
                    else ("llama-3.3-70b-versatile" if "Groq" in ai_backend else "meta-llama/llama-3.3-70b-instruct:free")
                )
                ai_model_name = st.text_input("Model ID", value=default_mod, help="Use 'auto' for Gemini to auto-discover the newest active Flash model for your key.")

        st.divider()
        st.subheader("💰 Risk & Stock Focus")
        capital_inr = st.number_input("Trading Capital (₹)", min_value=10_000, max_value=100_000_000, value=500_000, step=50_000)
        risk_pct = st.slider("Max Risk per Trade (%)", 0.25, 3.0, 1.0, 0.25)

        available_syms = sorted(ohlcv_map.keys())
        default_sym = st.session_state.get("selected_symbol", "RELIANCE" if "RELIANCE" in available_syms else available_syms[0])
        if default_sym not in available_syms:
            default_sym = available_syms[0]
        selected_symbol = st.selectbox("🔎 Active Stock Focus", available_syms, index=available_syms.index(default_sym))
        st.session_state["selected_symbol"] = selected_symbol

        st.caption(f"Loaded: **{len(ohlcv_map)}** / {len(universe_df)} stocks • `{state['uni_source']}`")
        loaded_dt = state.get("loaded_ts", "")[:19].replace("T", " ")
        st.caption(f"Last Updated: `{loaded_dt}`")

    if "refresh_notice" in st.session_state:
        st.success(f"✅ {st.session_state.pop('refresh_notice')}")

    # Compute universe-wide scores (cached!)
    nifty50_df = benchmarks.get("NIFTY_50")
    nifty200_df = benchmarks.get("NIFTY_200")
    nifty500_df = benchmarks.get("NIFTY_500")
    vix_df = benchmarks.get("INDIA_VIX")

    cache_key = f"{state['loaded_ts']}_{selected_universe}_{len(fundamentals)}_{len(news_map)}_{len(nse_meta_map)}"
    scored_df = run_cached_universe_scan(
        cache_key=cache_key,
        _universe_df=universe_df,
        _ohlcv_map=ohlcv_map,
        _benchmark_df=nifty50_df,
        _fundamentals_map=fundamentals,
        weights_tuple=tuple(sorted(weights.items())),
        _news_map=news_map,
        _nse_meta_map=nse_meta_map,
    )

    if scored_df.empty:
        st.error("No stock data available. Please refresh prices or switch to Offline Demo mode.")
        return

    # ---------------- MAIN TABS ----------------
    tab_pulse, tab_screener, tab_deep, tab_ml, tab_compare_bt, tab_journal = st.tabs(
        [
            "🌐 Market Pulse & News",
            "🏆 Multi-Technique Screener",
            "🔬 Deep Analyser & AI",
            "🤖 ML & Panel Alpha",
            "⚖️ Peer Compare & Backtest",
            "📓 Paper Journal & Data",
        ]
    )

    # ==========================================================
    # TAB 1: MARKET PULSE & INDIA NEWS
    # ==========================================================
    with tab_pulse:
        k1, k2, k3, k4, k5, k6 = st.columns(6)

        for col_widget, bm_df, label in [
            (k1, nifty50_df, "Nifty 50"),
            (k2, nifty500_df if nifty500_df is not None else nifty200_df, "Nifty 500" if nifty500_df is not None else "Nifty 200"),
        ]:
            if bm_df is not None and len(bm_df) >= 2:
                last_v = float(bm_df["Close"].iloc[-1])
                chg_v = ((last_v / float(bm_df["Close"].iloc[-2])) - 1.0) * 100.0
                with col_widget:
                    _render_kpi_card(label, f"{last_v:,.1f}", f"{chg_v:+.2f}% (1D)", chg_v >= 0)
            else:
                with col_widget:
                    _render_kpi_card(label, "N/A", "Unavailable")

        if vix_df is not None and len(vix_df) >= 2:
            vix_last = float(vix_df["Close"].iloc[-1])
            vix_chg = vix_last - float(vix_df["Close"].iloc[-2])
            regime = "Low Vol (Bull)" if vix_last < 15 else ("Normal Vol" if vix_last < 21 else "High Fear")
            with k3:
                _render_kpi_card("India VIX", f"{vix_last:.2f}", f"{vix_chg:+.2f} • {regime}", vix_last < 18)
        else:
            with k3:
                _render_kpi_card("India VIX", "N/A", "Unavailable")

        adv = int((scored_df["1D %"] > 0).sum())
        dec = int((scored_df["1D %"] <= 0).sum())
        pct_200 = float(scored_df["Above 200DMA"].mean() * 100.0)
        with k4:
            _render_kpi_card("Breadth (Adv/Dec)", f"{adv} / {dec}", f"{scored_df['Above 50DMA'].mean()*100:.0f}% > 50DMA", adv >= dec)
        with k5:
            _render_kpi_card("Primary Uptrend", f"{pct_200:.1f}% > 200DMA", f"{int(scored_df['Squeeze'].sum())} in TTM Squeeze", pct_200 >= 50)

        fii_dii = state.get("fii_dii")
        with k6:
            if fii_dii and ("fii_net_cr" in fii_dii or "dii_net_cr" in fii_dii):
                fii_net = fii_dii.get("fii_net_cr", 0.0)
                dii_net = fii_dii.get("dii_net_cr", 0.0)
                _render_kpi_card("FII / DII Net (Cr)", f"{fii_net:+,.0f}", f"DII: ₹{dii_net:+,.0f} Cr", (fii_net + dii_net) >= 0)
            else:
                safe_picks = int((scored_df["Red Flags"] == "None").sum())
                _render_kpi_card("Clean Setups", f"{safe_picks}", "No red-flag entry warnings", True)

        regime_res = detect_market_regime(nifty50_df, vix_df)
        reg_emoji = "🟢" if regime_res.current_regime == "LOW-VOL BULL" else ("🟡" if regime_res.current_regime == "HIGH-VOL CHOP" else "🔴")
        st.markdown(
            f"**{reg_emoji} Market Regime Engine (GMM)**: `{regime_res.current_regime}` • "
            f"**Sizing Multiplier**: `{regime_res.position_size_mult:.2f}x ({regime_res.risk_mode})` • "
            f"Probs: Bull `{regime_res.regime_probs.get('LOW-VOL BULL', 0)}%` | "
            f"Chop `{regime_res.regime_probs.get('HIGH-VOL CHOP', 0)}%` | "
            f"Bear `{regime_res.regime_probs.get('BEAR STRESS', 0)}%`"
        )

        if beginner_mode:
            st.info(
                "🌱 **Market Pulse Guide**: When **>55%** of stocks are above their 200-DMA and **India VIX < 17**, trend-following breakouts work best. When breadth drops below 40%, focus only on top leaders or stay cautious."
            )

        c_sec1, c_sec2 = st.columns([1.15, 1.0])
        with c_sec1:
            horizon_col = st.radio("Sector Return Horizon", ["1D %", "1W %", "1M %", "3M %"], index=2, horizontal=True)
            st.plotly_chart(plot_sector_rotation(scored_df, metric_col=horizon_col), width="stretch")
        with c_sec2:
            st.plotly_chart(plot_sector_rrg(scored_df), width="stretch")

        # Market News Pulse + Top Picks
        n_col, p_col = st.columns([1.1, 1.2])
        with n_col:
            st.subheader("📰 Live Indian Market News & Catalysts")
            mkt_news = fetch_india_market_headlines(universe_df=universe_df, allow_network=not state["is_demo"])
            if mkt_news:
                for item in mkt_news[:10]:
                    sent = analyze_stock_news([item])
                    s_lbl = sent["sentiment_label"]
                    pill = "pill-bull" if "BULL" in s_lbl or "POS" in s_lbl else ("pill-bear" if "BEAR" in s_lbl or "NEG" in s_lbl else "pill-warn")
                    tags = ", ".join(item.get("matched_symbols", []))
                    tag_html = f" • <b>{tags}</b>" if tags else ""
                    st.markdown(
                        f"<div style='margin-bottom:8px;padding-bottom:6px;border-bottom:1px solid rgba(255,255,255,0.06);'>"
                        f"<span class='{pill}'>{s_lbl}</span>"
                        f"<a href='{item.get('link','#')}' target='_blank' style='color:#E6EDF3;text-decoration:none;font-weight:500;'>{item.get('title')}</a>"
                        f"<div class='metric-label'>{item.get('publisher')} • {item.get('published_str','')}{tag_html}</div></div>",
                        unsafe_allow_html=True,
                    )
            else:
                st.caption("Switch to Live mode or click Refresh to load India market headlines.")

        with p_col:
            st.subheader("🔥 Top Conviction Picks Today")
            top12 = scored_df[
                ["Rank", "Symbol", "Sector", "Price", "1D %", "Quant Score", "Rating", "Weekly Trend", "Red Flags"]
            ].head(12)
            st.dataframe(
                top12,
                hide_index=True,
                height=460,
                column_config={
                    "Quant Score": st.column_config.ProgressColumn("Score", min_value=0, max_value=100, format="%.1f"),
                    "Price": st.column_config.NumberColumn("Price (₹)", format="₹%.2f"),
                },
            )

    # ==========================================================
    # TAB 2: MULTI-TECHNIQUE & NEWS SCREENER
    # ==========================================================
    with tab_screener:
        st.subheader(f"🏆 Stock Screener ({len(scored_df)} Stocks) — {preset_name}")
        if beginner_mode:
            st.caption("💡 Tip: Keep **Hide Chase/Risk Warnings** checked to avoid buying overextended or illiquid stocks.")

        f1, f2, f3, f4, f5 = st.columns(5)
        min_score = f1.slider("Min Quant Score", 0, 90, 50 if beginner_mode else 45, 5)
        sectors = ["All Sectors"] + sorted(scored_df["Sector"].dropna().unique().tolist())
        sel_sector = f2.selectbox("Sector", sectors)
        sel_ratings = f3.multiselect(
            "Conviction Rating",
            ["STRONG BUY", "BUY", "WATCH / HOLD", "WEAK", "AVOID"],
            default=["STRONG BUY", "BUY"] if beginner_mode else ["STRONG BUY", "BUY", "WATCH / HOLD"],
        )
        rsi_range = f4.slider("RSI(14) Range", 10, 90, (35, 72) if beginner_mode else (20, 80))
        trend_filter = f5.selectbox(
            "MTF & Trend Filter",
            ["All", "Weekly & Daily BULL", "Above 200DMA", "Above 50DMA & SuperTrend Bull", "Volatility Squeeze Only"],
            index=1 if beginner_mode else 0,
        )

        f6, f7, f8, f9 = st.columns([1, 1, 1.2, 1.3])
        min_turnover_cr = f6.number_input("Min Turnover (₹ Cr/day)", min_value=0.0, max_value=500.0, value=10.0 if beginner_mode else 0.0, step=5.0)
        min_rvol = f7.number_input("Min RVOL", min_value=0.0, max_value=5.0, value=0.0, step=0.2)
        hide_red_flags = f8.checkbox("🛡️ Hide Red-Flag Warnings", value=beginner_mode)
        signal_query = f9.text_input("Signal / Catalyst Filter", placeholder="e.g. BREAKOUT, ORDER WIN, PULLBACK")

        filt = scored_df[
            (scored_df["Quant Score"] >= min_score)
            & (scored_df["RSI(14)"] >= rsi_range[0])
            & (scored_df["RSI(14)"] <= rsi_range[1])
            & (scored_df["RVOL"] >= min_rvol)
            & (scored_df["Turnover (Cr)"] >= min_turnover_cr)
        ]
        if sel_sector != "All Sectors":
            filt = filt[filt["Sector"] == sel_sector]
        if sel_ratings:
            filt = filt[filt["Rating"].isin(sel_ratings)]
        if hide_red_flags:
            filt = filt[filt["Red Flags"] == "None"]
        if trend_filter == "Weekly & Daily BULL":
            filt = filt[filt["Above 200DMA"] & (filt["Weekly Trend"] == "BULL")]
        elif trend_filter == "Above 200DMA":
            filt = filt[filt["Above 200DMA"]]
        elif trend_filter == "Above 50DMA & SuperTrend Bull":
            filt = filt[filt["Above 50DMA"] & (filt["SuperTrend"] == "BULL")]
        elif trend_filter == "Volatility Squeeze Only":
            filt = filt[filt["Squeeze"]]

        if signal_query.strip():
            q = signal_query.strip().upper()
            filt = filt[
                filt["Bullish Signals"].str.upper().str.contains(q, na=False)
                | filt["Catalysts"].str.upper().str.contains(q, na=False)
            ]

        display_cols = [
            "Rank", "Symbol", "Company", "Sector", "Price", "1D %", "1W %", "1M %",
            "Quant Score", "Rating", "Trend", "Timing", "Volume/Flow", "Fundamentals",
            "News", "RSI(14)", "RVOL", "Turnover (Cr)", "Weekly Trend", "Catalysts",
            "Bullish Signals", "Red Flags",
        ]
        filt_show = filt[display_cols].head(120)
        st.markdown(f"Showing **{len(filt_show)}** matching stocks (out of {len(scored_df)} analysed).")
        st.dataframe(
            filt_show,
            hide_index=True,
            height=500,
            column_config={
                "Quant Score": st.column_config.ProgressColumn("Quant Score", min_value=0, max_value=100, format="%.1f"),
                "News": st.column_config.ProgressColumn("News", min_value=0, max_value=100, format="%.0f"),
                "Price": st.column_config.NumberColumn("Price (₹)", format="₹%.2f"),
            },
        )

        act1, act2, _ = st.columns([1.2, 1.4, 2.5])
        act1.download_button("⬇️ Export CSV", data=filt_show.to_csv(index=False).encode("utf-8"), file_name="nse_screener.csv", mime="text/csv")
        if not filt_show.empty:
            top_pick = str(filt_show.iloc[0]["Symbol"])
            if act2.button(f"🔬 Analyse Top Pick ({top_pick})"):
                st.session_state["selected_symbol"] = top_pick
                st.info(f"Active focus set to **{top_pick}** — open **Deep Analyser & AI** tab.")

    # ==========================================================
    # TAB 3: DEEP STOCK ANALYSER + FREE AI ANALYST + NEWS
    # ==========================================================
    with tab_deep:
        sym = selected_symbol
        stock_df = ohlcv_map[sym]
        meta_row = universe_df[universe_df["symbol"] == sym].iloc[0]

        fund = fundamentals.get(sym)
        if fund is None and not state["is_demo"]:
            with st.spinner(f"Fetching fundamentals for {sym}..."):
                fund = fetch_single_fundamental(sym)
                fundamentals[sym] = fund

        # Fetch stock-specific news & NSE delivery % on demand
        stock_news_items = fetch_stock_news(sym, company_name=str(meta_row["company_name"]), allow_network=not state["is_demo"])
        news_summary = analyze_stock_news(stock_news_items)
        news_map[sym] = news_summary

        nse_meta = nse_meta_map.get(sym)
        if nse_meta is None and not state["is_demo"]:
            nse_meta = fetch_nse_symbol_microstructure(sym)
            nse_meta_map[sym] = nse_meta

        detail = score_single_stock(
            symbol=sym,
            ohlcv_df=stock_df,
            benchmark_df=nifty50_df,
            fundamental=fund,
            weights=weights,
            company_name=str(meta_row["company_name"]),
            sector=str(meta_row["sector"]),
            news_info=news_summary,
            nse_meta=nse_meta,
        )
        ind_df = detail["_ind_df"]
        bull_tags, bear_tags = detect_signals(ind_df)
        sr_levels = find_support_resistance(ind_df)
        poc_price = compute_volume_profile_poc(ind_df)
        plan = build_trade_plan(ind_df, capital_inr=float(capital_inr), risk_pct=float(risk_pct))

        h1, h2, h3 = st.columns([2.6, 0.8, 0.8])
        with h1:
            st.subheader(f"{sym} — {meta_row['company_name']}")
            st.caption(
                f"Sector: **{meta_row['sector']}** • Weekly Trend: **{detail['Weekly Trend']}** • "
                f"Avg Turnover: **₹{detail['Turnover (Cr)']:.1f} Cr/day** • Last Bar: **{ind_df.index[-1].strftime('%Y-%m-%d')}**"
            )
        with h2:
            if st.button(f"🔄 Update {sym}", key=f"refresh_single_{sym}", width="stretch", help="Fetch latest quote, fundamentals, delivery % & news for this stock"):
                if not state["is_demo"]:
                    updated = fetch_ohlcv_batch([sym], force_refresh=True)
                    if sym in updated:
                        ohlcv_map[sym] = updated[sym]
                    fundamentals[sym] = fetch_single_fundamental(sym)
                    fresh_news = fetch_stock_news(sym, company_name=str(meta_row["company_name"]), force_refresh=True, allow_network=True)
                    news_map[sym] = analyze_stock_news(fresh_news)
                    nse_meta_map[sym] = fetch_nse_symbol_microstructure(sym, force_refresh=True)
                state["loaded_ts"] = datetime.now().isoformat()
                _clear_derived_caches(symbol=sym)
                st.session_state["refresh_notice"] = f"Updated latest quote, news & fundamentals for {sym}."
                st.rerun()
        with h3:
            st.markdown(f"<div style='text-align:right;margin-top:6px;'>{_grade_html(detail['Rating'])}</div>", unsafe_allow_html=True)

        # Beginner Plain-English Verdict & Mistake Warnings
        if beginner_mode:
            verdict_bullets = build_beginner_verdict(detail)
            st.markdown(
                "<div class='beginner-box'><b>🌱 Plain-English Trade Summary</b><br>"
                + "<br>".join(f"• {b}" for b in verdict_bullets)
                + "</div>",
                unsafe_allow_html=True,
            )

        if detail["Red Flags"] != "None":
            st.warning(f"⚠️ **Risk Guardrail Warnings for {sym}**: {detail['Red Flags']}")

        d1, d2, d3, d4, d5, d6 = st.columns(6)
        d1.metric("Last Price", f"₹{detail['Price']:,.2f}", f"{detail['1D %']:+.2f}%")
        d2.metric("Quant Score", f"{detail['Quant Score']}/100", f"News {detail['News']}/100")
        d3.metric("1M / 3M Return", f"{detail['1M %']:+.1f}%", f"3M: {detail['3M %']:+.1f}%")
        d4.metric("RSI(14) / Weekly", f"{detail['RSI(14)']:.1f}", f"Wk: {detail['Weekly Trend']}")
        d5.metric("RVOL / Delivery", f"{detail['RVOL']:.2f}x", f"Deliv: {detail['Delivery %']}%" if not pd.isna(detail["Delivery %"]) else f"ATR {detail['ATR %']:.1f}%")
        d6.metric("52W High Dist", f"{detail['52W High %']:+.1f}%", f"RS {detail['RS vs Nifty']:+.1f}")

        # Signal Pills + Watchlist / Paper Trade quick buttons
        sig_col, btn_col1, btn_col2 = st.columns([3.0, 1.0, 1.0])
        with sig_col:
            pills = "".join(f'<span class="pill-bull">▲ {t}</span>' for t in bull_tags)
            pills += "".join(f'<span class="pill-bear">▼ {t}</span>' for t in bear_tags)
            for cat in news_summary.get("catalysts", []):
                pills += f'<span class="pill-warn">📰 {cat}</span>'
            st.markdown(pills or '<span class="metric-label">No extreme technical or news triggers today.</span>', unsafe_allow_html=True)
        with btn_col1:
            if st.button(f"⭐ Watchlist", width="stretch"):
                add_to_watchlist(sym, notes=f"Quant {detail['Quant Score']} ({detail['Rating']})")
                st.success(f"Saved {sym}")
        with btn_col2:
            if st.button(f"📓 Paper Buy", width="stretch", help="Simulate buying this trade plan in your Paper Journal"):
                open_paper_trade(
                    symbol=sym,
                    entry_price=plan["entry_ref"],
                    shares=max(1, plan["suggested_shares"]),
                    stop_loss=plan["stop_loss"],
                    target_1=plan["target_1"],
                    notes=f"{preset_name} | Score {detail['Quant Score']}",
                )
                st.success(f"Logged paper buy for {sym}!")

        # Chart controls
        ctrl1, ctrl2, ctrl3, ctrl4, ctrl5, ctrl6 = st.columns(6)
        tf_choice = ctrl1.selectbox("Timeframe", ["Daily (6M)", "Daily (1Y)", "Daily (3M)", "Daily (2Y)", "Intraday 1H (3M)"])
        show_ema = ctrl2.checkbox("EMAs (21/50/200)", value=True)
        show_st = ctrl3.checkbox("SuperTrend", value=True)
        show_bb = ctrl4.checkbox("Bollinger Bands", value=False)
        show_avwap = ctrl5.checkbox("Anchored VWAP", value=True)
        show_sr = ctrl6.checkbox("Pivot S/R & POC", value=True)

        chart_ind_df = ind_df
        bars = {"Daily (3M)": 65, "Daily (6M)": 130, "Daily (1Y)": 252, "Daily (2Y)": 504}.get(tf_choice, 150)
        if tf_choice == "Intraday 1H (3M)" and not state["is_demo"]:
            intra = fetch_intraday_ohlcv(sym, interval="1h", period="3mo")
            if intra is not None and len(intra) > 30:
                chart_ind_df = compute_indicators(intra)
                bars = min(len(chart_ind_df), 240)

        st.plotly_chart(
            plot_candlestick_analysis(
                chart_ind_df,
                symbol=sym,
                bars=bars,
                show_ema=show_ema,
                show_bb=show_bb,
                show_supertrend=show_st,
                show_avwap=show_avwap,
                sr_levels=sr_levels if show_sr else None,
                poc_price=poc_price if show_sr else None,
            ),
            width="stretch",
        )

        c_rad, c_plan, c_fund = st.columns([1.0, 1.25, 1.0])
        with c_rad:
            st.plotly_chart(plot_pillar_radar(detail, sym), width="stretch")

        with c_plan:
            st.subheader("🎯 Trade Plan & Correlation Check")
            open_paper = [t["symbol"] for t in load_paper_trades() if t.get("status") == "OPEN"]
            corr_info = check_portfolio_correlation(sym, open_paper, ohlcv_map)
            if corr_info["warning"]:
                st.warning(f"🔗 High correlation ({corr_info['max_corr']}) with open paper holding **{corr_info['most_correlated']}** — consider trimming size.")

            plan_rows = [
                ("Entry Zone", plan["entry_zone"]),
                ("Stop-Loss (ATR/Struct)", f"₹{plan['stop_loss']:,.2f} ({plan['stop_loss_pct']:+.2f}%)"),
                ("Target 1 (R:R)", f"₹{plan['target_1']:,.2f} ({plan['target_1_pct']:+.2f}%) • {plan['rr_t1']}R"),
                ("Target 2 (Extended)", f"₹{plan['target_2']:,.2f} ({plan['target_2_pct']:+.2f}%) • {plan['rr_t2']}R"),
                ("Suggested Qty", f"{plan['suggested_shares']} shares (₹{plan['position_value_inr']:,.0f} | {plan['capital_alloc_pct']}%)"),
                ("Max Trade Risk", f"₹{plan['max_loss_inr']:,.0f} ({risk_pct:.2f}% cap)"),
                ("VPVR POC / AVWAP", f"POC ₹{poc_price:,.1f}" if poc_price else "N/A"),
            ]
            st.table(pd.DataFrame(plan_rows, columns=["Parameter", "Value"]))

        with c_fund:
            st.subheader("📑 Fundamental Snapshot")
            if fund:
                def _fmt(v, fmt="{:.2f}", scale=1.0, suffix=""):
                    if v is None or (isinstance(v, float) and np.isnan(v)):
                        return "N/A"
                    return fmt.format(float(v) * scale) + suffix

                fund_rows = [
                    ("Market Cap", _fmt(fund.get("marketCap"), "{:,.0f}", 1e-7, " Cr")),
                    ("Trailing / Fwd P/E", f"{_fmt(fund.get('trailingPE'))} / {_fmt(fund.get('forwardPE'))}"),
                    ("Price / Book", _fmt(fund.get("priceToBook"))),
                    ("ROE", _fmt(fund.get("returnOnEquity"), "{:.1f}", 100.0, "%")),
                    ("Profit Margin", _fmt(fund.get("profitMargins"), "{:.1f}", 100.0, "%")),
                    ("Rev / Earn Growth", f"{_fmt(fund.get('revenueGrowth'), '{:+.1f}', 100.0, '%')} / {_fmt(fund.get('earningsGrowth'), '{:+.1f}', 100.0, '%')}"),
                    ("Analyst Target", _fmt(fund.get("targetMeanPrice"), "₹{:,.2f}")),
                ]
                st.table(pd.DataFrame(fund_rows, columns=["Metric", "Value"]))
            else:
                st.info("Fundamental metadata unavailable.")

        # Free AI Analyst + Stock News Section
        st.divider()
        ai_col, news_col = st.columns([1.2, 1.0])
        with ai_col:
            st.subheader(f"🧠 Free AI Research Analyst ({ai_backend.split('(')[0].strip()})")
            user_q = st.text_input("Ask AI a question about this stock (optional)", placeholder="e.g. Is this a safe entry for a beginner right now?")
            if st.button("✨ Generate AI Analysis", type="primary"):
                ml_cached = st.session_state.get(f"ml_res_{sym}_10_{data_mode}")
                ml_sum = None
                if ml_cached is not None:
                    ml_sum = {
                        "horizon": ml_cached.horizon,
                        "predicted_price": ml_cached.predicted_price,
                        "predicted_return_pct": ml_cached.predicted_return_pct,
                        "prob_up_pct": ml_cached.prob_up_pct,
                        "dir_acc_pct": ml_cached.oos_metrics["dir_acc_pct"],
                        "signal_label": ml_cached.signal_label,
                    }
                with st.spinner("Synthesizing technicals, news, fundamentals & risk..."):
                    ai_md, used_lbl = generate_ai_stock_analysis(
                        backend=ai_backend,
                        detail=detail,
                        trade_plan=plan,
                        news_summary=news_summary,
                        ml_summary=ml_sum,
                        beginner_mode=beginner_mode,
                        user_question=user_q,
                        model_name=ai_model_name,
                        api_key=ai_api_key,
                    )
                    st.session_state[f"ai_memo_{sym}"] = (ai_md, used_lbl)

            if f"ai_memo_{sym}" in st.session_state:
                memo, used_lbl = st.session_state[f"ai_memo_{sym}"]
                st.caption(f"Engine: `{used_lbl}`")
                st.markdown(memo)

        with news_col:
            st.subheader(f"📰 {sym} News & Catalysts ({news_summary['sentiment_label']})")
            scored_items = news_summary.get("scored_items", [])
            if scored_items:
                for it in scored_items[:8]:
                    sl = it["sentiment_label"]
                    p_cls = "pill-bull" if sl == "POSITIVE" else ("pill-bear" if sl == "NEGATIVE" else "pill-warn")
                    st.markdown(
                        f"<div style='margin-bottom:8px;padding-bottom:6px;border-bottom:1px solid rgba(255,255,255,0.06);'>"
                        f"<span class='{p_cls}'>{sl}</span>"
                        f"<a href='{it.get('link','#')}' target='_blank' style='color:#E6EDF3;text-decoration:none;'>{it.get('title')}</a>"
                        f"<div class='metric-label'>{it.get('publisher')} • {it.get('age_days')}d ago</div></div>",
                        unsafe_allow_html=True,
                    )
            else:
                st.caption("No recent headlines fetched for this stock.")

        if beginner_mode:
            with st.expander("📘 New Trader's Quick Glossary (How to Read These Signals)", expanded=False):
                st.markdown(
                    """
                    - **RSI (14)**: Measures speed of price moves (0–100). Between **40–60** in an uptrend is a calm swing pullback; **>75** means stretched.
                    - **RVOL (Relative Volume)**: Today's volume vs 20-day average. **>1.5x** on a green day means strong institutional participation.
                    - **SuperTrend & Weekly Trend**: Trend-following guides. Best odds come when **Daily** and **Weekly** trends are both **BULL**.
                    - **ATR Stop-Loss & Risk:Reward (R:R)**: ATR measures normal daily swing size so your stop isn't triggered by random noise. Aim for **>= 2.0R** (make ₹2 for every ₹1 risked).
                    """
                )

    # ==========================================================
    # TAB 4: ML PREDICTOR & CROSS-SECTIONAL PANEL ALPHA
    # ==========================================================
    with tab_ml:
        st.subheader(f"🤖 Single-Stock Walk-Forward ML Ensemble — {selected_symbol}")
        ml_c1, ml_c2 = st.columns([1, 1.5])
        horizon = ml_c1.selectbox("Forecast Horizon (Trading Days)", [5, 10, 21], index=1)
        run_ml_btn = ml_c2.button(f"🚀 Train & Predict {selected_symbol}", type="primary", width="stretch")

        ml_cache_key = f"ml_res_{selected_symbol}_{horizon}_{data_mode}"
        if run_ml_btn or ml_cache_key not in st.session_state:
            with st.spinner(f"Running purged walk-forward ensemble for {selected_symbol} ({horizon}D)..."):
                try:
                    ml_res = train_and_predict(
                        symbol=selected_symbol,
                        ohlcv_df=ohlcv_map[selected_symbol],
                        benchmark_df=nifty50_df,
                        vix_df=vix_df,
                        horizon=horizon,
                    )
                    st.session_state[ml_cache_key] = ml_res
                    log_ml_prediction(
                        selected_symbol, horizon, ml_res.current_price, ml_res.predicted_price, ml_res.prob_up_pct
                    )
                except Exception as exc:
                    st.error(f"ML training error: {exc}")
                    ml_res = None
        else:
            ml_res = st.session_state.get(ml_cache_key)

        if ml_res is not None:
            m1, m2, m3, m4, m5 = st.columns(5)
            m1.metric("Current Price", f"₹{ml_res.current_price:,.2f}")
            m2.metric(f"{horizon}D ML Target", f"₹{ml_res.predicted_price:,.2f}", f"{ml_res.predicted_return_pct:+.2f}%")
            m3.metric("Prob (Up > 0%)", f"{ml_res.prob_up_pct:.1f}%", ml_res.signal_label)
            m4.metric("80% Confidence Band", f"₹{ml_res.lower_80_price:,.0f} – ₹{ml_res.upper_80_price:,.0f}")
            m5.metric("OOS Dir Acc / IC", f"{ml_res.oos_metrics['dir_acc_pct']:.1f}%", f"IC {ml_res.oos_metrics['ic']:+.3f}")

            g1, g2 = st.columns([1.4, 1.0])
            with g1:
                st.plotly_chart(plot_ml_forecast_fan(ohlcv_map[selected_symbol], ml_res), width="stretch")
            with g2:
                st.plotly_chart(plot_shap_waterfall(ml_res.shap_contributions, selected_symbol), width="stretch")

            with st.expander("Global Feature Importance (Split Attribution)", expanded=False):
                st.plotly_chart(plot_feature_importance(ml_res.feature_importance, "Top Single-Stock ML Drivers"), width="stretch")

        st.divider()
        st.subheader("🧠 Cross-Sectional Panel ML Ranker (All Stocks Combined + Triple-Barrier 2R Prob)")
        st.caption(
            "Trains one unified LightGBM Ranker & Triple-Barrier Classifier across the entire selected universe predicting excess return over Nifty 50."
        )
        pm1, pm2, pm3 = st.columns([1, 1, 2])
        panel_h = pm1.selectbox("Panel Horizon", [5, 10, 21], index=1, key="panel_h")
        panel_max = pm2.slider("Max Stocks in Panel", 30, 250, min(150, len(ohlcv_map)), 20)
        if pm3.button("⚡ Train Cross-Sectional Panel ML Ranker", width="stretch"):
            with st.spinner("Training unified cross-sectional LightGBM ranker & Triple-Barrier classifier..."):
                p_res = train_panel_ranker(
                    ohlcv_map=ohlcv_map,
                    benchmark_df=nifty50_df,
                    vix_df=vix_df,
                    horizon=panel_h,
                    max_stocks=panel_max,
                )
                st.session_state["panel_ml_res"] = p_res

        p_res = st.session_state.get("panel_ml_res")
        if p_res is not None:
            pk1, pk2, pk3, pk4 = st.columns(4)
            pk1.metric("Training Panel Size", f"{p_res.training_rows:,} rows", f"{p_res.universe_size} stocks")
            pk2.metric("OOS Spearman IC", f"{p_res.oos_ic:+.3f}")
            pk3.metric("OOS Excess-Dir Acc", f"{p_res.oos_dir_acc_pct:.1f}%")
            pk4.metric("Top-Quintile Alpha", f"{p_res.top_quintile_alpha_pct:+.2f}%", f"over {p_res.horizon}D")

            merged_panel = p_res.rankings.merge(
                scored_df[["Symbol", "Sector", "Quant Score", "Rating", "News", "Red Flags"]],
                on="Symbol",
                how="left",
            )
            pc1, pc2 = st.columns([1.6, 1.0])
            with pc1:
                st.dataframe(merged_panel.head(40), hide_index=True, height=380)
            with pc2:
                st.plotly_chart(plot_feature_importance(p_res.feature_importance, "Panel Alpha Feature Drivers"), width="stretch")

        with st.expander("📝 Live ML Prediction Audit Log (Tracked Accuracy Over Time)", expanded=False):
            audit_df = load_prediction_audit(ohlcv_map)
            if not audit_df.empty:
                st.dataframe(audit_df, hide_index=True)
            else:
                st.caption("Predictions generated here are automatically logged so you can track realized accuracy over time.")

    # ==========================================================
    # TAB 5: PEER COMPARE & STRATEGY BACKTESTER
    # ==========================================================
    with tab_compare_bt:
        st.subheader("⚖️ Side-by-Side Peer Comparison")
        default_peers = [s for s in ["HDFCBANK", "ICICIBANK", "SBIN", "KOTAKBANK"] if s in available_syms][:3]
        if len(default_peers) < 2:
            default_peers = available_syms[: min(3, len(available_syms))]
        peers = st.multiselect("Select 2–5 Stocks to Compare", available_syms, default=default_peers, max_selections=5)
        if len(peers) >= 2:
            comp_days = st.slider("Comparison Lookback (Days)", 30, 365, 180, 30)
            c_p1, c_p2 = st.columns([1.3, 1.2])
            with c_p1:
                st.plotly_chart(plot_peer_comparison(ohlcv_map, peers, days=comp_days), width="stretch")
            with c_p2:
                peer_tbl = scored_df[scored_df["Symbol"].isin(peers)][
                    ["Symbol", "Price", "1M %", "3M %", "Quant Score", "Rating", "P/E", "ROE %", "RSI(14)", "News", "Red Flags"]
                ]
                st.dataframe(peer_tbl, hide_index=True, height=400)

        st.divider()
        st.subheader("📉 Realistic Strategy & Portfolio Backtester")
        bt_mode = st.radio(
            "Backtest Mode",
            [
                "Single-Stock Strategy Backtest",
                "Universe Momentum Rotation Portfolio",
                "Multi-Factor Quant Portfolio (Survivorship-Guarded)",
            ],
            horizontal=True,
        )

        if bt_mode == "Single-Stock Strategy Backtest":
            b1, b2, b3, b4 = st.columns(4)
            bt_sym = b1.selectbox("Stock", available_syms, index=available_syms.index(selected_symbol), key="bt_sym")
            bt_strat = b2.selectbox(
                "Strategy Rule",
                ["Multi-Technique Quant", "SuperTrend + EMA200", "Mean Reversion Swing", "ML Walk-Forward Signal"],
            )
            atr_sl = b3.slider("Trailing ATR Stop (0 = Off)", 0.0, 3.0, 1.5, 0.5)
            deliv_bps = compute_nse_statutory_bps("delivery")
            cost_bps = b4.number_input("NSE Delivery Cost (bps / side)", min_value=0.0, max_value=100.0, value=deliv_bps, step=1.0)

            if st.button("▶️ Run Realistic Backtest (Next-Open Fill)", type="primary"):
                with st.spinner(f"Backtesting {bt_strat} on {bt_sym}..."):
                    bt_res = run_single_stock_backtest(
                        symbol=bt_sym,
                        ohlcv_df=ohlcv_map[bt_sym],
                        benchmark_df=nifty50_df,
                        vix_df=vix_df,
                        strategy=bt_strat,
                        cost_bps=float(cost_bps),
                        atr_stop_mult=float(atr_sl),
                        exec_at_next_open=True,
                    )
                    st.session_state["last_bt_res"] = bt_res

            bt_res = st.session_state.get("last_bt_res")
            if bt_res is not None:
                m = bt_res.metrics
                k1, k2, k3, k4, k5, k6 = st.columns(6)
                k1.metric("Strategy Return", f"{m['total_return_pct']:+.1f}%", f"CAGR {m['cagr_pct']:+.1f}%")
                k2.metric("Alpha vs Nifty", f"{m['alpha_pct']:+.1f}%", f"Bench {m['benchmark_return_pct']:+.1f}%")
                k3.metric("Sharpe / Sortino", f"{m['sharpe']:.2f}", f"Sortino {m['sortino']:.2f}")
                k4.metric("Max Drawdown", f"{m['max_drawdown_pct']:.1f}%", f"Bench {m['benchmark_max_dd_pct']:.1f}%")
                k5.metric("Win Rate", f"{m['win_rate_pct']:.1f}%", f"{m['num_trades']} trades")
                k6.metric("Profit Factor", f"{m['profit_factor']:.2f}", f"Exposure {m['exposure_pct']:.0f}%")
                st.plotly_chart(plot_backtest_equity(bt_res.equity_curve, bt_res.strategy_name), width="stretch")
                if not bt_res.trades.empty:
                    with st.expander("📋 Trade Log", expanded=False):
                        st.dataframe(bt_res.trades, hide_index=True)
        else:
            p1, p2, p3, p4 = st.columns(4)
            top_k = p1.slider("Holdings (Top K)", 5, 30, 10, 5)
            reb_days = p2.selectbox("Rebalance Days", [10, 21, 42, 63], index=1)
            lookback = p3.selectbox("Momentum Lookback", [21, 63, 126], index=1)
            deliv_bps_p = compute_nse_statutory_bps("delivery")
            cost_bps_p = p4.number_input("NSE Cost (bps/side)", min_value=0.0, max_value=100.0, value=deliv_bps_p, step=1.0, key="port_cost")

            if st.button("▶️ Run Portfolio Simulation", type="primary"):
                with st.spinner("Simulating survivorship-guarded portfolio rotation..."):
                    if bt_mode.startswith("Multi-Factor"):
                        p_res = run_quant_score_portfolio_backtest(
                            ohlcv_map=ohlcv_map,
                            benchmark_df=nifty50_df,
                            top_k=top_k,
                            rebalance_days=reb_days,
                            cost_bps=float(cost_bps_p),
                        )
                    else:
                        p_res = run_portfolio_rotation_backtest(
                            ohlcv_map=ohlcv_map,
                            benchmark_df=nifty50_df,
                            top_k=top_k,
                            rebalance_days=reb_days,
                            lookback_days=lookback,
                            cost_bps=float(cost_bps_p),
                        )
                    st.session_state["last_port_bt"] = p_res

            p_res = st.session_state.get("last_port_bt")
            if p_res is not None:
                m = p_res.metrics
                k1, k2, k3, k4, k5 = st.columns(5)
                k1.metric("Portfolio Return", f"{m['total_return_pct']:+.1f}%", f"CAGR {m['cagr_pct']:+.1f}%")
                k2.metric("Alpha vs Nifty", f"{m['alpha_pct']:+.1f}%", f"Bench {m['benchmark_return_pct']:+.1f}%")
                k3.metric("Sharpe Ratio", f"{m['sharpe']:.2f}", f"Sortino {m['sortino']:.2f}")
                k4.metric("Max Drawdown", f"{m['max_drawdown_pct']:.1f}%", f"Bench {m['benchmark_max_dd_pct']:.1f}%")
                k5.metric("Rebalances", f"{m['num_rebalances']}", f"Top-{top_k}")
                st.plotly_chart(plot_backtest_equity(p_res.equity_curve, p_res.strategy_name), width="stretch")

    # ==========================================================
    # TAB 6: PAPER TRADING JOURNAL, WATCHLIST & DATA MANAGER
    # ==========================================================
    with tab_journal:
        st.subheader("📓 Paper Trading Journal (Practice Risk-Free)")
        p_sum = compute_paper_portfolio_summary(ohlcv_map)
        pj1, pj2, pj3 = st.columns(3)
        pj1.metric("Open Paper MTM P&L", f"₹{p_sum['open_mtm_inr']:+,.2f}")
        pj2.metric("Closed Realized P&L", f"₹{p_sum['realized_pnl_inr']:+,.2f}")
        pj3.metric("Closed Trade Win Rate", f"{p_sum['closed_win_rate_pct']:.1f}%")

        if not p_sum["open_df"].empty:
            st.markdown("**Open Paper Positions**")
            st.dataframe(p_sum["open_df"], hide_index=True)
            cl1, cl2 = st.columns([2, 1])
            close_id = cl1.selectbox(
                "Select Open Trade to Close",
                p_sum["open_df"]["ID"].tolist(),
                format_func=lambda tid: f"{tid} — {p_sum['open_df'][p_sum['open_df']['ID']==tid]['Symbol'].iloc[0]}",
            )
            if cl2.button("✅ Close at Current Market Price", width="stretch"):
                row_sel = p_sum["open_df"][p_sum["open_df"]["ID"] == close_id].iloc[0]
                close_paper_trade(close_id, float(row_sel["Current (₹)"]))
                st.rerun()
        else:
            st.caption("No open paper trades. Open any stock in **Deep Analyser & AI** and click **📓 Paper Buy** to practice!")

        if not p_sum["closed_df"].empty:
            with st.expander("Closed Paper Trades History", expanded=False):
                st.dataframe(p_sum["closed_df"], hide_index=True)

        st.divider()
        wl_col, cache_col = st.columns([1.3, 1.0])
        with wl_col:
            st.subheader("⭐ Personal Watchlist")
            wl_items = load_watchlist()
            wl_syms = [item["symbol"] for item in wl_items]
            notes_map = {item["symbol"]: item.get("notes", "") for item in wl_items}

            if wl_syms:
                wl_df = scored_df[scored_df["Symbol"].isin(wl_syms)].copy()
                wl_df["Notes"] = wl_df["Symbol"].map(notes_map)
                st.dataframe(
                    wl_df[["Symbol", "Price", "1D %", "Quant Score", "Rating", "RSI(14)", "News", "Red Flags", "Notes"]],
                    hide_index=True,
                )

            a1, a2, a3 = st.columns([1.2, 1.5, 0.8])
            new_wl_sym = a1.selectbox("Add Stock", available_syms, key="wl_add_sym")
            new_wl_note = a2.text_input("Notes", placeholder="e.g. Watch breakout above 1450")
            if a3.button("➕ Save", width="stretch"):
                add_to_watchlist(new_wl_sym, new_wl_note)
                st.rerun()

            if wl_syms:
                r1, r2 = st.columns([2, 1])
                rem_sym = r1.selectbox("Remove Stock", wl_syms, key="wl_rem_sym")
                if r2.button("🗑️ Remove", width="stretch"):
                    remove_from_watchlist(rem_sym)
                    st.rerun()

        with cache_col:
            st.subheader("➕ Custom Ticker & Cache Manager")
            ct1, ct2 = st.columns([2, 1])
            custom_sym = ct1.text_input("Add any NSE symbol (outside index)", placeholder="e.g. MAZDOCK or KPITTECH")
            if ct2.button("Add Ticker", width="stretch") and custom_sym.strip():
                add_custom_ticker(custom_sym.strip().upper())
                get_universe_cached.clear()
                st.session_state.pop("market_state", None)
                st.rerun()

            stats = get_cache_stats()
            last_upd = (
                datetime.fromtimestamp(stats["latest_update_epoch"]).strftime("%Y-%m-%d %H:%M")
                if stats["latest_update_epoch"] > 0
                else "Never"
            )
            st.markdown(
                f"""
                - **Active Universe**: `{selected_universe}` ({len(universe_df)} stocks)
                - **Cached OHLCV Parquet Files**: `{stats['ohlcv_files']}`
                - **Cached Fundamentals**: `{stats['fundamentals_entries']}`
                - **Disk Cache Size**: `{stats['size_mb']} MB` • Last Write: `{last_upd}`
                """
            )
            if st.button("🧹 Clear Disk Cache", width="stretch"):
                deleted = clear_all_cache()
                st.success(f"Cleared {deleted} cached files.")

        st.divider()
        st.subheader("🔔 Automated Alert Engine (SQLite + Telegram / Webhook / Email)")
        al1, al2 = st.columns([1.2, 1.5])
        dispatch_ext = al1.checkbox("Dispatch to Telegram/Webhook/Email (via env vars)", value=False)
        if al2.button("🔔 Evaluate Watchlist, Paper Stops & Breakouts Now", width="stretch"):
            new_alerts = evaluate_and_dispatch_alerts(scored_df, ohlcv_map, dispatch_external=dispatch_ext)
            if new_alerts:
                st.success(f"Logged {len(new_alerts)} new alerts!")
            else:
                st.info("No new deduplicated alerts triggered right now.")

        recent_alerts = get_recent_alerts(limit=25)
        if recent_alerts:
            st.dataframe(pd.DataFrame(recent_alerts)[["alert_date", "symbol", "alert_type", "message", "channel"]], hide_index=True)


if __name__ == "__main__":
    main()
