"""Plotly interactive chart builders for technicals, RRG, peer comparison, ML & backtests."""

from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from src.ml.predictor import MLForecastResult

_BG = "#0B0F17"
_PANEL = "#121826"
_GRID = "rgba(255,255,255,0.06)"
_TEXT = "#E6EDF3"
_GREEN = "#00D4AA"
_RED = "#FF5A6E"
_AMBER = "#FFB020"
_BLUE = "#4DA6FF"
_PURPLE = "#A78BFA"
_CYAN = "#22D3EE"


def _base_layout(fig: go.Figure, title: str, height: int = 600) -> go.Figure:
    fig.update_layout(
        title=dict(text=title, font=dict(size=16, color=_TEXT)),
        template="plotly_dark",
        paper_bgcolor=_BG,
        plot_bgcolor=_PANEL,
        font=dict(color=_TEXT, size=12),
        height=height,
        margin=dict(l=48, r=24, t=52, b=36),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.01,
            xanchor="left",
            x=0.0,
            bgcolor="rgba(0,0,0,0)",
        ),
        hovermode="x unified",
    )
    fig.update_xaxes(gridcolor=_GRID, showline=False)
    fig.update_yaxes(gridcolor=_GRID, showline=False)
    return fig


def plot_candlestick_analysis(
    ind_df: pd.DataFrame,
    symbol: str,
    bars: int = 180,
    show_ema: bool = True,
    show_bb: bool = False,
    show_supertrend: bool = True,
    show_avwap: bool = False,
    sr_levels: Optional[Dict[str, List[float]]] = None,
    poc_price: Optional[float] = None,
) -> go.Figure:
    """Multi-pane interactive Candlestick + Overlays + Volume + RSI + MACD chart."""
    df = ind_df.tail(bars).copy()

    fig = make_subplots(
        rows=4,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.03,
        row_heights=[0.54, 0.14, 0.16, 0.16],
        subplot_titles=(f"{symbol} Price & Overlays", "Volume", "RSI (14)", "MACD (12, 26, 9)"),
    )

    fig.add_trace(
        go.Candlestick(
            x=df.index,
            open=df["Open"],
            high=df["High"],
            low=df["Low"],
            close=df["Close"],
            name="Price",
            increasing_line_color=_GREEN,
            decreasing_line_color=_RED,
            increasing_fillcolor=_GREEN,
            decreasing_fillcolor=_RED,
        ),
        row=1,
        col=1,
    )

    if show_ema:
        for col, color, dash in [
            ("EMA_21", _BLUE, "solid"),
            ("EMA_50", _AMBER, "solid"),
            ("EMA_200", _PURPLE, "dot"),
        ]:
            if col in df.columns:
                fig.add_trace(
                    go.Scatter(x=df.index, y=df[col], name=col, line=dict(color=color, width=1.6, dash=dash)),
                    row=1,
                    col=1,
                )

    if show_avwap and "AVWAP_52W_Low" in df.columns and df["AVWAP_52W_Low"].notna().any():
        fig.add_trace(
            go.Scatter(
                x=df.index,
                y=df["AVWAP_52W_Low"],
                name="AVWAP (52W Low)",
                line=dict(color=_CYAN, width=1.8, dash="dashdot"),
            ),
            row=1,
            col=1,
        )

    if show_bb and "BB_Upper" in df.columns:
        fig.add_trace(
            go.Scatter(
                x=df.index,
                y=df["BB_Upper"],
                name="BB Upper",
                line=dict(color="rgba(148,163,184,0.6)", width=1, dash="dash"),
            ),
            row=1,
            col=1,
        )
        fig.add_trace(
            go.Scatter(
                x=df.index,
                y=df["BB_Lower"],
                name="BB Lower",
                line=dict(color="rgba(148,163,184,0.6)", width=1, dash="dash"),
                fill="tonexty",
                fillcolor="rgba(148,163,184,0.08)",
            ),
            row=1,
            col=1,
        )

    if show_supertrend and "SuperTrend" in df.columns:
        bull_st = df["SuperTrend"].where(df["SuperTrend_Dir"] == 1)
        bear_st = df["SuperTrend"].where(df["SuperTrend_Dir"] == -1)
        fig.add_trace(go.Scatter(x=df.index, y=bull_st, name="SuperTrend (Bull)", line=dict(color=_GREEN, width=1.8)), row=1, col=1)
        fig.add_trace(go.Scatter(x=df.index, y=bear_st, name="SuperTrend (Bear)", line=dict(color=_RED, width=1.8)), row=1, col=1)

    if poc_price is not None:
        fig.add_hline(
            y=poc_price,
            line_dash="solid",
            line_color="rgba(34,211,238,0.5)",
            annotation_text=f"VPVR POC: ₹{poc_price:,.1f}",
            annotation_position="top left",
            row=1,
            col=1,
        )

    if sr_levels:
        for sup in sr_levels.get("supports", []):
            fig.add_hline(
                y=sup,
                line_dash="dot",
                line_color="rgba(0,212,170,0.45)",
                annotation_text=f"S: ₹{sup:,.1f}",
                annotation_position="bottom right",
                row=1,
                col=1,
            )
        for res in sr_levels.get("resistances", []):
            fig.add_hline(
                y=res,
                line_dash="dot",
                line_color="rgba(255,90,110,0.45)",
                annotation_text=f"R: ₹{res:,.1f}",
                annotation_position="top right",
                row=1,
                col=1,
            )

    vol_colors = np.where(df["Close"] >= df["Open"], "rgba(0,212,170,0.7)", "rgba(255,90,110,0.7)")
    fig.add_trace(go.Bar(x=df.index, y=df["Volume"], name="Volume", marker_color=vol_colors, showlegend=False), row=2, col=1)

    fig.add_trace(go.Scatter(x=df.index, y=df["RSI_14"], name="RSI(14)", line=dict(color=_BLUE, width=1.6), showlegend=False), row=3, col=1)
    fig.add_hline(y=70, line_dash="dash", line_color="rgba(255,90,110,0.4)", row=3, col=1)
    fig.add_hline(y=30, line_dash="dash", line_color="rgba(0,212,170,0.4)", row=3, col=1)

    hist_colors = np.where(df["MACD_Hist"] >= 0, _GREEN, _RED)
    fig.add_trace(go.Bar(x=df.index, y=df["MACD_Hist"], name="MACD Hist", marker_color=hist_colors, showlegend=False), row=4, col=1)
    fig.add_trace(go.Scatter(x=df.index, y=df["MACD"], name="MACD", line=dict(color=_BLUE, width=1.3), showlegend=False), row=4, col=1)
    fig.add_trace(go.Scatter(x=df.index, y=df["MACD_Signal"], name="Signal", line=dict(color=_AMBER, width=1.3), showlegend=False), row=4, col=1)

    _base_layout(fig, f"{symbol} — Multi-Technique Chart", height=760)
    fig.update_xaxes(rangeslider_visible=False)
    return fig


def plot_pillar_radar(scores: Dict[str, float], symbol: str) -> go.Figure:
    """6-pillar radar chart for stock conviction profile."""
    categories = ["Trend & MTF", "Timing", "Volume & Flow", "Fundamentals", "Patterns", "News & Catalysts"]
    values = [
        scores.get("Trend", 50.0),
        scores.get("Timing", 50.0),
        scores.get("Volume/Flow", 50.0),
        scores.get("Fundamentals", 50.0),
        scores.get("Patterns", 50.0),
        scores.get("News", 50.0),
    ]
    categories_closed = categories + [categories[0]]
    values_closed = values + [values[0]]

    fig = go.Figure(
        data=[
            go.Scatterpolar(
                r=values_closed,
                theta=categories_closed,
                fill="toself",
                fillcolor="rgba(0, 212, 170, 0.22)",
                line=dict(color=_GREEN, width=2.2),
                name=symbol,
            ),
            go.Scatterpolar(
                r=[60, 60, 60, 60, 60, 60, 60],
                theta=categories_closed,
                line=dict(color="rgba(255,255,255,0.25)", dash="dot", width=1),
                name="Threshold (60)",
            ),
        ]
    )
    fig.update_layout(
        polar=dict(
            bgcolor=_PANEL,
            radialaxis=dict(visible=True, range=[0, 100], gridcolor=_GRID, tickfont=dict(size=10)),
            angularaxis=dict(gridcolor=_GRID),
        ),
        paper_bgcolor=_BG,
        font=dict(color=_TEXT),
        height=350,
        margin=dict(l=45, r=45, t=40, b=30),
        title=dict(text=f"{symbol} — 6-Pillar Conviction", font=dict(size=14)),
        showlegend=False,
    )
    return fig


def plot_sector_rotation(scored_df: pd.DataFrame, metric_col: str = "1M %") -> go.Figure:
    sec = (
        scored_df.groupby("Sector", as_index=False)
        .agg(
            Stocks=("Symbol", "count"),
            Avg_Return=(metric_col, "mean"),
            Avg_Score=("Quant Score", "mean"),
        )
        .sort_values("Avg_Return", ascending=True)
    )
    colors = np.where(sec["Avg_Return"] >= 0, _GREEN, _RED)
    fig = go.Figure(
        go.Bar(
            x=sec["Avg_Return"].round(2),
            y=sec["Sector"],
            orientation="h",
            marker_color=colors,
            text=[f"{r:+.2f}%  (Score {s:.0f}, n={n})" for r, s, n in zip(sec["Avg_Return"], sec["Avg_Score"], sec["Stocks"])],
            textposition="auto",
        )
    )
    _base_layout(fig, f"Sector Rotation — Avg {metric_col} Return", height=460)
    fig.update_xaxes(title_text=f"Average {metric_col} Return (%)")
    return fig


def plot_sector_rrg(scored_df: pd.DataFrame) -> go.Figure:
    """4-Quadrant Relative Rotation Graph (Medium RS vs Short-Term Momentum)."""
    sec = (
        scored_df.groupby("Sector", as_index=False)
        .agg(
            Stocks=("Symbol", "count"),
            RS_Ratio=("RS vs Nifty", "mean"),
            Mom_1W=("1W %", "mean"),
            Ret_1M=("1M %", "mean"),
        )
    )
    if sec.empty:
        return go.Figure()

    med_x = float(sec["RS_Ratio"].median())
    med_y = float(sec["Mom_1W"].median())

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=sec["RS_Ratio"],
            y=sec["Mom_1W"],
            mode="markers+text",
            text=sec["Sector"],
            textposition="top center",
            marker=dict(
                size=np.clip(sec["Stocks"] * 1.4, 10, 32),
                color=sec["Ret_1M"],
                colorscale="RdYlGn",
                showscale=True,
                colorbar=dict(title="1M %"),
                line=dict(width=1, color="#FFFFFF"),
            ),
            hovertemplate="<b>%{text}</b><br>RS Ratio: %{x:.2f}<br>1W Mom: %{y:.2f}%<extra></extra>",
        )
    )
    fig.add_vline(x=med_x, line_dash="dot", line_color="rgba(255,255,255,0.35)")
    fig.add_hline(y=med_y, line_dash="dot", line_color="rgba(255,255,255,0.35)")
    _base_layout(fig, "Sector Relative Rotation Quadrant (RS vs 1W Momentum)", height=460)
    fig.update_xaxes(title_text="Relative Strength vs Nifty 50 (Higher = Leading)")
    fig.update_yaxes(title_text="Short-Term Momentum 1W % (Higher = Improving)")
    return fig


def plot_peer_comparison(ohlcv_map: Dict[str, pd.DataFrame], symbols: List[str], days: int = 180) -> go.Figure:
    """Normalized (Base=100) performance chart comparing 2-5 selected peer stocks."""
    fig = go.Figure()
    palette = [_GREEN, _BLUE, _AMBER, _PURPLE, _RED]
    for idx, sym in enumerate(symbols):
        df = ohlcv_map.get(sym)
        if df is None or df.empty:
            continue
        sub = df["Close"].tail(days)
        norm = (sub / float(sub.iloc[0])) * 100.0
        fig.add_trace(
            go.Scatter(
                x=norm.index,
                y=norm,
                name=f"{sym} ({norm.iloc[-1]-100:+.1f}%)",
                line=dict(color=palette[idx % len(palette)], width=2.2),
            )
        )
    _base_layout(fig, f"Peer Performance Comparison (Base = 100 over {days} sessions)", height=420)
    fig.update_yaxes(title_text="Indexed Value (Start = 100)")
    return fig


def plot_ml_forecast_fan(ohlcv_df: pd.DataFrame, ml_res: MLForecastResult) -> go.Figure:
    hist = ohlcv_df.tail(75)
    fp = ml_res.forecast_path

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=hist.index, y=hist["Close"], name="Historical Close", line=dict(color=_TEXT, width=2)))
    fig.add_trace(go.Scatter(x=fp["Date"], y=fp["Upper_95"], line=dict(width=0), showlegend=False, hoverinfo="skip"))
    fig.add_trace(
        go.Scatter(
            x=fp["Date"],
            y=fp["Lower_95"],
            fill="tonexty",
            fillcolor="rgba(77, 166, 255, 0.14)",
            line=dict(width=0),
            name="95% Confidence Band",
        )
    )
    fig.add_trace(go.Scatter(x=fp["Date"], y=fp["Upper_80"], line=dict(width=0), showlegend=False, hoverinfo="skip"))
    fig.add_trace(
        go.Scatter(
            x=fp["Date"],
            y=fp["Lower_80"],
            fill="tonexty",
            fillcolor="rgba(0, 212, 170, 0.24)",
            line=dict(width=0),
            name="80% Confidence Band",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=fp["Date"],
            y=fp["Expected"],
            name=f"ML Ensemble Forecast ({ml_res.horizon}D)",
            line=dict(color=_GREEN, width=2.8, dash="dash"),
            mode="lines+markers",
        )
    )

    _base_layout(
        fig,
        f"{ml_res.symbol} — {ml_res.horizon}-Day ML Price Forecast (Target: ₹{ml_res.predicted_price:,.2f})",
        height=440,
    )
    fig.update_yaxes(title_text="Price (₹)")
    return fig


def plot_feature_importance(fi_df: pd.DataFrame, title: str = "Top ML Feature Drivers") -> go.Figure:
    sub = fi_df.head(12).sort_values("Importance %", ascending=True)
    fig = go.Figure(
        go.Bar(
            x=sub["Importance %"].round(1),
            y=sub["Feature"],
            orientation="h",
            marker_color=_BLUE,
            text=[f"{v:.1f}%" for v in sub["Importance %"]],
            textposition="auto",
        )
    )
    _base_layout(fig, title, height=400)
    fig.update_xaxes(title_text="Relative Importance (%)")
    return fig


def plot_shap_waterfall(shap_df: pd.DataFrame, symbol: str) -> go.Figure:
    """Plot per-prediction TreeSHAP contributions showing bullish vs bearish drivers."""
    sub = shap_df.iloc[::-1].copy()
    colors = np.where(sub["SHAP Impact %"] >= 0, _GREEN, _RED)
    fig = go.Figure(
        go.Bar(
            x=sub["SHAP Impact %"],
            y=sub["Feature"],
            orientation="h",
            marker_color=colors,
            text=[f"{v:+.2f}%" for v in sub["SHAP Impact %"]],
            textposition="auto",
        )
    )
    _base_layout(fig, f"{symbol} — Per-Prediction TreeSHAP Drivers", height=400)
    fig.add_vline(x=0, line_color="rgba(255,255,255,0.35)", line_width=1)
    fig.update_xaxes(title_text="Return Contribution (%)")
    return fig


def plot_backtest_equity(equity_df: pd.DataFrame, title: str) -> go.Figure:
    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.06,
        row_heights=[0.70, 0.30],
        subplot_titles=(title, "Strategy Drawdown (%)"),
    )

    palette = [_GREEN, _BLUE, _AMBER]
    curve_cols = [c for c in equity_df.columns if c not in ("Drawdown %", "Position")]
    for idx, col in enumerate(curve_cols):
        fig.add_trace(
            go.Scatter(
                x=equity_df.index,
                y=equity_df[col],
                name=col,
                line=dict(color=palette[idx % len(palette)], width=2.2 if idx == 0 else 1.6),
            ),
            row=1,
            col=1,
        )

    fig.add_trace(
        go.Scatter(
            x=equity_df.index,
            y=equity_df["Drawdown %"],
            name="Drawdown %",
            fill="tozeroy",
            fillcolor="rgba(255, 90, 110, 0.25)",
            line=dict(color=_RED, width=1.4),
            showlegend=False,
        ),
        row=2,
        col=1,
    )

    _base_layout(fig, title, height=540)
    fig.update_yaxes(title_text="Growth of ₹100", row=1, col=1)
    fig.update_yaxes(title_text="DD %", row=2, col=1)
    return fig
