"""Tests for technical indicators, patterns, 5-pillar scoring, and trade plans."""

import numpy as np

from src.analysis.indicators import compute_indicators, find_support_resistance
from src.analysis.patterns import detect_signals
from src.analysis.scoring import scan_universe, score_single_stock
from src.analysis.trade_plan import build_trade_plan
from src.data.synthetic import generate_synthetic_universe_data
from src.data.universe import load_nifty200_universe


def test_indicators_and_support_resistance():
    uni, _ = load_nifty200_universe(allow_network=False)
    ohlcv_map, benchmarks, _ = generate_synthetic_universe_data(uni.head(3), periods=320)
    sym = uni.iloc[0]["symbol"]
    ind = compute_indicators(ohlcv_map[sym], benchmark_df=benchmarks["NIFTY_50"])

    required = {
        "EMA_9", "EMA_21", "EMA_50", "EMA_200", "RSI_14", "MACD", "MACD_Hist",
        "BB_Upper", "BB_Lower", "Squeeze_On", "SuperTrend", "SuperTrend_Dir",
        "ADX_14", "ATR_14", "CMF_20", "RVOL_20", "Mansfield_RS",
    }
    assert required.issubset(ind.columns)
    assert ((ind["RSI_14"] >= 0) & (ind["RSI_14"] <= 100)).all()
    assert set(ind["SuperTrend_Dir"].unique()).issubset({-1, 1})

    sr = find_support_resistance(ind)
    assert "supports" in sr and "resistances" in sr


def test_scoring_and_universe_scan():
    uni, _ = load_nifty200_universe(allow_network=False)
    sub = uni.head(15)
    ohlcv_map, benchmarks, fund_map = generate_synthetic_universe_data(sub, periods=320)

    sym = sub.iloc[0]["symbol"]
    res = score_single_stock(
        symbol=sym,
        ohlcv_df=ohlcv_map[sym],
        benchmark_df=benchmarks["NIFTY_50"],
        fundamental=fund_map[sym],
    )
    assert res is not None
    assert 0.0 <= res["Quant Score"] <= 100.0
    for col in ("Trend", "Timing", "Volume/Flow", "Fundamentals", "Patterns"):
        assert 0.0 <= res[col] <= 100.0

    bull, bear = detect_signals(res["_ind_df"])
    assert isinstance(bull, list) and isinstance(bear, list)

    board = scan_universe(sub, ohlcv_map, benchmark_df=benchmarks["NIFTY_50"], fundamentals_map=fund_map)
    assert len(board) == 15
    assert board["Rank"].tolist() == list(range(1, 16))
    assert board["Quant Score"].is_monotonic_decreasing


def test_trade_plan_risk_sizing():
    uni, _ = load_nifty200_universe(allow_network=False)
    ohlcv_map, benchmarks, _ = generate_synthetic_universe_data(uni.head(2), periods=300)
    sym = uni.iloc[0]["symbol"]
    ind = compute_indicators(ohlcv_map[sym], benchmark_df=benchmarks["NIFTY_50"])

    plan = build_trade_plan(ind, capital_inr=500_000, risk_pct=1.0)
    assert plan["stop_loss"] < plan["entry_ref"]
    assert plan["target_1"] > plan["entry_ref"]
    assert plan["target_2"] >= plan["target_1"]
    assert plan["rr_t1"] > 0
    assert plan["max_loss_inr"] <= 500_000 * 0.01 + 1e-6
    assert plan["position_value_inr"] <= 500_000 * 0.25 + plan["entry_ref"]
