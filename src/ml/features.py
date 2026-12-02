"""Stationary, zero-leakage feature engineering for ML return forecasting."""

from __future__ import annotations

from typing import List, Optional, Tuple

import numpy as np
import pandas as pd

from src.analysis.indicators import compute_indicators


def build_feature_matrix(
    ohlcv_df: pd.DataFrame,
    benchmark_df: Optional[pd.DataFrame] = None,
    vix_df: Optional[pd.DataFrame] = None,
    horizon: int = 10,
) -> Tuple[pd.DataFrame, pd.Series, List[str]]:
    """Construct stationary ML feature matrix X and forward H-day log-return target y.

    Note: The trailing `horizon` rows have NaN target (used for live inference).
    """
    ind = compute_indicators(ohlcv_df, benchmark_df=benchmark_df)
    close = ind["Close"].astype(float)
    high = ind["High"].astype(float)
    low = ind["Low"].astype(float)
    atr = ind["ATR_14"].replace(0, np.nan)

    feat = pd.DataFrame(index=ind.index)

    # Multi-horizon log returns
    for lag in (1, 2, 3, 5, 10, 21, 63):
        feat[f"log_ret_{lag}d"] = np.log(close / close.shift(lag))

    # Realized volatility & volatility regime ratios
    log_1d = feat["log_ret_1d"]
    feat["rv_10d"] = log_1d.rolling(10).std() * np.sqrt(252.0)
    feat["rv_20d"] = log_1d.rolling(20).std() * np.sqrt(252.0)
    feat["rv_60d"] = log_1d.rolling(60).std() * np.sqrt(252.0)
    feat["vol_ratio_10_60"] = feat["rv_10d"] / feat["rv_60d"].replace(0, np.nan)
    feat["atr_pct"] = ind["ATR_Pct"] / 100.0

    # Normalized distance from moving averages (in ATR units)
    for p in (9, 21, 50, 200):
        feat[f"dist_ema{p}_atr"] = (close - ind[f"EMA_{p}"]) / atr

    feat["ema21_50_spread"] = (ind["EMA_21"] - ind["EMA_50"]) / atr
    feat["ema50_200_spread"] = (ind["EMA_50"] - ind["EMA_200"]) / atr

    # Oscillators & mean-reversion states
    feat["rsi_14"] = ind["RSI_14"] / 100.0
    feat["rsi_slope_5d"] = (ind["RSI_14"] - ind["RSI_14"].shift(5)) / 100.0
    feat["stoch_rsi_k"] = ind["StochRSI_K"] / 100.0
    feat["bb_pctb"] = ind["BB_PctB"]
    feat["bb_width"] = ind["BB_Width"]
    feat["zscore_20"] = ind["ZScore_20"]
    feat["macd_hist_atr"] = ind["MACD_Hist"] / atr
    feat["adx_14"] = ind["ADX_14"] / 100.0
    feat["di_spread"] = (ind["Plus_DI"] - ind["Minus_DI"]) / 100.0
    feat["supertrend_dir"] = ind["SuperTrend_Dir"].astype(float)
    feat["squeeze_on"] = ind["Squeeze_On"].astype(float)
    feat["cci_20"] = ind["CCI_20"] / 200.0

    # Volume & intraday microstructure
    feat["log_rvol"] = np.log1p(ind["RVOL_20"].clip(lower=0.0))
    feat["cmf_20"] = ind["CMF_20"]
    feat["obv_z_20"] = ind["OBV_Z_20"]
    hl_range = (high - low).replace(0, np.nan)
    feat["bar_close_loc"] = (close - low) / hl_range
    feat["hl_range_pct"] = (high - low) / close.replace(0, np.nan)
    feat["pct_from_52w_high"] = ind["Pct_From_52W_High"] / 100.0

    # Market & Benchmark Regime (Nifty 50 + India VIX)
    if benchmark_df is not None and not benchmark_df.empty:
        b_close = benchmark_df["Close"].reindex(ind.index).ffill()
        feat["nifty_ret_5d"] = np.log(b_close / b_close.shift(5))
        feat["nifty_ret_21d"] = np.log(b_close / b_close.shift(21))
        feat["rs_excess_5d"] = feat["log_ret_5d"] - feat["nifty_ret_5d"]
        feat["rs_excess_21d"] = feat["log_ret_21d"] - feat["nifty_ret_21d"]
        feat["mansfield_rs"] = ind["Mansfield_RS"] / 100.0

    if vix_df is not None and not vix_df.empty:
        v_close = vix_df["Close"].reindex(ind.index).ffill()
        feat["india_vix"] = v_close / 100.0
        feat["india_vix_chg_5d"] = v_close.pct_change(5)

    # Calendar seasonality
    dow = ind.index.day_of_week
    feat["dow_sin"] = np.sin(2.0 * np.pi * dow / 5.0)
    feat["dow_cos"] = np.cos(2.0 * np.pi * dow / 5.0)

    # Clean infinities
    feat = feat.replace([np.inf, -np.inf], np.nan)

    # Forward H-day log return target (strictly future shift, NaN on final H rows)
    target = np.log(close.shift(-horizon) / close)
    target.name = f"fwd_log_ret_{horizon}d"

    feature_names = list(feat.columns)
    return feat, target, feature_names
