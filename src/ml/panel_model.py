"""Cross-Sectional Panel ML Ranker & Triple-Barrier Alpha Engine across the NSE Universe."""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier, LGBMRegressor
from scipy.stats import spearmanr

from src.config import PREDICTION_LOG_FILE
from src.ml.features import build_feature_matrix


@dataclass
class PanelMLResult:
    horizon: int
    universe_size: int
    training_rows: int
    oos_ic: float
    oos_dir_acc_pct: float
    top_quintile_alpha_pct: float
    rankings: pd.DataFrame
    feature_importance: pd.DataFrame


def _compute_triple_barrier_label(
    ohlcv_df: pd.DataFrame,
    horizon: int = 10,
    tp_atr_mult: float = 2.0,
    sl_atr_mult: float = 1.2,
) -> pd.Series:
    """Binary label = 1 if +tp_atr_mult*ATR target is reached before -sl_atr_mult*ATR stop within H days."""
    close = ohlcv_df["Close"].to_numpy(dtype=float)
    high = ohlcv_df["High"].to_numpy(dtype=float)
    low = ohlcv_df["Low"].to_numpy(dtype=float)
    prev_c = np.roll(close, 1)
    prev_c[0] = close[0]
    tr = np.maximum(high - low, np.maximum(np.abs(high - prev_c), np.abs(low - prev_c)))
    atr = pd.Series(tr).ewm(alpha=1.0 / 14.0, adjust=False).mean().to_numpy()

    n = len(close)
    labels = np.full(n, np.nan)
    for i in range(14, n - horizon):
        entry = close[i]
        step_atr = max(atr[i], entry * 0.005)
        tp_px = entry + tp_atr_mult * step_atr
        sl_px = entry - sl_atr_mult * step_atr
        hit = np.nan
        for j in range(i + 1, i + horizon + 1):
            if low[j] <= sl_px:
                hit = 0.0
                break
            if high[j] >= tp_px:
                hit = 1.0
                break
        if np.isnan(hit):
            hit = 1.0 if close[i + horizon] > entry else 0.0
        labels[i] = hit
    return pd.Series(labels, index=ohlcv_df.index)


def train_panel_ranker(
    ohlcv_map: Dict[str, pd.DataFrame],
    benchmark_df: Optional[pd.DataFrame] = None,
    vix_df: Optional[pd.DataFrame] = None,
    horizon: int = 10,
    max_stocks: int = 180,
    stride: int = 3,
) -> PanelMLResult:
    """Train a unified cross-sectional LightGBM ranker across the universe predicting excess return vs Nifty 50."""
    symbols = [s for s, df in ohlcv_map.items() if len(df) >= 260][:max_stocks]
    if len(symbols) < 8:
        raise ValueError("Need at least 8 stocks with >=260 bars for cross-sectional panel training.")

    bench_fwd = None
    if benchmark_df is not None and not benchmark_df.empty:
        b_close = benchmark_df["Close"].astype(float)
        bench_fwd = np.log(b_close.shift(-horizon) / b_close)

    panel_frames: List[pd.DataFrame] = []
    latest_rows: List[pd.DataFrame] = []
    feature_cols: List[str] = []

    for sym in symbols:
        df = ohlcv_map[sym].tail(620)
        feat, fwd_ret, names = build_feature_matrix(df, benchmark_df=benchmark_df, vix_df=vix_df, horizon=horizon)
        if not feature_cols:
            feature_cols = names

        tb_label = _compute_triple_barrier_label(df, horizon=horizon)

        excess_ret = fwd_ret.copy()
        if bench_fwd is not None:
            excess_ret = fwd_ret - bench_fwd.reindex(fwd_ret.index).ffill()

        # Latest inference row (t = 0)
        lat = feat.iloc[[-1]].copy()
        lat["Symbol"] = sym
        lat["Current Price"] = float(df["Close"].iloc[-1])
        lat["Date"] = df.index[-1]
        latest_rows.append(lat)

        # Training rows (skip warm-up and trailing horizon rows)
        tr_df = feat.iloc[180:-horizon:stride].copy()
        tr_df["target_alpha"] = excess_ret.iloc[180:-horizon:stride]
        tr_df["target_tb"] = tb_label.iloc[180:-horizon:stride]
        tr_df["Symbol"] = sym
        tr_df["Date"] = tr_df.index
        tr_df = tr_df.dropna(subset=["target_alpha", "target_tb"])
        if not tr_df.empty:
            panel_frames.append(tr_df)

    panel = pd.concat(panel_frames, axis=0, ignore_index=True)
    latest_panel = pd.concat(latest_rows, axis=0, ignore_index=True)

    # Add cross-sectional rank features per date (zero lookahead!)
    cs_base_cols = ["log_ret_21d", "rsi_14", "log_rvol", "mansfield_rs"] if "mansfield_rs" in feature_cols else ["log_ret_21d", "rsi_14", "log_rvol"]
    for col in cs_base_cols:
        cs_name = f"cs_pct_{col}"
        panel[cs_name] = panel.groupby("Date")[col].rank(pct=True)
        latest_panel[cs_name] = latest_panel[col].rank(pct=True)
        feature_cols.append(cs_name)

    panel = panel.sort_values("Date").reset_index(drop=True)
    unique_dates = np.sort(panel["Date"].unique())
    if len(unique_dates) < 15:
        raise ValueError("Not enough aligned dates for panel validation.")

    # Strict temporal 75/25 split with gap embargo
    split_idx = int(len(unique_dates) * 0.75)
    train_cutoff = unique_dates[max(split_idx - 2, 1)]
    test_start = unique_dates[min(split_idx + 2, len(unique_dates) - 1)]

    train_df = panel[panel["Date"] <= train_cutoff]
    val_df = panel[panel["Date"] >= test_start]
    if val_df.empty:
        val_df = panel.iloc[int(len(panel) * 0.8) :]
        train_df = panel.iloc[: int(len(panel) * 0.8)]

    reg = LGBMRegressor(
        n_estimators=220,
        learning_rate=0.04,
        num_leaves=31,
        min_child_samples=40,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_lambda=2.0,
        random_state=42,
        verbose=-1,
        n_jobs=1,
    )
    reg.fit(train_df[feature_cols], train_df["target_alpha"])
    val_pred = reg.predict(val_df[feature_cols])

    ic_raw, _ = spearmanr(val_df["target_alpha"], val_pred)
    oos_ic = float(ic_raw) if pd.notna(ic_raw) else 0.0
    oos_dir_acc = float(np.mean((val_pred > 0) == (val_df["target_alpha"] > 0)) * 100.0)

    # Top quintile excess return on validation set
    val_eval = pd.DataFrame({"actual": val_df["target_alpha"].to_numpy(), "pred": val_pred})
    q80 = val_eval["pred"].quantile(0.80)
    top_q_alpha = float((np.exp(val_eval[val_eval["pred"] >= q80]["actual"].mean()) - 1.0) * 100.0)

    # Refit regressor & triple-barrier classifier on full panel for live ranking
    reg.fit(panel[feature_cols], panel["target_alpha"])
    clf = LGBMClassifier(
        n_estimators=180,
        learning_rate=0.04,
        num_leaves=25,
        min_child_samples=40,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        verbose=-1,
        n_jobs=1,
    )
    clf.fit(panel[feature_cols], panel["target_tb"].astype(int))

    live_alpha_log = np.clip(reg.predict(latest_panel[feature_cols]), -0.25, 0.25)
    live_tb_prob = clf.predict_proba(latest_panel[feature_cols])[:, 1] * 100.0

    rankings = pd.DataFrame(
        {
            "Symbol": latest_panel["Symbol"],
            "Current Price": np.round(latest_panel["Current Price"], 2),
            f"Panel {horizon}D Alpha %": np.round((np.exp(live_alpha_log) - 1.0) * 100.0, 2),
            "2R Target Hit Prob %": np.round(live_tb_prob, 1),
        }
    )
    rankings["Panel ML Score"] = np.round(
        0.55 * rankings[f"Panel {horizon}D Alpha %"].rank(pct=True) * 100.0
        + 0.45 * rankings["2R Target Hit Prob %"],
        1,
    )
    rankings = rankings.sort_values("Panel ML Score", ascending=False).reset_index(drop=True)
    rankings.insert(0, "ML Rank", np.arange(1, len(rankings) + 1))

    importances = pd.DataFrame(
        {
            "Feature": feature_cols,
            "Importance": reg.feature_importances_.astype(float),
        }
    ).sort_values("Importance", ascending=False)
    if importances["Importance"].sum() > 0:
        importances["Importance %"] = (importances["Importance"] / importances["Importance"].sum()) * 100.0
    else:
        importances["Importance %"] = 0.0

    return PanelMLResult(
        horizon=horizon,
        universe_size=len(symbols),
        training_rows=len(panel),
        oos_ic=round(oos_ic, 3),
        oos_dir_acc_pct=round(oos_dir_acc, 1),
        top_quintile_alpha_pct=round(top_q_alpha, 2),
        rankings=rankings,
        feature_importance=importances.head(15).reset_index(drop=True),
    )


def log_ml_prediction(symbol: str, horizon: int, current_price: float, predicted_price: float, prob_up: float) -> None:
    """Persist live ML predictions so accuracy can be audited later."""
    logs: List[Dict[str, Any]] = []
    if PREDICTION_LOG_FILE.exists():
        try:
            with open(PREDICTION_LOG_FILE, "r", encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, list):
                logs = data
        except Exception:
            logs = []

    today = datetime.now().strftime("%Y-%m-%d")
    # Avoid duplicate log for same symbol+horizon+day
    logs = [x for x in logs if not (x.get("date") == today and x.get("symbol") == symbol and x.get("horizon") == horizon)]
    logs.append(
        {
            "date": today,
            "symbol": symbol,
            "horizon": horizon,
            "entry_price": round(current_price, 2),
            "predicted_price": round(predicted_price, 2),
            "predicted_return_pct": round(((predicted_price / current_price) - 1.0) * 100.0, 2) if current_price else 0.0,
            "prob_up_pct": round(prob_up, 1),
        }
    )
    PREDICTION_LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(PREDICTION_LOG_FILE, "w", encoding="utf-8") as f:
        json.dump(logs[-200:], f, indent=2)


def load_prediction_audit(ohlcv_map: Optional[Dict[str, pd.DataFrame]] = None) -> pd.DataFrame:
    """Load prediction log and compare against latest actual prices."""
    if not PREDICTION_LOG_FILE.exists():
        return pd.DataFrame()
    try:
        with open(PREDICTION_LOG_FILE, "r", encoding="utf-8") as f:
            logs = json.load(f)
        if not logs:
            return pd.DataFrame()
        df = pd.DataFrame(logs)
        if ohlcv_map:
            latest_px = {sym: float(ohlcv["Close"].iloc[-1]) for sym, ohlcv in ohlcv_map.items() if not ohlcv.empty}
            df["Current Price"] = df["symbol"].map(latest_px)
            df["Realized %"] = np.round(((df["Current Price"] / df["entry_price"]) - 1.0) * 100.0, 2)
        return df.iloc[::-1].reset_index(drop=True)
    except Exception:
        return pd.DataFrame()
