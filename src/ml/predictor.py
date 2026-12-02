"""Multi-model ML ensemble price predictor with purged walk-forward validation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier, LGBMRegressor
from scipy.stats import spearmanr
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler
from xgboost import XGBRegressor

from src.ml.features import build_feature_matrix


@dataclass
class MLForecastResult:
    symbol: str
    horizon: int
    current_price: float
    predicted_price: float
    predicted_return_pct: float
    prob_up_pct: float
    lower_80_price: float
    upper_80_price: float
    lower_95_price: float
    upper_95_price: float
    model_predictions: Dict[str, Dict[str, float]]
    oos_metrics: Dict[str, float]
    oos_frame: pd.DataFrame
    feature_importance: pd.DataFrame
    shap_contributions: pd.DataFrame
    forecast_path: pd.DataFrame
    signal_label: str


def _build_models(fast_mode: bool = False) -> Dict[str, Any]:
    if fast_mode:
        return {
            "LightGBM": LGBMRegressor(
                n_estimators=120,
                learning_rate=0.04,
                num_leaves=15,
                subsample=0.8,
                colsample_bytree=0.8,
                random_state=42,
                verbose=-1,
                n_jobs=1,
            ),
            "Ridge": Pipeline(
                [
                    ("imputer", SimpleImputer(strategy="median")),
                    ("scaler", RobustScaler()),
                    ("ridge", Ridge(alpha=25.0)),
                ]
            ),
        }

    return {
        "LightGBM": LGBMRegressor(
            n_estimators=180,
            learning_rate=0.035,
            num_leaves=20,
            min_child_samples=20,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_alpha=0.1,
            reg_lambda=1.0,
            random_state=42,
            verbose=-1,
            n_jobs=1,
        ),
        "XGBoost": XGBRegressor(
            n_estimators=180,
            learning_rate=0.035,
            max_depth=4,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_alpha=0.1,
            reg_lambda=1.5,
            random_state=42,
            verbosity=0,
            n_jobs=1,
        ),
        "RandomForest": Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                (
                    "rf",
                    RandomForestRegressor(
                        n_estimators=160,
                        max_depth=6,
                        min_samples_leaf=12,
                        random_state=42,
                        n_jobs=1,
                    ),
                ),
            ]
        ),
        "Ridge": Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", RobustScaler()),
                ("ridge", Ridge(alpha=30.0)),
            ]
        ),
    }


def train_and_predict(
    symbol: str,
    ohlcv_df: pd.DataFrame,
    benchmark_df: Optional[pd.DataFrame] = None,
    vix_df: Optional[pd.DataFrame] = None,
    horizon: int = 10,
    n_splits: int = 4,
    fast_mode: bool = False,
) -> MLForecastResult:
    """Train walk-forward ensemble models and forecast H-day ahead price + uncertainty bands."""
    feat, target, feature_names = build_feature_matrix(
        ohlcv_df, benchmark_df=benchmark_df, vix_df=vix_df, horizon=horizon
    )

    latest_X = feat.iloc[[-1]].copy()
    valid_mask = target.notna() & (feat.notna().sum(axis=1) >= int(len(feature_names) * 0.7))
    X_all = feat.loc[valid_mask].copy()
    y_all = target.loc[valid_mask].copy()

    # Drop leading warm-up rows with excessive NaNs (e.g. EMA200 warm-up)
    if len(X_all) > 220:
        X_all = X_all.iloc[120:]
        y_all = y_all.iloc[120:]

    if len(X_all) < 120:
        raise ValueError(f"Insufficient history ({len(X_all)} clean rows) for ML training on {symbol}.")

    # Impute remaining isolated NaNs inside feature matrix using training median later;
    # tree models handle NaNs natively, pipelines handle via SimpleImputer.
    models = _build_models(fast_mode=fast_mode)

    # Purged walk-forward cross-validation (gap=horizon prevents label overlap leakage)
    effective_splits = min(n_splits, max(2, len(X_all) // 90))
    tscv = TimeSeriesSplit(n_splits=effective_splits, gap=horizon)

    oof_preds: Dict[str, pd.Series] = {
        name: pd.Series(index=X_all.index, dtype=float) for name in models
    }
    oof_prob_up = pd.Series(index=X_all.index, dtype=float)

    for train_idx, test_idx in tscv.split(X_all):
        X_tr, y_tr = X_all.iloc[train_idx], y_all.iloc[train_idx]
        X_te = X_all.iloc[test_idx]

        for name, model in models.items():
            model.fit(X_tr, y_tr)
            oof_preds[name].iloc[test_idx] = model.predict(X_te)

        # Direction classifier (probability of positive H-day return)
        y_dir_tr = (y_tr > 0).astype(int)
        if y_dir_tr.nunique() == 2:
            clf = LGBMClassifier(
                n_estimators=120,
                learning_rate=0.04,
                num_leaves=15,
                subsample=0.8,
                random_state=42,
                verbose=-1,
                n_jobs=1,
            )
            clf.fit(X_tr, y_dir_tr)
            oof_prob_up.iloc[test_idx] = clf.predict_proba(X_te)[:, 1]
        else:
            oof_prob_up.iloc[test_idx] = 0.5

    # Evaluate each model on OOS indices & compute inverse-RMSE weights
    oos_valid = oof_preds[next(iter(models))].notna()
    y_oos = y_all.loc[oos_valid]

    model_oos_metrics: Dict[str, Dict[str, float]] = {}
    inv_rmse_weights: Dict[str, float] = {}

    for name in models:
        pred_oos = oof_preds[name].loc[oos_valid]
        rmse = float(root_mean_squared_error(y_oos, pred_oos))
        mae = float(mean_absolute_error(y_oos, pred_oos))
        dir_acc = float(np.mean((pred_oos > 0) == (y_oos > 0)) * 100.0)
        ic_val, _ = spearmanr(y_oos, pred_oos)
        ic = float(ic_val) if pd.notna(ic_val) else 0.0

        model_oos_metrics[name] = {
            "rmse_pct": round(rmse * 100.0, 2),
            "mae_pct": round(mae * 100.0, 2),
            "dir_acc_pct": round(dir_acc, 1),
            "ic": round(ic, 3),
        }
        inv_rmse_weights[name] = 1.0 / max(rmse, 1e-4)

    total_w = sum(inv_rmse_weights.values())
    norm_weights = {k: v / total_w for k, v in inv_rmse_weights.items()}

    # Ensemble OOS predictions
    ens_oos = pd.Series(0.0, index=y_oos.index)
    for name, w in norm_weights.items():
        ens_oos = ens_oos + w * oof_preds[name].loc[oos_valid]

    ens_rmse = float(root_mean_squared_error(y_oos, ens_oos))
    ens_mae = float(mean_absolute_error(y_oos, ens_oos))
    ens_dir_acc = float(np.mean((ens_oos > 0) == (y_oos > 0)) * 100.0)
    ens_ic_raw, _ = spearmanr(y_oos, ens_oos)
    ens_ic = float(ens_ic_raw) if pd.notna(ens_ic_raw) else 0.0

    # Empirical residual quantiles for conformal prediction bands
    residuals = (y_oos - ens_oos).to_numpy(dtype=float)
    q10, q90 = np.quantile(residuals, [0.10, 0.90])
    q025, q975 = np.quantile(residuals, [0.025, 0.975])

    # Refit all models on full labeled history for live H-day prediction
    current_price = float(ohlcv_df["Close"].iloc[-1])
    model_predictions: Dict[str, Dict[str, float]] = {}
    ens_log_ret = 0.0

    for name, model in models.items():
        model.fit(X_all, y_all)
        pred_log_ret = float(model.predict(latest_X)[0])
        # Clip extreme outlier extrapolation to realistic +/- 35%
        pred_log_ret = float(np.clip(pred_log_ret, -0.35, 0.35))
        ens_log_ret += norm_weights[name] * pred_log_ret
        pred_ret_pct = (np.exp(pred_log_ret) - 1.0) * 100.0
        model_predictions[name] = {
            "weight_pct": round(norm_weights[name] * 100.0, 1),
            "pred_return_pct": round(pred_ret_pct, 2),
            "pred_price": round(current_price * np.exp(pred_log_ret), 2),
            **model_oos_metrics[name],
        }

    # Final Calibrated Classifier fit for Prob(Up)
    y_dir_all = (y_all > 0).astype(int)
    if y_dir_all.nunique() == 2:
        base_clf = LGBMClassifier(
            n_estimators=140,
            learning_rate=0.04,
            num_leaves=15,
            subsample=0.8,
            random_state=42,
            verbose=-1,
            n_jobs=1,
        )
        min_cls = int(y_dir_all.value_counts().min())
        if len(X_all) >= 120 and min_cls >= 15:
            final_clf = CalibratedClassifierCV(base_clf, method="sigmoid", cv=3)
        else:
            final_clf = base_clf
        final_clf.fit(X_all, y_dir_all)
        prob_up = float(final_clf.predict_proba(latest_X)[0, 1]) * 100.0
    else:
        prob_up = 50.0

    predicted_price = float(current_price * np.exp(ens_log_ret))
    predicted_return_pct = (np.exp(ens_log_ret) - 1.0) * 100.0

    lower_80_price = float(current_price * np.exp(ens_log_ret + q10))
    upper_80_price = float(current_price * np.exp(ens_log_ret + q90))
    lower_95_price = float(current_price * np.exp(ens_log_ret + q025))
    upper_95_price = float(current_price * np.exp(ens_log_ret + q975))

    # Global feature importance + exact per-prediction TreeSHAP contributions
    lgbm_model = models["LightGBM"]
    importances = pd.DataFrame(
        {
            "Feature": feature_names,
            "Importance": lgbm_model.feature_importances_.astype(float),
        }
    ).sort_values("Importance", ascending=False)
    if importances["Importance"].sum() > 0:
        importances["Importance %"] = (importances["Importance"] / importances["Importance"].sum()) * 100.0
    else:
        importances["Importance %"] = 0.0

    raw_contrib = lgbm_model.predict(latest_X, pred_contrib=True)[0, :-1]
    shap_df = pd.DataFrame(
        {
            "Feature": feature_names,
            "SHAP Impact %": np.round((np.exp(raw_contrib) - 1.0) * 100.0, 3),
            "Abs Impact": np.abs(raw_contrib),
        }
    ).sort_values("Abs Impact", ascending=False)
    shap_df["Direction"] = np.where(shap_df["SHAP Impact %"] >= 0, "Bullish (+)", "Bearish (-)")
    shap_df = shap_df.drop(columns=["Abs Impact"]).head(12).reset_index(drop=True)

    # OOS comparison DataFrame
    oos_frame = pd.DataFrame(
        {
            "Actual Return %": (np.exp(y_oos) - 1.0) * 100.0,
            "Predicted Return %": (np.exp(ens_oos) - 1.0) * 100.0,
            "Prob Up %": oof_prob_up.loc[oos_valid] * 100.0,
        },
        index=y_oos.index,
    )

    # Daily interpolated trajectory cone from t=0 to t=horizon business days
    last_date = ohlcv_df.index[-1]
    future_dates = pd.bdate_range(start=last_date, periods=horizon + 1)
    frac = np.linspace(0.0, 1.0, horizon + 1)
    sqrt_frac = np.sqrt(frac)

    forecast_path = pd.DataFrame(
        {
            "Date": future_dates,
            "Expected": np.round(current_price * np.exp(ens_log_ret * frac), 2),
            "Lower_80": np.round(current_price * np.exp(ens_log_ret * frac + q10 * sqrt_frac), 2),
            "Upper_80": np.round(current_price * np.exp(ens_log_ret * frac + q90 * sqrt_frac), 2),
            "Lower_95": np.round(current_price * np.exp(ens_log_ret * frac + q025 * sqrt_frac), 2),
            "Upper_95": np.round(current_price * np.exp(ens_log_ret * frac + q975 * sqrt_frac), 2),
        }
    )

    if predicted_return_pct >= 2.5 and prob_up >= 58.0:
        signal_label = "BULLISH ALPHA"
    elif predicted_return_pct >= 0.8 and prob_up >= 52.0:
        signal_label = "MILD BULLISH"
    elif predicted_return_pct <= -2.0 and prob_up <= 44.0:
        signal_label = "BEARISH"
    else:
        signal_label = "NEUTRAL"

    return MLForecastResult(
        symbol=symbol,
        horizon=horizon,
        current_price=round(current_price, 2),
        predicted_price=round(predicted_price, 2),
        predicted_return_pct=round(predicted_return_pct, 2),
        prob_up_pct=round(prob_up, 1),
        lower_80_price=round(lower_80_price, 2),
        upper_80_price=round(upper_80_price, 2),
        lower_95_price=round(lower_95_price, 2),
        upper_95_price=round(upper_95_price, 2),
        model_predictions=model_predictions,
        oos_metrics={
            "dir_acc_pct": round(ens_dir_acc, 1),
            "rmse_pct": round(ens_rmse * 100.0, 2),
            "mae_pct": round(ens_mae * 100.0, 2),
            "ic": round(ens_ic, 3),
            "oos_samples": int(len(y_oos)),
        },
        oos_frame=oos_frame,
        feature_importance=importances.head(15).reset_index(drop=True),
        shap_contributions=shap_df,
        forecast_path=forecast_path,
        signal_label=signal_label,
    )


def scan_ml_candidates(
    symbols: List[str],
    ohlcv_map: Dict[str, pd.DataFrame],
    benchmark_df: Optional[pd.DataFrame] = None,
    vix_df: Optional[pd.DataFrame] = None,
    horizon: int = 10,
) -> pd.DataFrame:
    """Run fast walk-forward ML forecasts across a list of candidate symbols."""
    rows: List[Dict[str, Any]] = []
    for sym in symbols:
        df = ohlcv_map.get(sym)
        if df is None or len(df) < 260:
            continue
        try:
            res = train_and_predict(
                symbol=sym,
                ohlcv_df=df,
                benchmark_df=benchmark_df,
                vix_df=vix_df,
                horizon=horizon,
                n_splits=3,
                fast_mode=True,
            )
            rows.append(
                {
                    "Symbol": sym,
                    "Current Price": res.current_price,
                    f"ML {horizon}D Target": res.predicted_price,
                    f"ML {horizon}D Return %": res.predicted_return_pct,
                    "Prob Up %": res.prob_up_pct,
                    "OOS Dir Acc %": res.oos_metrics["dir_acc_pct"],
                    "OOS IC": res.oos_metrics["ic"],
                    "80% Range": f"₹{res.lower_80_price:,.0f} – ₹{res.upper_80_price:,.0f}",
                    "ML Signal": res.signal_label,
                }
            )
        except Exception:
            continue

    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows).sort_values(f"ML {horizon}D Return %", ascending=False).reset_index(drop=True)
