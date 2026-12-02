"""Gaussian Mixture / HMM-style Market Regime Detection on Nifty 50 and India VIX."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional

import numpy as np
import pandas as pd
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler


@dataclass
class MarketRegimeResult:
    current_regime: str
    regime_probs: Dict[str, float]
    position_size_mult: float
    risk_mode: str
    summary: str
    history_df: pd.DataFrame


def detect_market_regime(
    nifty_df: Optional[pd.DataFrame],
    vix_df: Optional[pd.DataFrame] = None,
) -> MarketRegimeResult:
    """Classify current Indian market regime into LOW-VOL BULL, HIGH-VOL CHOP, or BEAR STRESS."""
    if nifty_df is None or len(nifty_df) < 80:
        return MarketRegimeResult(
            current_regime="NEUTRAL",
            regime_probs={"LOW-VOL BULL": 33.3, "HIGH-VOL CHOP": 33.3, "BEAR STRESS": 33.3},
            position_size_mult=0.75,
            risk_mode="Standard",
            summary="Insufficient benchmark history for regime clustering.",
            history_df=pd.DataFrame(),
        )

    close = nifty_df["Close"].astype(float)
    log_ret = np.log(close / close.shift(1))
    ret_21 = log_ret.rolling(21).sum() * 100.0
    rv_21 = log_ret.rolling(21).std() * np.sqrt(252.0) * 100.0
    ema20 = close.ewm(span=20, adjust=False).mean()
    ema50 = close.ewm(span=50, adjust=False).mean()
    trend_spread = ((ema20 / ema50.replace(0, np.nan)) - 1.0) * 100.0

    feat = pd.DataFrame(
        {
            "ret_21": ret_21,
            "rv_21": rv_21,
            "trend_spread": trend_spread,
        },
        index=nifty_df.index,
    )

    if vix_df is not None and not vix_df.empty:
        vix_c = vix_df["Close"].astype(float).reindex(nifty_df.index).ffill()
        feat["vix"] = vix_c
    else:
        feat["vix"] = feat["rv_21"]

    feat = feat.dropna()
    if len(feat) < 60:
        return MarketRegimeResult(
            current_regime="NEUTRAL",
            regime_probs={"LOW-VOL BULL": 33.3, "HIGH-VOL CHOP": 33.3, "BEAR STRESS": 33.3},
            position_size_mult=0.75,
            risk_mode="Standard",
            summary="Insufficient aligned observations for regime clustering.",
            history_df=pd.DataFrame(),
        )

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(feat.to_numpy(dtype=float))

    gmm = GaussianMixture(n_components=3, covariance_type="full", random_state=42, n_init=3)
    gmm.fit(X_scaled)
    probs = gmm.predict_proba(X_scaled)
    states = gmm.predict(X_scaled)

    # Order states economically by (mean ret_21 + trend_spread - 0.5 * rv_21)
    cluster_scores = {}
    for s in range(3):
        mask = states == s
        if mask.sum() == 0:
            cluster_scores[s] = 0.0
        else:
            sub = feat.iloc[mask]
            cluster_scores[s] = float(sub["ret_21"].mean() + sub["trend_spread"].mean() - 0.35 * sub["rv_21"].mean())

    ordered = sorted(cluster_scores.keys(), key=lambda k: cluster_scores[k])
    label_map = {
        ordered[0]: "BEAR STRESS",
        ordered[1]: "HIGH-VOL CHOP",
        ordered[2]: "LOW-VOL BULL",
    }

    last_probs = probs[-1]
    regime_probs = {label_map[s]: round(float(last_probs[s]) * 100.0, 1) for s in range(3)}
    current_regime = label_map[int(states[-1])]

    mult_map = {
        "LOW-VOL BULL": (1.0, "Risk-On (Full Size)"),
        "HIGH-VOL CHOP": (0.65, "Selective Swing (65% Size)"),
        "BEAR STRESS": (0.40, "Defensive (40% Size)"),
    }
    pos_mult, risk_mode = mult_map[current_regime]

    last_row = feat.iloc[-1]
    summary = (
        f"Regime={current_regime} ({regime_probs[current_regime]:.0f}% prob) | "
        f"Nifty 21D={last_row['ret_21']:+.1f}%, Vol={last_row['rv_21']:.1f}%, VIX={last_row['vix']:.1f}."
    )

    history_df = pd.DataFrame(
        {
            "Close": close.reindex(feat.index),
            "Regime": [label_map[int(s)] for s in states],
            "Prob_Bull": np.round(probs[:, ordered[2]] * 100.0, 1),
            "Prob_Chop": np.round(probs[:, ordered[1]] * 100.0, 1),
            "Prob_Bear": np.round(probs[:, ordered[0]] * 100.0, 1),
        },
        index=feat.index,
    )

    return MarketRegimeResult(
        current_regime=current_regime,
        regime_probs=regime_probs,
        position_size_mult=pos_mult,
        risk_mode=risk_mode,
        summary=summary,
        history_df=history_df,
    )
