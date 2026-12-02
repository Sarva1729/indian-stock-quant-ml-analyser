"""Indian financial news sentiment scoring and catalyst detection."""

from __future__ import annotations

import math
import re
import time
from typing import Any, Dict, List, Tuple

_BULLISH_LEXICON: Dict[str, float] = {
    "order win": 2.4,
    "bags order": 2.4,
    "wins contract": 2.2,
    "contract win": 2.2,
    "earnings beat": 2.2,
    "profit jumps": 2.0,
    "profit surges": 2.1,
    "net profit rises": 1.8,
    "revenue rises": 1.5,
    "margin expansion": 1.8,
    "upgrade": 1.9,
    "upgraded": 1.9,
    "target hike": 1.8,
    "buy rating": 1.7,
    "outperform": 1.6,
    "buyback": 2.0,
    "bonus issue": 1.6,
    "dividend": 1.1,
    "acquisition": 1.3,
    "partnership": 1.4,
    "joint venture": 1.4,
    "approval": 1.5,
    "usfda approval": 2.3,
    "record high": 1.5,
    "52-week high": 1.4,
    "breakout": 1.3,
    "expansion": 1.3,
    "strong demand": 1.5,
    "bullish": 1.4,
    "surge": 1.4,
    "surges": 1.4,
    "rally": 1.3,
    "rallies": 1.3,
    "soars": 1.5,
    "gains": 1.0,
    "outperforms": 1.4,
    "rebound": 1.1,
    "fii buy": 1.6,
}

_BEARISH_LEXICON: Dict[str, float] = {
    "sebi probe": -2.5,
    "sebi notice": -2.3,
    "regulatory probe": -2.3,
    "penalty": -1.8,
    "fine": -1.4,
    "fraud": -2.8,
    "default": -2.6,
    "downgrade": -2.0,
    "downgraded": -2.0,
    "sell rating": -1.8,
    "target cut": -1.8,
    "earnings miss": -2.2,
    "profit falls": -1.9,
    "profit plunges": -2.2,
    "profit drops": -1.9,
    "net loss": -2.2,
    "margin pressure": -1.6,
    "weak guidance": -1.9,
    "resignation": -1.7,
    "promoter pledge": -2.0,
    "stake sale": -1.4,
    "block deal discount": -1.3,
    "slump": -1.5,
    "slumps": -1.5,
    "plunges": -1.7,
    "crashes": -1.9,
    "tumbles": -1.6,
    "falls": -1.0,
    "drops": -1.0,
    "bearish": -1.4,
    "probe": -1.5,
    "lawsuit": -1.5,
    "recall": -1.6,
    "headwinds": -1.2,
    "warning": -1.5,
}

_CATALYST_PATTERNS: List[Tuple[str, str, bool]] = [
    (r"(order\s+win|bags?\s+order|contract|awarded\s+project)", "ORDER WIN", True),
    (r"(earnings\s+beat|profit\s+(jumps|surges|soars)|q[1-4]\s+results.*beat)", "EARNINGS BEAT", True),
    (r"(upgrade|target\s+hike|buy\s+rating|outperform)", "ANALYST UPGRADE", True),
    (r"(buyback|bonus|interim\s+dividend|special\s+dividend)", "CAPITAL RETURN", True),
    (r"(usfda|approval|clearance|expansion|joint\s+venture|partnership)", "EXPANSION / APPROVAL", True),
    (r"(sebi|penalty|probe|investigation|gst\s+demand|notice)", "REGULATORY RISK", False),
    (r"(downgrade|target\s+cut|sell\s+rating)", "DOWNGRADE", False),
    (r"(profit\s+(falls|drops|plunges)|earnings\s+miss|net\s+loss|weak\s+guidance)", "EARNINGS WEAKNESS", False),
    (r"(pledge|resignation|fraud|default)", "GOVERNANCE ALERT", False),
]


def score_headline(title: str, age_days: float = 0.0) -> Dict[str, Any]:
    """Compute lexicon sentiment (-1..+1), recency weight, and catalyst tags for one headline."""
    low = title.lower()
    raw_score = 0.0
    negated = bool(re.search(r"\b(not|no|never|despite|unlikely)\b", low))

    for phrase, weight in _BULLISH_LEXICON.items():
        if phrase in low:
            raw_score += (-0.5 * weight) if negated else weight

    for phrase, weight in _BEARISH_LEXICON.items():
        if phrase in low:
            raw_score += (-0.4 * weight) if negated else weight

    # Squash into [-1, 1]
    norm = math.tanh(raw_score / 2.5)
    recency_w = math.exp(-max(age_days, 0.0) / 3.5)

    catalysts: List[str] = []
    for pat, label, _ in _CATALYST_PATTERNS:
        if re.search(pat, low):
            catalysts.append(label)

    return {
        "sentiment_val": round(norm, 3),
        "recency_weight": round(recency_w, 3),
        "catalysts": catalysts,
        "sentiment_label": "POSITIVE" if norm >= 0.15 else ("NEGATIVE" if norm <= -0.15 else "NEUTRAL"),
    }


def analyze_stock_news(news_items: List[Dict[str, Any]], now_ts: Optional[float] = None) -> Dict[str, Any]:
    """Aggregate recent headlines into a 0-100 News & Catalyst Pillar Score."""
    if not news_items:
        return {
            "news_score": 50.0,
            "sentiment_label": "NO RECENT NEWS",
            "article_count": 0,
            "catalysts": [],
            "scored_items": [],
        }

    now = now_ts or time.time()
    weighted_sum = 0.0
    weight_total = 0.0
    all_catalysts: List[str] = []
    scored_items: List[Dict[str, Any]] = []

    for item in news_items:
        pub_ts = float(item.get("published_ts") or now)
        age_days = max(0.0, (now - pub_ts) / 86400.0)
        res = score_headline(str(item.get("title", "")), age_days=age_days)
        w = res["recency_weight"]
        weighted_sum += res["sentiment_val"] * w
        weight_total += w
        for c in res["catalysts"]:
            if c not in all_catalysts:
                all_catalysts.append(c)

        enriched = dict(item)
        enriched.update(res)
        enriched["age_days"] = round(age_days, 1)
        scored_items.append(enriched)

    avg_sent = weighted_sum / max(weight_total, 1e-6)
    # Volume/coverage boost when fresh positive news exists
    fresh_count = sum(1 for it in scored_items if it["age_days"] <= 2.5)
    coverage_bonus = min(8.0, fresh_count * 2.0) * (1.0 if avg_sent > 0.1 else (-1.0 if avg_sent < -0.1 else 0.0))

    news_score = max(0.0, min(100.0, 50.0 + avg_sent * 42.0 + coverage_bonus))

    if news_score >= 64.0:
        label = "BULLISH CATALYST"
    elif news_score >= 55.0:
        label = "POSITIVE"
    elif news_score <= 36.0:
        label = "BEARISH RISK"
    elif news_score <= 45.0:
        label = "NEGATIVE"
    else:
        label = "NEUTRAL"

    return {
        "news_score": round(news_score, 1),
        "sentiment_label": label,
        "article_count": len(scored_items),
        "catalysts": all_catalysts,
        "scored_items": scored_items,
    }
