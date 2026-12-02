"""Central configuration and constants for the Indian Stock Quant, News & ML Analyser."""

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
CACHE_DIR = DATA_DIR / "cache"
OHLCV_CACHE_DIR = CACHE_DIR / "ohlcv"
FUNDAMENTALS_CACHE_FILE = CACHE_DIR / "fundamentals.json"
NEWS_CACHE_FILE = CACHE_DIR / "news_cache.json"
NSE_META_CACHE_FILE = CACHE_DIR / "nse_microstructure.json"
PANEL_MODEL_CACHE_FILE = CACHE_DIR / "panel_ml_model.joblib"
WATCHLIST_FILE = DATA_DIR / "watchlist.json"
JOURNAL_FILE = DATA_DIR / "paper_journal.json"
PREDICTION_LOG_FILE = DATA_DIR / "prediction_audit.json"
SQLITE_DB_FILE = DATA_DIR / "analyser.db"
CUSTOM_TICKERS_FILE = DATA_DIR / "custom_tickers.json"
BUNDLED_NIFTY200_FILE = Path(__file__).resolve().parent / "data" / "nifty200_constituents.csv"
BUNDLED_NIFTY500_FILE = Path(__file__).resolve().parent / "data" / "nifty500_constituents.csv"

for _d in (DATA_DIR, CACHE_DIR, OHLCV_CACHE_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# Benchmarks in Yahoo Finance format
BENCHMARK_TICKERS = {
    "NIFTY_50": "^NSEI",
    "NIFTY_200": "^CNX200",
    "NIFTY_500": "^CRSLDX",
    "INDIA_VIX": "^INDIAVIX",
}

# Supported NSE Index Universes
UNIVERSES = {
    "Nifty 50 (Blue-Chip Leaders)": {
        "key": "nifty50",
        "url": "https://www.niftyindices.com/IndexConstituent/ind_nifty50list.csv",
        "cache_file": CACHE_DIR / "nifty50_live.csv",
        "fallback": BUNDLED_NIFTY200_FILE,
        "desc": "Top 50 ultra-liquid Indian large-cap leaders (best for beginners & low-risk swings).",
    },
    "Nifty 200 (Large + Top Midcap)": {
        "key": "nifty200",
        "url": "https://www.niftyindices.com/IndexConstituent/ind_nifty200list.csv",
        "cache_file": CACHE_DIR / "nifty200_live.csv",
        "fallback": BUNDLED_NIFTY200_FILE,
        "desc": "200 flagship large-cap and liquid mid-cap NSE stocks.",
    },
    "Nifty 500 (Broad Market - Recommended)": {
        "key": "nifty500",
        "url": "https://www.niftyindices.com/IndexConstituent/ind_nifty500list.csv",
        "cache_file": CACHE_DIR / "nifty500_live.csv",
        "fallback": BUNDLED_NIFTY500_FILE,
        "desc": "500 stocks covering >94% of NSE market cap across Large, Mid & Small caps.",
    },
    "Nifty Midcap 150": {
        "key": "midcap150",
        "url": "https://www.niftyindices.com/IndexConstituent/ind_niftymidcap150list.csv",
        "cache_file": CACHE_DIR / "niftymidcap150_live.csv",
        "fallback": BUNDLED_NIFTY500_FILE,
        "desc": "150 high-growth institutional mid-cap stocks.",
    },
    "Nifty Smallcap 250": {
        "key": "smallcap250",
        "url": "https://www.niftyindices.com/IndexConstituent/ind_niftysmallcap250list.csv",
        "cache_file": CACHE_DIR / "niftysmallcap250_live.csv",
        "fallback": BUNDLED_NIFTY500_FILE,
        "desc": "250 emerging small-cap stocks (use liquidity filters carefully).",
    },
    "Nifty Total Market (750)": {
        "key": "total750",
        "url": "https://www.niftyindices.com/IndexConstituent/ind_niftytotalmarket_list.csv",
        "cache_file": CACHE_DIR / "niftytotal750_live.csv",
        "fallback": BUNDLED_NIFTY500_FILE,
        "desc": "Comprehensive 750-stock NSE investable universe.",
    },
}

DEFAULT_UNIVERSE_NAME = "Nifty 200 (Large + Top Midcap)"

# Cache TTLs (seconds)
OHLCV_TTL_SECONDS = 4 * 3600           # 4 hours
FUNDAMENTALS_TTL_SECONDS = 24 * 3600   # 24 hours
UNIVERSE_TTL_SECONDS = 7 * 24 * 3600   # 7 days
NEWS_TTL_SECONDS = 2 * 3600            # 2 hours
NSE_META_TTL_SECONDS = 4 * 3600        # 4 hours

# Default historical lookback
DEFAULT_HISTORY_PERIOD = "3y"

# Strategy Presets across 6 orthogonal pillars (weights normalized automatically)
STRATEGY_PRESETS = {
    "Balanced Quant (All-Rounder)": {
        "description": "Balanced blend of trend, momentum, timing, volume/delivery, fundamentals, patterns & news.",
        "beginner_friendly": True,
        "weights": {
            "trend_momentum": 0.26,
            "mean_reversion": 0.14,
            "volume_flow": 0.18,
            "fundamentals": 0.18,
            "patterns": 0.12,
            "news_catalyst": 0.12,
        },
    },
    "Safe Blue-Chip Compounders (Beginner)": {
        "description": "Low-volatility quality stocks with strong ROE, steady uptrends, and positive sentiment.",
        "beginner_friendly": True,
        "weights": {
            "trend_momentum": 0.25,
            "mean_reversion": 0.15,
            "volume_flow": 0.15,
            "fundamentals": 0.30,
            "patterns": 0.05,
            "news_catalyst": 0.10,
        },
    },
    "News Catalyst Breakout": {
        "description": "Targets stocks with positive breaking news/order wins confirmed by RVOL and uptrend.",
        "beginner_friendly": True,
        "weights": {
            "trend_momentum": 0.25,
            "mean_reversion": 0.05,
            "volume_flow": 0.25,
            "fundamentals": 0.05,
            "patterns": 0.15,
            "news_catalyst": 0.25,
        },
    },
    "Momentum Breakout": {
        "description": "Targets strong uptrends with high relative strength vs Nifty 50 and volume expansion.",
        "beginner_friendly": False,
        "weights": {
            "trend_momentum": 0.42,
            "mean_reversion": 0.05,
            "volume_flow": 0.23,
            "fundamentals": 0.05,
            "patterns": 0.17,
            "news_catalyst": 0.08,
        },
    },
    "Swing Pullback in Uptrend": {
        "description": "Finds primary uptrend stocks pulling back to oversold support zones (RSI/BB/EMA21).",
        "beginner_friendly": True,
        "weights": {
            "trend_momentum": 0.24,
            "mean_reversion": 0.36,
            "volume_flow": 0.14,
            "fundamentals": 0.06,
            "patterns": 0.12,
            "news_catalyst": 0.08,
        },
    },
    "Volatility Squeeze": {
        "description": "Focuses on BB-inside-KC volatility compression with positive Chaikin money flow.",
        "beginner_friendly": False,
        "weights": {
            "trend_momentum": 0.18,
            "mean_reversion": 0.24,
            "volume_flow": 0.28,
            "fundamentals": 0.05,
            "patterns": 0.18,
            "news_catalyst": 0.07,
        },
    },
    "GARP (Quality + Trend)": {
        "description": "Combines sector-relative valuation, ROE, and growth with constructive technicals.",
        "beginner_friendly": True,
        "weights": {
            "trend_momentum": 0.22,
            "mean_reversion": 0.10,
            "volume_flow": 0.13,
            "fundamentals": 0.37,
            "patterns": 0.08,
            "news_catalyst": 0.10,
        },
    },
}

# Indian Equity Delivery & Swing Cost Defaults
DEFAULT_TRANSACTION_COST_BPS = 15.0  # 0.15% one-way all-in approximation
NSE_DELIVERY_STATUTORY_BPS = {
    "stt_bps": 10.0,         # 0.10% STT on delivery buy & sell
    "exchange_bps": 0.325,   # NSE txn charge
    "sebi_bps": 0.01,        # SEBI turnover charge
    "stamp_buy_bps": 1.5,    # 0.015% stamp duty on buy
    "slippage_bps": 5.0,     # realistic execution slippage
}
