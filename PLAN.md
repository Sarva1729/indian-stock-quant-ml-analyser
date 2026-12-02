# Nifty 200 Quant & ML Stock Analyser — Project Plan

## 1. Objective
Build an interactive, institutional-grade Indian equity analysis, multi-technique stock selection, and ML price prediction platform targeting **Nifty 200** stocks using **Python** and **Streamlit**.

## 2. Data Sources & Architecture
- **Universe (`src/data/universe.py`)**:
  - Primary: Live Nifty 200 constituent CSV/JSON from `niftyindices.com` / NSE India API with browser-like headers.
  - Fallback: Bundled curated Nifty 200 constituent table (`src/data/nifty200_constituents.csv`) with symbol, company name, and sector so the app works reliably even under NSE rate-limits or offline mode.
- **Market & Fundamental Data (`src/data/market_data.py`)**:
  - **Yahoo Finance (`yfinance`)**: `.NS` NSE symbols for multi-year adjusted OHLCV (`auto_adjust=True`), plus benchmarks (`^NSEI` Nifty 50, `^CNX200` Nifty 200, `^INDIAVIX` India VIX) and fundamental valuation/quality metrics.
  - **Disk Cache (`src/data/cache.py`)**: Parquet caching for OHLCV time series and JSON/SQLite caching for fundamentals & constituent metadata with configurable TTL and incremental/manual refresh.
  - **Offline/Test Synthetic Fallback (`src/data/synthetic.py`)**: Realistic correlated geometric Brownian motion + regime generator for deterministic unit tests and offline demo mode.

## 3. Multi-Technique Stock Selection Engine (`src/analysis/`)
Each stock is scored from 0–100 across 5 transparent pillars, combinable via strategy presets or custom weights:
1. **Trend & Momentum (`indicators.py`, `scoring.py`)**: EMA 9/21/50/200 stack, SuperTrend(10,3), ADX(14), 1M/3M/6M returns, Mansfield Relative Strength vs Nifty 50, 52W High proximity.
2. **Mean Reversion & Timing**: RSI(14), Bollinger Band %B & TTM Volatility Squeeze (BB inside Keltner Channels), MACD Histogram, Stochastic RSI, 20-DMA Z-Score.
3. **Volume & Institutional Flow**: Relative Volume (RVOL), OBV slope, Chaikin Money Flow (CMF-20), ATR% volatility & 6M Sharpe/Sortino.
4. **Fundamentals & Quality**: P/E, Forward P/E, P/B, ROE, Profit Margin, Debt/Equity (sector-aware), Revenue & Earnings Growth, Analyst Target Upside.
5. **Price Action & Patterns**: Pivot Support/Resistance levels, Golden/Death Cross, Volatility Squeeze Breakout, Pullback-to-EMA21, 52W Breakout, Candlestick patterns.

Plus an **ATR-based Trade Plan & Position Sizing Calculator** (`trade_plan.py`) computing Entry, Stop-Loss, Target 1/2, Risk:Reward, and exact share quantity.

## 4. Machine Learning Price Prediction & Backtesting (`src/ml/`)
- **Stationary Feature Engineering (`features.py`)**: Multi-horizon log returns, volatility ratios, normalized oscillators, EMA-ATR distances, volume z-scores, calendar effects, and Nifty 50 / India VIX market regime features.
- **Ensemble Predictor (`predictor.py`)**: LightGBM, XGBoost, Random Forest, and Ridge Regression trained with purged Walk-Forward TimeSeriesSplit. Outputs horizon forecast (`5D`, `10D`, `21D`), expected return %, direction probability, conformal prediction intervals, out-of-sample metrics (Directional Accuracy, IC, RMSE), and feature importance.
- **Vectorized Backtester (`backtester.py`)**: Evaluates strategy & ML signals with realistic Indian equity transaction costs (STT/brokerage/slippage), equity curve vs Nifty 50, drawdown, Sharpe, Win Rate, and Profit Factor.

## 5. Interactive Streamlit UI (`app.py`, `src/ui/`)
1. **Market Pulse**: Nifty 50 / Nifty 200 / India VIX cards, market breadth, sector rotation heatmap, top movers.
2. **Multi-Technique Screener**: Strategy presets, weight sliders, filters, signal badges, downloadable shortlist.
3. **Deep Stock Analyser**: Multi-pane Plotly candlestick chart with overlays, 5-pillar radar, fundamental scorecard, trade plan & position sizer.
4. **ML Predictor & Alpha Scanner**: Single-stock ensemble forecast fan chart + walk-forward metrics + batch Nifty 200 ML alpha ranking.
5. **Backtester**: Historical strategy simulation & equity curve vs benchmark.
6. **Watchlist & Data Manager**: Persistent watchlist, cache controls, live/demo mode.
