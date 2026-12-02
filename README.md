# NSE Quant, News & ML Stock Analyser

An interactive Indian equity analysis, multi-technique stock selection, live news catalyst, free AI research, and ML forecasting platform built with **Python** and **Streamlit**.

## Key Features
- **Multi-Universe NSE Support**: Switch cleanly between **Nifty 50**, **Nifty 200**, **Nifty 500**, **Nifty Midcap 150**, **Nifty Smallcap 250**, **Nifty Total Market 750**, or add custom `.NS` tickers—backed by incremental Parquet caching.
- **News & Catalyst Stock Selection**: Aggregates live Yahoo Finance & Google News India RSS headlines, detects Indian catalysts (`ORDER WIN`, `EARNINGS BEAT`, `ANALYST UPGRADE`, `REGULATORY RISK`), and scores them in Pillar 6.
- **Free AI Stock Analyst**: Auto-detects **Local Ollama** (free/private), supports free-tier cloud APIs (**Google Gemini Flash**, **Groq**, **OpenRouter `:free`**), and includes a built-in zero-cost **Quant & News Synthesizer** fallback.
- **Beginner Guided Mode & Risk Guardrails**: Plain-English *"Why This Stock?"* verdicts, Red-Flag warnings (*Extended/Chase Risk, Falling Knife, Low Liquidity, Earnings <=5D*), Interactive Glossary, and a built-in **Paper Trading Journal**.
- **Robust 6-Pillar Scoring & MTF Confluence**: Weekly + Daily Multi-Timeframe alignment, Anchored VWAP, Volume Profile POC, NSE Delivery % integration, and Sector-Relative Fundamental scoring.
- **Single-Stock & Cross-Sectional Panel ML**: 4-model walk-forward ensemble (`LightGBM`, `XGBoost`, `Random Forest`, `Ridge`) with **Isotonic/Sigmoid Probability Calibration**, **Per-Prediction TreeSHAP Waterfall** attribution, a **GMM Market Regime Engine** (`LOW-VOL BULL` / `HIGH-VOL CHOP` / `BEAR STRESS`), and a unified **Cross-Sectional Panel LightGBM Ranker**.
- **Decoupled FastAPI Backend, SQLite Store, IST Scheduler & Alerts**: REST API (`src/api/server.py`) with built-in pre/post-market IST scheduler, multi-channel **Telegram / Webhook / Email** alert engine (`src/alerts/notifier.py`), **Docker / Docker Compose**, and **GitHub Actions CI**.

## Quick Start
```powershell
cd C:\Users\User\.gemini\antigravity\scratch\nifty200_analyser
.\.venv\Scripts\streamlit.exe run app.py
```

## Run Decoupled FastAPI + IST Scheduler
```powershell
.\.venv\Scripts\uvicorn.exe src.api.server:app --host 0.0.0.0 --port 8000
```

## Docker Compose (UI + API + Scheduler)
```bash
docker compose up --build
```

## Automated Daily Scan CLI
```powershell
.\.venv\Scripts\python.exe scripts\daily_scan.py --universe "Nifty 500 (Broad Market - Recommended)" --with-news --top 15
```

## Run Tests
```powershell
.\.venv\Scripts\pytest.exe -v
```
