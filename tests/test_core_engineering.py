"""Tests for core engineering & quant upgrades: SQLite store, GMM regime, TreeSHAP, Quant backtester, Alerts & FastAPI."""

from fastapi.testclient import TestClient

from src.alerts.notifier import evaluate_and_dispatch_alerts
from src.analysis.scoring import scan_universe
from src.api.scheduler import ISTBackgroundScheduler
from src.api.server import app as api_app
from src.data.journal import open_paper_trade
from src.data.store import (
    has_alert_today,
    init_db,
    list_alerts,
    list_job_runs,
    list_predictions,
    record_alert,
    record_job_run,
    upsert_prediction,
)
from src.data.synthetic import generate_synthetic_universe_data
from src.data.universe import load_universe
from src.ml.backtester import compute_nse_statutory_bps, run_quant_score_portfolio_backtest
from src.ml.panel_model import train_panel_ranker
from src.ml.predictor import train_and_predict
from src.ml.regime import detect_market_regime


def test_sqlite_store_roundtrip(tmp_path):
    db_file = tmp_path / "test_analyser.db"
    init_db(db_file)

    upsert_prediction("RELIANCE", 10, 1400.0, 1460.0, 62.5, db_path=db_file)
    preds = list_predictions(db_path=db_file)
    assert len(preds) == 1
    assert preds[0]["symbol"] == "RELIANCE"

    assert not has_alert_today("RELIANCE", "QUANT_BREAKOUT", db_path=db_file)
    record_alert("RELIANCE", "QUANT_BREAKOUT", "Breakout detected", db_path=db_file)
    assert has_alert_today("RELIANCE", "QUANT_BREAKOUT", db_path=db_file)
    assert len(list_alerts(db_path=db_file)) == 1

    record_job_run("pre_market_refresh", "SUCCESS", "200 stocks updated", db_path=db_file)
    jobs = list_job_runs(db_path=db_file)
    assert len(jobs) == 1 and jobs[0]["status"] == "SUCCESS"


def test_gmm_market_regime_and_treeshap():
    uni, _ = load_universe("Nifty 50 (Blue-Chip Leaders)", allow_network=False)
    sub = uni.head(10)
    ohlcv_map, benchmarks, _ = generate_synthetic_universe_data(sub, periods=420)

    regime = detect_market_regime(benchmarks["NIFTY_50"], benchmarks["INDIA_VIX"])
    assert regime.current_regime in {"LOW-VOL BULL", "HIGH-VOL CHOP", "BEAR STRESS"}
    assert abs(sum(regime.regime_probs.values()) - 100.0) <= 0.5
    assert regime.position_size_mult in {1.0, 0.65, 0.40}
    assert not regime.history_df.empty

    sym = sub.iloc[0]["symbol"]
    ml_res = train_and_predict(
        sym,
        ohlcv_map[sym],
        benchmark_df=benchmarks["NIFTY_50"],
        vix_df=benchmarks["INDIA_VIX"],
        horizon=10,
    )
    assert not ml_res.shap_contributions.empty
    assert {"Feature", "SHAP Impact %", "Direction"}.issubset(ml_res.shap_contributions.columns)

    panel_res = train_panel_ranker(
        ohlcv_map,
        benchmark_df=benchmarks["NIFTY_50"],
        vix_df=benchmarks["INDIA_VIX"],
        horizon=5,
        max_stocks=10,
        stride=5,
    )
    assert "Top SHAP Driver" in panel_res.rankings.columns


def test_statutory_costs_and_quant_portfolio_backtest():
    deliv_bps = compute_nse_statutory_bps("delivery")
    intra_bps = compute_nse_statutory_bps("intraday")
    assert deliv_bps > intra_bps > 0

    uni, _ = load_universe("Nifty 50 (Blue-Chip Leaders)", allow_network=False)
    sub = uni.head(14)
    ohlcv_map, benchmarks, _ = generate_synthetic_universe_data(sub, periods=450)
    # Trim one stock to simulate a newer IPO (tests survivorship/active-history guard)
    first_sym = sub.iloc[0]["symbol"]
    ohlcv_map[first_sym] = ohlcv_map[first_sym].tail(230)

    bt = run_quant_score_portfolio_backtest(
        ohlcv_map=ohlcv_map,
        benchmark_df=benchmarks["NIFTY_50"],
        top_k=5,
        rebalance_days=21,
        min_turnover_cr=0.0,
    )
    assert not bt.equity_curve.empty
    assert bt.metrics["statutory_cost_bps"] == deliv_bps


def test_alert_engine_and_fastapi_endpoints(tmp_path, monkeypatch):
    import src.data.journal as j_mod
    import src.data.store as store_mod

    db_file = tmp_path / "api_test.db"
    monkeypatch.setattr(store_mod, "SQLITE_DB_FILE", db_file)
    monkeypatch.setattr(j_mod, "JOURNAL_FILE", tmp_path / "journal.json")
    monkeypatch.setenv("NIFTY_ANALYSER_DEMO", "1")
    monkeypatch.setenv("ENABLE_IST_SCHEDULER", "0")

    uni, _ = load_universe("Nifty 50 (Blue-Chip Leaders)", allow_network=False)
    sub = uni.head(10)
    ohlcv_map, benchmarks, fund_map = generate_synthetic_universe_data(sub, periods=300)
    sym = sub.iloc[0]["symbol"]
    curr_px = float(ohlcv_map[sym]["Close"].iloc[-1])

    # Open paper trade whose stop-loss is already breached so alert fires deterministically
    open_paper_trade(sym, entry_price=curr_px * 1.1, shares=5, stop_loss=curr_px * 1.05, target_1=curr_px * 1.2)
    board = scan_universe(sub, ohlcv_map, benchmark_df=benchmarks["NIFTY_50"], fundamentals_map=fund_map)

    alerts = evaluate_and_dispatch_alerts(board, ohlcv_map, dispatch_external=False)
    assert any(a["alert_type"] == "PAPER_STOP_HIT" and a["symbol"] == sym for a in alerts)
    # Deduplicated on repeat same-day call
    alerts_repeat = evaluate_and_dispatch_alerts(board, ohlcv_map, dispatch_external=False)
    assert not any(a["alert_type"] == "PAPER_STOP_HIT" and a["symbol"] == sym for a in alerts_repeat)

    sched = ISTBackgroundScheduler()
    sched.register_daily_ist_job("unit_job", "09:05", lambda: "ok")
    assert sched.run_job_now("unit_job") == "ok"

    with TestClient(api_app) as client:
        assert client.get("/health").status_code == 200
        reg = client.get("/regime")
        assert reg.status_code == 200
        assert "current_regime" in reg.json()

        scr = client.get("/screener?limit=5")
        assert scr.status_code == 200
        assert len(scr.json()["results"]) == 5

        st_resp = client.get("/stock/RELIANCE")
        assert st_resp.status_code == 200
        assert "trade_plan" in st_resp.json()

        ml_resp = client.get("/ml/predict/RELIANCE?horizon=5")
        assert ml_resp.status_code == 200
        assert "shap_contributions" in ml_resp.json()

        al_resp = client.post("/alerts/evaluate")
        assert al_resp.status_code == 200
