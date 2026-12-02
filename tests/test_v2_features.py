"""Tests for V2 features: multi-universe, news catalysts, AI analyst, panel ML, and paper journal."""

from src.analysis.ai_analyst import generate_ai_stock_analysis
from src.analysis.indicators import compute_indicators, compute_volume_profile_poc
from src.analysis.news_sentiment import analyze_stock_news, score_headline
from src.analysis.scoring import build_beginner_verdict, scan_universe, score_single_stock
from src.analysis.trade_plan import build_trade_plan, check_portfolio_correlation
from src.data.journal import close_paper_trade, compute_paper_portfolio_summary, open_paper_trade
from src.data.synthetic import generate_synthetic_universe_data
from src.data.universe import load_universe
from src.ml.backtester import run_single_stock_backtest
from src.ml.panel_model import train_panel_ranker


def test_multi_universe_and_indicators_v2():
    uni50, src50 = load_universe("Nifty 50 (Blue-Chip Leaders)", allow_network=False)
    assert len(uni50) == 50

    ohlcv_map, benchmarks, fund_map = generate_synthetic_universe_data(uni50.head(12), periods=320)
    sym = uni50.iloc[0]["symbol"]
    ind = compute_indicators(ohlcv_map[sym], benchmark_df=benchmarks["NIFTY_50"])
    assert {"Weekly_Trend", "Weekly_RSI", "Avg_Turnover_Cr", "AVWAP_52W_Low"}.issubset(ind.columns)
    poc = compute_volume_profile_poc(ind)
    assert poc is not None and poc > 0


def test_news_sentiment_and_ai_analyst():
    pos = score_headline("Company bags order win worth Rs 2,500 crore and profit surges 30%", age_days=0.5)
    assert pos["sentiment_val"] > 0.3
    assert "ORDER WIN" in pos["catalysts"]

    neg = score_headline("SEBI probe and regulatory penalty hit stock after earnings miss", age_days=0.2)
    assert neg["sentiment_val"] < -0.3
    assert "REGULATORY RISK" in neg["catalysts"]

    summary = analyze_stock_news(
        [
            {"title": "Bags order win for power grid project", "publisher": "ET", "age_days": 0.5},
            {"title": "Analyst upgrade with target hike", "publisher": "Mint", "age_days": 1.0},
        ]
    )
    assert summary["news_score"] > 60.0
    assert summary["sentiment_label"] in {"BULLISH CATALYST", "POSITIVE"}

    uni, _ = load_universe("Nifty 50 (Blue-Chip Leaders)", allow_network=False)
    ohlcv_map, benchmarks, fund_map = generate_synthetic_universe_data(uni.head(3), periods=300)
    sym = uni.iloc[0]["symbol"]
    detail = score_single_stock(
        sym,
        ohlcv_map[sym],
        benchmark_df=benchmarks["NIFTY_50"],
        fundamental=fund_map[sym],
        news_info=summary,
    )
    assert detail is not None
    bullets = build_beginner_verdict(detail)
    assert len(bullets) == 3

    plan = build_trade_plan(detail["_ind_df"])
    text, used = generate_ai_stock_analysis(
        backend="Built-in Quant & News Synthesizer (Free)",
        detail=detail,
        trade_plan=plan,
        news_summary=summary,
        beginner_mode=True,
        user_question="Is this safe?",
    )
    assert sym in text and "Built-in" in used


def test_panel_ml_ranker_and_realistic_backtest():
    uni, _ = load_universe("Nifty 50 (Blue-Chip Leaders)", allow_network=False)
    sub = uni.head(14)
    ohlcv_map, benchmarks, fund_map = generate_synthetic_universe_data(sub, periods=420)

    panel_res = train_panel_ranker(
        ohlcv_map=ohlcv_map,
        benchmark_df=benchmarks["NIFTY_50"],
        vix_df=benchmarks["INDIA_VIX"],
        horizon=5,
        max_stocks=14,
        stride=4,
    )
    assert len(panel_res.rankings) == 14
    assert "2R Target Hit Prob %" in panel_res.rankings.columns
    assert 0.0 <= panel_res.oos_dir_acc_pct <= 100.0

    sym = sub.iloc[0]["symbol"]
    bt = run_single_stock_backtest(
        symbol=sym,
        ohlcv_df=ohlcv_map[sym],
        benchmark_df=benchmarks["NIFTY_50"],
        strategy="Multi-Technique Quant",
        atr_stop_mult=1.5,
        exec_at_next_open=True,
    )
    assert not bt.equity_curve.empty


def test_paper_journal_and_correlation(tmp_path, monkeypatch):
    import src.data.journal as j_mod

    monkeypatch.setattr(j_mod, "JOURNAL_FILE", tmp_path / "journal.json")
    uni, _ = load_universe("Nifty 50 (Blue-Chip Leaders)", allow_network=False)
    ohlcv_map, _, _ = generate_synthetic_universe_data(uni.head(4), periods=120)
    sym = uni.iloc[0]["symbol"]
    px = float(ohlcv_map[sym]["Close"].iloc[-1])

    tr = open_paper_trade(sym, entry_price=px, shares=10, stop_loss=px * 0.95, target_1=px * 1.1)
    summary = compute_paper_portfolio_summary(ohlcv_map)
    assert len(summary["open_df"]) == 1

    closed = close_paper_trade(tr["id"], exit_price=px * 1.05)
    assert closed is not None and closed["status"] == "CLOSED"

    corr = check_portfolio_correlation(sym, [uni.iloc[1]["symbol"]], ohlcv_map)
    assert "max_corr" in corr


def test_gemini_routing_and_key_sanitization(monkeypatch):
    import src.analysis.ai_analyst as ai_mod

    captured = []

    class _FakeResp:
        def __init__(self, status_code, payload, reason="OK"):
            self.status_code = status_code
            self._payload = payload
            self.ok = status_code < 400
            self.reason = reason

        def json(self):
            return self._payload

    def _fake_get(url, headers=None, timeout=10):
        # Simulate AI Studio listing active models for AIza/AQ AI Studio keys,
        # and 403 for Vertex-only AQ key.
        if headers and headers.get("x-goog-api-key") == "AQ.VERTEX_ONLY":
            return _FakeResp(403, {}, "Forbidden")
        return _FakeResp(
            200,
            {
                "models": [
                    {"name": "models/gemini-3.5-flash-lite", "supportedGenerationMethods": ["generateContent"]},
                    {"name": "models/text-embedding-004", "supportedGenerationMethods": ["embedContent"]},
                ]
            },
        )

    def _fake_post(url, headers=None, json=None, timeout=25):
        captured.append((url, headers))
        return _FakeResp(200, {"candidates": [{"content": {"parts": [{"text": "Bullish setup"}]}}]})

    monkeypatch.setattr(ai_mod.requests, "get", _fake_get)
    monkeypatch.setattr(ai_mod.requests, "post", _fake_post)

    # 1. AQ. Google AI Studio key -> discovers gemini-3.5-flash-lite on generativelanguage
    txt1, used1 = generate_ai_stock_analysis(
        backend="Google Gemini (Free Tier API)",
        detail={"Symbol": "RELIANCE", "Price": 1400.0},
        trade_plan={"entry_zone": "1390-1405", "stop_loss": 1350.0, "target_1": 1500.0},
        news_summary={"sentiment_label": "NEUTRAL", "catalysts": [], "scored_items": []},
        api_key="AQ.AISTUDIO_NEW_KEY",
    )
    assert txt1 == "Bullish setup"
    assert used1 == "Gemini Free (gemini-3.5-flash-lite)"
    assert "generativelanguage.googleapis.com" in captured[0][0]
    assert "key=" not in captured[0][0]
    assert captured[0][1]["x-goog-api-key"] == "AQ.AISTUDIO_NEW_KEY"

    # 2. AQ. Vertex-only key (403 on /v1beta/models) -> routes to Vertex Express
    captured.clear()
    txt2, used2 = generate_ai_stock_analysis(
        backend="Google Gemini (Free Tier API)",
        detail={"Symbol": "TCS", "Price": 4000.0},
        trade_plan={"entry_zone": "3980-4010", "stop_loss": 3900.0, "target_1": 4200.0},
        news_summary={"sentiment_label": "NEUTRAL", "catalysts": [], "scored_items": []},
        api_key="AQ.VERTEX_ONLY",
    )
    assert txt2 == "Bullish setup"
    assert "Vertex Express" in used2
    assert "aiplatform.googleapis.com" in captured[0][0]
    assert captured[0][1]["x-goog-api-key"] == "AQ.VERTEX_ONLY"
