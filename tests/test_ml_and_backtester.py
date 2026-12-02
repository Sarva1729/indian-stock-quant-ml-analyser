"""Tests for ML feature matrix, walk-forward ensemble predictor, and backtester."""

from src.data.synthetic import generate_synthetic_universe_data
from src.data.universe import load_nifty200_universe
from src.ml.backtester import run_portfolio_rotation_backtest, run_single_stock_backtest
from src.ml.features import build_feature_matrix
from src.ml.predictor import scan_ml_candidates, train_and_predict


def test_feature_matrix_no_target_on_tail():
    uni, _ = load_nifty200_universe(allow_network=False)
    ohlcv_map, benchmarks, _ = generate_synthetic_universe_data(uni.head(2), periods=400)
    sym = uni.iloc[0]["symbol"]
    feat, target, names = build_feature_matrix(
        ohlcv_map[sym],
        benchmark_df=benchmarks["NIFTY_50"],
        vix_df=benchmarks["INDIA_VIX"],
        horizon=10,
    )
    assert len(feat) == 400
    assert len(names) >= 25
    # Last 10 rows must have NaN target so live inference never peeks into future
    assert target.iloc[-10:].isna().all()
    assert target.iloc[:-10].notna().all()


def test_ml_ensemble_walk_forward_prediction():
    uni, _ = load_nifty200_universe(allow_network=False)
    ohlcv_map, benchmarks, _ = generate_synthetic_universe_data(uni.head(3), periods=500)
    sym = uni.iloc[0]["symbol"]

    res = train_and_predict(
        symbol=sym,
        ohlcv_df=ohlcv_map[sym],
        benchmark_df=benchmarks["NIFTY_50"],
        vix_df=benchmarks["INDIA_VIX"],
        horizon=10,
    )
    assert res.symbol == sym
    assert res.horizon == 10
    assert 0.0 <= res.prob_up_pct <= 100.0
    assert res.lower_95_price <= res.lower_80_price <= res.upper_80_price <= res.upper_95_price
    assert set(res.model_predictions.keys()) == {"LightGBM", "XGBoost", "RandomForest", "Ridge"}
    assert 0.0 <= res.oos_metrics["dir_acc_pct"] <= 100.0
    assert len(res.forecast_path) == 11
    assert not res.feature_importance.empty

    batch_df = scan_ml_candidates(
        [r.symbol for r in uni.head(3).itertuples()],
        ohlcv_map=ohlcv_map,
        benchmark_df=benchmarks["NIFTY_50"],
        vix_df=benchmarks["INDIA_VIX"],
        horizon=5,
    )
    assert len(batch_df) == 3


def test_single_and_portfolio_backtesters():
    uni, _ = load_nifty200_universe(allow_network=False)
    sub = uni.head(15)
    ohlcv_map, benchmarks, _ = generate_synthetic_universe_data(sub, periods=500)
    sym = sub.iloc[0]["symbol"]

    for strat in ("Multi-Technique Quant", "SuperTrend + EMA200", "Mean Reversion Swing", "ML Walk-Forward Signal"):
        bt = run_single_stock_backtest(
            symbol=sym,
            ohlcv_df=ohlcv_map[sym],
            benchmark_df=benchmarks["NIFTY_50"],
            vix_df=benchmarks["INDIA_VIX"],
            strategy=strat,
        )
        assert not bt.equity_curve.empty
        assert bt.metrics["max_drawdown_pct"] <= 0.0

    p_bt = run_portfolio_rotation_backtest(
        ohlcv_map=ohlcv_map,
        benchmark_df=benchmarks["NIFTY_50"],
        top_k=5,
        rebalance_days=21,
    )
    assert not p_bt.equity_curve.empty
    assert p_bt.metrics["num_rebalances"] >= 5
