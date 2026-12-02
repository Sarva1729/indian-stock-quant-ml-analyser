"""Vectorized single-stock and Nifty 200 rotation portfolio backtesting engine."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from src.analysis.indicators import compute_indicators
from src.config import DEFAULT_TRANSACTION_COST_BPS, NSE_DELIVERY_STATUTORY_BPS
from src.ml.predictor import train_and_predict


def compute_nse_statutory_bps(
    mode: str = "delivery",
    brokerage_bps: float = 0.0,
    slippage_bps: float = 5.0,
) -> float:
    """Compute realistic one-way effective NSE transaction cost in basis points.

    Delivery: STT (10 bps/side) + Stamp (1.5 bps buy -> 0.75 avg) + Exchange/SEBI + 18% GST + slippage.
    Intraday: STT (2.5 bps sell -> 1.25 avg) + Stamp (0.3 bps buy -> 0.15 avg) + Exchange/SEBI + GST + slippage.
    """
    exch_sebi = NSE_DELIVERY_STATUTORY_BPS["exchange_bps"] + NSE_DELIVERY_STATUTORY_BPS["sebi_bps"]
    gst_mult = 1.18
    if mode == "intraday":
        stt = 1.25
        stamp = 0.15
    else:
        stt = NSE_DELIVERY_STATUTORY_BPS["stt_bps"]
        stamp = NSE_DELIVERY_STATUTORY_BPS["stamp_buy_bps"] * 0.5

    total_bps = stt + stamp + (brokerage_bps + exch_sebi) * gst_mult + slippage_bps
    return round(float(total_bps), 2)


@dataclass
class BacktestResult:
    strategy_name: str
    equity_curve: pd.DataFrame
    metrics: Dict[str, Any]
    trades: pd.DataFrame


def _compute_perf_metrics(strat_ret: pd.Series, bench_ret: pd.Series, positions: Optional[pd.Series] = None) -> Dict[str, Any]:
    eq = (1.0 + strat_ret.fillna(0.0)).cumprod()
    bench_eq = (1.0 + bench_ret.fillna(0.0)).cumprod()

    n_days = max(len(strat_ret), 1)
    years = n_days / 252.0

    total_ret = (eq.iloc[-1] - 1.0) * 100.0
    bench_total_ret = (bench_eq.iloc[-1] - 1.0) * 100.0
    cagr = ((eq.iloc[-1] ** (1.0 / years)) - 1.0) * 100.0 if years > 0.1 else total_ret

    vol = strat_ret.std() * np.sqrt(252.0)
    mean_ann = strat_ret.mean() * 252.0
    sharpe = (mean_ann - 0.065) / vol if vol > 1e-8 else 0.0

    downside = strat_ret[strat_ret < 0].std() * np.sqrt(252.0)
    sortino = (mean_ann - 0.065) / downside if downside > 1e-8 else 0.0

    peak = eq.cummax()
    dd = (eq / peak - 1.0) * 100.0
    max_dd = float(dd.min())

    bench_peak = bench_eq.cummax()
    bench_dd = (bench_eq / bench_peak - 1.0) * 100.0
    bench_max_dd = float(bench_dd.min())

    exposure_pct = float(positions.mean() * 100.0) if positions is not None else 100.0

    return {
        "total_return_pct": round(float(total_ret), 2),
        "benchmark_return_pct": round(float(bench_total_ret), 2),
        "alpha_pct": round(float(total_ret - bench_total_ret), 2),
        "cagr_pct": round(float(cagr), 2),
        "sharpe": round(float(sharpe), 2),
        "sortino": round(float(sortino), 2),
        "max_drawdown_pct": round(max_dd, 2),
        "benchmark_max_dd_pct": round(bench_max_dd, 2),
        "exposure_pct": round(exposure_pct, 1),
    }


def _extract_trades(close: pd.Series, signal: pd.Series, cost_bps: float) -> pd.DataFrame:
    """Build discrete round-trip trade log from binary 0/1 position series."""
    pos = signal.fillna(0).astype(int)
    prev_pos = pos.shift(1).fillna(0).astype(int)
    entries = pos[(pos == 1) & (prev_pos == 0)].index
    exits = pos[(pos == 0) & (prev_pos == 1)].index

    trades: List[Dict[str, Any]] = []
    cost_frac = (cost_bps / 10_000.0) * 2.0  # round-trip

    for i, entry_dt in enumerate(entries):
        exit_candidates = exits[exits > entry_dt]
        exit_dt = exit_candidates[0] if len(exit_candidates) > 0 else close.index[-1]
        entry_px = float(close.loc[entry_dt])
        exit_px = float(close.loc[exit_dt])
        gross_ret = (exit_px / entry_px) - 1.0
        net_ret = gross_ret - cost_frac
        hold_days = int(close.index.get_loc(exit_dt) - close.index.get_loc(entry_dt))
        trades.append(
            {
                "Entry Date": entry_dt.strftime("%Y-%m-%d"),
                "Exit Date": exit_dt.strftime("%Y-%m-%d"),
                "Entry Price": round(entry_px, 2),
                "Exit Price": round(exit_px, 2),
                "Holding Days": hold_days,
                "Net Return %": round(net_ret * 100.0, 2),
            }
        )
    return pd.DataFrame(trades)


def run_single_stock_backtest(
    symbol: str,
    ohlcv_df: pd.DataFrame,
    benchmark_df: Optional[pd.DataFrame] = None,
    vix_df: Optional[pd.DataFrame] = None,
    strategy: str = "Multi-Technique Quant",
    cost_bps: float = DEFAULT_TRANSACTION_COST_BPS,
    horizon: int = 10,
    atr_stop_mult: float = 0.0,
    exec_at_next_open: bool = True,
) -> BacktestResult:
    """Backtest technical or out-of-sample ML signals with Next-Open fill and optional ATR stop-loss."""
    ind = compute_indicators(ohlcv_df, benchmark_df=benchmark_df)
    close = ind["Close"].astype(float)
    open_px = ind["Open"].astype(float)
    low_px = ind["Low"].astype(float)
    atr_series = ind["ATR_14"].bfill().astype(float)
    daily_ret = close.pct_change().fillna(0.0)

    if strategy == "Multi-Technique Quant":
        raw_sig = (
            (ind["Close"] > ind["EMA_50"])
            & (ind["SuperTrend_Dir"] == 1)
            & (ind["RSI_14"] >= 42.0)
            & (ind["RSI_14"] <= 78.0)
        ).astype(int)
    elif strategy == "SuperTrend + EMA200":
        raw_sig = ((ind["Close"] > ind["EMA_200"]) & (ind["SuperTrend_Dir"] == 1)).astype(int)
    elif strategy == "Mean Reversion Swing":
        sig_arr = np.zeros(len(ind), dtype=int)
        in_pos = 0
        rsi_vals = ind["RSI_14"].to_numpy()
        above_200 = (ind["Close"] > ind["EMA_200"]).to_numpy()
        for i in range(1, len(ind)):
            if in_pos == 0 and above_200[i] and rsi_vals[i] < 38.0:
                in_pos = 1
            elif in_pos == 1 and (rsi_vals[i] > 64.0 or not above_200[i]):
                in_pos = 0
            sig_arr[i] = in_pos
        raw_sig = pd.Series(sig_arr, index=ind.index)
    elif strategy == "ML Walk-Forward Signal":
        ml_res = train_and_predict(
            symbol=symbol,
            ohlcv_df=ohlcv_df,
            benchmark_df=benchmark_df,
            vix_df=vix_df,
            horizon=horizon,
            n_splits=4,
            fast_mode=True,
        )
        oos = ml_res.oos_frame
        ind = ind.loc[oos.index]
        close = ind["Close"].astype(float)
        open_px = ind["Open"].astype(float)
        low_px = ind["Low"].astype(float)
        atr_series = ind["ATR_14"].bfill().astype(float)
        daily_ret = close.pct_change().fillna(0.0)
        raw_sig = ((oos["Predicted Return %"] > 0.5) & (oos["Prob Up %"] >= 52.0)).astype(int)
    else:
        raise ValueError(f"Unknown strategy: {strategy}")

    # Shift signal by 1 bar so today's close signal executes at next session
    pos = raw_sig.shift(1).fillna(0).astype(int)

    # Simulate Next-Open entry/exit & optional intraday ATR stop-loss
    if exec_at_next_open or atr_stop_mult > 0.0:
        n = len(close)
        c_arr = close.to_numpy()
        o_arr = open_px.to_numpy()
        l_arr = low_px.to_numpy()
        a_arr = atr_series.to_numpy()
        p_arr = pos.to_numpy().copy()
        strat_arr = np.zeros(n, dtype=float)
        cost_frac = cost_bps / 10_000.0

        in_trade = False
        stop_px = 0.0
        for i in range(1, n):
            want = p_arr[i] == 1
            if not in_trade and want:
                # Enter at today's Open (signal fired at yesterday's close)
                in_trade = True
                entry_px = o_arr[i] if exec_at_next_open else c_arr[i - 1]
                stop_px = entry_px - atr_stop_mult * a_arr[i - 1] if atr_stop_mult > 0 else 0.0
                if atr_stop_mult > 0 and l_arr[i] <= stop_px:
                    exit_px = min(o_arr[i], stop_px) if o_arr[i] < stop_px else stop_px
                    strat_arr[i] = (exit_px / entry_px) - 1.0 - 2.0 * cost_frac
                    in_trade = False
                    p_arr[i] = 0
                else:
                    strat_arr[i] = (c_arr[i] / entry_px) - 1.0 - cost_frac
            elif in_trade and not want:
                # Exit at today's Open
                exit_px = o_arr[i] if exec_at_next_open else c_arr[i - 1]
                strat_arr[i] = (exit_px / c_arr[i - 1]) - 1.0 - cost_frac
                in_trade = False
            elif in_trade and want:
                if atr_stop_mult > 0 and l_arr[i] <= stop_px:
                    exit_px = min(o_arr[i], stop_px) if o_arr[i] < stop_px else stop_px
                    strat_arr[i] = (exit_px / c_arr[i - 1]) - 1.0 - cost_frac
                    in_trade = False
                    p_arr[i] = 0
                else:
                    strat_arr[i] = (c_arr[i] / c_arr[i - 1]) - 1.0
                    # Trail stop upwards
                    if atr_stop_mult > 0:
                        stop_px = max(stop_px, c_arr[i] - atr_stop_mult * a_arr[i])
            else:
                strat_arr[i] = 0.0

        pos = pd.Series(p_arr, index=ind.index)
        strat_ret = pd.Series(strat_arr, index=ind.index)
    else:
        turnover = pos.diff().abs().fillna(0.0)
        cost = turnover * (cost_bps / 10_000.0)
        strat_ret = pos * daily_ret - cost

    if benchmark_df is not None and not benchmark_df.empty:
        bench_ret = benchmark_df["Close"].reindex(ind.index).ffill().pct_change().fillna(0.0)
        bench_label = "Nifty 50"
    else:
        bench_ret = daily_ret
        bench_label = f"{symbol} Buy & Hold"

    stock_bh_eq = (1.0 + daily_ret).cumprod() * 100.0
    strat_eq = (1.0 + strat_ret).cumprod() * 100.0
    bench_eq = (1.0 + bench_ret).cumprod() * 100.0
    dd = (strat_eq / strat_eq.cummax() - 1.0) * 100.0

    equity_curve = pd.DataFrame(
        {
            "Strategy": strat_eq,
            "Buy & Hold": stock_bh_eq,
            bench_label: bench_eq,
            "Drawdown %": dd,
            "Position": pos,
        },
        index=ind.index,
    )

    metrics = _compute_perf_metrics(strat_ret, bench_ret, positions=pos)
    trades_df = _extract_trades(close, pos, cost_bps=cost_bps)
    if not trades_df.empty:
        wins = trades_df[trades_df["Net Return %"] > 0]
        losses = trades_df[trades_df["Net Return %"] <= 0]
        win_rate = (len(wins) / len(trades_df)) * 100.0
        gross_win = wins["Net Return %"].sum() if not wins.empty else 0.0
        gross_loss = abs(losses["Net Return %"].sum()) if not losses.empty else 0.0
        profit_factor = (gross_win / gross_loss) if gross_loss > 0 else float("inf")
        metrics["num_trades"] = int(len(trades_df))
        metrics["win_rate_pct"] = round(float(win_rate), 1)
        metrics["profit_factor"] = round(float(profit_factor), 2) if np.isfinite(profit_factor) else 99.0
    else:
        metrics["num_trades"] = 0
        metrics["win_rate_pct"] = 0.0
        metrics["profit_factor"] = 0.0

    return BacktestResult(
        strategy_name=strategy,
        equity_curve=equity_curve,
        metrics=metrics,
        trades=trades_df,
    )


def run_portfolio_rotation_backtest(
    ohlcv_map: Dict[str, pd.DataFrame],
    benchmark_df: Optional[pd.DataFrame] = None,
    top_k: int = 10,
    rebalance_days: int = 21,
    lookback_days: int = 63,
    cost_bps: float = DEFAULT_TRANSACTION_COST_BPS,
) -> BacktestResult:
    """Backtest a cross-sectional Nifty 200 momentum rotation portfolio (Top-K stocks)."""
    # Build aligned close price panel
    close_series = {sym: df["Close"] for sym, df in ohlcv_map.items() if len(df) >= 200}
    if len(close_series) < top_k:
        raise ValueError("Not enough stocks with sufficient history for portfolio rotation backtest.")

    prices = pd.DataFrame(close_series).sort_index()
    # Keep last ~2.5 years without backfilling pre-listing prices (prevents lookahead/survivorship leak)
    prices = prices.tail(min(len(prices), 630))
    valid_counts = prices.expanding().count()

    daily_rets = prices.pct_change().fillna(0.0)
    mom_score = prices.pct_change(lookback_days)
    ema_200 = prices.ewm(span=200, adjust=False).mean()

    dates = prices.index
    start_idx = max(200, lookback_days + 5)
    weights = pd.DataFrame(0.0, index=dates, columns=prices.columns)

    current_holdings: List[str] = []
    for i in range(start_idx, len(dates)):
        if (i - start_idx) % rebalance_days == 0:
            active_mask = prices.iloc[i].notna() & (valid_counts.iloc[i] >= 200)
            uptrend_mask = active_mask & (prices.iloc[i] > ema_200.iloc[i])
            scores = mom_score.iloc[i][uptrend_mask].dropna().sort_values(ascending=False)
            current_holdings = list(scores.head(top_k).index)
        if current_holdings:
            w_val = 1.0 / len(current_holdings)
            weights.loc[dates[i], current_holdings] = w_val

    # Shift weights by 1 day to avoid lookahead
    exec_weights = weights.shift(1).iloc[start_idx:].fillna(0.0)
    sub_rets = daily_rets.iloc[start_idx:]

    turnover = exec_weights.diff().abs().sum(axis=1).fillna(0.0) / 2.0
    costs = turnover * 2.0 * (cost_bps / 10_000.0)
    port_ret = (exec_weights * sub_rets).sum(axis=1) - costs

    if benchmark_df is not None and not benchmark_df.empty:
        bench_ret = benchmark_df["Close"].reindex(sub_rets.index).ffill().pct_change().fillna(0.0)
        bench_label = "Nifty 50"
    else:
        bench_ret = sub_rets.mean(axis=1)
        bench_label = "Universe Equal-Weight"

    port_eq = (1.0 + port_ret).cumprod() * 100.0
    bench_eq = (1.0 + bench_ret).cumprod() * 100.0
    eq_wt_eq = (1.0 + sub_rets.mean(axis=1)).cumprod() * 100.0
    dd = (port_eq / port_eq.cummax() - 1.0) * 100.0

    equity_curve = pd.DataFrame(
        {
            f"Top-{top_k} Momentum Portfolio": port_eq,
            "Universe Equal-Weight": eq_wt_eq,
            bench_label: bench_eq,
            "Drawdown %": dd,
        },
        index=sub_rets.index,
    )

    metrics = _compute_perf_metrics(port_ret, bench_ret)
    metrics["num_rebalances"] = int((len(sub_rets) // rebalance_days) + 1)

    return BacktestResult(
        strategy_name=f"Top-{top_k} Nifty 200 Momentum Rotation ({rebalance_days}D)",
        equity_curve=equity_curve,
        metrics=metrics,
        trades=pd.DataFrame(),
    )


def run_quant_score_portfolio_backtest(
    ohlcv_map: Dict[str, pd.DataFrame],
    benchmark_df: Optional[pd.DataFrame] = None,
    top_k: int = 10,
    rebalance_days: int = 21,
    min_turnover_cr: float = 10.0,
    cost_bps: Optional[float] = None,
) -> BacktestResult:
    """Backtest historical multi-factor Quant Rank (Trend + Timing + Flow + Momentum) across active universe."""
    eff_cost = cost_bps if cost_bps is not None else compute_nse_statutory_bps("delivery")
    valid_syms = [s for s, df in ohlcv_map.items() if len(df) >= 220]
    if len(valid_syms) < top_k:
        raise ValueError("Not enough stocks with >=220 bars for Quant Score portfolio backtest.")

    close_panel = pd.DataFrame({s: ohlcv_map[s]["Close"] for s in valid_syms}).sort_index()
    vol_panel = pd.DataFrame({s: ohlcv_map[s]["Volume"] for s in valid_syms}).sort_index()

    # Use trailing ~2.5 years without pre-listing backfill
    close_panel = close_panel.tail(min(len(close_panel), 630))
    vol_panel = vol_panel.reindex(close_panel.index).fillna(0.0)
    active_counts = close_panel.expanding().count()

    daily_rets = close_panel.pct_change().fillna(0.0)
    turnover_cr = (close_panel * vol_panel).rolling(20, min_periods=5).mean() / 1e7

    # Vectorized multi-factor score panel (Trend + Momentum + RSI Sweet-Spot + RVOL)
    ema21 = close_panel.ewm(span=21, adjust=False).mean()
    ema50 = close_panel.ewm(span=50, adjust=False).mean()
    ema200 = close_panel.ewm(span=200, adjust=False).mean()

    delta = close_panel.diff()
    gain = delta.clip(lower=0.0).ewm(alpha=1.0 / 14.0, adjust=False).mean()
    loss = (-delta).clip(lower=0.0).ewm(alpha=1.0 / 14.0, adjust=False).mean()
    rsi = 100.0 - (100.0 / (1.0 + gain / loss.replace(0, np.nan)))

    rvol = vol_panel / vol_panel.rolling(20, min_periods=5).mean().replace(0, np.nan)
    mom63 = close_panel.pct_change(63)
    mom21 = close_panel.pct_change(21)

    trend_pts = (
        (close_panel > ema200).astype(float) * 20.0
        + (ema50 > ema200).astype(float) * 15.0
        + (close_panel > ema21).astype(float) * 10.0
    )
    timing_pts = np.where((rsi >= 42.0) & (rsi <= 65.0), 20.0, np.where(rsi < 42.0, 12.0, 6.0))
    flow_pts = np.clip((rvol - 0.7) * 12.0, 0.0, 15.0)
    mom_pts = mom63.rank(axis=1, pct=True) * 12.0 + mom21.rank(axis=1, pct=True) * 8.0
    quant_panel = trend_pts + timing_pts + flow_pts + mom_pts

    dates = close_panel.index
    start_idx = 205
    weights = pd.DataFrame(0.0, index=dates, columns=close_panel.columns)
    holdings: List[str] = []

    for i in range(start_idx, len(dates)):
        if (i - start_idx) % rebalance_days == 0:
            eligible = (
                close_panel.iloc[i].notna()
                & (active_counts.iloc[i] >= 200)
                & (turnover_cr.iloc[i] >= min_turnover_cr)
                & (close_panel.iloc[i] > ema200.iloc[i])
            )
            ranked = quant_panel.iloc[i][eligible].dropna().sort_values(ascending=False)
            if ranked.empty:
                # Fallback to any liquid active stocks if entire market below 200DMA
                liq_only = close_panel.iloc[i].notna() & (active_counts.iloc[i] >= 200)
                ranked = quant_panel.iloc[i][liq_only].dropna().sort_values(ascending=False)
            holdings = list(ranked.head(top_k).index)
        if holdings:
            weights.loc[dates[i], holdings] = 1.0 / len(holdings)

    exec_weights = weights.shift(1).iloc[start_idx:].fillna(0.0)
    sub_rets = daily_rets.iloc[start_idx:]
    turnover = exec_weights.diff().abs().sum(axis=1).fillna(0.0) / 2.0
    costs = turnover * 2.0 * (eff_cost / 10_000.0)
    port_ret = (exec_weights * sub_rets).sum(axis=1) - costs

    if benchmark_df is not None and not benchmark_df.empty:
        bench_ret = benchmark_df["Close"].reindex(sub_rets.index).ffill().pct_change().fillna(0.0)
        bench_label = "Nifty 50"
    else:
        bench_ret = sub_rets.mean(axis=1)
        bench_label = "Universe Equal-Weight"

    port_eq = (1.0 + port_ret).cumprod() * 100.0
    bench_eq = (1.0 + bench_ret).cumprod() * 100.0
    dd = (port_eq / port_eq.cummax() - 1.0) * 100.0

    equity_curve = pd.DataFrame(
        {
            f"Top-{top_k} Multi-Factor Quant": port_eq,
            bench_label: bench_eq,
            "Drawdown %": dd,
        },
        index=sub_rets.index,
    )
    metrics = _compute_perf_metrics(port_ret, bench_ret)
    metrics["num_rebalances"] = int((len(sub_rets) // rebalance_days) + 1)
    metrics["statutory_cost_bps"] = eff_cost

    return BacktestResult(
        strategy_name=f"Top-{top_k} Multi-Factor Quant Portfolio ({rebalance_days}D | {eff_cost} bps)",
        equity_curve=equity_curve,
        metrics=metrics,
        trades=pd.DataFrame(),
    )
