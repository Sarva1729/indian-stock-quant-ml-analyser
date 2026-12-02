"""Tests for Nifty 200 universe loading, caching, and synthetic fallback."""

from src.data.cache import load_ohlcv, save_ohlcv
from src.data.synthetic import generate_synthetic_ohlcv, generate_synthetic_universe_data
from src.data.universe import load_nifty200_universe


def test_load_bundled_nifty200_universe():
    df, source = load_nifty200_universe(allow_network=False)
    assert len(df) >= 195
    assert {"symbol", "yf_symbol", "company_name", "sector"}.issubset(df.columns)
    assert (df["yf_symbol"] == df["symbol"] + ".NS").all()
    assert "RELIANCE" in set(df["symbol"])
    assert source.startswith("cache:") or source.startswith("bundled:")


def test_ohlcv_parquet_cache_roundtrip(tmp_path, monkeypatch):
    import src.data.cache as cache_mod

    monkeypatch.setattr(cache_mod, "OHLCV_CACHE_DIR", tmp_path)
    df = generate_synthetic_ohlcv("RELIANCE", periods=100)
    save_ohlcv("RELIANCE.NS", df)
    loaded = load_ohlcv("RELIANCE.NS")
    assert loaded is not None
    assert len(loaded) == 100
    assert list(loaded.columns) == ["Open", "High", "Low", "Close", "Volume"]


def test_generate_synthetic_universe_data():
    uni, _ = load_nifty200_universe(allow_network=False)
    sub = uni.head(12)
    ohlcv_map, benchmarks, fund_map = generate_synthetic_universe_data(sub, periods=300)
    assert len(ohlcv_map) == 12
    assert "NIFTY_50" in benchmarks
    assert "INDIA_VIX" in benchmarks
    assert len(fund_map) == 12
