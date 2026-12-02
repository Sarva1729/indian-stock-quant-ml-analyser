"""Smoke test for the Streamlit application using Streamlit's AppTest harness."""

from pathlib import Path

from streamlit.testing.v1 import AppTest

APP_PATH = Path(__file__).resolve().parent.parent / "app.py"


def test_streamlit_app_renders_offline_demo(monkeypatch):
    monkeypatch.setenv("NIFTY_ANALYSER_DEMO", "1")
    at = AppTest.from_file(str(APP_PATH), default_timeout=60)
    at.run()
    assert not at.exception, f"App raised exception: {at.exception}"
    assert len(at.title) >= 1
    assert "NSE Quant" in at.title[0].value
    assert len(at.tabs) == 6

    # Verify top "Refresh Latest Stock Updates" button triggers clean refresh
    at.button(key="top_refresh_all").click().run()
    assert not at.exception, f"App raised exception on refresh: {at.exception}"
    assert any("Latest stock prices" in s.value for s in at.success)
