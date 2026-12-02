"""Alert engine evaluating watchlist, paper trades, and quant signals with multi-channel delivery."""

from __future__ import annotations

import os
import smtplib
from email.message import EmailMessage
from typing import Any, Dict, List, Optional

import pandas as pd
import requests

from src.data.journal import compute_paper_portfolio_summary
from src.data.store import has_alert_today, list_alerts, record_alert
from src.data.watchlist import load_watchlist


def _send_telegram(text: str, token: Optional[str] = None, chat_id: Optional[str] = None) -> bool:
    tok = (token or os.environ.get("TELEGRAM_BOT_TOKEN", "")).strip()
    cid = (chat_id or os.environ.get("TELEGRAM_CHAT_ID", "")).strip()
    if not tok or not cid:
        return False
    try:
        r = requests.post(
            f"https://api.telegram.org/bot{tok}/sendMessage",
            json={"chat_id": cid, "text": text, "parse_mode": "Markdown"},
            timeout=10,
        )
        return r.status_code == 200
    except Exception:
        return False


def _send_webhook(text: str, webhook_url: Optional[str] = None) -> bool:
    url = (webhook_url or os.environ.get("ALERT_WEBHOOK_URL", "")).strip()
    if not url:
        return False
    try:
        # Compatible with Discord ("content") and Slack ("text") webhooks
        payload = {"content": text, "text": text}
        r = requests.post(url, json=payload, timeout=10)
        return 200 <= r.status_code < 300
    except Exception:
        return False


def _send_email(subject: str, body: str) -> bool:
    host = os.environ.get("SMTP_HOST", "").strip()
    user = os.environ.get("SMTP_USER", "").strip()
    pwd = os.environ.get("SMTP_PASS", "").strip()
    to_addr = os.environ.get("ALERT_EMAIL_TO", "").strip()
    port = int(os.environ.get("SMTP_PORT", "587"))
    if not (host and user and pwd and to_addr):
        return False
    try:
        msg = EmailMessage()
        msg["Subject"] = subject
        msg["From"] = user
        msg["To"] = to_addr
        msg.set_content(body)
        with smtplib.SMTP(host, port, timeout=10) as srv:
            srv.starttls()
            srv.login(user, pwd)
            srv.send_message(msg)
        return True
    except Exception:
        return False


def evaluate_and_dispatch_alerts(
    scored_df: pd.DataFrame,
    ohlcv_map: Dict[str, pd.DataFrame],
    dispatch_external: bool = False,
    min_strong_score: float = 74.0,
) -> List[Dict[str, Any]]:
    """Scan scored universe, watchlist, and open paper trades for actionable alerts."""
    triggered: List[Dict[str, Any]] = []
    if scored_df is None or scored_df.empty:
        return triggered

    wl_syms = {item["symbol"] for item in load_watchlist()}
    paper_summary = compute_paper_portfolio_summary(ohlcv_map)

    # 1. Open Paper Trade Stop-Loss / Target Hit Alerts
    open_df = paper_summary.get("open_df")
    if open_df is not None and not open_df.empty:
        for row in open_df.to_dict("records"):
            status = row.get("Status")
            if status in ("STOP HIT", "TARGET HIT"):
                atype = f"PAPER_{status.replace(' ', '_')}"
                sym = str(row["Symbol"])
                msg = (
                    f"{sym} paper position triggered {status} "
                    f"(Curr ₹{row['Current (₹)']}, Stop ₹{row['Stop (₹)']}, Target ₹{row['Target (₹)']})"
                )
                if not has_alert_today(sym, atype):
                    triggered.append({"symbol": sym, "alert_type": atype, "message": msg})

    # 2. Watchlist & Top Breakout Alerts
    for row in scored_df.to_dict("records"):
        sym = str(row["Symbol"])
        score = float(row.get("Quant Score", 0.0))
        sigs = str(row.get("Bullish Signals", ""))
        red_flags = str(row.get("Red Flags", "None"))
        price = row.get("Price")

        if sym in wl_syms and "NEGATIVE NEWS RISK" in red_flags:
            atype = "WATCHLIST_NEWS_RISK"
            msg = f"Watchlist {sym} (₹{price}) flagged NEGATIVE NEWS RISK (News {row.get('News')}/100)."
            if not has_alert_today(sym, atype):
                triggered.append({"symbol": sym, "alert_type": atype, "message": msg})

        elif score >= min_strong_score and ("BREAKOUT" in sigs or "SQUEEZE" in sigs):
            atype = "QUANT_BREAKOUT"
            msg = f"{sym} (₹{price}) Quant Score {score:.1f} ({row.get('Rating')}) | Signals: {sigs}"
            if not has_alert_today(sym, atype):
                triggered.append({"symbol": sym, "alert_type": atype, "message": msg})

        if len(triggered) >= 12:
            break

    # Persist to SQLite and optionally dispatch externally
    if triggered:
        lines = ["*NSE Quant & News Alerts*"]
        for item in triggered:
            lines.append(f"- [{item['alert_type']}] {item['message']}")
        digest = "\n".join(lines)

        sent_tg = _send_telegram(digest) if dispatch_external else False
        sent_wh = _send_webhook(digest) if dispatch_external else False
        sent_em = _send_email("NSE Quant & News Alerts", digest) if dispatch_external else False
        channels = [c for c, ok in (("telegram", sent_tg), ("webhook", sent_wh), ("email", sent_em)) if ok]
        channel_str = ",".join(channels) if channels else "local_db"

        for item in triggered:
            record_alert(
                symbol=item["symbol"],
                alert_type=item["alert_type"],
                message=item["message"],
                channel=channel_str,
                delivered=True,
            )

    return triggered


def get_recent_alerts(limit: int = 50) -> List[Dict[str, Any]]:
    return list_alerts(limit=limit)
