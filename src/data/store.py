"""Transactional SQLite operational store for predictions, alerts, and scheduled job runs."""

from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional

import src.config as _cfg

SQLITE_DB_FILE = getattr(_cfg, "SQLITE_DB_FILE", _cfg.DATA_DIR / "analyser.db")


@contextmanager
def _get_conn(db_path: Optional[Path] = None) -> Iterator[sqlite3.Connection]:
    path = db_path or SQLITE_DB_FILE
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path), timeout=15.0)
    conn.row_factory = sqlite3.Row
    try:
        conn.execute("PRAGMA journal_mode=WAL;")
        yield conn
        conn.commit()
    finally:
        conn.close()


def init_db(db_path: Optional[Path] = None) -> None:
    """Initialize operational SQLite schema if not present."""
    with _get_conn(db_path) as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS prediction_audit (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                pred_date TEXT NOT NULL,
                symbol TEXT NOT NULL,
                horizon INTEGER NOT NULL,
                entry_price REAL NOT NULL,
                predicted_price REAL NOT NULL,
                predicted_return_pct REAL NOT NULL,
                prob_up_pct REAL NOT NULL,
                model_type TEXT NOT NULL DEFAULT 'ensemble',
                created_at TEXT NOT NULL,
                UNIQUE(pred_date, symbol, horizon, model_type)
            );

            CREATE TABLE IF NOT EXISTS alert_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                alert_date TEXT NOT NULL,
                symbol TEXT NOT NULL,
                alert_type TEXT NOT NULL,
                message TEXT NOT NULL,
                channel TEXT NOT NULL DEFAULT 'local',
                delivered INTEGER NOT NULL DEFAULT 1,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS job_runs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                job_name TEXT NOT NULL,
                started_at TEXT NOT NULL,
                finished_at TEXT,
                status TEXT NOT NULL,
                summary TEXT
            );
            """
        )


def upsert_prediction(
    symbol: str,
    horizon: int,
    entry_price: float,
    predicted_price: float,
    prob_up_pct: float,
    model_type: str = "ensemble",
    db_path: Optional[Path] = None,
) -> None:
    init_db(db_path)
    today = datetime.now().strftime("%Y-%m-%d")
    now_iso = datetime.now().isoformat(timespec="seconds")
    ret_pct = round(((predicted_price / entry_price) - 1.0) * 100.0, 2) if entry_price else 0.0
    with _get_conn(db_path) as conn:
        conn.execute(
            """
            INSERT INTO prediction_audit (
                pred_date, symbol, horizon, entry_price, predicted_price,
                predicted_return_pct, prob_up_pct, model_type, created_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(pred_date, symbol, horizon, model_type)
            DO UPDATE SET
                entry_price = excluded.entry_price,
                predicted_price = excluded.predicted_price,
                predicted_return_pct = excluded.predicted_return_pct,
                prob_up_pct = excluded.prob_up_pct,
                created_at = excluded.created_at
            """,
            (
                today,
                symbol.strip().upper(),
                int(horizon),
                round(float(entry_price), 2),
                round(float(predicted_price), 2),
                ret_pct,
                round(float(prob_up_pct), 1),
                model_type,
                now_iso,
            ),
        )


def list_predictions(limit: int = 200, db_path: Optional[Path] = None) -> List[Dict[str, Any]]:
    init_db(db_path)
    with _get_conn(db_path) as conn:
        rows = conn.execute(
            """
            SELECT pred_date AS date, symbol, horizon, entry_price, predicted_price,
                   predicted_return_pct, prob_up_pct, model_type, created_at
            FROM prediction_audit
            ORDER BY id DESC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()
    return [dict(r) for r in rows]


def record_alert(
    symbol: str,
    alert_type: str,
    message: str,
    channel: str = "local",
    delivered: bool = True,
    db_path: Optional[Path] = None,
) -> None:
    init_db(db_path)
    today = datetime.now().strftime("%Y-%m-%d")
    now_iso = datetime.now().isoformat(timespec="seconds")
    with _get_conn(db_path) as conn:
        conn.execute(
            """
            INSERT INTO alert_history (alert_date, symbol, alert_type, message, channel, delivered, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (today, symbol.strip().upper(), alert_type, message, channel, 1 if delivered else 0, now_iso),
        )


def has_alert_today(symbol: str, alert_type: str, db_path: Optional[Path] = None) -> bool:
    init_db(db_path)
    today = datetime.now().strftime("%Y-%m-%d")
    with _get_conn(db_path) as conn:
        row = conn.execute(
            "SELECT 1 FROM alert_history WHERE alert_date = ? AND symbol = ? AND alert_type = ? LIMIT 1",
            (today, symbol.strip().upper(), alert_type),
        ).fetchone()
    return row is not None


def list_alerts(limit: int = 100, db_path: Optional[Path] = None) -> List[Dict[str, Any]]:
    init_db(db_path)
    with _get_conn(db_path) as conn:
        rows = conn.execute(
            "SELECT * FROM alert_history ORDER BY id DESC LIMIT ?",
            (limit,),
        ).fetchall()
    return [dict(r) for r in rows]


def record_job_run(
    job_name: str,
    status: str,
    summary: str = "",
    started_at: Optional[str] = None,
    db_path: Optional[Path] = None,
) -> None:
    init_db(db_path)
    now_iso = datetime.now().isoformat(timespec="seconds")
    with _get_conn(db_path) as conn:
        conn.execute(
            """
            INSERT INTO job_runs (job_name, started_at, finished_at, status, summary)
            VALUES (?, ?, ?, ?, ?)
            """,
            (job_name, started_at or now_iso, now_iso, status, summary),
        )


def list_job_runs(limit: int = 30, db_path: Optional[Path] = None) -> List[Dict[str, Any]]:
    init_db(db_path)
    with _get_conn(db_path) as conn:
        rows = conn.execute(
            "SELECT * FROM job_runs ORDER BY id DESC LIMIT ?",
            (limit,),
        ).fetchall()
    return [dict(r) for r in rows]
