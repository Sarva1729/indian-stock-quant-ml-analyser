"""Lightweight IST-aware background scheduler for pre-market and post-market refresh jobs."""

from __future__ import annotations

import logging
import threading
import time
from datetime import datetime
from typing import Callable, Dict, Optional
from zoneinfo import ZoneInfo

from src.data.store import record_job_run

logger = logging.getLogger(__name__)
IST = ZoneInfo("Asia/Kolkata")


class ISTBackgroundScheduler:
    """Daemon thread scheduler running daily IST market jobs without external dependencies."""

    def __init__(self, poll_seconds: int = 45) -> None:
        self.poll_seconds = poll_seconds
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._jobs: Dict[str, tuple[str, Callable[[], str]]] = {}
        self._last_run_date: Dict[str, str] = {}

    def register_daily_ist_job(self, name: str, hhmm: str, fn: Callable[[], str]) -> None:
        """Register a daily job at HH:MM IST (e.g. '09:05' or '16:00')."""
        self._jobs[name] = (hhmm, fn)

    def run_job_now(self, name: str) -> str:
        if name not in self._jobs:
            raise KeyError(f"Unknown scheduled job: {name}")
        _, fn = self._jobs[name]
        started = datetime.now(IST).isoformat(timespec="seconds")
        try:
            summary = fn()
            record_job_run(name, status="SUCCESS", summary=summary, started_at=started)
            return summary
        except Exception as exc:
            logger.exception("Scheduled job %s failed", name)
            record_job_run(name, status="FAILED", summary=str(exc), started_at=started)
            return f"FAILED: {exc}"

    def _loop(self) -> None:
        while not self._stop_event.is_set():
            now_ist = datetime.now(IST)
            # Only trigger Mon-Fri
            if now_ist.weekday() < 5:
                today_str = now_ist.strftime("%Y-%m-%d")
                hhmm_now = now_ist.strftime("%H:%M")
                for name, (target_hhmm, _) in list(self._jobs.items()):
                    if hhmm_now >= target_hhmm and self._last_run_date.get(name) != today_str:
                        self._last_run_date[name] = today_str
                        self.run_job_now(name)
            self._stop_event.wait(self.poll_seconds)

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._loop, name="ist-scheduler", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
