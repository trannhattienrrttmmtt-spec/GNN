# -*- coding: utf-8 -*-
"""Section 14 — Windows-Safe Process Liveness, Heartbeat & Control State (`service_state.py`).

Uses SQLite `monitoring_sessions` + `service_heartbeats` + OS PID liveness checks (Windows `OpenProcess`
via `ctypes.windll.kernel32` or POSIX `os.kill(pid, 0)`) to:
- Prevent duplicate monitoring workers.
- Detect stale/crashed heartbeats cleanly.
- Issue real `RUN`, `PAUSE`, `STOP` signals read by the independent monitoring daemon.
"""
from __future__ import annotations

import ctypes
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
from typing import Any, Dict, Optional

from bitcoin_data.config import DEFAULT_DB_PATH
from bitcoin_data.database import utc_now_iso
from bitcoin_monitor.monitoring_database import MonitoringDatabase

STALE_HEARTBEAT_SECONDS = 90.0


def is_pid_alive(pid: int) -> bool:
    """Return True iff OS process `pid` is currently alive."""
    if not isinstance(pid, int) or pid <= 0:
        return False
    if os.name == "nt":
        PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
        STILL_ACTIVE = 259
        kernel32 = ctypes.windll.kernel32
        handle = kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, int(pid))
        if not handle:
            return False
        try:
            exit_code = ctypes.c_ulong()
            if kernel32.GetExitCodeProcess(handle, ctypes.byref(exit_code)):
                return int(exit_code.value) == STILL_ACTIVE
            return False
        finally:
            kernel32.CloseHandle(handle)
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def get_current_process_rss_mb() -> float:
    """Return current process resident memory in MiB (Windows & POSIX compatible, zero extra deps)."""
    try:
        if os.name == "nt":
            class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
                _fields_ = [
                    ("cb", ctypes.c_ulong),
                    ("PageFaultCount", ctypes.c_ulong),
                    ("PeakWorkingSetSize", ctypes.c_size_t),
                    ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t),
                    ("PeakPagefileUsage", ctypes.c_size_t),
                ]

            pmc = PROCESS_MEMORY_COUNTERS()
            pmc.cb = ctypes.sizeof(PROCESS_MEMORY_COUNTERS)
            hproc = ctypes.windll.kernel32.GetCurrentProcess()
            if ctypes.windll.psapi.GetProcessMemoryInfo(hproc, ctypes.byref(pmc), pmc.cb):
                return round(float(pmc.WorkingSetSize) / (1024.0 * 1024.0), 2)
    except Exception:
        pass
    return 0.0


def get_service_status(
    db_path: Path = DEFAULT_DB_PATH,
    stale_seconds: float = STALE_HEARTBEAT_SECONDS,
) -> Dict[str, Any]:
    """Inspect real monitoring service state from SQLite + OS PID check."""
    if not Path(db_path).is_file():
        return {
            "state": "STOPPED",
            "is_alive": False,
            "is_stale": False,
            "session_id": None,
            "pid": None,
            "control_signal": "STOP",
            "last_heartbeat_utc": None,
            "heartbeat_age_seconds": None,
            "config": {},
        }

    with MonitoringDatabase(db_path, readonly=True) as db:
        if not db.has_monitoring_tables():
            return {
                "state": "STOPPED",
                "is_alive": False,
                "is_stale": False,
                "session_id": None,
                "pid": None,
                "control_signal": "STOP",
                "last_heartbeat_utc": None,
                "heartbeat_age_seconds": None,
                "config": {},
            }
        sess = db.conn.execute(
            "SELECT * FROM monitoring_sessions ORDER BY started_at_utc DESC LIMIT 1"
        ).fetchone()
        if sess is None:
            return {
                "state": "STOPPED",
                "is_alive": False,
                "is_stale": False,
                "session_id": None,
                "pid": None,
                "control_signal": "STOP",
                "last_heartbeat_utc": None,
                "heartbeat_age_seconds": None,
                "config": {},
            }
        hb = db.conn.execute(
            "SELECT * FROM service_heartbeats WHERE session_id = ? ORDER BY id DESC LIMIT 1",
            (sess["session_id"],),
        ).fetchone()

    pid = int(sess["pid"])
    raw_status = str(sess["status"])
    alive = is_pid_alive(pid) if raw_status in ("STARTING", "RUNNING", "PAUSED", "STOPPING") else False

    hb_utc = str(hb["heartbeat_utc"]) if hb is not None else str(sess["updated_at_utc"])
    try:
        hb_dt = datetime.fromisoformat(hb_utc.replace("Z", "+00:00"))
        age_s = max(0.0, (datetime.now(timezone.utc) - hb_dt).total_seconds())
    except Exception:
        age_s = 9999.0

    is_stale = bool(raw_status in ("STARTING", "RUNNING", "PAUSED") and (not alive or age_s > float(stale_seconds)))
    effective_state = raw_status
    if raw_status in ("STARTING", "RUNNING", "PAUSED", "STOPPING") and not alive:
        effective_state = "STALE_STOPPED"
    elif is_stale:
        effective_state = "STALE_HEARTBEAT"

    return {
        "state": effective_state,
        "raw_db_status": raw_status,
        "is_alive": alive,
        "is_stale": is_stale,
        "session_id": str(sess["session_id"]),
        "pid": pid,
        "control_signal": str(sess["control_signal"]),
        "started_at_utc": str(sess["started_at_utc"]),
        "updated_at_utc": str(sess["updated_at_utc"]),
        "stopped_at_utc": sess["stopped_at_utc"],
        "last_heartbeat_utc": hb_utc,
        "heartbeat_age_seconds": round(age_s, 1),
        "last_error": sess["last_error"],
        "config": json.loads(str(sess["config_json"])) if sess["config_json"] else {},
    }


def send_control_signal(db_path: Path, signal: str) -> Dict[str, Any]:
    """Write `RUN`, `PAUSE`, or `STOP` control signal to the latest active monitoring session."""
    sig = signal.upper()
    if sig not in ("RUN", "PAUSE", "STOP"):
        raise ValueError(f"Invalid control signal: {signal}")

    with MonitoringDatabase(db_path, readonly=False) as db:
        sess = db.conn.execute(
            "SELECT session_id, pid, status FROM monitoring_sessions ORDER BY started_at_utc DESC LIMIT 1"
        ).fetchone()
        if sess is None:
            return {"ok": False, "message": "No monitoring session exists."}

        sid = str(sess["session_id"])
        pid = int(sess["pid"])
        alive = is_pid_alive(pid)

        if not alive and sig == "STOP":
            db.conn.execute(
                "UPDATE monitoring_sessions SET status = 'STOPPED', control_signal = 'STOP', stopped_at_utc = ?, updated_at_utc = ? WHERE session_id = ?",
                (utc_now_iso(), utc_now_iso(), sid),
            )
            db.log_system_event("service_control", "STALE_CLEANUP", f"Cleaned up stale stopped session {sid} (PID {pid}).")
            db.commit()
            return {"ok": True, "session_id": sid, "message": f"Session {sid} marked STOPPED (PID {pid} was already exited)."}

        if not alive:
            return {"ok": False, "session_id": sid, "message": f"Monitoring worker PID {pid} is not running."}

        db.conn.execute(
            "UPDATE monitoring_sessions SET control_signal = ?, updated_at_utc = ? WHERE session_id = ?",
            (sig, utc_now_iso(), sid),
        )
        db.log_system_event("service_control", f"SIGNAL_{sig}", f"Issued {sig} signal to session {sid} (PID {pid}).")
        db.commit()
    return {"ok": True, "session_id": sid, "signal": sig, "message": f"Issued {sig} to session {sid} (PID {pid})."}
