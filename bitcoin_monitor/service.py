# -*- coding: utf-8 -*-
"""Sections 12, 14, 24 — Independent Live Bitcoin Anomaly Monitoring Service (`service.py`).

Orchestrates:
  Collector -> SQLite Database -> Inference Queue -> Frozen Scoring Worker -> Alert Engine -> Dashboard

Supports real Windows-safe Start, Pause, Resume, Stop, Status, and bounded Smoke-Test mode.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
from typing import Any, Dict, Optional
import uuid

from bitcoin_data.config import CollectorHTTPClient, DEFAULT_DB_PATH
from bitcoin_data.database import utc_now_iso
from bitcoin_monitor.collector_adapter import ContinuousCollectorAdapter
from bitcoin_monitor.confirmation_worker import ConfirmationTransitionWorker
from bitcoin_monitor.explanation_worker import ExplanationJobWorker
from bitcoin_monitor.inference_worker import AutomaticInferenceWorker
from bitcoin_monitor.monitoring_database import MonitoringDatabase
from bitcoin_monitor.service_state import (
    get_current_process_rss_mb,
    get_service_status,
    send_control_signal,
)

ROOT = Path(__file__).resolve().parents[1]


@dataclass
class MonitorConfig:
    poll_interval_seconds: float = 12.0
    min_request_interval_seconds: float = 0.25
    confirmation_depth: int = 1
    max_mempool_txs_per_cycle: int = 8
    max_block_pages_per_cycle: int = 2
    inference_batch_size: int = 25
    max_queue_size: int = 5000
    max_cycles: Optional[int] = None  # None = continuous unbounded monitoring until Stop signal
    request_budget_per_cycle: int = 40


class BitcoinMonitoringService:
    """Runs inside its own independent Python process (never inside Streamlit's render loop)."""

    def __init__(
        self,
        db_path: Path = DEFAULT_DB_PATH,
        config: Optional[MonitorConfig] = None,
        client: Optional[CollectorHTTPClient] = None,
        device: Optional[str] = None,
        session_id: Optional[str] = None,
    ) -> None:
        self.db_path = Path(db_path)
        self.config = config or MonitorConfig()
        self.session_id = session_id or f"mon-{uuid.uuid4().hex[:12]}"
        self.pid = os.getpid()
        self._stop_requested = False
        self._external_client = client
        self._device = device

    def _install_signal_handlers(self) -> None:
        def _handle(signum, frame):
            self._stop_requested = True

        for sig in (signal.SIGINT, signal.SIGTERM):
            try:
                signal.signal(sig, _handle)
            except Exception:
                pass

    def run_forever(self) -> Dict[str, Any]:
        self._install_signal_handlers()
        db = MonitoringDatabase(self.db_path, readonly=False)
        client = self._external_client or CollectorHTTPClient(
            min_request_interval_seconds=self.config.min_request_interval_seconds,
            max_requests=None,  # Per-cycle budget enforced safely without hard global cap
        )
        own_client = self._external_client is None
        cycles_completed = 0
        total_scored = 0
        total_alerts = 0
        total_mempool = 0
        total_confirmed = 0
        api_errors = 0
        all_latencies_ms = []

        try:
            # Prevent duplicate live worker
            cur_st = get_service_status(self.db_path)
            if cur_st["is_alive"] and cur_st["pid"] != self.pid:
                raise RuntimeError(
                    f"A monitoring worker is already running (PID={cur_st['pid']}, session={cur_st['session_id']})."
                )

            now = utc_now_iso()
            existing_row = db.conn.execute(
                "SELECT control_signal FROM monitoring_sessions WHERE session_id = ?",
                (self.session_id,),
            ).fetchone()
            if existing_row is None:
                db.conn.execute(
                    """
                    INSERT INTO monitoring_sessions (
                        session_id, pid, status, control_signal, config_json, started_at_utc, updated_at_utc
                    ) VALUES (?, ?, 'STARTING', 'RUN', ?, ?, ?)
                    """,
                    (self.session_id, self.pid, json.dumps(asdict(self.config)), now, now),
                )
            else:
                db.conn.execute(
                    "UPDATE monitoring_sessions SET pid = ?, updated_at_utc = ? WHERE session_id = ?",
                    (self.pid, now, self.session_id),
                )
            db.log_system_event("service", "SERVICE_STARTING", f"Starting monitoring session {self.session_id} (PID {self.pid}).")
            db.commit()

            # Load frozen models ONCE for the entire worker lifetime
            worker = AutomaticInferenceWorker(
                device=self._device,
                max_queue_size=self.config.max_queue_size,
            )
            recovered = worker.queue.recover_stale_processing_jobs(db)
            exp_worker = ExplanationJobWorker(device=self._device)
            exp_recovered = exp_worker.recover_interrupted_jobs(db)
            if recovered > 0 or exp_recovered > 0:
                db.log_system_event(
                    "service",
                    "RECOVERY",
                    f"Recovered {recovered} stale PROCESSING jobs and {exp_recovered} interrupted explanation jobs.",
                )

            collector = ContinuousCollectorAdapter(
                client=client,
                model_bundle_id=worker.model_bundle_id,
                job_queue=worker.queue,
                confirmation_depth=self.config.confirmation_depth,
                max_mempool_txs_per_cycle=self.config.max_mempool_txs_per_cycle,
                max_block_pages_per_cycle=self.config.max_block_pages_per_cycle,
            )
            conf_worker = ConfirmationTransitionWorker(
                client=client,
                model_bundle_id=worker.model_bundle_id,
                job_queue=worker.queue,
                confirmation_depth=self.config.confirmation_depth,
                max_checks_per_cycle=self.config.max_mempool_txs_per_cycle,
            )

            db.conn.execute(
                "UPDATE monitoring_sessions SET status = 'RUNNING', updated_at_utc = ? WHERE session_id = ?",
                (utc_now_iso(), self.session_id),
            )
            db.commit()

            while not self._stop_requested:
                row = db.conn.execute(
                    "SELECT control_signal FROM monitoring_sessions WHERE session_id = ?",
                    (self.session_id,),
                ).fetchone()
                ctrl = str(row["control_signal"]) if row is not None else "STOP"

                if ctrl == "STOP":
                    break

                if ctrl == "PAUSE":
                    db.conn.execute(
                        "UPDATE monitoring_sessions SET status = 'PAUSED', updated_at_utc = ? WHERE session_id = ?",
                        (utc_now_iso(), self.session_id),
                    )
                    kpis = db.get_dashboard_kpis()
                    db.record_heartbeat(
                        session_id=self.session_id,
                        pid=self.pid,
                        status="PAUSED",
                        observed_txs=kpis["observed_txs"],
                        confirmed_txs=kpis["confirmed_txs"],
                        scored_txs=kpis["scored_txs"],
                        pending_jobs=kpis["pending_inference"],
                        alerts_count=kpis["total_alerts"],
                        api_requests=client.requests_made,
                        api_errors=api_errors,
                        mem_rss_mb=get_current_process_rss_mb(),
                    )
                    db.commit()
                    time.sleep(1.0)
                    continue

                # Active RUNNING cycle
                db.conn.execute(
                    "UPDATE monitoring_sessions SET status = 'RUNNING', updated_at_utc = ? WHERE session_id = ?",
                    (utc_now_iso(), self.session_id),
                )
                db.commit()

                # 1. Poll live mempool
                try:
                    mp_res = collector.poll_live_mempool_once(db)
                    total_mempool += int(mp_res["mempool_new_ingested"])
                except Exception as exc:
                    api_errors += 1
                    db.log_collection_error("phase6_mempool", "/mempool/recent", type(exc).__name__, None, str(exc))
                    db.log_system_event("collector", "MEMPOOL_POLL_ERROR", str(exc), level="WARNING")
                    db.commit()

                # 2. Check pending mempool confirmations
                try:
                    conf_worker.check_pending_confirmations_once(db)
                except Exception as exc:
                    api_errors += 1
                    db.log_collection_error("phase6_confirm", "status_poll", type(exc).__name__, None, str(exc))
                    db.commit()

                # 3. Poll newly confirmed blocks
                try:
                    blk_res = collector.poll_confirmed_blocks_once(db)
                    total_confirmed += int(blk_res["confirmed_txs_ingested"])
                except Exception as exc:
                    api_errors += 1
                    db.log_collection_error("phase6_blocks", "/blocks/tip", type(exc).__name__, None, str(exc))
                    db.log_system_event("collector", "BLOCK_POLL_ERROR", str(exc), level="WARNING")
                    db.commit()

                # 4. Run automatic frozen-model scoring worker on pending queue
                inf_res = worker.process_pending_batch(db, batch_size=self.config.inference_batch_size)
                total_scored += int(inf_res["scored"])
                total_alerts += int(inf_res["alerts_created"])
                all_latencies_ms.extend(inf_res["latencies_ms"])

                # 4b. Drain bounded batch of QUEUED explanation jobs (exact local SQLite context, 0 external API calls)
                try:
                    exp_worker.process_queued_batch(db, max_jobs=3)
                except Exception as exc:
                    db.log_system_event("explanation_worker", "EXPLANATION_BATCH_ERROR", str(exc), level="WARNING")
                    db.commit()

                # 5. Record heartbeat
                kpis = db.get_dashboard_kpis()
                db.record_heartbeat(
                    session_id=self.session_id,
                    pid=self.pid,
                    status="RUNNING",
                    observed_txs=kpis["observed_txs"],
                    confirmed_txs=kpis["confirmed_txs"],
                    scored_txs=kpis["scored_txs"],
                    pending_jobs=kpis["pending_inference"],
                    alerts_count=kpis["total_alerts"],
                    api_requests=client.requests_made,
                    api_errors=api_errors,
                    mem_rss_mb=get_current_process_rss_mb(),
                )
                db.commit()

                cycles_completed += 1
                if self.config.max_cycles is not None and cycles_completed >= int(self.config.max_cycles):
                    break

                # Interruptible sleep so Pause/Stop responds within 1 second!
                sleep_end = time.time() + float(self.config.poll_interval_seconds)
                while time.time() < sleep_end and not self._stop_requested:
                    row_chk = db.conn.execute(
                        "SELECT control_signal FROM monitoring_sessions WHERE session_id = ?",
                        (self.session_id,),
                    ).fetchone()
                    if row_chk is not None and str(row_chk["control_signal"]) in ("PAUSE", "STOP"):
                        break
                    time.sleep(min(1.0, max(0.05, sleep_end - time.time())))

            # Graceful shutdown
            now_stop = utc_now_iso()
            db.conn.execute(
                """
                UPDATE monitoring_sessions
                SET status = 'STOPPED', control_signal = 'STOP', stopped_at_utc = ?, updated_at_utc = ?
                WHERE session_id = ?
                """,
                (now_stop, now_stop, self.session_id),
            )
            db.log_system_event("service", "SERVICE_STOPPED", f"Gracefully stopped session {self.session_id} after {cycles_completed} cycle(s).")
            db.commit()
            return {
                "session_id": self.session_id,
                "status": "STOPPED",
                "cycles_completed": cycles_completed,
                "total_mempool_ingested": total_mempool,
                "total_confirmed_ingested": total_confirmed,
                "total_scored": total_scored,
                "total_alerts": total_alerts,
                "api_requests": client.requests_made,
                "api_errors": api_errors,
                "inference_latencies_ms": all_latencies_ms,
            }
        except Exception as exc:
            now_err = utc_now_iso()
            try:
                db.conn.execute(
                    "UPDATE monitoring_sessions SET status = 'ERROR', last_error = ?, stopped_at_utc = ?, updated_at_utc = ? WHERE session_id = ?",
                    (str(exc)[:500], now_err, now_err, self.session_id),
                )
                db.log_system_event("service", "SERVICE_ERROR", str(exc), level="ERROR")
                db.commit()
            except Exception:
                pass
            raise
        finally:
            if own_client:
                client.close()
            db.close()


def start_monitoring_subprocess(
    db_path: Path = DEFAULT_DB_PATH,
    poll_interval: float = 12.0,
    confirmation_depth: int = 1,
    max_queue_size: int = 5000,
    max_cycles: Optional[int] = None,
) -> Dict[str, Any]:
    """Safely launch independent background monitoring daemon (`shell=False`, zero duplicate workers)."""
    st = get_service_status(db_path)
    if st["is_alive"]:
        return {
            "started": False,
            "already_running": True,
            "pid": st["pid"],
            "session_id": st["session_id"],
            "message": f"Monitoring service is already running (PID {st['pid']}, status={st['state']}).",
        }

    session_id = f"mon-{uuid.uuid4().hex[:12]}"
    cmd = [
        sys.executable,
        "-X",
        "utf8",
        str(ROOT / "run_bitcoin_monitor.py"),
        "_worker",
        "--db",
        str(Path(db_path).resolve()),
        "--session-id",
        session_id,
        "--poll-interval",
        str(float(poll_interval)),
        "--confirmation-depth",
        str(int(confirmation_depth)),
        "--max-queue-size",
        str(int(max_queue_size)),
    ]
    if max_cycles is not None:
        cmd.extend(["--max-cycles", str(int(max_cycles))])

    log_dir = ROOT / "data" / "bitcoin_live" / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_file = log_dir / "monitor_worker.log"

    creation_flags = 0
    if os.name == "nt":
        creation_flags = subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.DETACHED_PROCESS

    with log_file.open("a", encoding="utf-8") as lf:
        proc = subprocess.Popen(
            cmd,
            cwd=str(ROOT),
            stdout=lf,
            stderr=lf,
            shell=False,
            creationflags=creation_flags,
        )

    # Pre-register STARTING session immediately with exact OS PID to prevent startup race / duplicate spawns
    now = utc_now_iso()
    cfg_dict = asdict(
        MonitorConfig(
            poll_interval_seconds=float(poll_interval),
            confirmation_depth=int(confirmation_depth),
            max_queue_size=int(max_queue_size),
            max_cycles=max_cycles,
        )
    )
    with MonitoringDatabase(db_path, readonly=False) as db:
        db.conn.execute(
            """
            INSERT OR REPLACE INTO monitoring_sessions (
                session_id, pid, status, control_signal, config_json, started_at_utc, updated_at_utc
            ) VALUES (?, ?, 'STARTING', 'RUN', ?, ?, ?)
            """,
            (session_id, int(proc.pid), json.dumps(cfg_dict), now, now),
        )
        db.commit()

    return {
        "started": True,
        "already_running": False,
        "pid": proc.pid,
        "session_id": session_id,
        "message": f"Started independent monitoring worker (PID {proc.pid}, session {session_id}).",
    }


def pause_monitoring(db_path: Path = DEFAULT_DB_PATH) -> Dict[str, Any]:
    return send_control_signal(db_path, "PAUSE")


def resume_monitoring(db_path: Path = DEFAULT_DB_PATH) -> Dict[str, Any]:
    return send_control_signal(db_path, "RUN")


def stop_monitoring(db_path: Path = DEFAULT_DB_PATH) -> Dict[str, Any]:
    return send_control_signal(db_path, "STOP")
