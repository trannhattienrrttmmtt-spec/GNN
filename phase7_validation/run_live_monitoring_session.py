# -*- coding: utf-8 -*-
"""Phase 7 — Bounded 15-Minute Live Bitcoin Mainnet Monitoring Validation Runner."""
from __future__ import annotations

import csv
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import sys
import time
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bitcoin_monitor.monitoring_database import MonitoringDatabase, utc_now_iso
from bitcoin_monitor.service import start_monitoring_subprocess, stop_monitoring
from bitcoin_monitor.service_state import get_service_status
from web.bitcoin_monitor_page import get_active_monitor_db_path
from web.ui_theme import format_vn_time

OUT_ROOT = ROOT / "results" / "final_system_validation"
for sub in ("reports", "benchmarks", "tests", "screenshots", "logs"):
    (OUT_ROOT / sub).mkdir(parents=True, exist_ok=True)


def _snapshot_db(db_path: Path) -> Dict[str, Any]:
    with MonitoringDatabase(db_path, readonly=True) as db:
        kpis = db.get_dashboard_kpis()
        max_blk = db.conn.execute("SELECT COALESCE(MAX(block_height), 0), COUNT(*) FROM blocks").fetchone()
        blk_heights = [int(r[0]) for r in db.conn.execute("SELECT block_height FROM blocks ORDER BY block_height ASC").fetchall()]
        exp_counts = {
            str(r[0]): int(r[1])
            for r in db.conn.execute("SELECT status, COUNT(*) FROM explanation_jobs GROUP BY status").fetchall()
        }
        job_total = int(db.conn.execute("SELECT COUNT(*) FROM inference_jobs").fetchone()[0])
        tx_conf_hist = int(
            db.conn.execute(
                "SELECT COUNT(*) FROM transaction_status_history WHERE old_status = 'unconfirmed' AND new_status = 'confirmed'"
            ).fetchone()[0]
        )
        return {
            "snapshot_utc": utc_now_iso(),
            "kpis": kpis,
            "max_block_height": int(max_blk[0]),
            "blocks_count": int(max_blk[1]),
            "block_heights": blk_heights,
            "explanation_jobs": exp_counts,
            "inference_jobs_total": job_total,
            "unconfirmed_to_confirmed_transitions": tx_conf_hist,
        }


def run_live_session(duration_seconds: int = 900, sample_interval_seconds: int = 20) -> Dict[str, Any]:
    db_path = get_active_monitor_db_path()
    pre_svc = get_service_status(db_path)
    if pre_svc["is_alive"]:
        raise RuntimeError(f"Service must be STOPPED before Phase 7 live validation (found PID {pre_svc['pid']}).")

    pre_snap = _snapshot_db(db_path)
    session_start_utc = pre_snap["snapshot_utc"]
    (OUT_ROOT / "logs" / "pre_session_snapshot.json").write_text(
        json.dumps(pre_snap, indent=2), encoding="utf-8"
    )

    start_res = start_monitoring_subprocess(
        db_path=db_path,
        poll_interval=15.0,
        confirmation_depth=1,
        max_queue_size=5000,
    )
    if not start_res.get("started"):
        raise RuntimeError(f"Failed to start live monitoring session: {start_res}")

    session_id = str(start_res["session_id"])
    pid = int(start_res["pid"])
    t0 = time.time()
    metrics_rows: List[Dict[str, Any]] = []
    log_path = OUT_ROOT / "logs" / "live_monitoring_session.log"

    with log_path.open("w", encoding="utf-8") as lf:
        lf.write(f"[{session_start_utc}] Started Phase 7 live monitoring session_id={session_id} pid={pid} duration={duration_seconds}s\n")
        lf.flush()

        cycle_idx = 0
        while True:
            elapsed = time.time() - t0
            svc = get_service_status(db_path)
            snap = _snapshot_db(db_path)
            k = snap["kpis"]
            pk = pre_snap["kpis"]

            hb_row = None
            with MonitoringDatabase(db_path, readonly=True) as db:
                hb_row = db.conn.execute(
                    "SELECT api_requests, api_errors, mem_rss_mb FROM service_heartbeats WHERE session_id = ? ORDER BY id DESC LIMIT 1",
                    (session_id,),
                ).fetchone()

            row = {
                "sample_index": cycle_idx,
                "timestamp_utc": snap["snapshot_utc"],
                "timestamp_vn": format_vn_time(snap["snapshot_utc"]),
                "elapsed_seconds": round(elapsed, 1),
                "session_id": session_id,
                "pid": pid,
                "service_state": svc["state"],
                "current_block_height": snap["max_block_height"],
                "new_blocks_count": snap["blocks_count"] - pre_snap["blocks_count"],
                "new_observed_txs": k["observed_txs"] - pk["observed_txs"],
                "new_confirmed_txs": k["confirmed_txs"] - pk["confirmed_txs"],
                "new_unconfirmed_txs": k["unconfirmed_txs"] - pk["unconfirmed_txs"],
                "pending_confirmations": k["unconfirmed_txs"],
                "new_queued_jobs": snap["inference_jobs_total"] - pre_snap["inference_jobs_total"],
                "new_scored_txs": k["scored_txs"] - pk["scored_txs"],
                "new_alerts": k["total_alerts"] - pk["total_alerts"],
                "unconfirmed_to_confirmed_new": snap["unconfirmed_to_confirmed_transitions"] - pre_snap["unconfirmed_to_confirmed_transitions"],
                "explanation_jobs_completed": snap["explanation_jobs"].get("COMPLETED", 0),
                "explanation_jobs_queued": snap["explanation_jobs"].get("QUEUED", 0),
                "api_requests_session": int(hb_row["api_requests"]) if hb_row else 0,
                "api_errors_session": int(hb_row["api_errors"]) if hb_row else 0,
                "queue_backlog": k["pending_inference"],
                "heartbeat_age_seconds": svc["heartbeat_age_seconds"] if svc["heartbeat_age_seconds"] is not None else -1.0,
                "mem_rss_mb": round(float(hb_row["mem_rss_mb"]), 1) if hb_row and hb_row["mem_rss_mb"] is not None else 0.0,
            }
            metrics_rows.append(row)
            lf.write(
                f"[{row['timestamp_vn']}] t={row['elapsed_seconds']}s state={row['service_state']} "
                f"blk={row['current_block_height']} (+{row['new_blocks_count']}) "
                f"obs=+{row['new_observed_txs']} conf=+{row['new_confirmed_txs']} scored=+{row['new_scored_txs']} "
                f"alerts=+{row['new_alerts']} exp_done={row['explanation_jobs_completed']} exp_q={row['explanation_jobs_queued']} "
                f"q={row['queue_backlog']} api={row['api_requests_session']}/{row['api_errors_session']}err\n"
            )
            lf.flush()

            # Persist CSV incrementally so live progress is always on disk
            csv_path = OUT_ROOT / "live_monitoring_session_metrics.csv"
            with csv_path.open("w", newline="", encoding="utf-8") as cf:
                w = csv.DictWriter(cf, fieldnames=list(row.keys()))
                w.writeheader()
                w.writerows(metrics_rows)

            cycle_idx += 1
            if elapsed >= duration_seconds:
                break
            time.sleep(min(sample_interval_seconds, max(1.0, duration_seconds - elapsed)))

        # Stop monitoring cleanly
        stop_res = stop_monitoring(db_path)
        lf.write(f"[{utc_now_iso()}] Issued STOP: {stop_res}\n")
        for _ in range(40):
            if not get_service_status(db_path)["is_alive"]:
                break
            time.sleep(0.5)
        post_svc = get_service_status(db_path)
        post_snap = _snapshot_db(db_path)
        lf.write(f"[{utc_now_iso()}] Post-stop state={post_svc['state']} is_alive={post_svc['is_alive']}\n")

    # Build live_transaction_trace.csv for transactions scored during this session
    trace_rows: List[Dict[str, Any]] = []
    with MonitoringDatabase(db_path, readonly=True) as db:
        q_rows = db.conn.execute(
            """
            SELECT ap.txid, ap.block_height, ap.scored_at_utc, ap.graphsage_score,
                   ap.graphsage_percentile, ap.alert_level, ap.inference_latency_ms,
                   t.first_seen_utc, t.source_mode, t.status,
                   ij.enqueued_at_utc, ij.status AS job_status,
                   aa.alert_id, aa.severity AS alert_severity, aa.explanation_status
            FROM anomaly_predictions ap
            LEFT JOIN transactions t ON t.txid = ap.txid
            LEFT JOIN inference_jobs ij ON ij.txid = ap.txid AND ij.model_bundle_id = ap.model_bundle_id
            LEFT JOIN anomaly_alerts aa ON aa.prediction_key = ap.prediction_key
            WHERE ap.scored_at_utc >= ?
            ORDER BY ap.scored_at_utc ASC
            """,
            (session_start_utc,),
        ).fetchall()
        for r in q_rows:
            d = dict(r)
            d["scored_at_vn"] = format_vn_time(d.get("scored_at_utc"))
            trace_rows.append(d)

    trace_path = OUT_ROOT / "live_transaction_trace.csv"
    if trace_rows:
        with trace_path.open("w", newline="", encoding="utf-8") as tf:
            w = csv.DictWriter(tf, fieldnames=list(trace_rows[0].keys()))
            w.writeheader()
            w.writerows(trace_rows)
    else:
        trace_path.write_text("txid,block_height,scored_at_utc,graphsage_score,graphsage_percentile,alert_level\n", encoding="utf-8")

    summary = {
        "session_id": session_id,
        "pid": pid,
        "duration_target_seconds": duration_seconds,
        "duration_actual_seconds": round(time.time() - t0, 1),
        "session_start_utc": session_start_utc,
        "session_end_utc": post_snap["snapshot_utc"],
        "post_stop_state": post_svc["state"],
        "post_stop_is_alive": post_svc["is_alive"],
        "pre_snapshot": pre_snap,
        "post_snapshot": post_snap,
        "deltas": {
            "new_blocks": sorted(set(post_snap["block_heights"]) - set(pre_snap["block_heights"])),
            "new_blocks_count": post_snap["blocks_count"] - pre_snap["blocks_count"],
            "new_observed_txs": post_snap["kpis"]["observed_txs"] - pre_snap["kpis"]["observed_txs"],
            "new_confirmed_txs": post_snap["kpis"]["confirmed_txs"] - pre_snap["kpis"]["confirmed_txs"],
            "new_unconfirmed_txs": post_snap["kpis"]["unconfirmed_txs"] - pre_snap["kpis"]["unconfirmed_txs"],
            "new_scored_txs": post_snap["kpis"]["scored_txs"] - pre_snap["kpis"]["scored_txs"],
            "new_alerts": post_snap["kpis"]["total_alerts"] - pre_snap["kpis"]["total_alerts"],
            "unconfirmed_to_confirmed_transitions": post_snap["unconfirmed_to_confirmed_transitions"] - pre_snap["unconfirmed_to_confirmed_transitions"],
            "explanation_jobs_completed_delta": post_snap["explanation_jobs"].get("COMPLETED", 0) - pre_snap["explanation_jobs"].get("COMPLETED", 0),
            "explanation_jobs_remaining_queued": post_snap["explanation_jobs"].get("QUEUED", 0),
            "db_growth_bytes": post_snap["kpis"]["db_size_bytes"] - pre_snap["kpis"]["db_size_bytes"],
            "traced_scored_txs": len(trace_rows),
        },
        "samples_collected": len(metrics_rows),
    }
    (OUT_ROOT / "logs" / "live_monitoring_session_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary["deltas"], indent=2))
    return summary


if __name__ == "__main__":
    dur = int(sys.argv[1]) if len(sys.argv) > 1 else 900
    run_live_session(duration_seconds=dur, sample_interval_seconds=20)
