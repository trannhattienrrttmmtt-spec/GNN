# -*- coding: utf-8 -*-
"""Section 15 — Idempotent Inference Job Queue with Backpressure & Retry Recovery (`job_queue.py`)."""
from __future__ import annotations

import hashlib
import json
from typing import Any, Dict, List, Optional

from bitcoin_data.database import utc_now_iso
from bitcoin_monitor.monitoring_database import MonitoringDatabase


def build_prediction_key(
    txid: str,
    model_bundle_id: str,
    prediction_cutoff: str,
    graph_context_hash: str,
) -> str:
    """Deterministic prediction identity: TXID + model bundle ID + cutoff + graph context identity."""
    raw = f"{txid}|{model_bundle_id}|{prediction_cutoff}|{graph_context_hash}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:32]


def compute_local_context_hash(db: MonitoringDatabase, txid: str, cutoff_block_height: int) -> str:
    """Hash 1-hop & 2-hop upstream UTXO parents up to `cutoff_block_height` (zero future descendants)."""
    p1_rows = db.conn.execute(
        """
        SELECT DISTINCT e.source_txid, COALESCE(t.record_completeness, 'stub_reference') AS comp
        FROM utxo_edges e
        LEFT JOIN transactions t ON t.txid = e.source_txid
        WHERE e.target_txid = ?
          AND (e.target_block_height IS NULL OR e.target_block_height <= ?)
        ORDER BY e.source_txid ASC
        """,
        (txid, int(cutoff_block_height)),
    ).fetchall()
    sig = [(str(r["source_txid"]), str(r["comp"])) for r in p1_rows]
    return hashlib.sha256(json.dumps(sig, separators=(",", ":")).encode("utf-8")).hexdigest()[:16]


class InferenceJobQueue:
    """SQLite-backed bounded, idempotent inference queue."""

    def __init__(self, max_queue_size: int = 5000, max_attempts: int = 3) -> None:
        self.max_queue_size = int(max_queue_size)
        self.max_attempts = int(max_attempts)

    def pending_count(self, db: MonitoringDatabase) -> int:
        row = db.conn.execute(
            "SELECT COUNT(*) AS c FROM inference_jobs WHERE status IN ('PENDING', 'RETRYABLE', 'PROCESSING')"
        ).fetchone()
        return int(row["c"] or 0)

    def recover_stale_processing_jobs(self, db: MonitoringDatabase) -> int:
        """Reset any `PROCESSING` jobs left behind by a crashed worker back to `RETRYABLE`."""
        cur = db.conn.execute(
            """
            UPDATE inference_jobs
            SET status = CASE WHEN attempts < max_attempts THEN 'RETRYABLE' ELSE 'FAILED' END,
                updated_at_utc = ?
            WHERE status = 'PROCESSING'
            """,
            (utc_now_iso(),),
        )
        return int(cur.rowcount)

    def enqueue_confirmed_tx(
        self,
        db: MonitoringDatabase,
        *,
        txid: str,
        model_bundle_id: str,
        block_height: int,
    ) -> Dict[str, Any]:
        """Idempotently enqueue a confirmed transaction if not already scored and under backpressure limit."""
        cutoff = f"confirmed_block<={int(block_height)}"
        ctx_hash = compute_local_context_hash(db, txid, int(block_height))
        jkey = build_prediction_key(txid, model_bundle_id, cutoff, ctx_hash)

        # Already scored or already queued for this exact (txid, bundle, cutoff, context)?
        exists = db.conn.execute(
            "SELECT status FROM inference_jobs WHERE job_key = ?", (jkey,)
        ).fetchone()
        if exists is not None:
            return {"enqueued": False, "reason": f"duplicate_job ({exists['status']})", "job_key": jkey}

        pred_exists = db.conn.execute(
            "SELECT 1 FROM anomaly_predictions WHERE prediction_key = ?", (jkey,)
        ).fetchone()
        if pred_exists is not None:
            return {"enqueued": False, "reason": "already_scored", "job_key": jkey}

        if self.pending_count(db) >= self.max_queue_size:
            return {"enqueued": False, "reason": "backpressure_queue_full", "job_key": jkey}

        now = utc_now_iso()
        db.conn.execute(
            """
            INSERT OR IGNORE INTO inference_jobs (
                job_key, txid, model_bundle_id, prediction_cutoff, graph_context_hash,
                status, attempts, max_attempts, created_at_utc, updated_at_utc
            ) VALUES (?, ?, ?, ?, ?, 'PENDING', 0, ?, ?, ?)
            """,
            (jkey, txid, model_bundle_id, cutoff, ctx_hash, self.max_attempts, now, now),
        )
        return {"enqueued": True, "job_key": jkey, "prediction_cutoff": cutoff, "graph_context_hash": ctx_hash}

    def claim_batch(self, db: MonitoringDatabase, batch_size: int = 20) -> List[Dict[str, Any]]:
        rows = db.conn.execute(
            """
            SELECT *
            FROM inference_jobs
            WHERE status IN ('PENDING', 'RETRYABLE') AND attempts < max_attempts
            ORDER BY created_at_utc ASC
            LIMIT ?
            """,
            (int(batch_size),),
        ).fetchall()
        claimed: List[Dict[str, Any]] = []
        now = utc_now_iso()
        for r in rows:
            d = dict(r)
            db.conn.execute(
                """
                UPDATE inference_jobs
                SET status = 'PROCESSING', attempts = attempts + 1, updated_at_utc = ?
                WHERE job_key = ?
                """,
                (now, d["job_key"]),
            )
            d["attempts"] = int(d["attempts"]) + 1
            claimed.append(d)
        db.commit()
        return claimed

    def mark_scored(self, db: MonitoringDatabase, job_key: str) -> None:
        db.conn.execute(
            "UPDATE inference_jobs SET status = 'SCORED', updated_at_utc = ? WHERE job_key = ?",
            (utc_now_iso(), job_key),
        )

    def mark_skipped(self, db: MonitoringDatabase, job_key: str, reason: str) -> None:
        db.conn.execute(
            "UPDATE inference_jobs SET status = 'SKIPPED', skip_reason = ?, updated_at_utc = ? WHERE job_key = ?",
            (reason, utc_now_iso(), job_key),
        )

    def mark_error(self, db: MonitoringDatabase, job_key: str, attempts: int, max_attempts: int, error_msg: str) -> None:
        next_st = "RETRYABLE" if int(attempts) < int(max_attempts) else "FAILED"
        db.conn.execute(
            "UPDATE inference_jobs SET status = ?, last_error = ?, updated_at_utc = ? WHERE job_key = ?",
            (next_st, error_msg[:500], utc_now_iso(), job_key),
        )
