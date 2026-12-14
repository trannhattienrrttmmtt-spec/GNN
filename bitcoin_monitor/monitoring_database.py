# -*- coding: utf-8 -*-
"""Section 18 — Safe SQLite Schema Extension & Paginated Queries for Live Monitoring (`monitoring_database.py`).

Extends `BitcoinDatabase` (`data/bitcoin_live/bitcoin_transactions.sqlite3`) with 7 monitoring tables:
- monitoring_sessions
- inference_jobs
- anomaly_predictions
- anomaly_alerts
- explanation_jobs
- service_heartbeats
- system_events

Guarantees:
- Preserves all Phase 2 tables and data 100% untouched.
- Never modifies `results/real_bitcoin_anomaly/datasets/` (`v3_multiday`).
- Uses SQLite WAL mode + 15s busy timeout so Streamlit read-only queries never lock the collector.
- Uses bounded SQL `LIMIT/OFFSET` pagination so the dashboard never loads the full DB into RAM.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import sqlite3
from typing import Any, Dict, List, Optional, Tuple

from bitcoin_data.config import DEFAULT_DB_PATH
from bitcoin_data.database import BitcoinDatabase, utc_now_iso

MONITORING_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS monitoring_sessions (
    session_id TEXT PRIMARY KEY,
    pid INTEGER NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('STARTING', 'RUNNING', 'PAUSED', 'STOPPING', 'STOPPED', 'ERROR')),
    control_signal TEXT NOT NULL DEFAULT 'RUN' CHECK (control_signal IN ('RUN', 'PAUSE', 'STOP')),
    config_json TEXT NOT NULL,
    started_at_utc TEXT NOT NULL,
    updated_at_utc TEXT NOT NULL,
    stopped_at_utc TEXT,
    last_error TEXT
);

CREATE INDEX IF NOT EXISTS idx_mon_sessions_status ON monitoring_sessions(status, updated_at_utc);

CREATE TABLE IF NOT EXISTS inference_jobs (
    job_key TEXT PRIMARY KEY,
    txid TEXT NOT NULL,
    model_bundle_id TEXT NOT NULL,
    prediction_cutoff TEXT NOT NULL,
    graph_context_hash TEXT NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('PENDING', 'PROCESSING', 'SCORED', 'FAILED', 'SKIPPED', 'RETRYABLE')),
    attempts INTEGER NOT NULL DEFAULT 0,
    max_attempts INTEGER NOT NULL DEFAULT 3,
    skip_reason TEXT,
    last_error TEXT,
    created_at_utc TEXT NOT NULL,
    updated_at_utc TEXT NOT NULL,
    FOREIGN KEY (txid) REFERENCES transactions(txid) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_inf_jobs_status ON inference_jobs(status, updated_at_utc);
CREATE INDEX IF NOT EXISTS idx_inf_jobs_txid ON inference_jobs(txid);

CREATE TABLE IF NOT EXISTS anomaly_predictions (
    prediction_key TEXT PRIMARY KEY,
    txid TEXT NOT NULL,
    model_bundle_id TEXT NOT NULL,
    dataset_schema_version TEXT NOT NULL,
    prediction_cutoff TEXT NOT NULL,
    graph_context_hash TEXT NOT NULL,
    block_height INTEGER,
    graphsage_score REAL NOT NULL,
    graphsage_percentile REAL NOT NULL,
    mlp_score REAL,
    mlp_percentile REAL,
    iforest_score REAL,
    iforest_percentile REAL,
    alert_level TEXT NOT NULL,
    feature_completeness_ratio REAL NOT NULL,
    parents_1hop_full INTEGER NOT NULL DEFAULT 0,
    parents_1hop_stub INTEGER NOT NULL DEFAULT 0,
    inference_latency_ms REAL NOT NULL,
    top_residuals_json TEXT NOT NULL,
    scored_at_utc TEXT NOT NULL,
    FOREIGN KEY (txid) REFERENCES transactions(txid) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_anom_pred_txid ON anomaly_predictions(txid, scored_at_utc);
CREATE INDEX IF NOT EXISTS idx_anom_pred_level ON anomaly_predictions(alert_level, scored_at_utc);
CREATE INDEX IF NOT EXISTS idx_anom_pred_time ON anomaly_predictions(scored_at_utc);

CREATE TABLE IF NOT EXISTS anomaly_alerts (
    alert_id TEXT PRIMARY KEY,
    txid TEXT NOT NULL,
    prediction_key TEXT NOT NULL,
    created_at_utc TEXT NOT NULL,
    raw_score REAL NOT NULL,
    percentile REAL NOT NULL,
    threshold_value REAL NOT NULL,
    severity TEXT NOT NULL CHECK (severity IN ('Elevated anomaly', 'High anomaly', 'Very high anomaly')),
    model_bundle_id TEXT NOT NULL,
    prediction_cutoff TEXT NOT NULL,
    explanation_status TEXT NOT NULL DEFAULT 'NOT_GENERATED'
        CHECK (explanation_status IN ('NOT_GENERATED', 'QUEUED', 'GENERATING', 'COMPLETED', 'FAILED')),
    review_status TEXT NOT NULL DEFAULT 'UNREVIEWED'
        CHECK (review_status IN ('UNREVIEWED', 'ACKNOWLEDGED', 'DISMISSED')),
    review_note TEXT,
    reviewed_at_utc TEXT,
    FOREIGN KEY (txid) REFERENCES transactions(txid) ON DELETE CASCADE,
    FOREIGN KEY (prediction_key) REFERENCES anomaly_predictions(prediction_key) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_alerts_sev_time ON anomaly_alerts(severity, created_at_utc);
CREATE INDEX IF NOT EXISTS idx_alerts_txid ON anomaly_alerts(txid);
CREATE INDEX IF NOT EXISTS idx_alerts_review ON anomaly_alerts(review_status, created_at_utc);

CREATE TABLE IF NOT EXISTS explanation_jobs (
    txid TEXT NOT NULL,
    model_bundle_id TEXT NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('NOT_GENERATED', 'QUEUED', 'GENERATING', 'COMPLETED', 'FAILED')),
    cache_key TEXT,
    requested_at_utc TEXT NOT NULL,
    completed_at_utc TEXT,
    elapsed_ms REAL,
    error_message TEXT,
    PRIMARY KEY (txid, model_bundle_id),
    FOREIGN KEY (txid) REFERENCES transactions(txid) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_exp_jobs_status ON explanation_jobs(status, requested_at_utc);

CREATE TABLE IF NOT EXISTS service_heartbeats (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT NOT NULL,
    pid INTEGER NOT NULL,
    status TEXT NOT NULL,
    heartbeat_utc TEXT NOT NULL,
    observed_txs INTEGER NOT NULL DEFAULT 0,
    confirmed_txs INTEGER NOT NULL DEFAULT 0,
    scored_txs INTEGER NOT NULL DEFAULT 0,
    pending_jobs INTEGER NOT NULL DEFAULT 0,
    alerts_count INTEGER NOT NULL DEFAULT 0,
    api_requests INTEGER NOT NULL DEFAULT 0,
    api_errors INTEGER NOT NULL DEFAULT 0,
    mem_rss_mb REAL DEFAULT 0.0
);

CREATE INDEX IF NOT EXISTS idx_heartbeats_time ON service_heartbeats(heartbeat_utc);
CREATE INDEX IF NOT EXISTS idx_heartbeats_session ON service_heartbeats(session_id, id);

CREATE TABLE IF NOT EXISTS system_events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    event_time_utc TEXT NOT NULL,
    level TEXT NOT NULL CHECK (level IN ('INFO', 'WARNING', 'ERROR')),
    component TEXT NOT NULL,
    event_type TEXT NOT NULL,
    message TEXT NOT NULL,
    details_json TEXT
);

CREATE INDEX IF NOT EXISTS idx_sys_events_time ON system_events(event_time_utc);
"""

MONITORING_TABLE_NAMES = (
    "monitoring_sessions",
    "inference_jobs",
    "anomaly_predictions",
    "anomaly_alerts",
    "explanation_jobs",
    "service_heartbeats",
    "system_events",
)


class MonitoringDatabase(BitcoinDatabase):
    """Extends `BitcoinDatabase` with safe idempotent migrations and paginated monitoring queries."""

    def __init__(self, db_path: Path = DEFAULT_DB_PATH, readonly: bool = False) -> None:
        super().__init__(db_path=db_path, readonly=readonly)
        if not readonly:
            self.conn.execute("PRAGMA busy_timeout = 15000;")
            self.conn.executescript(MONITORING_SCHEMA_SQL)
            self.conn.commit()
        else:
            self.conn.execute("PRAGMA busy_timeout = 5000;")

    def has_monitoring_tables(self) -> bool:
        rows = self.conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table'"
        ).fetchall()
        existing = {str(r["name"]) for r in rows}
        return set(MONITORING_TABLE_NAMES).issubset(existing)

    def mark_block_reorged(self, block_hash: str) -> None:
        now = utc_now_iso()
        self.conn.execute(
            "UPDATE blocks SET in_best_chain = 0, reorg_detected = 1 WHERE block_hash = ?",
            (block_hash,),
        )
        self.conn.execute(
            "UPDATE transactions SET confirmation_state = 'reorg_orphaned', is_confirmed = 0, updated_at_utc = ? WHERE block_hash = ?",
            (now, block_hash),
        )
        self.commit()

    def log_collection_error(
        self,
        collector_name: str,
        endpoint_or_txid: str,
        error_type: str,
        http_status: Optional[int],
        error_message: str,
    ) -> None:
        self.conn.execute(
            """
            INSERT INTO collection_errors (
                collector_name, endpoint_or_txid, error_type, http_status, error_message, occurred_at_utc
            ) VALUES (?, ?, ?, ?, ?, ?)
            """,
            (collector_name, endpoint_or_txid, error_type, http_status, error_message[:500], utc_now_iso()),
        )

    def log_system_event(
        self,
        component: str,
        event_type: str,
        message: str,
        level: str = "INFO",
        details: Optional[Dict[str, Any]] = None,
    ) -> None:
        self.conn.execute(
            """
            INSERT INTO system_events (event_time_utc, level, component, event_type, message, details_json)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                utc_now_iso(),
                level.upper(),
                component,
                event_type,
                message,
                json.dumps(details, ensure_ascii=False) if details is not None else None,
            ),
        )

    def record_heartbeat(
        self,
        session_id: str,
        pid: int,
        status: str,
        observed_txs: int,
        confirmed_txs: int,
        scored_txs: int,
        pending_jobs: int,
        alerts_count: int,
        api_requests: int,
        api_errors: int,
        mem_rss_mb: float = 0.0,
    ) -> None:
        self.conn.execute(
            """
            INSERT INTO service_heartbeats (
                session_id, pid, status, heartbeat_utc,
                observed_txs, confirmed_txs, scored_txs, pending_jobs,
                alerts_count, api_requests, api_errors, mem_rss_mb
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                session_id,
                int(pid),
                status,
                utc_now_iso(),
                int(observed_txs),
                int(confirmed_txs),
                int(scored_txs),
                int(pending_jobs),
                int(alerts_count),
                int(api_requests),
                int(api_errors),
                float(mem_rss_mb),
            ),
        )

    def archive_old_heartbeats(self, retain_days: int = 14) -> int:
        """Explicitly prune stale heartbeat rows ONLY when caller configures retention policy."""
        cutoff = (datetime.now(timezone.utc) - timedelta(days=int(retain_days))).isoformat()
        cur = self.conn.execute("DELETE FROM service_heartbeats WHERE heartbeat_utc < ?", (cutoff,))
        self.conn.commit()
        return int(cur.rowcount)

    def get_dashboard_kpis(self) -> Dict[str, Any]:
        """Fast SQL-aggregated KPI summary without loading full tables into RAM."""
        tx_row = self.conn.execute(
            """
            SELECT
                COUNT(*) AS total_nodes,
                SUM(CASE WHEN record_completeness = 'full' THEN 1 ELSE 0 END) AS observed_full_txs,
                SUM(CASE WHEN record_completeness = 'full' AND is_confirmed = 1 THEN 1 ELSE 0 END) AS confirmed_txs,
                SUM(CASE WHEN record_completeness = 'full' AND (is_confirmed = 0 OR confirmation_state = 'unconfirmed') THEN 1 ELSE 0 END) AS unconfirmed_txs,
                SUM(CASE WHEN record_completeness = 'full' AND is_coinbase = 1 THEN 1 ELSE 0 END) AS coinbase_txs
            FROM transactions
            """
        ).fetchone()

        err_cnt = int(self.conn.execute("SELECT COUNT(*) AS c FROM collection_errors").fetchone()["c"])
        req_sum = int(
            self.conn.execute("SELECT COALESCE(SUM(requests_made), 0) AS s FROM collector_checkpoints").fetchone()["s"]
        )

        kpis: Dict[str, Any] = {
            "total_graph_nodes": int(tx_row["total_nodes"] or 0),
            "observed_txs": int(tx_row["observed_full_txs"] or 0),
            "confirmed_txs": int(tx_row["confirmed_txs"] or 0),
            "unconfirmed_txs": int(tx_row["unconfirmed_txs"] or 0),
            "coinbase_txs": int(tx_row["coinbase_txs"] or 0),
            "scored_txs": 0,
            "high_anomaly_alerts": 0,
            "total_alerts": 0,
            "pending_inference": 0,
            "failed_inference": 0,
            "api_request_count": req_sum,
            "api_error_count": err_cnt,
            "db_size_bytes": self.db_path.stat().st_size if self.db_path.is_file() else 0,
        }

        if self.has_monitoring_tables():
            kpis["scored_txs"] = int(
                self.conn.execute("SELECT COUNT(DISTINCT txid) AS c FROM anomaly_predictions").fetchone()["c"]
            )
            al_row = self.conn.execute(
                """
                SELECT
                    COUNT(*) AS total_alerts,
                    SUM(CASE WHEN severity IN ('High anomaly', 'Very high anomaly') THEN 1 ELSE 0 END) AS high_alerts
                FROM anomaly_alerts
                """
            ).fetchone()
            kpis["total_alerts"] = int(al_row["total_alerts"] or 0)
            kpis["high_anomaly_alerts"] = int(al_row["high_alerts"] or 0)

            jb_row = self.conn.execute(
                """
                SELECT
                    SUM(CASE WHEN status IN ('PENDING', 'RETRYABLE', 'PROCESSING') THEN 1 ELSE 0 END) AS pending_c,
                    SUM(CASE WHEN status = 'FAILED' THEN 1 ELSE 0 END) AS failed_c
                FROM inference_jobs
                """
            ).fetchone()
            kpis["pending_inference"] = int(jb_row["pending_c"] or 0)
            kpis["failed_inference"] = int(jb_row["failed_c"] or 0)

            hb_last = self.conn.execute(
                "SELECT api_requests FROM service_heartbeats ORDER BY id DESC LIMIT 1"
            ).fetchone()
            if hb_last is not None and int(hb_last["api_requests"] or 0) > kpis["api_request_count"]:
                kpis["api_request_count"] = int(hb_last["api_requests"])
        return kpis

    def get_paginated_live_transactions(
        self,
        page: int = 1,
        page_size: int = 25,
        status_filter: str = "ALL",
        search_txid: str = "",
    ) -> Tuple[List[Dict[str, Any]], int]:
        """Paginated SQL join of observed transactions with latest anomaly prediction and explanation status."""
        offset = max(0, (int(page) - 1) * int(page_size))
        where_clauses = ["t.record_completeness = 'full'"]
        params: List[Any] = []

        if status_filter == "CONFIRMED":
            where_clauses.append("t.is_confirmed = 1")
        elif status_filter == "UNCONFIRMED":
            where_clauses.append("(t.is_confirmed = 0 OR t.confirmation_state = 'unconfirmed')")
        elif status_filter == "SCORED" and self.has_monitoring_tables():
            where_clauses.append("EXISTS (SELECT 1 FROM anomaly_predictions p WHERE p.txid = t.txid)")

        if search_txid.strip():
            where_clauses.append("t.txid LIKE ?")
            params.append(f"%{search_txid.strip().lower()}%")

        where_sql = " AND ".join(where_clauses)
        total = int(
            self.conn.execute(f"SELECT COUNT(*) AS c FROM transactions t WHERE {where_sql}", params).fetchone()["c"]
        )

        if self.has_monitoring_tables():
            sql = f"""
                SELECT
                    t.txid,
                    COALESCE(t.first_observed_utc, t.ingested_at_utc) AS observed_time,
                    t.confirmation_state AS status,
                    t.block_height,
                    t.fee_sats,
                    t.input_count,
                    t.output_count,
                    t.is_coinbase,
                    p.graphsage_score AS anomaly_score,
                    p.graphsage_percentile AS anomaly_percentile,
                    COALESCE(p.alert_level, CASE WHEN t.is_coinbase = 1 THEN 'Coinbase (Excluded)' WHEN t.is_confirmed = 0 THEN 'Pending confirmation' ELSE 'Not yet scored' END) AS alert_level,
                    COALESCE(e.status, 'NOT_GENERATED') AS explanation_status,
                    p.scored_at_utc
                FROM transactions t
                LEFT JOIN (
                    SELECT p1.*
                    FROM anomaly_predictions p1
                    INNER JOIN (
                        SELECT txid, MAX(scored_at_utc) AS max_t
                        FROM anomaly_predictions
                        GROUP BY txid
                    ) p2 ON p1.txid = p2.txid AND p1.scored_at_utc = p2.max_t
                ) p ON p.txid = t.txid
                LEFT JOIN explanation_jobs e ON e.txid = t.txid
                WHERE {where_sql}
                ORDER BY COALESCE(p.scored_at_utc, t.updated_at_utc) DESC, COALESCE(t.block_height, 0) DESC
                LIMIT ? OFFSET ?
            """
        else:
            sql = f"""
                SELECT
                    t.txid,
                    COALESCE(t.first_observed_utc, t.ingested_at_utc) AS observed_time,
                    t.confirmation_state AS status,
                    t.block_height,
                    t.fee_sats,
                    t.input_count,
                    t.output_count,
                    t.is_coinbase,
                    NULL AS anomaly_score,
                    NULL AS anomaly_percentile,
                    'Not yet scored' AS alert_level,
                    'NOT_GENERATED' AS explanation_status,
                    NULL AS scored_at_utc
                FROM transactions t
                WHERE {where_sql}
                ORDER BY t.updated_at_utc DESC, COALESCE(t.block_height, 0) DESC
                LIMIT ? OFFSET ?
            """

        rows = [dict(r) for r in self.conn.execute(sql, params + [int(page_size), offset]).fetchall()]
        return rows, total

    def get_paginated_alerts(
        self,
        severity_filter: str = "ALL",
        review_filter: str = "ALL",
        search_txid: str = "",
        limit: int = 100,
    ) -> List[Dict[str, Any]]:
        if not self.has_monitoring_tables():
            return []
        where_clauses = ["1=1"]
        params: List[Any] = []
        if severity_filter != "ALL":
            where_clauses.append("severity = ?")
            params.append(severity_filter)
        if review_filter != "ALL":
            where_clauses.append("review_status = ?")
            params.append(review_filter)
        if search_txid.strip():
            where_clauses.append("txid LIKE ?")
            params.append(f"%{search_txid.strip().lower()}%")

        sql = f"""
            SELECT *
            FROM anomaly_alerts
            WHERE {' AND '.join(where_clauses)}
            ORDER BY created_at_utc DESC, raw_score DESC
            LIMIT ?
        """
        return [dict(r) for r in self.conn.execute(sql, params + [int(limit)]).fetchall()]
