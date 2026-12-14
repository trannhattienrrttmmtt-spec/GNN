# -*- coding: utf-8 -*-
"""Section 15 — Automatic Frozen-Model Inference Worker (`inference_worker.py`).

Loads frozen `BitcoinConfirmedAnomalyScorer` ONCE per worker lifecycle and scores eligible
confirmed non-coinbase transactions from `inference_jobs` using strict causal 2-hop UTXO context.
Never uses heuristic fallback scores on model/feature failure and never includes future descendants.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd

from bitcoin_anomaly.inference import (
    BitcoinConfirmedAnomalyScorer,
    CoinbaseCohortRejectedError,
    EssentialFeaturesMissingError,
    UnconfirmedMempoolTxRejectedError,
)
from bitcoin_data.database import utc_now_iso
from bitcoin_monitor.alert_engine import AnomalyAlertEngine
from bitcoin_monitor.job_queue import InferenceJobQueue
from bitcoin_monitor.monitoring_database import MonitoringDatabase

ROOT = Path(__file__).resolve().parents[1]


class AutomaticInferenceWorker:
    """Persistent frozen-model scorer for the continuous monitoring pipeline."""

    def __init__(
        self,
        bundle_root: Optional[Path] = None,
        device: Optional[str] = None,
        max_queue_size: int = 5000,
    ) -> None:
        self.bundle_root = Path(bundle_root or (ROOT / "results" / "real_bitcoin_anomaly"))
        # Loaded ONCE and reused across all transactions!
        self.scorer = BitcoinConfirmedAnomalyScorer(
            bundle_root=self.bundle_root,
            device=device,
            verify_checksums=True,
        )
        self.alert_engine = AnomalyAlertEngine(self.bundle_root / "models" / "anomaly_calibration.json")
        self.queue = InferenceJobQueue(max_queue_size=max_queue_size)
        self.model_bundle_id = str(self.scorer.manifest["bundle_id"])
        self.schema_sha256 = str(self.scorer.manifest["inference_requirements"]["feature_schema_sha256"])

    @staticmethod
    def _extract_causal_2hop_tables_from_db(
        db: MonitoringDatabase,
        target_txid: str,
        cutoff_block_height: int,
    ) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """Extract exact 2-hop upstream causal subgraph `(g -> p -> target)` up to `cutoff_block_height`."""
        e1_rows = db.conn.execute(
            """
            SELECT DISTINCT source_txid, target_txid
            FROM utxo_edges
            WHERE target_txid = ?
              AND (target_block_height IS NULL OR target_block_height <= ?)
            """,
            (target_txid, int(cutoff_block_height)),
        ).fetchall()
        p1_list = sorted({str(r["source_txid"]) for r in e1_rows})

        e2_rows: List[Any] = []
        if p1_list:
            placeholders = ",".join("?" for _ in p1_list)
            e2_rows = db.conn.execute(
                f"""
                SELECT DISTINCT source_txid, target_txid
                FROM utxo_edges
                WHERE target_txid IN ({placeholders})
                  AND (target_block_height IS NULL OR target_block_height <= ?)
                """,
                p1_list + [int(cutoff_block_height)],
            ).fetchall()

        all_edges = [{"source_txid": str(r["source_txid"]), "target_txid": str(r["target_txid"])} for r in list(e1_rows) + list(e2_rows)]
        sub_txids = sorted({target_txid} | {e["source_txid"] for e in all_edges} | {e["target_txid"] for e in all_edges})

        ph = ",".join("?" for _ in sub_txids)
        meta_rows = [
            dict(r)
            for r in db.conn.execute(
                f"""
                SELECT txid, record_completeness, is_confirmed, is_coinbase, block_height
                FROM transactions
                WHERE txid IN ({ph})
                """,
                sub_txids,
            ).fetchall()
        ]
        snap_rows = [
            dict(r)
            for r in db.conn.execute(
                f"""
                SELECT txid, features_json
                FROM feature_snapshots
                WHERE observation_mode = 'confirmed_block' AND txid IN ({ph})
                """,
                sub_txids,
            ).fetchall()
        ]
        ft_records = []
        for r in snap_rows:
            d = json.loads(str(r["features_json"]))
            d["txid"] = str(r["txid"])
            ft_records.append(d)

        ft_df = pd.DataFrame(ft_records) if ft_records else pd.DataFrame(columns=["txid"])
        meta_df = pd.DataFrame(meta_rows)
        ed_df = pd.DataFrame(all_edges).drop_duplicates() if all_edges else pd.DataFrame(columns=["source_txid", "target_txid"])
        return ft_df, meta_df, ed_df

    def process_pending_batch(self, db: MonitoringDatabase, batch_size: int = 25) -> Dict[str, Any]:
        """Claim and score up to `batch_size` jobs from `inference_jobs`."""
        jobs = self.queue.claim_batch(db, batch_size=batch_size)
        scored_cnt = 0
        skipped_cnt = 0
        failed_cnt = 0
        alerts_created = 0
        latencies_ms: List[float] = []

        for job in jobs:
            txid = str(job["txid"])
            jkey = str(job["job_key"])
            cutoff = str(job["prediction_cutoff"])
            ctx_hash = str(job["graph_context_hash"])
            try:
                cutoff_h = int(cutoff.split("<=")[1]) if "<=" in cutoff else 10**9
                ft_df, meta_df, ed_df = self._extract_causal_2hop_tables_from_db(db, txid, cutoff_h)
                res = self.scorer.score_2hop_causal_subgraph(
                    target_txid=txid,
                    node_features_df=ft_df,
                    node_meta_df=meta_df,
                    dedup_edges_df=ed_df,
                )

                sage_s = res["scores"]["graphsage_autoencoder"]
                mlp_s = res["scores"]["mlp_autoencoder"]
                if_s = res["scores"]["isolation_forest"]
                ctx_info = res["graph_context_at_cutoff"]

                cls_info = self.alert_engine.classify_score(float(sage_s["raw_score"]))
                now = utc_now_iso()

                db.conn.execute(
                    """
                    INSERT OR IGNORE INTO anomaly_predictions (
                        prediction_key, txid, model_bundle_id, dataset_schema_version,
                        prediction_cutoff, graph_context_hash, block_height,
                        graphsage_score, graphsage_percentile,
                        mlp_score, mlp_percentile,
                        iforest_score, iforest_percentile,
                        alert_level, feature_completeness_ratio,
                        parents_1hop_full, parents_1hop_stub,
                        inference_latency_ms, top_residuals_json, scored_at_utc
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        jkey,
                        txid,
                        self.model_bundle_id,
                        self.schema_sha256,
                        cutoff,
                        ctx_hash,
                        int(res["block_height"]),
                        float(sage_s["raw_score"]),
                        float(sage_s["reference_percentile"]),
                        float(mlp_s["raw_score"]),
                        float(mlp_s["reference_percentile"]),
                        float(if_s["raw_score"]),
                        float(if_s["reference_percentile"]),
                        str(cls_info["alert_level"]),
                        1.0,
                        int(ctx_info["parents_1hop_full"]),
                        int(ctx_info["parents_1hop_stub"]),
                        float(res["inference_latency_ms"]),
                        json.dumps(res["top_feature_residuals_graphsage"], ensure_ascii=False),
                        now,
                    ),
                )
                al = self.alert_engine.evaluate_and_persist_alert(
                    db,
                    txid=txid,
                    prediction_key=jkey,
                    raw_score=float(sage_s["raw_score"]),
                    percentile=float(sage_s["reference_percentile"]),
                    model_bundle_id=self.model_bundle_id,
                    prediction_cutoff=cutoff,
                )
                if al is not None:
                    alerts_created += 1

                self.queue.mark_scored(db, jkey)
                scored_cnt += 1
                latencies_ms.append(float(res["inference_latency_ms"]))
            except (UnconfirmedMempoolTxRejectedError, CoinbaseCohortRejectedError, EssentialFeaturesMissingError) as exc:
                self.queue.mark_skipped(db, jkey, f"{type(exc).__name__}: {exc}")
                skipped_cnt += 1
            except Exception as exc:
                self.queue.mark_error(db, jkey, int(job["attempts"]), int(job["max_attempts"]), f"{type(exc).__name__}: {exc}")
                failed_cnt += 1
                db.log_system_event("inference_worker", "JOB_ERROR", f"Error scoring {txid}: {exc}", level="WARNING")
        db.commit()
        return {
            "claimed": len(jobs),
            "scored": scored_cnt,
            "skipped": skipped_cnt,
            "failed": failed_cnt,
            "alerts_created": alerts_created,
            "latencies_ms": latencies_ms,
        }
