# -*- coding: utf-8 -*-
"""Phase 7 — Bounded Automatic Explanation Job Worker (`explanation_worker.py`).

Drains `explanation_jobs` with `status='QUEUED'` using the exact stored SQLite 2-hop
graph context (`explain_stored_prediction_from_db`) so:
1. High/Very-high anomaly alerts automatically transition `QUEUED -> GENERATING -> COMPLETED`.
2. Zero external API requests are used (100% local SQLite context matching the stored prediction).
3. Explanation results are persisted in `results/final_xai/cache/bitcoin_mainnet/` for instant UI display.
"""
from __future__ import annotations

from pathlib import Path
import time
from typing import Any, Dict, Optional

from bitcoin_monitor.monitoring_database import MonitoringDatabase, utc_now_iso

ROOT = Path(__file__).resolve().parents[1]
BTC_BUNDLE_ROOT = ROOT / "results" / "real_bitcoin_anomaly"
FINAL_XAI_CACHE = ROOT / "results" / "final_xai" / "cache" / "bitcoin_mainnet"


class ExplanationJobWorker:
    """Bounded worker that drains `QUEUED` explanation jobs from SQLite."""

    def __init__(
        self,
        *,
        bundle_root: Path = BTC_BUNDLE_ROOT,
        cache_dir: Path = FINAL_XAI_CACHE,
        device: Optional[str] = None,
    ) -> None:
        self.bundle_root = Path(bundle_root)
        self.cache_dir = Path(cache_dir)
        self.device = device
        self._explainer: Any = None

    def _get_explainer(self) -> Any:
        if self._explainer is None:
            from phase5_xai.bitcoin_xai import BitcoinMainnetXAIEngine
            from phase5_xai.online_bitcoin_xai import OnlineBitcoinTransactionExplainer

            engine = BitcoinMainnetXAIEngine(
                bundle_root=self.bundle_root,
                cache_dir=self.cache_dir,
                device=self.device,
                load_offline_v3_graph=False,
            )
            self._explainer = OnlineBitcoinTransactionExplainer(engine)
        return self._explainer

    @staticmethod
    def recover_interrupted_jobs(db: MonitoringDatabase) -> int:
        """Reset any `GENERATING` explanation jobs left behind by an abrupt crash back to `QUEUED`."""
        cur = db.conn.execute(
            "UPDATE explanation_jobs SET status = 'QUEUED' WHERE status = 'GENERATING'"
        )
        db.conn.execute(
            "UPDATE anomaly_alerts SET explanation_status = 'QUEUED' WHERE explanation_status = 'GENERATING'"
        )
        return int(cur.rowcount)

    def process_queued_batch(
        self,
        db: MonitoringDatabase,
        *,
        max_jobs: int = 3,
    ) -> Dict[str, Any]:
        """Process up to `max_jobs` QUEUED explanation jobs using exact SQLite context."""
        rows = db.conn.execute(
            """
            SELECT ej.txid, ej.model_bundle_id,
                   (SELECT ap.block_height
                    FROM anomaly_predictions ap
                    WHERE ap.txid = ej.txid AND ap.model_bundle_id = ej.model_bundle_id
                    ORDER BY ap.scored_at_utc DESC LIMIT 1) AS block_height
            FROM explanation_jobs ej
            WHERE ej.status = 'QUEUED'
            ORDER BY ej.requested_at_utc ASC
            LIMIT ?
            """,
            (int(max_jobs),),
        ).fetchall()

        if not rows:
            return {"claimed": 0, "completed": 0, "failed": 0, "latencies_ms": []}

        explainer = self._get_explainer()
        completed = 0
        failed = 0
        latencies_ms = []

        for r in rows:
            txid = str(r["txid"])
            bundle_id = str(r["model_bundle_id"])
            cutoff_h = int(r["block_height"]) if r["block_height"] is not None else None

            db.conn.execute(
                "UPDATE explanation_jobs SET status = 'GENERATING' WHERE txid = ? AND model_bundle_id = ?",
                (txid, bundle_id),
            )
            db.conn.execute(
                "UPDATE anomaly_alerts SET explanation_status = 'GENERATING' WHERE txid = ? AND model_bundle_id = ?",
                (txid, bundle_id),
            )
            db.commit()

            t0 = time.perf_counter()
            try:
                res = explainer.explain_stored_prediction_from_db(
                    db,
                    txid,
                    cutoff_block_height=cutoff_h,
                    use_cache=True,
                )
                elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                gnn_x = res.get("graphsage_xai") or {}
                cache_key = str(gnn_x.get("cache_key") or res.get("graph_context_hash") or "")
                now = utc_now_iso()
                db.conn.execute(
                    """
                    UPDATE explanation_jobs
                    SET status = 'COMPLETED', cache_key = ?, completed_at_utc = ?, elapsed_ms = ?, error_message = NULL
                    WHERE txid = ? AND model_bundle_id = ?
                    """,
                    (cache_key, now, elapsed_ms, txid, bundle_id),
                )
                db.conn.execute(
                    """
                    UPDATE anomaly_alerts
                    SET explanation_status = 'COMPLETED'
                    WHERE txid = ? AND model_bundle_id = ?
                    """,
                    (txid, bundle_id),
                )
                db.commit()
                completed += 1
                latencies_ms.append(elapsed_ms)
            except Exception as exc:
                elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                err_msg = f"{type(exc).__name__}: {exc}"[:500]
                db.conn.execute(
                    """
                    UPDATE explanation_jobs
                    SET status = 'FAILED', completed_at_utc = ?, elapsed_ms = ?, error_message = ?
                    WHERE txid = ? AND model_bundle_id = ?
                    """,
                    (utc_now_iso(), elapsed_ms, err_msg, txid, bundle_id),
                )
                db.conn.execute(
                    """
                    UPDATE anomaly_alerts
                    SET explanation_status = 'FAILED'
                    WHERE txid = ? AND model_bundle_id = ?
                    """,
                    (txid, bundle_id),
                )
                db.commit()
                failed += 1

        return {
            "claimed": len(rows),
            "completed": completed,
            "failed": failed,
            "latencies_ms": latencies_ms,
        }
