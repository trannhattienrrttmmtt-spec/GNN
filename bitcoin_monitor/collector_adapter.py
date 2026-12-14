# -*- coding: utf-8 -*-
"""Section 13 — Continuous Collector Adapter (`collector_adapter.py`).

Reuses `bitcoin_data.config.CollectorHTTPClient`, `bitcoin_transaction_parser.parse_transaction`,
and `bitcoin_data.feature_pipeline.compute_and_store_feature_snapshot` to continuously ingest:
A. Live Mempool observations (NEVER scored by confirmed model while unconfirmed).
B. Newly Confirmed Blocks (paginated from checkpoint with configurable confirmation depth,
   TXID deduplication, reorg handling, and NO global total-transaction cap!).
"""
from __future__ import annotations

import json
import time
from typing import Any, Dict, List, Optional

from bitcoin_data.config import CollectorHTTPClient, ESPLORA_BLOCK_PAGE_SIZE
from bitcoin_data.database import utc_now_iso
from bitcoin_data.feature_pipeline import compute_and_store_feature_snapshot
from bitcoin_monitor.job_queue import InferenceJobQueue
from bitcoin_monitor.monitoring_database import MonitoringDatabase
from bitcoin_transaction_parser import parse_transaction

CONTINUOUS_CHECKPOINT_NAME = "phase6_continuous_monitor"


class ContinuousCollectorAdapter:
    """Polls mempool & newly confirmed blocks without any global transaction ceiling."""

    def __init__(
        self,
        client: CollectorHTTPClient,
        model_bundle_id: str,
        job_queue: InferenceJobQueue,
        confirmation_depth: int = 1,
        max_mempool_txs_per_cycle: int = 10,
        max_block_pages_per_cycle: int = 2,
    ) -> None:
        self.client = client
        self.model_bundle_id = str(model_bundle_id)
        self.job_queue = job_queue
        self.confirmation_depth = max(1, int(confirmation_depth))
        self.max_mempool_txs_per_cycle = max(1, int(max_mempool_txs_per_cycle))
        self.max_block_pages_per_cycle = max(1, int(max_block_pages_per_cycle))

    def _load_cursor(self, db: MonitoringDatabase) -> Dict[str, Any]:
        cp = db.load_checkpoint(CONTINUOUS_CHECKPOINT_NAME)
        if cp and cp.get("cursor"):
            return dict(cp["cursor"])
        return {
            "last_confirmed_height": None,
            "active_block_height": None,
            "active_block_hash": None,
            "active_page_start": 0,
            "total_mempool_observed": 0,
            "total_confirmed_ingested": 0,
        }

    def _save_cursor(self, db: MonitoringDatabase, cursor: Dict[str, Any], status: str = "RUNNING") -> None:
        db.save_checkpoint(
            collector_name=CONTINUOUS_CHECKPOINT_NAME,
            cursor=cursor,
            target_goal=None,  # Unbounded continuous monitoring!
            target_collected=int(cursor.get("total_confirmed_ingested", 0)),
            context_collected=int(cursor.get("total_mempool_observed", 0)),
            requests_made=int(self.client.requests_made),
            errors_count=0,
            status=status,
            resume_command="python run_bitcoin_monitor.py start",
        )

    def poll_live_mempool_once(self, db: MonitoringDatabase) -> Dict[str, Any]:
        """Observe newly seen mempool transactions; store immutable first-seen snapshot, NEVER score."""
        recent = self.client.get_mempool_recent()
        observed_new = 0
        skipped_dup = 0
        now_unix = time.time()

        for item in recent[: self.max_mempool_txs_per_cycle]:
            txid = str(item.get("txid", "")).lower()
            if not txid:
                continue
            existing = db.conn.execute(
                "SELECT record_completeness FROM transactions WHERE txid = ?", (txid,)
            ).fetchone()
            if existing is not None and str(existing["record_completeness"]) == "full":
                skipped_dup += 1
                continue

            try:
                raw_tx = self.client.get_transaction(txid)
            except Exception as exc:
                db.log_collection_error("phase6_mempool", txid, type(exc).__name__, None, str(exc))
                continue
            parsed = parse_transaction(raw_tx)
            is_conf = bool(parsed["is_confirmed"] and parsed["block_height"] is not None)
            db.upsert_parsed_transaction(
                parsed,
                cohort_role="target",
                source_mode="live_mempool",
                provider_used=self.client.last_provider_used,
                first_observed_mempool_unix=now_unix if not is_conf else None,
            )
            if not is_conf:
                compute_and_store_feature_snapshot(
                    db,
                    parsed,
                    observation_mode="mempool_first_seen",
                    prediction_cutoff_unix=now_unix,
                    prediction_cutoff_block_height=None,
                )
            else:
                # Transaction confirmed before we fetched its body -> compute confirmed snapshot & enqueue!
                compute_and_store_feature_snapshot(
                    db,
                    parsed,
                    observation_mode="confirmed_block",
                    prediction_cutoff_unix=float(parsed["block_time"] or now_unix),
                    prediction_cutoff_block_height=int(parsed["block_height"]),
                )
                if not parsed["is_coinbase"]:
                    self.job_queue.enqueue_confirmed_tx(
                        db,
                        txid=txid,
                        model_bundle_id=self.model_bundle_id,
                        block_height=int(parsed["block_height"]),
                    )
            observed_new += 1

        db.commit()
        return {"mempool_new_ingested": observed_new, "mempool_duplicates_skipped": skipped_dup}

    def poll_confirmed_blocks_once(self, db: MonitoringDatabase) -> Dict[str, Any]:
        """Collect pages from newly confirmed blocks at `tip_height - confirmation_depth + 1`."""
        cursor = self._load_cursor(db)
        tip_height = int(self.client.get_tip_height())
        eligible_height = max(0, tip_height - self.confirmation_depth + 1)

        if cursor["active_block_height"] is None:
            if cursor["last_confirmed_height"] is None:
                # Start from latest eligible confirmed block so we don't replay genesis!
                next_h = eligible_height
            elif int(cursor["last_confirmed_height"]) < eligible_height:
                next_h = int(cursor["last_confirmed_height"]) + 1
            else:
                return {
                    "tip_height": tip_height,
                    "eligible_height": eligible_height,
                    "confirmed_txs_ingested": 0,
                    "enqueued_jobs": 0,
                    "reorg_detected": False,
                }
            b_hash = self.client.get_block_hash(next_h)
            b_meta = self.client.get_block_metadata(b_hash)
            db.upsert_block(b_meta, provider_used=self.client.last_provider_used)
            cursor["active_block_height"] = next_h
            cursor["active_block_hash"] = b_hash
            cursor["active_page_start"] = 0

        cur_h = int(cursor["active_block_height"])
        cur_hash = str(cursor["active_block_hash"])
        reorg_detected = False

        # Reorg safety check before paginating
        b_status = self.client.get_block_status(cur_hash)
        if not bool(b_status.get("in_best_chain", True)):
            reorg_detected = True
            db.mark_block_reorged(cur_hash)
            db.log_system_event(
                "collector",
                "REORG_DETECTED",
                f"Block {cur_hash} at height #{cur_h} is no longer in best chain; switching to canonical block.",
                level="WARNING",
            )
            cur_hash = self.client.get_block_hash(cur_h)
            b_meta = self.client.get_block_metadata(cur_hash)
            db.upsert_block(b_meta, provider_used=self.client.last_provider_used)
            cursor["active_block_hash"] = cur_hash
            cursor["active_page_start"] = 0

        ingested = 0
        enqueued = 0
        for _ in range(self.max_block_pages_per_cycle):
            start_idx = int(cursor["active_page_start"])
            page_txs = self.client.get_block_txs_page(cur_hash, start_idx)
            if not page_txs:
                cursor["last_confirmed_height"] = cur_h
                cursor["active_block_height"] = None
                cursor["active_block_hash"] = None
                cursor["active_page_start"] = 0
                break

            for offset_i, raw_tx in enumerate(page_txs):
                parsed = parse_transaction(raw_tx)
                txid = str(parsed["txid"])
                tx_pos = start_idx + offset_i
                b_time = int(parsed["block_time"] or time.time())
                db.upsert_parsed_transaction(
                    parsed,
                    cohort_role="target",
                    source_mode="historical_block",
                    provider_used=self.client.last_provider_used,
                    tx_index_in_block=tx_pos,
                )
                compute_and_store_feature_snapshot(
                    db,
                    parsed,
                    observation_mode="confirmed_block",
                    prediction_cutoff_unix=float(b_time),
                    prediction_cutoff_block_height=cur_h,
                )
                ingested += 1
                if not parsed["is_coinbase"]:
                    enq = self.job_queue.enqueue_confirmed_tx(
                        db,
                        txid=txid,
                        model_bundle_id=self.model_bundle_id,
                        block_height=cur_h,
                    )
                    if enq.get("enqueued"):
                        enqueued += 1

            cursor["total_confirmed_ingested"] = int(cursor.get("total_confirmed_ingested", 0)) + len(page_txs)
            if len(page_txs) < ESPLORA_BLOCK_PAGE_SIZE:
                cursor["last_confirmed_height"] = cur_h
                cursor["active_block_height"] = None
                cursor["active_block_hash"] = None
                cursor["active_page_start"] = 0
                break
            cursor["active_page_start"] = start_idx + ESPLORA_BLOCK_PAGE_SIZE

        self._save_cursor(db, cursor, status="RUNNING")
        db.commit()
        return {
            "tip_height": tip_height,
            "eligible_height": eligible_height,
            "block_height_processed": cur_h,
            "confirmed_txs_ingested": ingested,
            "enqueued_jobs": enqueued,
            "reorg_detected": reorg_detected,
        }
