# -*- coding: utf-8 -*-
"""Section 13 — Mempool Confirmation Transition Tracker (`confirmation_worker.py`).

Checks tracked `unconfirmed` transactions in SQLite:
- If newly confirmed at `block_height <= tip - confirmation_depth + 1`:
  fetches confirmed tx metadata, preserves the immutable `mempool_first_seen` snapshot,
  stores the new `confirmed_block` feature snapshot, logs `transaction_status_history`,
  and enqueues the transaction for automatic confirmed-block anomaly scoring!
- If HTTP 404 (dropped/replaced from mempool): records status history cleanly without crash.
"""
from __future__ import annotations

import time
from typing import Any, Dict

from bitcoin_api_client import TransactionNotFoundError
from bitcoin_data.config import CollectorHTTPClient
from bitcoin_data.feature_pipeline import compute_and_store_feature_snapshot
from bitcoin_monitor.job_queue import InferenceJobQueue
from bitcoin_monitor.monitoring_database import MonitoringDatabase
from bitcoin_transaction_parser import parse_transaction


class ConfirmationTransitionWorker:
    """Monitors unconfirmed mempool transactions until confirmation or eviction."""

    def __init__(
        self,
        client: CollectorHTTPClient,
        model_bundle_id: str,
        job_queue: InferenceJobQueue,
        confirmation_depth: int = 1,
        max_checks_per_cycle: int = 10,
    ) -> None:
        self.client = client
        self.model_bundle_id = str(model_bundle_id)
        self.job_queue = job_queue
        self.confirmation_depth = max(1, int(confirmation_depth))
        self.max_checks_per_cycle = max(1, int(max_checks_per_cycle))

    def check_pending_confirmations_once(self, db: MonitoringDatabase) -> Dict[str, Any]:
        rows = db.conn.execute(
            """
            SELECT txid, confirmation_state
            FROM transactions
            WHERE record_completeness = 'full'
              AND (is_confirmed = 0 OR confirmation_state = 'unconfirmed')
            ORDER BY updated_at_utc ASC
            LIMIT ?
            """,
            (self.max_checks_per_cycle,),
        ).fetchall()

        if not rows:
            return {"checked": 0, "newly_confirmed": 0, "not_currently_observed": 0}

        tip_height = int(self.client.get_tip_height())
        eligible_max_h = max(0, tip_height - self.confirmation_depth + 1)

        newly_confirmed = 0
        not_observed = 0

        for r in rows:
            txid = str(r["txid"])
            try:
                st = self.client.get_transaction_status(txid)
            except TransactionNotFoundError:
                db.record_status_transition(
                    txid=txid,
                    old_status=str(r["confirmation_state"]),
                    new_status="not_currently_observed",
                    provider_used=self.client.last_provider_used,
                    note="HTTP 404 when polling unconfirmed tx status (evicted or replaced).",
                )
                not_observed += 1
                continue

            if bool(st.get("confirmed", False)) and st.get("block_height") is not None:
                bh = int(st["block_height"])
                if bh > eligible_max_h:
                    continue  # Wait until confirmation_depth is satisfied
                raw_tx = self.client.get_transaction(txid)
                parsed = parse_transaction(raw_tx)
                db.upsert_parsed_transaction(
                    parsed,
                    cohort_role="target",
                    source_mode="live_mempool",
                    provider_used=self.client.last_provider_used,
                )
                compute_and_store_feature_snapshot(
                    db,
                    parsed,
                    observation_mode="confirmed_block",
                    prediction_cutoff_unix=float(parsed["block_time"] or time.time()),
                    prediction_cutoff_block_height=bh,
                )
                if not parsed["is_coinbase"]:
                    self.job_queue.enqueue_confirmed_tx(
                        db,
                        txid=txid,
                        model_bundle_id=self.model_bundle_id,
                        block_height=bh,
                    )
                newly_confirmed += 1

        db.commit()
        return {
            "checked": len(rows),
            "newly_confirmed": newly_confirmed,
            "not_currently_observed": not_observed,
        }
