"""Confirmation Status Transition & Chain Reorganization Tracker (`confirmation_tracker.py`).

Tracks:
1. Mempool `unconfirmed -> confirmed` transitions via `GET /tx/{txid}/status`
   (recording transition in `transaction_status_history` WITHOUT mutating frozen
   `mempool_first_seen` feature snapshots!).
2. Stored `blocks` chain-reorganization checks via `GET /block-height/{height}`
   (`confirmed -> reorg_orphaned` when canonical block hash at `height` changes).
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional

from bitcoin_api_client import BitcoinAPIError, TransactionNotFoundError
from bitcoin_data.config import CollectorHTTPClient, validate_block_hash
from bitcoin_data.database import BitcoinDatabase, utc_now_iso


class ConfirmationTracker:
    """Polite status & reorganization tracker for collected Bitcoin transactions."""

    def __init__(self, db: BitcoinDatabase, client: CollectorHTTPClient) -> None:
        self.db = db
        self.client = client

    def verify_stored_blocks_for_reorg(self) -> Dict[str, Any]:
        """Re-check canonical hashes of stored best-chain blocks to detect reorganizations."""
        blocks = self.db.get_best_chain_blocks()
        checked = 0
        reorgs_detected = 0
        orphaned_txs = 0
        reorg_heights: List[int] = []

        for blk in blocks:
            if self.client.remaining_budget() == 0:
                break
            height = int(blk["block_height"])
            stored_hash = str(blk["block_hash"]).lower()
            canonical_hash = self.client.get_block_hash(height)
            checked += 1
            if canonical_hash != stored_hash:
                reorgs_detected += 1
                reorg_heights.append(height)
                orphaned_txs += self.db.mark_block_reorganized(
                    orphaned_block_hash=stored_hash,
                    replacement_block_hash=canonical_hash,
                    provider_used=self.client.last_provider_used,
                )

        self.db.commit()
        return {
            "blocks_checked": checked,
            "reorgs_detected": reorgs_detected,
            "reorg_heights": reorg_heights,
            "orphaned_transactions_marked": orphaned_txs,
        }

    def poll_unconfirmed_transactions(self, max_check: int = 50) -> Dict[str, Any]:
        """Check status of unconfirmed mempool transactions and log transitions.

        Anti-Leakage Rule:
        - Updating `transactions.is_confirmed` and `transaction_status_history` NEVER modifies
          existing `feature_snapshots` where `observation_mode = 'mempool_first_seen'`.
        """
        rows = self.db.conn.execute(
            """
            SELECT txid, confirmation_state
            FROM transactions
            WHERE record_completeness = 'full' AND confirmation_state = 'unconfirmed'
            ORDER BY first_observed_mempool_unix ASC
            LIMIT ?
            """,
            (max(1, int(max_check)),),
        ).fetchall()

        checked = 0
        newly_confirmed = 0
        dropped_not_found = 0
        now_utc = utc_now_iso()

        for r in rows:
            if self.client.remaining_budget() == 0:
                break
            txid = str(r["txid"])
            old_state = str(r["confirmation_state"])
            try:
                st = self.client.get_transaction_status(txid)
                checked += 1
            except TransactionNotFoundError:
                dropped_not_found += 1
                self.db.conn.execute(
                    """
                    INSERT INTO transaction_status_history (
                        txid, old_status, new_status, observed_at_utc, provider_used, note
                    ) VALUES (?, ?, 'evicted_or_not_found_404', ?, ?, 'HTTP 404 during confirmation check')
                    """,
                    (txid, old_state, now_utc, self.client.last_provider_used),
                )
                continue
            except BitcoinAPIError as exc:
                self.db.log_error(
                    collector_name="confirmation_tracker",
                    endpoint_or_txid=txid,
                    error_type=exc.__class__.__name__,
                    http_status=None,
                    error_message=str(exc),
                )
                break

            if bool(st.get("confirmed", False)):
                b_height = int(st["block_height"]) if isinstance(st.get("block_height"), int) else None
                b_hash_raw = st.get("block_hash")
                b_hash = validate_block_hash(b_hash_raw) if isinstance(b_hash_raw, str) and len(b_hash_raw) == 64 else None
                b_time = int(st["block_time"]) if isinstance(st.get("block_time"), int) else None

                self.db.conn.execute(
                    """
                    UPDATE transactions
                    SET is_confirmed = 1,
                        confirmation_state = 'confirmed',
                        block_hash = COALESCE(?, block_hash),
                        block_height = COALESCE(?, block_height),
                        block_time_unix = COALESCE(?, block_time_unix),
                        updated_at_utc = ?
                    WHERE txid = ?
                    """,
                    (b_hash, b_height, b_time, now_utc, txid),
                )
                self.db.conn.execute(
                    """
                    UPDATE utxo_edges
                    SET target_is_confirmed = 1,
                        target_block_height = COALESCE(?, target_block_height),
                        target_block_time_unix = COALESCE(?, target_block_time_unix)
                    WHERE target_txid = ?
                    """,
                    (b_height, b_time, txid),
                )
                self.db.conn.execute(
                    """
                    INSERT INTO transaction_status_history (
                        txid, old_status, new_status, block_hash, block_height,
                        block_time_unix, observed_at_utc, provider_used, note
                    ) VALUES (?, ?, 'confirmed', ?, ?, ?, ?, ?, 'Mempool -> Confirmed transition observed')
                    """,
                    (txid, old_state, b_hash, b_height, b_time, now_utc, self.client.last_provider_used),
                )
                newly_confirmed += 1

        self.db.commit()
        return {
            "checked_unconfirmed": checked,
            "newly_confirmed": newly_confirmed,
            "not_found_404": dropped_not_found,
        }
