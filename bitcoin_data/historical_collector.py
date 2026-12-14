"""Confirmed Block Historical Bitcoin Collector (`historical_collector.py`).

Implements Section B4 & B11:
1. Queries current tip height (`GET /blocks/tip/height`).
2. Selects consecutive confirmed blocks at safe confirmation depth (`>= min_confirmations`).
3. Fetches block metadata (`GET /block/{hash}`) and paginates transactions (`GET /block/{hash}/txs/{start_index}`,
   25 transactions/page) instead of issuing 1 HTTP call per transaction.
4. Parses integer-satoshi transaction inputs/outputs via Phase 1 `parse_transaction`.
5. Persists transactions, inputs, outputs, directed UTXO edges, and `confirmed_block` feature snapshots.
6. Commits atomically per page and updates `collector_checkpoints`.
7. Checks stored block hashes on resume to detect and handle chain reorganizations.
8. Supports graceful `Ctrl+C` (`SIGINT`) shutdown without data corruption or duplicate rows on resume.
"""
from __future__ import annotations

import math
import signal
import time
from typing import Any, Callable, Dict, List, Optional, Set

from bitcoin_api_client import BitcoinAPIError, RateLimitExceededError
from bitcoin_transaction_parser import TransactionParseError, parse_transaction
from bitcoin_data.config import (
    CollectorHTTPClient,
    CollectorLimits,
    ESPLORA_BLOCK_PAGE_SIZE,
)
from bitcoin_data.confirmation_tracker import ConfirmationTracker
from bitcoin_data.database import BitcoinDatabase, utc_now_iso
from bitcoin_data.feature_pipeline import compute_and_store_feature_snapshot


class HistoricalBlockCollector:
    """Paginated, resumable, reorg-aware confirmed block collector."""

    COLLECTOR_NAME = "historical_confirmed"

    def __init__(
        self,
        db: BitcoinDatabase,
        client: CollectorHTTPClient,
        limits: Optional[CollectorLimits] = None,
        stop_check: Optional[Callable[[], bool]] = None,
    ) -> None:
        self.db = db
        self.client = client
        self.limits = limits or CollectorLimits()
        self._external_stop_check = stop_check
        self._sigint_received = False

    def _should_stop(self, start_monotonic: float) -> Optional[str]:
        if self._sigint_received:
            return "SIGINT_CTRL_C"
        if self._external_stop_check is not None and self._external_stop_check():
            return "EXTERNAL_STOP_SIGNAL"
        if (
            self.limits.max_runtime_seconds is not None
            and (time.monotonic() - start_monotonic) >= float(self.limits.max_runtime_seconds)
        ):
            return "MAX_RUNTIME_REACHED"
        if self.client.remaining_budget() == 0:
            return "MAX_REQUESTS_REACHED"
        return None

    def _build_resume_cmd(self, target: int) -> str:
        db_arg = f' --db "{self.db.db_path}"' if "bitcoin_transactions.sqlite3" not in str(self.db.db_path) else ""
        return f"python collect_bitcoin_data.py historical --target {int(target)} --resume{db_arg}"

    def collect(
        self,
        target_transactions: int = 10_000,
        resume: bool = True,
        start_height: Optional[int] = None,
        complete_final_block: bool = False,
    ) -> Dict[str, Any]:
        """Collect up to `target_transactions` unbiased confirmed Bitcoin transactions."""
        target_goal = max(1, int(target_transactions))
        t0 = time.monotonic()
        started_utc = utc_now_iso()
        errors_in_run = 0
        stop_reason = "COMPLETED"

        prev_handler = signal.getsignal(signal.SIGINT)

        def _handle_sigint(signum: int, frame: Any) -> None:
            self._sigint_received = True

        try:
            signal.signal(signal.SIGINT, _handle_sigint)
        except ValueError:
            # Non-main thread (e.g., inside test worker)
            prev_handler = None

        try:
            # 1. On resume, verify previously stored blocks for chain reorganization
            reorg_report = {"blocks_checked": 0, "reorgs_detected": 0, "reorg_heights": [], "orphaned_transactions_marked": 0}
            saved_ckpt = self.db.load_checkpoint(self.COLLECTOR_NAME) if resume else None
            if resume and len(self.db.get_best_chain_blocks()) > 0:
                tracker = ConfirmationTracker(self.db, self.client)
                reorg_report = tracker.verify_stored_blocks_for_reorg()

            tip_height = self.client.get_tip_height()
            max_safe_height = max(0, tip_height - max(1, int(self.limits.min_confirmations)))

            # Determine starting block & page cursor
            cursor: Dict[str, Any] = {}
            if saved_ckpt is not None and isinstance(saved_ckpt.get("cursor"), dict):
                cursor = dict(saved_ckpt["cursor"])
                # If a reorg invalidated our in-progress block, clear current_block_hash so it re-fetches canonical
                if reorg_report["reorgs_detected"] > 0 and cursor.get("current_height") in reorg_report["reorg_heights"]:
                    cursor["current_block_hash"] = None
                    cursor["next_start_index"] = 0

            already_target = self.db.count_target_transactions(confirmed_only=True)
            if already_target >= target_goal and not cursor.get("finishing_block"):
                resume_cmd = self._build_resume_cmd(target_goal)
                self.db.save_checkpoint(
                    collector_name=self.COLLECTOR_NAME,
                    cursor=cursor,
                    target_goal=target_goal,
                    target_collected=already_target,
                    context_collected=self.db.count_context_nodes(),
                    requests_made=self.client.requests_made,
                    errors_count=errors_in_run,
                    status="COMPLETED",
                    resume_command=resume_cmd,
                    started_at_utc=started_utc,
                )
                return {
                    "status": "COMPLETED",
                    "stop_reason": "TARGET_ALREADY_SATISFIED",
                    "tip_height": tip_height,
                    "max_safe_height": max_safe_height,
                    "target_goal": target_goal,
                    "target_collected": already_target,
                    "context_nodes": self.db.count_context_nodes(),
                    "requests_made": self.client.requests_made,
                    "errors_count": errors_in_run,
                    "reorg_check": reorg_report,
                    "resume_command": resume_cmd,
                }

            # Choose consecutive block cursor chronologically so intra-window UTXO parents precede spenders
            if "current_height" in cursor and cursor["current_height"] is not None:
                current_height = int(cursor["current_height"])
                next_start_idx = int(cursor.get("next_start_index", 0))
                anchor_low_height = int(cursor.get("anchor_low_height", current_height))
            elif start_height is not None:
                current_height = min(int(start_height), max_safe_height)
                next_start_idx = 0
                anchor_low_height = current_height
            else:
                remaining = max(1, target_goal - already_target)
                est_blocks = max(2, min(20, int(math.ceil(remaining / 2200.0)) + 2))
                current_height = max(0, max_safe_height - est_blocks + 1)
                next_start_idx = 0
                anchor_low_height = current_height

            visited_heights: Set[int] = {
                int(b["block_height"])
                for b in self.db.get_best_chain_blocks()
                if b["block_height"] != current_height
            }

            while True:
                sig = self._should_stop(t0)
                if sig is not None:
                    stop_reason = sig
                    break

                already_target = self.db.count_target_transactions(confirmed_only=True)
                if already_target >= target_goal and next_start_idx == 0:
                    stop_reason = "COMPLETED"
                    break

                # Pick next unvisited safe block height if current_height was already completed or exceeds max_safe_height
                if current_height > max_safe_height or (current_height in visited_heights and next_start_idx == 0):
                    # Step backward below anchor_low_height if we reached max_safe_height before hitting target_goal
                    candidate_down = anchor_low_height - 1
                    while candidate_down in visited_heights and candidate_down >= 0:
                        candidate_down -= 1
                    if candidate_down < 0:
                        stop_reason = "NO_MORE_BLOCKS_AVAILABLE"
                        break
                    current_height = candidate_down
                    anchor_low_height = min(anchor_low_height, current_height)
                    next_start_idx = 0

                # Fetch canonical block hash & metadata
                block_hash = self.client.get_block_hash(current_height)
                if (
                    cursor.get("current_height") == current_height
                    and cursor.get("current_block_hash")
                    and str(cursor["current_block_hash"]) != block_hash
                ):
                    # Reorg occurred mid-block! Mark old hash reorganized and restart block from index 0
                    self.db.mark_block_reorganized(
                        orphaned_block_hash=str(cursor["current_block_hash"]),
                        replacement_block_hash=block_hash,
                        provider_used=self.client.last_provider_used,
                    )
                    next_start_idx = 0

                block_meta = self.client.get_block_metadata(block_hash)
                # Also verify prev_block_hash continuity if height - 1 is stored in best chain
                prev_blk_row = self.db.conn.execute(
                    "SELECT block_hash FROM blocks WHERE block_height = ? AND in_best_chain = 1",
                    (current_height - 1,),
                ).fetchone()
                if (
                    prev_blk_row is not None
                    and isinstance(block_meta.get("previousblockhash"), str)
                    and str(prev_blk_row["block_hash"]).lower() != str(block_meta["previousblockhash"]).lower()
                ):
                    # Parent block reorg detected via previousblockhash mismatch!
                    self.db.mark_block_reorganized(
                        orphaned_block_hash=str(prev_blk_row["block_hash"]),
                        replacement_block_hash=str(block_meta["previousblockhash"]),
                        provider_used=self.client.last_provider_used,
                    )

                self.db.upsert_block(block_meta, provider_used=self.client.last_provider_used, commit=True)
                tx_count_in_block = int(block_meta["tx_count"])
                block_ts = int(block_meta["timestamp"])

                # Paginate block transactions (25 per page)
                block_aborted = False
                while next_start_idx < tx_count_in_block:
                    sig = self._should_stop(t0)
                    if sig is not None:
                        stop_reason = sig
                        block_aborted = True
                        break

                    already_target = self.db.count_target_transactions(confirmed_only=True)
                    if already_target >= target_goal and not complete_final_block:
                        stop_reason = "COMPLETED"
                        block_aborted = True
                        break

                    page_txs = self.client.get_block_txs_page(block_hash, next_start_idx)
                    if not page_txs:
                        break

                    try:
                        for offset, raw_tx in enumerate(page_txs):
                            tx_idx = next_start_idx + offset
                            # Inject confirmed block header metadata if raw_tx status is minimal
                            raw_status = dict(raw_tx.get("status") or {})
                            raw_status["confirmed"] = True
                            raw_status.setdefault("block_height", current_height)
                            raw_status.setdefault("block_hash", block_hash)
                            raw_status.setdefault("block_time", block_ts)

                            try:
                                parsed = parse_transaction(raw_tx, raw_status=raw_status)
                            except (TransactionParseError, ValueError) as p_err:
                                errors_in_run += 1
                                self.db.log_error(
                                    collector_name=self.COLLECTOR_NAME,
                                    endpoint_or_txid=str(raw_tx.get("txid", f"block_{current_height}_idx_{tx_idx}")),
                                    error_type="PARSE_ERROR",
                                    http_status=None,
                                    error_message=str(p_err),
                                )
                                continue

                            # Unbiased cohort assignment: target until target_goal is reached, then context_only
                            role = "target" if already_target < target_goal else "context_only"
                            res = self.db.upsert_parsed_transaction(
                                parsed_tx=parsed,
                                cohort_role=role,
                                source_mode="historical_block",
                                provider_used=self.client.last_provider_used,
                                tx_index_in_block=tx_idx,
                                first_observed_mempool_unix=None,  # Strictly NULL for historical txs!
                                max_context_nodes=self.limits.max_context_nodes,
                            )
                            if role == "target" and res["is_new_full"]:
                                already_target += 1
                            elif role == "target":
                                # Recount exact DB target count if upgraded an existing context node
                                already_target = self.db.count_target_transactions(confirmed_only=True)

                            compute_and_store_feature_snapshot(
                                db=self.db,
                                parsed_tx=parsed,
                                observation_mode="confirmed_block",
                                prediction_cutoff_unix=float(block_ts),
                                prediction_cutoff_block_height=current_height,
                            )

                        next_start_idx += ESPLORA_BLOCK_PAGE_SIZE
                        cursor = {
                            "current_height": current_height,
                            "current_block_hash": block_hash,
                            "next_start_index": next_start_idx if next_start_idx < tx_count_in_block else 0,
                            "anchor_low_height": anchor_low_height,
                            "finishing_block": bool(complete_final_block and next_start_idx < tx_count_in_block),
                        }
                        self.db.save_checkpoint(
                            collector_name=self.COLLECTOR_NAME,
                            cursor=cursor,
                            target_goal=target_goal,
                            target_collected=self.db.count_target_transactions(confirmed_only=True),
                            context_collected=self.db.count_context_nodes(),
                            requests_made=self.client.requests_made,
                            errors_count=errors_in_run,
                            status="IN_PROGRESS",
                            resume_command=self._build_resume_cmd(target_goal),
                            started_at_utc=started_utc,
                            commit=True,  # Atomic commit of the entire 25-tx page + checkpoint!
                        )
                    except Exception:
                        self.db.rollback()
                        raise

                if block_aborted:
                    break

                # Block completed cleanly; advance to next consecutive block height
                visited_heights.add(current_height)
                current_height += 1
                next_start_idx = 0
                cursor["current_height"] = current_height
                cursor["current_block_hash"] = None
                cursor["next_start_index"] = 0
                cursor["finishing_block"] = False

        except RateLimitExceededError as rl_err:
            errors_in_run += 1
            stop_reason = "RATE_LIMIT_OR_BUDGET_REACHED"
            self.db.log_error(
                collector_name=self.COLLECTOR_NAME,
                endpoint_or_txid=None,
                error_type="RATE_LIMIT_STOP",
                http_status=429 if "429" in str(rl_err) else None,
                error_message=str(rl_err),
                commit=True,
            )
        except BitcoinAPIError as api_err:
            errors_in_run += 1
            stop_reason = f"API_ERROR: {api_err.__class__.__name__}"
            self.db.log_error(
                collector_name=self.COLLECTOR_NAME,
                endpoint_or_txid=None,
                error_type=api_err.__class__.__name__,
                http_status=None,
                error_message=str(api_err),
                commit=True,
            )
        finally:
            if prev_handler is not None:
                try:
                    signal.signal(signal.SIGINT, prev_handler)
                except ValueError:
                    pass

        final_target = self.db.count_target_transactions(confirmed_only=True)
        final_ctx = self.db.count_context_nodes()
        final_status = "COMPLETED" if final_target >= target_goal else f"PAUSED_{stop_reason}"
        resume_cmd = self._build_resume_cmd(target_goal)

        existing_ck = self.db.load_checkpoint(self.COLLECTOR_NAME)
        final_cursor = existing_ck["cursor"] if existing_ck else {}
        self.db.save_checkpoint(
            collector_name=self.COLLECTOR_NAME,
            cursor=final_cursor,
            target_goal=target_goal,
            target_collected=final_target,
            context_collected=final_ctx,
            requests_made=self.client.requests_made,
            errors_count=errors_in_run,
            status=final_status,
            resume_command=resume_cmd,
            started_at_utc=started_utc,
            commit=True,
        )

        return {
            "status": final_status,
            "stop_reason": stop_reason,
            "target_goal": target_goal,
            "target_collected": final_target,
            "context_nodes": final_ctx,
            "requests_made": self.client.requests_made,
            "errors_count": errors_in_run,
            "elapsed_seconds": round(time.monotonic() - t0, 2),
            "resume_command": resume_cmd,
        }
