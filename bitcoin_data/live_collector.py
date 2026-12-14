"""Live Mempool Collector (`live_collector.py`).

Implements Section B5 & B11:
- Polls `GET /mempool/recent` (verified Esplora REST endpoint) and fetches full JSON via `GET /tx/{txid}`
  for unseen transactions.
- Strictly deduplicates by `txid` across memory and SQLite.
- Records `first_observed_mempool_unix` (explicitly documented as provider-observed timestamp,
  NEVER claimed to be global network broadcast time or 100% global mempool coverage).
- Logs collection gaps (`COLLECTION_GAP`) whenever polling is delayed or reconnects after an error.
- Enforces `--max-txs`, `--max-runtime`, `--max-requests`, `--poll-interval`, and graceful `Ctrl+C` shutdown.
"""
from __future__ import annotations

import signal
import time
from typing import Any, Callable, Dict, Optional, Set

from bitcoin_api_client import BitcoinAPIError, RateLimitExceededError, TransactionNotFoundError
from bitcoin_transaction_parser import TransactionParseError, parse_transaction
from bitcoin_data.config import CollectorHTTPClient, CollectorLimits
from bitcoin_data.confirmation_tracker import ConfirmationTracker
from bitcoin_data.database import BitcoinDatabase, utc_now_iso
from bitcoin_data.feature_pipeline import compute_and_store_feature_snapshot


class LiveMempoolCollector:
    """Bounded, deduplicated REST mempool collector with gap logging and resume support."""

    COLLECTOR_NAME = "live_mempool"

    def __init__(
        self,
        db: BitcoinDatabase,
        client: CollectorHTTPClient,
        limits: Optional[CollectorLimits] = None,
        sleep_fn: Callable[[float], None] = time.sleep,
        wall_clock_fn: Callable[[], float] = time.time,
        stop_check: Optional[Callable[[], bool]] = None,
    ) -> None:
        self.db = db
        self.client = client
        self.limits = limits or CollectorLimits()
        self._sleep = sleep_fn
        self._wall_clock = wall_clock_fn
        self._external_stop_check = stop_check
        self._sigint_received = False

    def _build_resume_cmd(self, max_txs: Optional[int]) -> str:
        tx_flag = f" --max-txs {int(max_txs)}" if max_txs is not None else ""
        return f"python collect_bitcoin_data.py live{tx_flag} --resume"

    def collect(
        self,
        max_new_transactions: Optional[int] = 50,
        resume: bool = True,
        track_confirmations: bool = True,
    ) -> Dict[str, Any]:
        t0 = time.monotonic()
        started_utc = utc_now_iso()
        new_mempool_txs = 0
        duplicate_skips = 0
        errors_in_run = 0
        gaps_logged = 0
        polls_completed = 0
        stop_reason = "COMPLETED"

        prev_handler = signal.getsignal(signal.SIGINT)

        def _handle_sigint(signum: int, frame: Any) -> None:
            self._sigint_received = True

        try:
            signal.signal(signal.SIGINT, _handle_sigint)
        except ValueError:
            prev_handler = None

        seen_txids: Set[str] = {
            str(r["txid"])
            for r in self.db.conn.execute(
                "SELECT txid FROM transactions WHERE record_completeness = 'full'"
            ).fetchall()
        }

        last_poll_wall: Optional[float] = None
        if resume:
            ck = self.db.load_checkpoint(self.COLLECTOR_NAME)
            if ck and isinstance(ck.get("cursor"), dict) and ck["cursor"].get("last_poll_unix"):
                prev_poll = float(ck["cursor"]["last_poll_unix"])
                gap_sec = self._wall_clock() - prev_poll
                if gap_sec > max(15.0, 3.0 * float(self.limits.poll_interval_seconds)):
                    gaps_logged += 1
                    self.db.log_error(
                        collector_name=self.COLLECTOR_NAME,
                        endpoint_or_txid="/mempool/recent",
                        error_type="COLLECTION_GAP",
                        http_status=None,
                        error_message=f"Collection gap of {gap_sec:.1f}s detected on resume before polling.",
                        commit=True,
                    )

        try:
            while True:
                if self._sigint_received:
                    stop_reason = "SIGINT_CTRL_C"
                    break
                if self._external_stop_check is not None and self._external_stop_check():
                    stop_reason = "EXTERNAL_STOP_SIGNAL"
                    break
                if max_new_transactions is not None and new_mempool_txs >= int(max_new_transactions):
                    stop_reason = "MAX_TXS_REACHED"
                    break
                if (
                    self.limits.max_runtime_seconds is not None
                    and (time.monotonic() - t0) >= float(self.limits.max_runtime_seconds)
                ):
                    stop_reason = "MAX_RUNTIME_REACHED"
                    break
                if self.client.remaining_budget() == 0:
                    stop_reason = "MAX_REQUESTS_REACHED"
                    break

                now_wall = self._wall_clock()
                if last_poll_wall is not None:
                    delta = now_wall - last_poll_wall
                    if delta > max(15.0, 3.0 * float(self.limits.poll_interval_seconds)):
                        gaps_logged += 1
                        self.db.log_error(
                            collector_name=self.COLLECTOR_NAME,
                            endpoint_or_txid="/mempool/recent",
                            error_type="COLLECTION_GAP",
                            http_status=None,
                            error_message=f"Inter-poll delay of {delta:.1f}s exceeded expected interval.",
                            commit=True,
                        )
                last_poll_wall = now_wall

                try:
                    recent_items = self.client.get_mempool_recent()
                    polls_completed += 1
                except RateLimitExceededError as rl_err:
                    errors_in_run += 1
                    stop_reason = "RATE_LIMIT_OR_BUDGET_REACHED"
                    self.db.log_error(
                        collector_name=self.COLLECTOR_NAME,
                        endpoint_or_txid="/mempool/recent",
                        error_type="RATE_LIMIT_STOP",
                        http_status=429 if "429" in str(rl_err) else None,
                        error_message=str(rl_err),
                        commit=True,
                    )
                    break
                except BitcoinAPIError as api_err:
                    errors_in_run += 1
                    self.db.log_error(
                        collector_name=self.COLLECTOR_NAME,
                        endpoint_or_txid="/mempool/recent",
                        error_type="TRANSIENT_RECONNECT",
                        http_status=None,
                        error_message=str(api_err),
                        commit=True,
                    )
                    # Polite bounded wait before reconnect attempt if runtime remains
                    self._sleep(min(5.0, max(0.5, float(self.limits.poll_interval_seconds))))
                    continue

                for item in recent_items:
                    if self._sigint_received or self.client.remaining_budget() == 0:
                        break
                    if max_new_transactions is not None and new_mempool_txs >= int(max_new_transactions):
                        break

                    txid = str(item["txid"]).lower()
                    if txid in seen_txids or self.db.has_full_transaction(txid):
                        seen_txids.add(txid)
                        duplicate_skips += 1
                        continue

                    observed_ts = self._wall_clock()
                    try:
                        raw_tx = self.client.get_transaction(txid)
                        parsed = parse_transaction(raw_tx)
                    except TransactionNotFoundError:
                        errors_in_run += 1
                        self.db.log_error(
                            collector_name=self.COLLECTOR_NAME,
                            endpoint_or_txid=txid,
                            error_type="MEMPOOL_TX_NOT_FOUND_404",
                            http_status=404,
                            error_message="Transaction disappeared from provider mempool before /tx/{txid} fetch.",
                            commit=True,
                        )
                        continue
                    except RateLimitExceededError as rl_err:
                        errors_in_run += 1
                        stop_reason = "RATE_LIMIT_OR_BUDGET_REACHED"
                        self.db.log_error(
                            collector_name=self.COLLECTOR_NAME,
                            endpoint_or_txid=txid,
                            error_type="RATE_LIMIT_STOP",
                            http_status=429 if "429" in str(rl_err) else None,
                            error_message=str(rl_err),
                            commit=True,
                        )
                        break
                    except (BitcoinAPIError, TransactionParseError, ValueError) as err:
                        errors_in_run += 1
                        self.db.log_error(
                            collector_name=self.COLLECTOR_NAME,
                            endpoint_or_txid=txid,
                            error_type=err.__class__.__name__,
                            http_status=None,
                            error_message=str(err),
                            commit=True,
                        )
                        continue

                    try:
                        self.db.upsert_parsed_transaction(
                            parsed_tx=parsed,
                            cohort_role="target",
                            source_mode="live_mempool",
                            provider_used=self.client.last_provider_used,
                            tx_index_in_block=None,
                            first_observed_mempool_unix=observed_ts,
                            max_context_nodes=self.limits.max_context_nodes,
                        )
                        # Store immutable mempool_first_seen snapshot strictly at `observed_ts` (no block_height!)
                        compute_and_store_feature_snapshot(
                            db=self.db,
                            parsed_tx=parsed,
                            observation_mode="mempool_first_seen",
                            prediction_cutoff_unix=observed_ts,
                            prediction_cutoff_block_height=None,
                            immutable_if_exists=True,
                        )
                        self.db.commit()
                        seen_txids.add(txid)
                        new_mempool_txs += 1
                    except Exception:
                        self.db.rollback()
                        raise

                # Save checkpoint after each poll cycle
                self.db.save_checkpoint(
                    collector_name=self.COLLECTOR_NAME,
                    cursor={"last_poll_unix": self._wall_clock(), "polls_completed": polls_completed},
                    target_goal=max_new_transactions,
                    target_collected=new_mempool_txs,
                    context_collected=self.db.count_context_nodes(),
                    requests_made=self.client.requests_made,
                    errors_count=errors_in_run,
                    status="IN_PROGRESS",
                    resume_command=self._build_resume_cmd(max_new_transactions),
                    started_at_utc=started_utc,
                    commit=True,
                )

                if stop_reason == "RATE_LIMIT_OR_BUDGET_REACHED":
                    break
                if max_new_transactions is not None and new_mempool_txs >= int(max_new_transactions):
                    stop_reason = "MAX_TXS_REACHED"
                    break
                if (
                    self.limits.max_runtime_seconds is not None
                    and (time.monotonic() - t0) + float(self.limits.poll_interval_seconds) >= float(self.limits.max_runtime_seconds)
                ):
                    stop_reason = "MAX_RUNTIME_REACHED"
                    break

                self._sleep(max(0.0, float(self.limits.poll_interval_seconds)))

            # Optional bounded confirmation transition check at end of run
            confirm_transitions = {"checked_unconfirmed": 0, "newly_confirmed": 0, "not_found_404": 0}
            if track_confirmations and not self._sigint_received and (self.client.remaining_budget() or 1) > 0:
                tracker = ConfirmationTracker(self.db, self.client)
                confirm_transitions = tracker.poll_unconfirmed_transactions(max_check=15)

        finally:
            if prev_handler is not None:
                try:
                    signal.signal(signal.SIGINT, prev_handler)
                except ValueError:
                    pass

        resume_cmd = self._build_resume_cmd(max_new_transactions)
        final_status = "COMPLETED" if stop_reason in ("MAX_TXS_REACHED", "COMPLETED") else f"STOPPED_{stop_reason}"
        self.db.save_checkpoint(
            collector_name=self.COLLECTOR_NAME,
            cursor={"last_poll_unix": self._wall_clock(), "polls_completed": polls_completed},
            target_goal=max_new_transactions,
            target_collected=new_mempool_txs,
            context_collected=self.db.count_context_nodes(),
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
            "new_mempool_transactions": new_mempool_txs,
            "duplicate_skips": duplicate_skips,
            "polls_completed": polls_completed,
            "gaps_logged": gaps_logged,
            "errors_count": errors_in_run,
            "requests_made": self.client.requests_made,
            "confirmation_transitions": confirm_transitions,
            "elapsed_seconds": round(time.monotonic() - t0, 2),
            "resume_command": resume_cmd,
        }
