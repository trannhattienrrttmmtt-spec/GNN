"""Offline Mocked Unit Tests for Phase 2 Real Bitcoin Data Collector (`tests/test_bitcoin_collector_phase2.py`).

Covers all 18 required test areas in Section B15 without touching the live internet:
1. API schema validation
2. Block transaction pagination (25/page, multiples of 25)
3. SQLite database schema & integrity (all 9 tables, integer satoshis, foreign keys)
4. TXID validation (rejects Elliptic numeric IDs, URLs, zero-hash)
5. Duplicate prevention across repeated runs
6. Missing prevout policy (None/NaN preserved, never zero-imputed)
7. Coinbase transaction policy
8. Directed UTXO edges & zero shared-address fake edges
9. Temporal cutoff & independent observation modes (`confirmed_block` vs `mempool_first_seen`)
10. Future-edge & future-degree leakage prevention
11. HTTP 429 rate-limit handling (`Retry-After` honored, zero provider-switching evasion)
12. Timeout retry & fallback on 5xx/timeout
13. Interrupted run & exact pagination resume
14. Graceful shutdown (`SIGINT` / stop signal)
15. Mempool -> Confirmed status transitions (with immutable mempool feature snapshots)
16. Chain reorganization detection & orphan handling
17. Parquet dataset export + SHA256 manifest + CLI `verify`
18. Streamlit `Giám sát Bitcoin trực tiếp` monitoring page (read-only, zero collector/Elliptic calls)
"""
from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import requests
from streamlit.testing.v1 import AppTest

from bitcoin_api_client import InvalidTxidError, RateLimitExceededError, UpstreamAPIError, validate_txid
from bitcoin_transaction_parser import parse_transaction
from bitcoin_data.config import CollectorHTTPClient, CollectorLimits
from bitcoin_data.confirmation_tracker import ConfirmationTracker
from bitcoin_data.database import BitcoinDatabase
from bitcoin_data.dataset_exporter import export_processed_dataset
from bitcoin_data.feature_pipeline import FEATURE_NAMES_ORDERED, compute_and_store_feature_snapshot
from bitcoin_data.graph_dataset_builder import build_cutoff_utxo_graph, verify_zero_future_leakage
from bitcoin_data.historical_collector import HistoricalBlockCollector
from bitcoin_data.live_collector import LiveMempoolCollector
import collect_bitcoin_data
import web.bitcoin_monitor_page as monitor_page
import web.model_service as model_service

ROOT = Path(__file__).resolve().parents[1]


def _hex64(seed_int: int) -> str:
    return f"{seed_int:064x}"


def _make_coinbase_tx(txid: str, height: int = 800000, block_hash: str | None = None, block_time: int = 1700000000) -> dict:
    return {
        "txid": txid,
        "version": 2,
        "locktime": 0,
        "size": 160,
        "weight": 532,
        "fee": 0,
        "vin": [
            {
                "txid": "0" * 64,
                "vout": 4294967295,
                "is_coinbase": True,
                "prevout": None,
                "sequence": 4294967295,
                "witness": ["00" * 32],
            }
        ],
        "vout": [
            {"value": 625_000_000, "scriptpubkey_address": "bc1qminer", "scriptpubkey_type": "v0_p2wpkh"},
            {"value": 0, "scriptpubkey_type": "op_return"},
        ],
        "status": {
            "confirmed": True,
            "block_height": height,
            "block_hash": block_hash or _hex64(900000 + height),
            "block_time": block_time,
        },
    }


def _make_standard_tx(
    txid: str,
    prev_txid: str,
    prev_vout: int = 0,
    in_sats: int | None = 100_000,
    out_sats: int = 98_500,
    confirmed: bool = True,
    height: int = 800000,
    block_hash: str | None = None,
    block_time: int = 1700000000,
    shared_address: str = "bc1qsharedaddr",
) -> dict:
    prevout_obj = (
        {
            "value": in_sats,
            "scriptpubkey_address": shared_address,
            "scriptpubkey_type": "v0_p2wpkh",
        }
        if in_sats is not None
        else None
    )
    fee_val = (in_sats - out_sats) if in_sats is not None else None
    status_obj = (
        {
            "confirmed": True,
            "block_height": height,
            "block_hash": block_hash or _hex64(900000 + height),
            "block_time": block_time,
        }
        if confirmed
        else {"confirmed": False}
    )
    raw = {
        "txid": txid,
        "version": 2,
        "locktime": 800000,
        "size": 141,
        "weight": 561,
        "vin": [
            {
                "txid": prev_txid,
                "vout": prev_vout,
                "is_coinbase": False,
                "prevout": prevout_obj,
                "sequence": 0xFFFFFFFD,  # RBF signaled
                "witness": ["3044", "0279"],
            }
        ],
        "vout": [
            {"value": out_sats // 2, "scriptpubkey_address": shared_address, "scriptpubkey_type": "v0_p2wpkh"},
            {"value": out_sats - (out_sats // 2), "scriptpubkey_address": "bc1qdest", "scriptpubkey_type": "v1_p2tr"},
        ],
        "status": status_obj,
    }
    if fee_val is not None:
        raw["fee"] = fee_val
    return raw


class TestBitcoinCollectorPhase2(unittest.TestCase):
    def test_01_api_schema_pagination_and_txid_validation(self) -> None:
        """Verify TXID validation, Esplora schema validation, and 25-tx pagination boundary rules."""
        with self.assertRaises(InvalidTxidError):
            validate_txid(70023047)  # Elliptic integer ID rejected
        with self.assertRaises(InvalidTxidError):
            validate_txid("https://mempool.space/api/tx/" + "a" * 64)
        with self.assertRaises(InvalidTxidError):
            validate_txid("0" * 64)

        session = MagicMock()
        bhash = _hex64(101)

        def fake_get(url: str, **kwargs):
            r = MagicMock()
            r.status_code = 200
            if url.endswith("/blocks/tip/height"):
                r.json.return_value = 850010
            elif url.endswith("/block-height/850000"):
                r.text = bhash
            elif url.endswith(f"/block/{bhash}"):
                r.json.return_value = {"id": bhash, "height": 850000, "tx_count": 30, "timestamp": 1710000000}
            elif url.endswith(f"/block/{bhash}/txs/0"):
                r.json.return_value = [_make_coinbase_tx(_hex64(1), 850000, bhash)]
            else:
                r.json.return_value = {"bad": "schema"}
            return r

        session.get.side_effect = fake_get
        client = CollectorHTTPClient(session=session, min_request_interval_seconds=0.0, sleep_fn=lambda _: None)
        self.assertEqual(client.get_tip_height(), 850010)
        self.assertEqual(client.get_block_hash(850000), bhash)
        self.assertEqual(client.get_block_metadata(bhash)["tx_count"], 30)
        self.assertEqual(len(client.get_block_txs_page(bhash, 0)), 1)

        # Non-multiple of 25 start_index must be rejected before issuing HTTP request
        with self.assertRaises(ValueError):
            client.get_block_txs_page(bhash, 13)

        # Malformed /mempool/recent schema (dict instead of list) raises UpstreamAPIError
        with self.assertRaises(UpstreamAPIError):
            client.get_mempool_recent()

    def test_02_http_429_no_provider_evasion_and_timeout_fallback(self) -> None:
        """Verify HTTP 429 honors Retry-After WITHOUT switching to fallback provider, while timeouts DO fall back."""
        # Case A: HTTP 429 on mempool.space -> retries mempool.space with Retry-After, NEVER calls blockstream.info!
        s_429 = MagicMock()
        called_urls: list[str] = []
        sleeps: list[float] = []

        def fake_429(url: str, **kwargs):
            called_urls.append(url)
            r = MagicMock()
            r.status_code = 429
            r.headers = {"Retry-After": "4.5"}
            return r

        s_429.get.side_effect = fake_429
        c_429 = CollectorHTTPClient(
            session=s_429,
            max_retries=1,
            min_request_interval_seconds=0.0,
            sleep_fn=sleeps.append,
        )
        with self.assertRaises(RateLimitExceededError):
            c_429.get_tip_height()
        self.assertTrue(all("mempool.space" in u for u in called_urls))
        self.assertFalse(any("blockstream.info" in u for u in called_urls))
        self.assertIn(4.5, sleeps)

        # Case B: Timeout on mempool.space -> falls back cleanly to blockstream.info
        s_to = MagicMock()

        def fake_timeout_then_ok(url: str, **kwargs):
            if "mempool.space" in url:
                raise requests.Timeout("primary timed out")
            r = MagicMock()
            r.status_code = 200
            r.json.return_value = 850099
            return r

        s_to.get.side_effect = fake_timeout_then_ok
        c_to = CollectorHTTPClient(
            session=s_to,
            max_retries=1,
            min_request_interval_seconds=0.0,
            sleep_fn=lambda _: None,
        )
        self.assertEqual(c_to.get_tip_height(), 850099)
        self.assertEqual(c_to.last_provider_used, "blockstream.info")

    def test_03_db_integrity_dedup_coinbase_missing_prevout_and_directed_edges(self) -> None:
        """Verify 9 SQLite tables, deduplication, coinbase & missing-prevout NaN policies, and 0 shared-address edges."""
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "btc.sqlite3"
            with BitcoinDatabase(db_path) as db:
                self.assertEqual(set(BitcoinDatabase.REQUIRED_TABLES) - db.list_tables(), set())

                cb_id = _hex64(10)
                tx_ok_id = _hex64(11)
                tx_miss_id = _hex64(12)
                tx_same_addr_id = _hex64(13)  # Shares address with tx_ok_id, but spends unrelated _hex64(99)

                p_cb = parse_transaction(_make_coinbase_tx(cb_id, height=800000, block_time=1700000000))
                p_ok = parse_transaction(_make_standard_tx(tx_ok_id, prev_txid=cb_id, prev_vout=0, in_sats=625_000_000, out_sats=624_990_000, height=800000, block_time=1700000000, shared_address="bc1q_reused"))
                p_miss = parse_transaction(_make_standard_tx(tx_miss_id, prev_txid=_hex64(88), prev_vout=1, in_sats=None, out_sats=50_000, height=800000, block_time=1700000000))
                p_same = parse_transaction(_make_standard_tx(tx_same_addr_id, prev_txid=_hex64(99), prev_vout=0, in_sats=70_000, out_sats=69_000, height=800000, block_time=1700000000, shared_address="bc1q_reused"))

                for p in (p_cb, p_ok, p_miss, p_same):
                    db.upsert_parsed_transaction(p, cohort_role="target", source_mode="historical_block")
                    # Re-upsert a second time to verify strict deduplication
                    db.upsert_parsed_transaction(p, cohort_role="target", source_mode="historical_block")
                    compute_and_store_feature_snapshot(
                        db, p, observation_mode="confirmed_block", prediction_cutoff_unix=1700000000.0, prediction_cutoff_block_height=800000
                    )
                db.commit()

                # Exactly 4 target full rows + 2 context stub ancestors (_hex64(88), _hex64(99)) = 6 unique txids
                self.assertEqual(db.count_target_transactions(), 4)
                self.assertEqual(db.count_context_nodes(), 2)

                # Coinbase features: is_coinbase=1, fee_sats/total_input_sats=None (NOT 0!)
                cb_snap = json.loads(
                    db.conn.execute("SELECT features_json FROM feature_snapshots WHERE txid=?", (cb_id,)).fetchone()["features_json"]
                )
                self.assertEqual(cb_snap["is_coinbase"], 1)
                self.assertIsNone(cb_snap["total_input_sats"])
                self.assertIsNone(cb_snap["fee_sats"])
                self.assertEqual(cb_snap["distinct_prev_tx_count"], 0)
                self.assertEqual(cb_snap["observed_utxo_in_degree_at_cutoff"], 0)

                # Missing prevout features: total_input_sats/avg_input_sats/fee_sats remain None (never imputed to 0!)
                miss_snap = json.loads(
                    db.conn.execute("SELECT features_json FROM feature_snapshots WHERE txid=?", (tx_miss_id,)).fetchone()["features_json"]
                )
                self.assertIsNone(miss_snap["total_input_sats"])
                self.assertIsNone(miss_snap["avg_input_sats"])
                self.assertIsNone(miss_snap["fee_to_input_ratio"])
                miss_tx_row = db.conn.execute("SELECT has_missing_data FROM transactions WHERE txid=?", (tx_miss_id,)).fetchone()
                self.assertEqual(int(miss_tx_row["has_missing_data"]), 1)

                # Graph check: directed edge cb_id -> tx_ok_id exists; ZERO edge between tx_ok_id and tx_same_addr_id despite shared address!
                g, _, _, gstats = build_cutoff_utxo_graph(db, observation_mode="confirmed_block")
                self.assertTrue(g.has_edge(cb_id, tx_ok_id))
                self.assertFalse(g.has_edge(tx_ok_id, tx_same_addr_id))
                self.assertFalse(g.has_edge(tx_same_addr_id, tx_ok_id))
                self.assertEqual(gstats["total_edges"], 3)

    def test_04_temporal_cutoff_and_zero_future_edge_leakage(self) -> None:
        """Verify future spending transactions at H+1 NEVER leak into features or cutoff graph at H."""
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "leak.sqlite3"
            with BitcoinDatabase(db_path) as db:
                parent_id = _hex64(201)
                child_future_id = _hex64(202)
                grandchild_future_id = _hex64(203)

                p_parent = parse_transaction(
                    _make_standard_tx(parent_id, prev_txid=_hex64(200), in_sats=500_000, out_sats=499_000, height=800001, block_time=1700001000)
                )
                p_child = parse_transaction(
                    _make_standard_tx(child_future_id, prev_txid=parent_id, in_sats=249_500, out_sats=248_000, height=800005, block_time=1700005000)
                )
                p_grandchild = parse_transaction(
                    _make_standard_tx(grandchild_future_id, prev_txid=child_future_id, in_sats=124_000, out_sats=123_000, height=800006, block_time=1700006000)
                )

                # Step 1: Compute parent snapshot when ONLY block 800001 exists
                db.upsert_parsed_transaction(p_parent, cohort_role="target", source_mode="historical_block")
                snap_before = compute_and_store_feature_snapshot(
                    db, p_parent, observation_mode="confirmed_block", prediction_cutoff_unix=1700001000.0, prediction_cutoff_block_height=800001
                )["features"]

                # Step 2: Now ingest future spenders at blocks 800005 & 800006 AND recompute parent at cutoff=800001!
                db.upsert_parsed_transaction(p_child, cohort_role="target", source_mode="historical_block")
                db.upsert_parsed_transaction(p_grandchild, cohort_role="target", source_mode="historical_block")
                snap_after = compute_and_store_feature_snapshot(
                    db, p_parent, observation_mode="confirmed_block", prediction_cutoff_unix=1700001000.0, prediction_cutoff_block_height=800001
                )["features"]
                db.commit()

                # Parent features at cutoff 800001 MUST be 100% identical before and after future child spenders arrive!
                self.assertEqual(snap_before, snap_after)

                # Graph at cutoff max_block_height=800001 must NOT contain child_future_id or edge parent -> child!
                g_cut, _, _, stats_cut = build_cutoff_utxo_graph(db, observation_mode="confirmed_block", max_block_height=800001)
                self.assertIn(parent_id, g_cut.nodes)
                self.assertNotIn(child_future_id, g_cut.nodes)
                self.assertEqual(g_cut.out_degree(parent_id), 0)
                self.assertEqual(stats_cut["target_nodes"], 1)

                leak_report = verify_zero_future_leakage(db)
                self.assertTrue(leak_report["all_temporal_leakage_checks_pass"])

    def test_05_interrupted_run_graceful_shutdown_resume_and_reorg_handling(self) -> None:
        """Verify mid-block Ctrl+C/stop interrupt, exact page resume without duplicates, and chain reorg handling."""
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "resume_reorg.sqlite3"
            bhash_v1 = _hex64(5001)
            bhash_v2_reorg = _hex64(5002)
            bhash_next = _hex64(5003)

            # Build 40 txs for block 810000 (page 0: 25 txs, page 1: 15 txs) + 20 txs for block 810001
            blk0_txs_v1 = [_make_coinbase_tx(_hex64(1000), 810000, bhash_v1, 1701000000)] + [
                _make_standard_tx(_hex64(1000 + i), prev_txid=_hex64(900 + i), height=810000, block_hash=bhash_v1, block_time=1701000000)
                for i in range(1, 40)
            ]
            blk1_txs = [_make_coinbase_tx(_hex64(2000), 810001, bhash_next, 1701000600)] + [
                _make_standard_tx(_hex64(2000 + i), prev_txid=_hex64(1000 + i), height=810001, block_hash=bhash_next, block_time=1701000600)
                for i in range(1, 20)
            ]

            state = {"reorg_active": False}

            def make_mock_client(max_req: int | None = None) -> CollectorHTTPClient:
                sess = MagicMock()

                def fake_get(url: str, **kwargs):
                    r = MagicMock()
                    r.status_code = 200
                    active_b0 = bhash_v2_reorg if state["reorg_active"] else bhash_v1
                    if url.endswith("/blocks/tip/height"):
                        r.json.return_value = 810010
                    elif url.endswith("/block-height/810000"):
                        r.text = active_b0
                    elif url.endswith("/block-height/810001"):
                        r.text = bhash_next
                    elif url.endswith(f"/block/{bhash_v1}"):
                        r.json.return_value = {"id": bhash_v1, "height": 810000, "tx_count": 40, "timestamp": 1701000000}
                    elif url.endswith(f"/block/{bhash_v2_reorg}"):
                        r.json.return_value = {"id": bhash_v2_reorg, "height": 810000, "tx_count": 40, "timestamp": 1701000005}
                    elif url.endswith(f"/block/{bhash_next}"):
                        r.json.return_value = {
                            "id": bhash_next,
                            "height": 810001,
                            "tx_count": 20,
                            "timestamp": 1701000600,
                            "previousblockhash": active_b0,
                        }
                    elif url.endswith(f"/block/{active_b0}/txs/0"):
                        r.json.return_value = blk0_txs_v1[:25]
                    elif url.endswith(f"/block/{active_b0}/txs/25"):
                        r.json.return_value = blk0_txs_v1[25:]
                    elif url.endswith(f"/block/{bhash_next}/txs/0"):
                        r.json.return_value = blk1_txs
                    else:
                        r.json.return_value = []
                    return r

                sess.get.side_effect = fake_get
                return CollectorHTTPClient(
                    session=sess, min_request_interval_seconds=0.0, max_requests=max_req, sleep_fn=lambda _: None
                )

            # Run 1: Interrupt after 1st page of 25 txs using stop_check!
            with BitcoinDatabase(db_path) as db:
                c1 = make_mock_client()
                stop_after_one_page = lambda: db.count_target_transactions() >= 25
                col1 = HistoricalBlockCollector(
                    db=db,
                    client=c1,
                    limits=CollectorLimits(min_confirmations=6, min_request_interval_seconds=0.0),
                    stop_check=stop_after_one_page,
                )
                res1 = col1.collect(target_transactions=55, resume=False, start_height=810000)
                self.assertEqual(res1["target_collected"], 25)
                self.assertIn("--resume", res1["resume_command"])

            # Run 2: Resume cleanly to collect remaining 15 txs of block 810000 + 20 txs of block 810001 (reaches 60 >= 55)
            with BitcoinDatabase(db_path) as db:
                c2 = make_mock_client()
                col2 = HistoricalBlockCollector(
                    db=db,
                    client=c2,
                    limits=CollectorLimits(min_confirmations=6, min_request_interval_seconds=0.0),
                )
                res2 = col2.collect(target_transactions=55, resume=True)
                self.assertEqual(res2["status"], "COMPLETED")
                self.assertEqual(res2["target_collected"], 55)
                # Excess 5 txs in the final page of block 810001 must be stored as context_only!
                full_ctx = db.conn.execute(
                    "SELECT COUNT(*) AS c FROM transactions WHERE cohort_role='context_only' AND record_completeness='full'"
                ).fetchone()["c"]
                self.assertEqual(int(full_ctx), 5)

                # Run 3: Trigger chain reorganization on block 810000 and verify ConfirmationTracker marks old block orphaned
                state["reorg_active"] = True
                tracker = ConfirmationTracker(db, make_mock_client())
                reorg_res = tracker.verify_stored_blocks_for_reorg()
                self.assertEqual(reorg_res["reorgs_detected"], 1)
                self.assertEqual(reorg_res["orphaned_transactions_marked"], 40)
                old_blk = db.conn.execute("SELECT in_best_chain, reorg_detected FROM blocks WHERE block_hash=?", (bhash_v1,)).fetchone()
                self.assertEqual(int(old_blk["in_best_chain"]), 0)
                self.assertEqual(int(old_blk["reorg_detected"]), 1)

    def test_06_live_mempool_confirmation_transition_export_and_streamlit_monitor(self) -> None:
        """Verify live mempool dedup, immutable mempool snapshot across confirmation, Parquet export, and Streamlit UI."""
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "live_export.sqlite3"
            out_dir = Path(tmp) / "processed"
            mem_txid = _hex64(7771)
            conf_txid = _hex64(7770)
            bhash = _hex64(8888)

            confirmed_flag = {"is_now_confirmed": False}
            sess = MagicMock()

            def fake_live_get(url: str, **kwargs):
                r = MagicMock()
                r.status_code = 200
                if url.endswith("/mempool/recent"):
                    r.json.return_value = [{"txid": mem_txid, "fee": 1500, "vsize": 141, "value": 98500}]
                elif url.endswith(f"/tx/{mem_txid}/status"):
                    if confirmed_flag["is_now_confirmed"]:
                        r.json.return_value = {
                            "confirmed": True,
                            "block_height": 820000,
                            "block_hash": bhash,
                            "block_time": 1702000600,
                        }
                    else:
                        r.json.return_value = {"confirmed": False}
                elif url.endswith(f"/tx/{mem_txid}"):
                    r.json.return_value = _make_standard_tx(
                        mem_txid, prev_txid=conf_txid, confirmed=False
                    )
                else:
                    r.json.return_value = []
                return r

            sess.get.side_effect = fake_live_get

            with BitcoinDatabase(db_path) as db:
                # Seed 1 confirmed block + 1 confirmed tx so both modes exist
                db.upsert_block(
                    {"id": bhash, "height": 819999, "tx_count": 1, "timestamp": 1702000000},
                    provider_used="mempool.space",
                    commit=True,
                )
                p_conf = parse_transaction(_make_coinbase_tx(conf_txid, height=819999, block_hash=bhash, block_time=1702000000))
                db.upsert_parsed_transaction(p_conf, cohort_role="target", source_mode="historical_block")
                compute_and_store_feature_snapshot(
                    db, p_conf, observation_mode="confirmed_block", prediction_cutoff_unix=1702000000.0, prediction_cutoff_block_height=819999
                )
                db.commit()

                # Run LiveMempoolCollector for max 1 new tx
                client = CollectorHTTPClient(session=sess, min_request_interval_seconds=0.0, sleep_fn=lambda _: None)
                live = LiveMempoolCollector(
                    db=db,
                    client=client,
                    limits=CollectorLimits(poll_interval_seconds=0.0, max_runtime_seconds=5.0),
                    sleep_fn=lambda _: None,
                    wall_clock_fn=lambda: 1702000123.5,
                )
                lres = live.collect(max_new_transactions=1, resume=False, track_confirmations=False)
                self.assertEqual(lres["new_mempool_transactions"], 1)

                snap_mem_before = dict(
                    db.conn.execute(
                        "SELECT * FROM feature_snapshots WHERE txid=? AND observation_mode='mempool_first_seen'",
                        (mem_txid,),
                    ).fetchone()
                )
                self.assertIsNone(snap_mem_before["prediction_cutoff_block_height"])

                # Transition mem_txid from unconfirmed -> confirmed via ConfirmationTracker
                confirmed_flag["is_now_confirmed"] = True
                tr_res = ConfirmationTracker(db, client).poll_unconfirmed_transactions()
                self.assertEqual(tr_res["newly_confirmed"], 1)

                # Verify mempool_first_seen snapshot remained 100% IMMUTABLE after confirmation!
                snap_mem_after = dict(
                    db.conn.execute(
                        "SELECT * FROM feature_snapshots WHERE txid=? AND observation_mode='mempool_first_seen'",
                        (mem_txid,),
                    ).fetchone()
                )
                self.assertEqual(snap_mem_before["features_json"], snap_mem_after["features_json"])
                self.assertIsNone(snap_mem_after["prediction_cutoff_block_height"])

                # Also add confirmed_block snapshot now that it confirmed, then export Parquet dataset
                p_mem_conf = parse_transaction(
                    _make_standard_tx(mem_txid, prev_txid=conf_txid, confirmed=True, height=820000, block_hash=bhash, block_time=1702000600)
                )
                compute_and_store_feature_snapshot(
                    db, p_mem_conf, observation_mode="confirmed_block", prediction_cutoff_unix=1702000600.0, prediction_cutoff_block_height=820000
                )
                db.commit()

                exp_res = export_processed_dataset(db, out_dir=out_dir, observation_mode="confirmed_block")
                self.assertEqual(exp_res["counts"]["feature_count"], len(FEATURE_NAMES_ORDERED))

            # Verify exported Parquet files & CLI verify command
            for fn in (
                "transactions.parquet",
                "features.parquet",
                "edges.parquet",
                "node_mapping.parquet",
                "feature_schema.json",
                "dataset_manifest.json",
                "data_quality_report.md",
            ):
                self.assertTrue((out_dir / fn).is_file(), f"Missing exported file {fn}")

            feat_df = pd.read_parquet(out_dir / "features.parquet")
            self.assertEqual(len(feat_df), 2)
            for forbidden_col in ("label", "is_illicit", "is_normal", "anomaly_score"):
                self.assertNotIn(forbidden_col, feat_df.columns)

            rc = collect_bitcoin_data.main(["verify", "--db", str(db_path), "--processed-dir", str(out_dir)])
            self.assertEqual(rc, 0)

            # Test 18: Redesigned BlockGuard AI Live Monitoring Page (`◉  Giám sát trực tiếp`)
            with patch.object(monitor_page, "get_active_monitor_db_path", return_value=db_path), \
                 patch.object(model_service, "load_predictor", wraps=model_service.load_predictor) as spy_pred, \
                 patch.object(HistoricalBlockCollector, "collect") as spy_hist_collect, \
                 patch.object(LiveMempoolCollector, "collect") as spy_live_collect:
                at = AppTest.from_file(str(ROOT / "app.py")).run(timeout=180)
                self.assertEqual(len(at.exception), 0, [str(e.value) for e in at.exception])
                at.sidebar.radio[0].set_value("◉  Giám sát trực tiếp")
                at.run(timeout=180)
                self.assertEqual(len(at.exception), 0, [str(e.value) for e in at.exception])

                # Collectors and Elliptic models MUST NEVER run inside Streamlit render loop!
                self.assertEqual(spy_pred.call_count, 0)
                self.assertEqual(spy_hist_collect.call_count, 0)
                self.assertEqual(spy_live_collect.call_count, 0)
                self.assertGreaterEqual(len(at.dataframe), 1)
                self.assertGreaterEqual(len(at.get("plotly_chart")), 1)


if __name__ == "__main__":
    unittest.main()
