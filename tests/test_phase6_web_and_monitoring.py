# -*- coding: utf-8 -*-
"""Section 25 — Comprehensive End-to-End Test Suite for Phase 6 Web Integration & Live Monitoring."""
from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import time
import unittest
from unittest.mock import MagicMock

import numpy as np
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bitcoin_data.config import CollectorHTTPClient
from bitcoin_data.feature_pipeline import compute_and_store_feature_snapshot
from bitcoin_monitor.alert_engine import AnomalyAlertEngine
from bitcoin_monitor.collector_adapter import ContinuousCollectorAdapter
from bitcoin_monitor.inference_worker import AutomaticInferenceWorker
from bitcoin_monitor.job_queue import InferenceJobQueue
from bitcoin_monitor.monitoring_database import MonitoringDatabase
from bitcoin_monitor.service import (
    pause_monitoring,
    resume_monitoring,
    start_monitoring_subprocess,
    stop_monitoring,
)
from bitcoin_monitor.service_state import get_service_status
from bitcoin_transaction_parser import parse_transaction
from web.elliptic_phase6_service import (
    ELLIPTIC_MODEL_CHOICES,
    generate_on_demand_elliptic_xai,
    load_elliptic_phase6_runtime,
    run_elliptic_live_inference,
)


def _sample_raw_confirmed_tx(txid: str, block_height: int = 980000, prev_txid: str = "a" * 64, is_coinbase: bool = False) -> dict:
    if is_coinbase:
        vin = [{"txid": "0" * 64, "vout": 4294967295, "is_coinbase": True, "prevout": None, "sequence": 4294967295}]
    else:
        vin = [
            {
                "txid": prev_txid,
                "vout": 0,
                "is_coinbase": False,
                "prevout": {"value": 150000, "scriptpubkey_type": "v0_p2wpkh"},
                "witness": ["3044", "02ab"],
                "sequence": 4294967293,
            }
        ]
    return {
        "txid": txid,
        "version": 2,
        "locktime": 0,
        "size": 222,
        "weight": 561,
        "fee": 1500 if not is_coinbase else 0,
        "vin": vin,
        "vout": [
            {"value": 100000, "scriptpubkey_type": "v0_p2wpkh"},
            {"value": 48500, "scriptpubkey_type": "v0_p2wpkh"},
        ],
        "status": {"confirmed": True, "block_height": block_height, "block_hash": "0" * 63 + "1", "block_time": 1796000000},
    }


class TestPhase6WebAndMonitoring(unittest.TestCase):
    def test_01_elliptic_phase6_frozen_inference_equivalence_and_unknown_handling(self) -> None:
        """Verify frozen Tri-Fusion & RF+BiDir-SAGE loading, equivalence, Unknown handling, and Directional Edge IG."""
        rt = load_elliptic_phase6_runtime("cpu")
        self.assertTrue(all(rt["hash_status"].values()))
        # Case_1B_Val_Official (txId 355163044)
        res = run_elliptic_live_inference(rt, 355163044, model_choice=ELLIPTIC_MODEL_CHOICES[0])
        self.assertTrue(res["saved_artifact_available"])
        self.assertLess(res["live_vs_saved_abs_diff"], 5e-6)
        self.assertAlmostEqual(res["components"]["tri_threshold"], 0.42, places=6)

        # Comparison model RF + BiDir-GraphSAGE
        res_comp = run_elliptic_live_inference(rt, 355163044, model_choice=ELLIPTIC_MODEL_CHOICES[1])
        self.assertAlmostEqual(res_comp["active_threshold"], 0.44, places=6)

        # Unknown node (txId 232431890) is NEVER treated as Licit ground truth
        res_unk = run_elliptic_live_inference(rt, 232431890, model_choice=ELLIPTIC_MODEL_CHOICES[0])
        self.assertTrue(res_unk["is_unknown_ground_truth"])
        self.assertEqual(res_unk["ground_truth_status"], "Unknown")

        # On-demand Phase 5 XAI (RF/XGB TreeSHAP + Directional Edge IG)
        xai_res = generate_on_demand_elliptic_xai(rt, 355163044, ig_steps=16)
        self.assertLess(xai_res["rf_additivity_err"], 1e-10)
        self.assertLess(xai_res["xgb_additivity_err"], 1e-6)
        self.assertGreater(len(xai_res["directional_edges"]), 0)

    def test_02_monitoring_db_queue_dedup_scoring_reorg_and_alerts(self) -> None:
        """Verify SQLite migrations, queue deduplication, scoring worker, coinbase skip, alert thresholds, and reorg."""
        with tempfile.TemporaryDirectory() as td:
            db_path = Path(td) / "mon_unit.sqlite3"
            worker = AutomaticInferenceWorker(device="cpu")
            ae = AnomalyAlertEngine()
            self.assertIsNotNone(ae.p95)
            self.assertIsNotNone(ae.p99)
            self.assertIsNotNone(ae.p99_5)
            self.assertLess(ae.p95, ae.p99)
            self.assertLess(ae.p99, ae.p99_5)

            tx_ok = "1" * 64
            tx_cb = "2" * 64
            parsed_ok = parse_transaction(_sample_raw_confirmed_tx(tx_ok, block_height=980000))
            parsed_cb = parse_transaction(_sample_raw_confirmed_tx(tx_cb, block_height=980000, is_coinbase=True))

            with MonitoringDatabase(db_path, readonly=False) as db:
                self.assertTrue(db.has_monitoring_tables())
                db.upsert_parsed_transaction(parsed_ok, cohort_role="target", source_mode="historical_block")
                compute_and_store_feature_snapshot(db, parsed_ok, "confirmed_block", 1796000000.0, 980000)
                db.upsert_parsed_transaction(parsed_cb, cohort_role="target", source_mode="historical_block")
                compute_and_store_feature_snapshot(db, parsed_cb, "confirmed_block", 1796000000.0, 980000)
                db.commit()

                # Queue deduplication: second enqueue with identical identity MUST be skipped
                e1 = worker.queue.enqueue_confirmed_tx(db, txid=tx_ok, model_bundle_id=worker.model_bundle_id, block_height=980000)
                e2 = worker.queue.enqueue_confirmed_tx(db, txid=tx_ok, model_bundle_id=worker.model_bundle_id, block_height=980000)
                e_cb = worker.queue.enqueue_confirmed_tx(db, txid=tx_cb, model_bundle_id=worker.model_bundle_id, block_height=980000)
                db.commit()
                self.assertTrue(e1["enqueued"])
                self.assertFalse(e2["enqueued"])
                self.assertTrue(e_cb["enqueued"])

                # Process batch -> tx_ok SCORED, tx_cb SKIPPED cleanly
                batch_res = worker.process_pending_batch(db, batch_size=10)
                self.assertEqual(batch_res["scored"], 1)
                self.assertEqual(batch_res["skipped"], 1)
                self.assertEqual(batch_res["failed"], 0)

                # Verify alert engine thresholds using isolated unit-test fixture scores (never on live DB!)
                al_hi = ae.evaluate_and_persist_alert(
                    db,
                    txid=tx_ok,
                    prediction_key=e1["job_key"],
                    raw_score=float(ae.p99_5 + 0.5),
                    percentile=99.9,
                    model_bundle_id=worker.model_bundle_id,
                    prediction_cutoff="confirmed_block<=980000",
                )
                db.commit()
                self.assertIsNotNone(al_hi)
                self.assertEqual(al_hi["severity"], "Very high anomaly")

                # Verify acknowledge review update
                AnomalyAlertEngine.update_alert_review(db, al_hi["alert_id"], "ACKNOWLEDGED", "Reviewed structure")
                alerts = db.get_paginated_alerts(review_filter="ACKNOWLEDGED")
                self.assertEqual(len(alerts), 1)

                # Verify concurrent read-only DB access while writer is open
                with MonitoringDatabase(db_path, readonly=True) as db_ro:
                    kpis = db_ro.get_dashboard_kpis()
                    self.assertEqual(kpis["scored_txs"], 1)

                # Verify reorg marking
                db.upsert_block({"id": "0" * 63 + "1", "height": 980000, "timestamp": 1796000000, "tx_count": 2})
                db.mark_block_reorged("0" * 63 + "1")
                b_row = db.conn.execute("SELECT in_best_chain, reorg_detected FROM blocks WHERE block_hash = ?", ("0" * 63 + "1",)).fetchone()
                self.assertEqual(int(b_row["in_best_chain"]), 0)
                self.assertEqual(int(b_row["reorg_detected"]), 1)

    def test_03_monitoring_service_start_pause_resume_stop_and_duplicate_guard(self) -> None:
        """Verify real subprocess Start, duplicate prevention, Pause, Resume, Stop, and stale heartbeat detection."""
        with tempfile.TemporaryDirectory() as td:
            db_path = Path(td) / "ipc_lifecycle.sqlite3"
            with MonitoringDatabase(db_path, readonly=False) as db:
                pass

            s1 = start_monitoring_subprocess(db_path=db_path, poll_interval=30.0, max_cycles=5)
            self.assertTrue(s1["started"])
            s2 = start_monitoring_subprocess(db_path=db_path, poll_interval=30.0)
            self.assertTrue(s2["already_running"])

            p_res = pause_monitoring(db_path)
            self.assertTrue(p_res["ok"])
            r_res = resume_monitoring(db_path)
            self.assertTrue(r_res["ok"])
            st_res = stop_monitoring(db_path)
            self.assertTrue(st_res["ok"])

            deadline = time.time() + 12.0
            while time.time() < deadline:
                cur = get_service_status(db_path)
                if not cur["is_alive"]:
                    break
                time.sleep(0.3)
            self.assertFalse(get_service_status(db_path)["is_alive"])

    def test_04_all_7_blockguard_pages_render_without_exceptions(self) -> None:
        """Verify all 7 redesigned BlockGuard AI Streamlit pages render cleanly without exceptions."""
        all_labels = [
            "◫  Tổng quan",
            "⌕  Phân tích giao dịch",
            "◉  Giám sát trực tiếp",
            "△  Cảnh báo",
            "☍  Mạng lưới giao dịch",
            "▤  Nghiên cứu mô hình",
            "⚙  Cài đặt",
        ]
        at = AppTest.from_file(str(ROOT / "app.py")).run(timeout=180)
        self.assertEqual(len(at.exception), 0, [str(e.value) for e in at.exception])
        for label in all_labels:
            with self.subTest(page=label):
                at.sidebar.radio[0].set_value(label)
                at.run(timeout=180)
                self.assertEqual(len(at.exception), 0, [str(e.value) for e in at.exception])

    def test_05_bug_f_upsert_block_and_bug_h_exact_db_xai_consistency(self) -> None:
        """Regression guard for Bug F (upsert_block signature) and Bug H (0.0 diff between stored score and XAI)."""
        from phase5_xai.bitcoin_xai import BitcoinMainnetXAIEngine
        from phase5_xai.online_bitcoin_xai import OnlineBitcoinTransactionExplainer

        with tempfile.TemporaryDirectory() as td:
            db_path = Path(td) / "bug_fh_guard.sqlite3"
            worker = AutomaticInferenceWorker(device="cpu")
            mock_client = MagicMock()
            mock_client.last_provider_used = "mempool.space"
            mock_client.requests_made = 3
            mock_client.get_tip_height.return_value = 980005
            b_hash = "0" * 63 + "a"
            mock_client.get_block_hash.return_value = b_hash
            mock_client.get_block_metadata.return_value = {
                "id": b_hash, "height": 980005, "timestamp": 1796000000, "tx_count": 2, "size": 500, "weight": 1200
            }
            mock_client.get_block_status.return_value = {"in_best_chain": True}
            tx_live = "3" * 64
            mock_client.get_block_txs_page.return_value = [_sample_raw_confirmed_tx(tx_live, block_height=980005)]

            with MonitoringDatabase(db_path, readonly=False) as db:
                adapter = ContinuousCollectorAdapter(
                    client=mock_client,
                    model_bundle_id=worker.model_bundle_id,
                    job_queue=worker.queue,
                    confirmation_depth=1,
                    max_block_pages_per_cycle=1,
                )
                # Bug F guard: must ingest confirmed block cleanly without upsert_block TypeError!
                blk_res = adapter.poll_confirmed_blocks_once(db)
                self.assertEqual(blk_res["confirmed_txs_ingested"], 1)
                self.assertEqual(blk_res["enqueued_jobs"], 1)

                batch = worker.process_pending_batch(db, batch_size=5)
                self.assertEqual(batch["scored"], 1)

                stored_row = db.conn.execute(
                    "SELECT graphsage_score, block_height FROM anomaly_predictions WHERE txid = ?", (tx_live,)
                ).fetchone()
                self.assertIsNotNone(stored_row)

                # Bug H guard: DB-exact XAI must match stored prediction score to < 1e-6!
                engine = BitcoinMainnetXAIEngine(device="cpu", load_offline_v3_graph=False)
                explainer = OnlineBitcoinTransactionExplainer(engine)
                xai_res = explainer.explain_stored_prediction_from_db(
                    db, tx_live, cutoff_block_height=int(stored_row["block_height"]), use_cache=False
                )
                self.assertAlmostEqual(
                    float(stored_row["graphsage_score"]),
                    float(xai_res["reconstruction_score_verified"]),
                    places=6,
                )


if __name__ == "__main__":
    unittest.main()
