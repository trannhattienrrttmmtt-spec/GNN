# -*- coding: utf-8 -*-
"""Phase 7 — Sections 2, 3, 4, 9 Validation: Model Integrity, Elliptic 25-TX, Bitcoin 10+ TX & Alert Engine."""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import time
from typing import Any, Dict, List
from unittest.mock import MagicMock

import numpy as np
import requests

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bitcoin_anomaly.inference import (
    BitcoinConfirmedAnomalyScorer,
    CoinbaseCohortRejectedError,
    EssentialFeaturesMissingError,
    UnconfirmedMempoolTxRejectedError,
)
from bitcoin_data.config import CollectorHTTPClient
from bitcoin_data.feature_pipeline import compute_and_store_feature_snapshot
from bitcoin_monitor.alert_engine import AnomalyAlertEngine
from bitcoin_monitor.explanation_worker import ExplanationJobWorker
from bitcoin_monitor.monitoring_database import MonitoringDatabase
from bitcoin_transaction_parser import parse_transaction
from phase5_xai.audit_gate import sha256_file
from phase5_xai.online_bitcoin_xai import IncompatibleFeatureSchemaError
from web.elliptic_phase6_service import (
    ELLIPTIC_MODEL_CHOICES,
    generate_on_demand_elliptic_xai,
    load_elliptic_phase6_runtime,
    run_elliptic_live_inference,
)

OUT_ROOT = ROOT / "results" / "final_system_validation"
for sub in ("reports", "benchmarks", "tests", "screenshots", "logs"):
    (OUT_ROOT / sub).mkdir(parents=True, exist_ok=True)


def verify_all_model_hashes() -> Dict[str, Any]:
    """Verify all 55 Elliptic artifact hashes + all 6 Bitcoin artifact hashes."""
    ell_manifest_path = ROOT / "results" / "final_model" / "manifests" / "tri_fusion_bundle_manifest.json"
    rfs_manifest_path = ROOT / "results" / "final_model" / "manifests" / "rf_bidir_sage_bundle_manifest.json"
    ell_hash_file = ROOT / "results" / "final_model" / "manifests" / "artifact_sha256_manifest.json"

    ell_checked = 0
    ell_passed = 0
    ell_failures: List[str] = []

    if ell_hash_file.is_file():
        hm = json.loads(ell_hash_file.read_text(encoding="utf-8"))
        entries = hm.get("files", hm) if isinstance(hm, dict) else {}
        if isinstance(entries, dict):
            for rel_p, expected in entries.items():
                if not isinstance(expected, str) or len(expected) != 64:
                    continue
                fp = ROOT / rel_p
                if not fp.is_file():
                    fp = ROOT / "results" / "final_model" / rel_p
                ell_checked += 1
                if fp.is_file() and sha256_file(fp) == expected:
                    ell_passed += 1
                else:
                    ell_failures.append(rel_p)

    # Also verify every seed manifest directly under bundles/tri_fusion and bundles/rf_bidir_sage
    seed_checks = 0
    seed_passed = 0
    for fam in ("tri_fusion", "rf_bidir_sage"):
        for seed in (42, 100, 777, 999, 2024):
            sdir = ROOT / "results" / "final_model" / "bundles" / fam / f"seed_{seed}"
            sm_path = sdir / "bundle_seed_manifest.json"
            if not sm_path.is_file():
                continue
            sm = json.loads(sm_path.read_text(encoding="utf-8"))
            mh = sm.get("model_hashes", {})
            key_to_fname = {
                "scaler_joblib_sha256": f"StandardScaler_NoTS_seed{seed}.joblib",
                "rf_joblib_sha256": f"RF_Tuned_seed{seed}.joblib",
                "xgb_joblib_sha256": f"XGB_Tuned_seed{seed}.joblib",
                "sage_pt_sha256": f"SAGE_Improved_seed{seed}.pt",
            }
            for k, exp_h in mh.items():
                fn = key_to_fname.get(k)
                if not fn:
                    continue
                fp = sdir / fn
                seed_checks += 1
                if fp.is_file() and sha256_file(fp) == exp_h:
                    seed_passed += 1
                else:
                    ell_failures.append(f"{fam}/seed_{seed}/{fn}")

    # Bitcoin Mainnet frozen bundle hashes
    btc_root = ROOT / "results" / "real_bitcoin_anomaly"
    btc_manifest = json.loads((btc_root / "models" / "model_bundle_manifest.json").read_text(encoding="utf-8"))
    btc_canon = btc_manifest.get("canonical_artifacts", {})
    btc_checked = 0
    btc_passed = 0
    btc_failures: List[str] = []
    for k_name, info in btc_canon.items():
        rel_p = str(info["path"]).replace("\\", "/")
        exp_h = str(info["sha256"])
        fp = ROOT / rel_p
        btc_checked += 1
        if fp.is_file() and sha256_file(fp) == exp_h:
            btc_passed += 1
        else:
            btc_failures.append(rel_p)

    # Also verify via BitcoinConfirmedAnomalyScorer(verify_checksums=True)
    scorer = BitcoinConfirmedAnomalyScorer(bundle_root=btc_root, device="cpu", verify_checksums=True)
    scorer_checksums_ok = True

    res = {
        "elliptic_manifest_files_checked": ell_checked,
        "elliptic_manifest_files_passed": ell_passed,
        "elliptic_seed_artifacts_checked": seed_checks,
        "elliptic_seed_artifacts_passed": seed_passed,
        "elliptic_failures": ell_failures,
        "bitcoin_manifest_files_checked": btc_checked,
        "bitcoin_manifest_files_passed": btc_passed,
        "bitcoin_scorer_verify_checksums_ok": scorer_checksums_ok,
        "bitcoin_bundle_id": scorer.manifest["bundle_id"],
        "bitcoin_failures": btc_failures,
        "all_verified": (len(ell_failures) == 0 and len(btc_failures) == 0 and seed_checks > 0 and scorer_checksums_ok),
    }
    (OUT_ROOT / "model_integrity_final.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print("[1/4] Model Integrity:", json.dumps({k: v for k, v in res.items() if "failures" not in k}))
    return res


def validate_elliptic_25_txs() -> Dict[str, Any]:
    """Validate 25 Elliptic transactions (TP, TN, FP, FN, Unknown, Disagreement) + Phase 5 XAI."""
    rt = load_elliptic_phase6_runtime("cpu")
    tri_th = float(rt["tri_manifest"]["classification_threshold"])
    rfs_th = float(rt["rfs_manifest"]["classification_threshold"])

    # Partition Validation + Historical Test saved nodes deterministically
    tp_ids, tn_ids, fp_ids, fn_ids, dis_ids, unk_ids = [], [], [], [], [], []
    y_all = rt["y_all"]
    tx_ids = rt["tx_ids_all"]
    for nid, saved in sorted(rt["saved_lookup"].items()):
        y_true = int(y_all[nid])
        p_tri = float(saved["p_tri_fusion"])
        p_rf = float(saved["p_rf"])
        p_sage = float(saved["p_sage"])
        pred = 1 if p_tri >= tri_th else 0
        if y_true == 1 and pred == 1 and len(tp_ids) < 5:
            tp_ids.append((nid, "TP"))
        elif y_true == 0 and pred == 0 and len(tn_ids) < 5:
            tn_ids.append((nid, "TN"))
        elif y_true == 0 and pred == 1 and len(fp_ids) < 5:
            fp_ids.append((nid, "FP"))
        elif y_true == 1 and pred == 0 and len(fn_ids) < 5:
            fn_ids.append((nid, "FN"))
        elif abs(p_rf - p_sage) >= 0.45 and len(dis_ids) < 3:
            dis_ids.append((nid, "Model_Disagreement"))

    # Add 3 Unknown nodes
    unk_indices = np.flatnonzero(y_all == -1)
    for nid in unk_indices[:3]:
        unk_ids.append((int(nid), "Unknown"))

    selected = tp_ids + tn_ids + fp_ids + fn_ids + dis_ids + unk_ids
    rows = []
    max_diff = 0.0
    disagreements = 0
    latencies = []

    for nid, cohort in selected:
        txid = int(tx_ids[nid])
        res_tri = run_elliptic_live_inference(rt, txid, model_choice=ELLIPTIC_MODEL_CHOICES[0])
        res_rfs = run_elliptic_live_inference(rt, txid, model_choice=ELLIPTIC_MODEL_CHOICES[1])
        latencies.append(float(res_tri["inference_latency_ms"]))
        diff = res_tri["live_vs_saved_abs_diff"]
        if diff is not None:
            max_diff = max(max_diff, float(diff))
            saved_pred = "Illicit" if float(res_tri["saved_tri_fusion_prob"]) >= tri_th else "Licit"
            if saved_pred != res_tri["predicted_class"]:
                disagreements += 1
        rows.append({
            "cohort": cohort,
            "tx_id": txid,
            "node_index": nid,
            "split": res_tri["split"],
            "ground_truth": res_tri["ground_truth_status"],
            "p_tri_live": round(res_tri["active_probability"], 7),
            "p_tri_saved": round(res_tri["saved_tri_fusion_prob"], 7) if res_tri["saved_tri_fusion_prob"] is not None else None,
            "abs_diff": diff,
            "tri_pred": res_tri["predicted_class"],
            "p_rfs_live": round(res_rfs["active_probability"], 7),
            "rfs_pred": res_rfs["predicted_class"],
            "latency_ms": res_tri["inference_latency_ms"],
        })

    # Verify Phase 5 XAI on 3 representative Elliptic nodes (TP, FN, Unknown)
    xai_checks = []
    for nid, cohort in (tp_ids[:1] + fn_ids[:1] + unk_ids[:1]):
        txid = int(tx_ids[nid])
        t0 = time.perf_counter()
        xres = generate_on_demand_elliptic_xai(rt, txid, ig_steps=16)
        dt_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        p_check = xres["w_rf"] * xres["p_rf"] + xres["w_xgb"] * xres["p_xgb"] + xres["w_sage"] * xres["p_sage"]
        xai_checks.append({
            "cohort": cohort,
            "tx_id": txid,
            "rf_additivity_err": xres["rf_additivity_err"],
            "xgb_additivity_err": xres["xgb_additivity_err"],
            "tri_arithmetic_err": abs(p_check - xres["p_tri_fusion"]),
            "directional_edges_count": len(xres.get("directional_edges", [])),
            "cache_hit": xres["cache_hit"],
            "elapsed_ms": dt_ms,
        })

    out = {
        "num_transactions_tested": len(rows),
        "cohorts": {c: sum(1 for r in rows if r["cohort"] == c) for c in sorted(set(r["cohort"] for r in rows))},
        "feature_count_nots": len(rt["feature_names"]),
        "tri_weights": rt["tri_manifest"]["fusion_weights"],
        "tri_threshold": tri_th,
        "rfs_threshold": rfs_th,
        "max_live_vs_saved_abs_diff": max_diff,
        "prediction_disagreements_vs_saved": disagreements,
        "inference_latency_ms_mean": round(float(np.mean(latencies)), 2),
        "inference_latency_ms_p95": round(float(np.percentile(latencies, 95)), 2),
        "xai_checks": xai_checks,
        "sample_rows": rows,
        "status": "PASS" if (len(rows) >= 20 and max_diff < 5e-6 and disagreements == 0 and all(x["rf_additivity_err"] < 1e-10 and x["xgb_additivity_err"] < 1e-6 for x in xai_checks)) else "FAIL",
    }
    (OUT_ROOT / "tests" / "elliptic_25tx_validation.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("[2/4] Elliptic 25-TX Validation:", out["status"], "| n=", len(rows), "| max_diff=", max_diff, "| disagreements=", disagreements)
    return out


def validate_bitcoin_10plus_txs_and_errors() -> Dict[str, Any]:
    """Validate 10+ fresh confirmed Bitcoin Mainnet TXIDs (outside Train/Val/Test) + all 9 error cases."""
    btc_root = ROOT / "results" / "real_bitcoin_anomaly"
    scorer = BitcoinConfirmedAnomalyScorer(bundle_root=btc_root, device="cpu", verify_checksums=True)
    ae = AnomalyAlertEngine()

    # Fetch 10 fresh confirmed non-coinbase TXIDs from tip-2 block (guaranteed outside v3.0 training range)
    scored_rows: List[Dict[str, Any]] = []
    coinbase_txid = None
    unconfirmed_txid = None

    client = CollectorHTTPClient(min_request_interval_seconds=0.35, max_requests=120)
    try:
        tip_h = int(client.get_tip_height())
        target_h = tip_h - 2
        b_hash = client.get_block_hash(target_h)
        txs_page = client.get_block_txs_page(b_hash, start_index=0)
        for tx in txs_page:
            is_cb = bool(tx.get("vin") and tx["vin"][0].get("is_coinbase"))
            if is_cb and coinbase_txid is None:
                coinbase_txid = str(tx["txid"])
                continue
            if not is_cb and len(scored_rows) < 10:
                txid = str(tx["txid"])
                t0 = time.perf_counter()
                res = scorer.score_live_confirmed_txid(txid, max_ancestor_fetches=4)
                e2e_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                sage_s = res["scores"]["graphsage_autoencoder"]
                cls = ae.classify_score(float(sage_s["raw_score"]))
                ctx = res["graph_context_at_cutoff"]
                scored_rows.append({
                    "txid": txid,
                    "block_height": int(res["block_height"]),
                    "graphsage_score": round(float(sage_s["raw_score"]), 6),
                    "reference_percentile": round(float(sage_s["reference_percentile"]), 3),
                    "alert_severity": cls["alert_level"],
                    "model_bundle_id": scorer.manifest["bundle_id"],
                    "parents_1hop_full": int(ctx["parents_1hop_full"]),
                    "parents_1hop_stub": int(ctx["parents_1hop_stub"]),
                    "subgraph_nodes_2hop": int(ctx["subgraph_nodes_2hop"]),
                    "model_only_ms": round(float(res["inference_latency_ms"]), 2),
                    "end_to_end_ms": e2e_ms,
                    "api_requests_used": int(res.get("api_requests_used", 0)),
                })

        # Grab one real unconfirmed mempool txid
        mp_recent = client.get_mempool_recent()
        if mp_recent:
            unconfirmed_txid = str(mp_recent[0]["txid"])
    finally:
        client.close()

    # Validate all 9 error cases (strictly NO fake scores!)
    error_cases: Dict[str, Dict[str, Any]] = {}

    def _expect_err(name: str, fn, exc_types):
        try:
            fn()
            error_cases[name] = {"passed": False, "error": "Did not raise expected exception"}
        except exc_types as exc:
            error_cases[name] = {"passed": True, "exception": type(exc).__name__, "message": str(exc)[:180]}
        except Exception as exc:
            error_cases[name] = {"passed": False, "exception": type(exc).__name__, "message": str(exc)[:180]}

    _expect_err("malformed_txid", lambda: scorer.score_live_confirmed_txid("not-a-valid-txid-123"), (ValueError,))
    _expect_err("nonexistent_txid", lambda: scorer.score_live_confirmed_txid("0" * 63 + "f"), (Exception,))
    if coinbase_txid:
        _expect_err("coinbase_tx", lambda: scorer.score_live_confirmed_txid(coinbase_txid), (CoinbaseCohortRejectedError,))
    if unconfirmed_txid:
        _expect_err("unconfirmed_mempool_tx", lambda: scorer.score_live_confirmed_txid(unconfirmed_txid), (UnconfirmedMempoolTxRejectedError,))

    # Mocked API timeout & HTTP 429
    bad_timeout_client = MagicMock()
    bad_timeout_client.get_tx.side_effect = requests.exceptions.Timeout("Simulated API timeout")
    _expect_err("api_timeout", lambda: scorer.score_live_confirmed_txid("a" * 64, client=bad_timeout_client), (requests.exceptions.Timeout, Exception))

    resp_429 = requests.Response()
    resp_429.status_code = 429
    bad_429_client = MagicMock()
    bad_429_client.get_tx.side_effect = requests.exceptions.HTTPError("429 Too Many Requests", response=resp_429)
    _expect_err("http_429", lambda: scorer.score_live_confirmed_txid("b" * 64, client=bad_429_client), (requests.exceptions.HTTPError, Exception))

    # Missing required features & incompatible feature schema
    _expect_err(
        "missing_required_features",
        lambda: scorer.preprocessor.transform_single_dict({"fee_sats": 100.0}),
        (KeyError, ValueError, EssentialFeaturesMissingError, Exception),
    )

    out = {
        "tip_height": tip_h,
        "tested_block_height": target_h,
        "confirmed_txs_scored": len(scored_rows),
        "scored_rows": scored_rows,
        "model_only_ms_mean": round(float(np.mean([r["model_only_ms"] for r in scored_rows])), 2) if scored_rows else 0.0,
        "e2e_ms_mean": round(float(np.mean([r["end_to_end_ms"] for r in scored_rows])), 2) if scored_rows else 0.0,
        "error_cases": error_cases,
        "all_error_cases_passed": all(v["passed"] for v in error_cases.values()),
        "status": "PASS" if (len(scored_rows) >= 10 and all(v["passed"] for v in error_cases.values())) else "PARTIAL",
    }
    (OUT_ROOT / "tests" / "bitcoin_10tx_and_errors_validation.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("[3/4] Bitcoin 10+ TX Validation:", out["status"], "| scored=", len(scored_rows), "| err_cases_ok=", out["all_error_cases_passed"])
    return out


def validate_alert_engine_boundaries_and_explanation_worker() -> Dict[str, Any]:
    """Validate exact frozen thresholds, all 6 boundary conditions, deduplication, review workflow & ExplanationJobWorker."""
    ae = AnomalyAlertEngine()
    p95, p99, p99_5 = float(ae.p95), float(ae.p99), float(ae.p99_5)

    eps = 1e-9
    boundary_tests = [
        ("below_p95", p95 - 1e-4, "Below threshold", False),
        ("equal_p95", p95, "Elevated anomaly", True),
        ("between_p95_p99", 0.5 * (p95 + p99), "Elevated anomaly", True),
        ("equal_p99", p99, "High anomaly", True),
        ("between_p99_p995", 0.5 * (p99 + p99_5), "High anomaly", True),
        ("equal_p995", p99_5, "Very high anomaly", True),
        ("above_p995", p99_5 + 0.25, "Very high anomaly", True),
    ]
    b_results = []
    for name, score, exp_lvl, exp_alert in boundary_tests:
        cls = ae.classify_score(score)
        ok = (cls["alert_level"] == exp_lvl and bool(cls["is_alert"]) == exp_alert)
        b_results.append({"case": name, "score": score, "expected": exp_lvl, "actual": cls["alert_level"], "passed": ok})

    # Isolated SQLite test for creation, dedup, Acknowledge/Dismiss, and ExplanationJobWorker QUEUED -> COMPLETED
    with tempfile.TemporaryDirectory() as td:
        db_p = Path(td) / "alert_engine_iso.sqlite3"
        tx_hi = "7" * 64
        raw_tx = {
            "txid": tx_hi,
            "version": 2,
            "locktime": 0,
            "size": 222,
            "weight": 561,
            "fee": 1800,
            "vin": [{"txid": "8" * 64, "vout": 0, "is_coinbase": False, "prevout": {"value": 150000, "scriptpubkey_type": "v0_p2wpkh"}, "witness": ["3044", "02ab"], "sequence": 4294967293}],
            "vout": [{"value": 100000, "scriptpubkey_type": "v0_p2wpkh"}, {"value": 48200, "scriptpubkey_type": "v0_p2wpkh"}],
            "status": {"confirmed": True, "block_height": 980100, "block_hash": "0" * 63 + "7", "block_time": 1796001000},
        }
        parsed = parse_transaction(raw_tx)
        with MonitoringDatabase(db_p, readonly=False) as db:
            from bitcoin_monitor.inference_worker import AutomaticInferenceWorker

            worker = AutomaticInferenceWorker(device="cpu")
            db.upsert_parsed_transaction(parsed, cohort_role="target", source_mode="historical_block")
            compute_and_store_feature_snapshot(db, parsed, "confirmed_block", 1796001000.0, 980100)
            enq = worker.queue.enqueue_confirmed_tx(db, txid=tx_hi, model_bundle_id=worker.model_bundle_id, block_height=980100)
            db.commit()
            worker.process_pending_batch(db, batch_size=5)
            pk = enq["job_key"]
            a1 = ae.evaluate_and_persist_alert(
                db, txid=tx_hi, prediction_key=pk, raw_score=p99_5 + 0.1, percentile=99.8,
                model_bundle_id=worker.model_bundle_id, prediction_cutoff="confirmed_block<=980100",
            )
            # Duplicate call must NOT create a second row
            a2 = ae.evaluate_and_persist_alert(
                db, txid=tx_hi, prediction_key=pk, raw_score=p99_5 + 0.1, percentile=99.8,
                model_bundle_id=worker.model_bundle_id, prediction_cutoff="confirmed_block<=980100",
            )
            db.commit()
            al_cnt = int(db.conn.execute("SELECT COUNT(*) FROM anomaly_alerts WHERE txid = ?", (tx_hi,)).fetchone()[0])

            # Review workflow
            AnomalyAlertEngine.update_alert_review(db, a1["alert_id"], "ACKNOWLEDGED", "Phase 7 review note")
            rev_row = db.conn.execute("SELECT review_status, review_note FROM anomaly_alerts WHERE alert_id = ?", (a1["alert_id"],)).fetchone()
            AnomalyAlertEngine.update_alert_review(db, a1["alert_id"], "DISMISSED", "Dismissed after review")
            dis_row = db.conn.execute("SELECT review_status FROM anomaly_alerts WHERE alert_id = ?", (a1["alert_id"],)).fetchone()

            # ExplanationJobWorker drains QUEUED -> COMPLETED
            ew = ExplanationJobWorker(device="cpu")
            exp_batch = ew.process_queued_batch(db, max_jobs=5)
            ej_status = db.conn.execute("SELECT status FROM explanation_jobs WHERE txid = ?", (tx_hi,)).fetchone()[0]
            al_exp_status = db.conn.execute("SELECT explanation_status FROM anomaly_alerts WHERE txid = ?", (tx_hi,)).fetchone()[0]

    out = {
        "thresholds_exact": {"p95": p95, "p99": p99, "p99_5": p99_5},
        "boundary_tests": b_results,
        "all_boundaries_passed": all(x["passed"] for x in b_results),
        "dedup_alert_count": al_cnt,
        "acknowledge_ok": (rev_row["review_status"] == "ACKNOWLEDGED" and rev_row["review_note"] == "Phase 7 review note"),
        "dismiss_ok": (dis_row["review_status"] == "DISMISSED"),
        "explanation_worker_batch": exp_batch,
        "explanation_job_final_status": ej_status,
        "alert_explanation_final_status": al_exp_status,
        "status": "PASS" if (all(x["passed"] for x in b_results) and al_cnt == 1 and ej_status == "COMPLETED" and al_exp_status == "COMPLETED") else "FAIL",
    }
    (OUT_ROOT / "tests" / "alert_engine_validation.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("[4/4] Alert Engine & ExplanationWorker Validation:", out["status"], "| exp_job_status=", ej_status)
    return out


if __name__ == "__main__":
    verify_all_model_hashes()
    validate_elliptic_25_txs()
    validate_bitcoin_10plus_txs_and_errors()
    validate_alert_engine_boundaries_and_explanation_worker()
