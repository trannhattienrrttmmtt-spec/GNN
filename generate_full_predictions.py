"""Generate checked full-dataset RF/GAT/fusion probabilities from the Week-5 bundle.

This is inference only. It never fits a scaler/model, reads labels for scoring,
or writes the prediction artifact unless all 2,989 Validation rows pass the
locked-vector regression gate.
"""
from __future__ import annotations

import argparse
import json
import os
import tempfile
import time
from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd
import psutil
import torch

from data_loader import load_elliptic_data
from run_gnn import build_temporal_prefix
from streamlit_xai_backend import (
    ALPHA,
    EXPECTED_BUNDLE_ID,
    FUSION_THRESHOLD,
    load_verified_xai_bundle,
)
from xai_verified_bundle import _scaler_from_saved_statistics, sha256_file


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results/week6_full_dataset_xai"
EXPECTED_NODES = 203769
EXPECTED_FEATURES = 166
REGRESSION_TOLERANCE = {"rf": 1.0e-12, "gat": 1.0e-5, "fusion": 1.0e-5}


def _atomic_parquet(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=path.stem + ".", suffix=".tmp.parquet", dir=str(path.parent))
    os.close(fd)
    temporary = Path(name)
    try:
        frame.to_parquet(temporary, index=False, engine="pyarrow")
        os.replace(str(temporary), str(path))
    finally:
        if temporary.exists():
            temporary.unlink()


def _atomic_json(payload: Dict[str, object], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=path.stem + ".", suffix=".tmp", dir=str(path.parent))
    os.close(fd)
    temporary = Path(name)
    try:
        temporary.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
        os.replace(str(temporary), str(path))
    finally:
        if temporary.exists():
            temporary.unlink()


def _split_for_time(times: np.ndarray) -> np.ndarray:
    return np.where(times <= 30, "train", np.where(times <= 34, "validation", "test"))


def _run_gat_by_temporal_step(model, data, device: torch.device) -> np.ndarray:
    times = data.time_steps.detach().cpu().numpy().astype(np.int64)
    probabilities = np.full(data.num_nodes, np.nan, dtype=np.float64)
    model.eval()
    with torch.no_grad():
        for step in sorted(np.unique(times).tolist()):
            view = build_temporal_prefix(data, int(step), device)
            targets = np.flatnonzero(times == int(step))
            local_targets = view["global_to_local"][torch.as_tensor(targets, dtype=torch.long)]
            logits = model(view["x"], view["edge_index"])
            values = torch.softmax(logits[local_targets], dim=-1)[:, 1]
            probabilities[targets] = values.detach().cpu().numpy().astype(np.float64)
            del view, logits, values, local_targets
            if device.type == "cuda":
                torch.cuda.synchronize(device)
    if not np.isfinite(probabilities).all():
        raise RuntimeError("GAT temporal inference left nodes without finite probabilities.")
    return probabilities


def generate(device_name: str = "auto", rf_batch_size: int = 4096) -> Dict[str, object]:
    if rf_batch_size <= 0:
        raise ValueError("rf_batch_size must be positive.")
    started = time.perf_counter()
    process = psutil.Process()
    peak_rss = process.memory_info().rss

    # Integrity gate: validates model hashes, manifest, locked vectors, scaler,
    # feature order, node mapping, probability finiteness and fusion arithmetic.
    bundle = load_verified_xai_bundle(ROOT)
    manifest = bundle["manifest"]
    if manifest["model_bundle_id"] != EXPECTED_BUNDLE_ID:
        raise RuntimeError("Unexpected verified model bundle ID.")

    if device_name == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device_name)
        if device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but not available; use --device cpu.")

    data, frame, _ = load_elliptic_data(str(ROOT / "data"), feature_mode="AF")
    if data.num_nodes != EXPECTED_NODES or data.x.size(1) != EXPECTED_FEATURES:
        raise RuntimeError("Dataset node/feature dimensions differ from the audited Elliptic AF dataset.")
    if frame["txId"].duplicated().any():
        raise RuntimeError("Transaction IDs are not unique; refusing ambiguous node lookup.")
    if frame["txId"].isna().any() or not np.isfinite(data.x.numpy()).all():
        raise RuntimeError("Dataset has missing transaction IDs or non-finite features.")

    rf_bundle = bundle["rf_bundle"]
    rf = bundle["rf_model"]
    if list(np.asarray(rf.classes_).tolist()) != [0, 1]:
        raise RuntimeError("RF classes do not verify Licit=0, Illicit=1.")
    scaler = _scaler_from_saved_statistics(
        np.asarray(rf_bundle["scaler_mean"], dtype=np.float64),
        np.asarray(rf_bundle["scaler_scale"], dtype=np.float64),
    )
    raw_features = data.x.detach().cpu().numpy()
    scaled = scaler.transform(raw_features).astype(np.float32)
    if scaled.shape != (EXPECTED_NODES, EXPECTED_FEATURES) or not np.isfinite(scaled).all():
        raise RuntimeError("Scaled AF matrix has an invalid shape or non-finite values.")
    data.x = torch.from_numpy(scaled)

    p_rf = np.empty(data.num_nodes, dtype=np.float64)
    illicit_col = list(np.asarray(rf.classes_).tolist()).index(1)
    for start_idx in range(0, data.num_nodes, rf_batch_size):
        end_idx = min(start_idx + rf_batch_size, data.num_nodes)
        p_rf[start_idx:end_idx] = rf.predict_proba(scaled[start_idx:end_idx])[:, illicit_col]
        peak_rss = max(peak_rss, process.memory_info().rss)
    if not np.isfinite(p_rf).all():
        raise RuntimeError("RF generated non-finite probabilities.")

    gat_model = bundle["gat_model"].to(device).eval()
    gat_model_before = sha256_file(
        ROOT / "results/week5_xai/verified_models" / manifest["artifacts"]["gat"]["copied_path"]
    )
    p_gat = _run_gat_by_temporal_step(gat_model, data, device)
    if device.type == "cuda":
        torch.cuda.empty_cache()
    gat_model_after = sha256_file(
        ROOT / "results/week5_xai/verified_models" / manifest["artifacts"]["gat"]["copied_path"]
    )
    if gat_model_before != gat_model_after or gat_model_after != manifest["artifacts"]["gat"]["sha256"]:
        raise RuntimeError("GAT checkpoint bytes changed during inference.")

    rf_weighted = (1.0 - ALPHA) * p_rf
    gat_weighted = ALPHA * p_gat
    p_fusion = rf_weighted + gat_weighted
    if not (np.isfinite(p_gat).all() and np.isfinite(p_fusion).all()):
        raise RuntimeError("GAT/Fusion probabilities contain non-finite values.")
    if any(np.any((p < 0) | (p > 1)) for p in (p_rf, p_gat, p_fusion)):
        raise RuntimeError("A probability is outside [0, 1].")

    # Regression gate by node_index; no Test labels or metrics are read.
    validation = bundle["validation"].sort_values("node_index", kind="stable")
    val_nodes = validation["node_index"].to_numpy(dtype=np.int64)
    val_rf = validation["p_rf_illicit"].to_numpy(dtype=np.float64)
    val_gat = validation["p_gat_illicit"].to_numpy(dtype=np.float64)
    val_fusion = validation["p_fusion_illicit"].to_numpy(dtype=np.float64)
    gates = {}
    for name, actual, expected in (
        ("rf", p_rf[val_nodes], val_rf),
        ("gat", p_gat[val_nodes], val_gat),
        ("fusion", p_fusion[val_nodes], val_fusion),
    ):
        delta = np.abs(actual - expected)
        gates[name] = {
            "pass": bool(np.all(delta <= REGRESSION_TOLERANCE[name])),
            "rows": int(len(delta)),
            "tolerance_absolute": REGRESSION_TOLERANCE[name],
            "max_absolute_difference": float(delta.max()),
            "mean_absolute_difference": float(delta.mean()),
            "mismatches": int((delta > REGRESSION_TOLERANCE[name]).sum()),
        }
    gate_report = {
        "model_bundle_id": EXPECTED_BUNDLE_ID,
        "model_artifact_sha256": {
            "rf": manifest["artifacts"]["rf"]["sha256"],
            "gat": manifest["artifacts"]["gat"]["sha256"],
        },
        "validation_protocol": "target-time temporal prefix <= target time step",
        "validation_nodes": int(len(val_nodes)),
        "gates": gates,
        "overall_pass": all(v["pass"] for v in gates.values()),
        "test_labels_used": False,
        "test_metrics_computed": False,
        "created_unix_time": time.time(),
    }
    _atomic_json(gate_report, OUT / "reports/validation_regression_gate.json")
    if not gate_report["overall_pass"]:
        raise RuntimeError("Validation regression gate failed; full prediction Parquet was not written.")

    times = data.time_steps.detach().cpu().numpy().astype(np.int64)
    labels = data.y.detach().cpu().numpy().astype(np.int64)
    ground_truth = np.where(labels == 1, "Illicit", np.where(labels == 0, "Licit", "Unknown"))
    predicted = np.where(p_fusion >= FUSION_THRESHOLD, "Illicit", "Licit")
    output = pd.DataFrame({
        "node_index": np.arange(data.num_nodes, dtype=np.int64),
        "transaction_id": frame["txId"].to_numpy(dtype=np.int64),
        "time_step": times,
        "split": _split_for_time(times),
        "ground_truth_status": ground_truth,
        "p_rf": p_rf,
        "p_gat": p_gat,
        "rf_weighted": rf_weighted,
        "gat_weighted": gat_weighted,
        "p_fusion": p_fusion,
        "threshold": np.full(data.num_nodes, FUSION_THRESHOLD, dtype=np.float64),
        "predicted_class": predicted,
        "bundle_id": np.full(data.num_nodes, EXPECTED_BUNDLE_ID, dtype=object),
    })
    if (output["node_index"].nunique() != EXPECTED_NODES
            or output["transaction_id"].nunique() != EXPECTED_NODES
            or output.isna().any().any()):
        raise RuntimeError("Output mapping uniqueness/completeness check failed.")
    if not np.allclose(output["rf_weighted"] + output["gat_weighted"], output["p_fusion"], rtol=0, atol=1e-15):
        raise RuntimeError("Fusion decomposition is inconsistent.")

    prediction_path = OUT / "predictions/full_predictions.parquet"
    _atomic_parquet(output, prediction_path)
    result = {
        "schema_version": "1.0",
        "model_bundle_id": EXPECTED_BUNDLE_ID,
        "model_artifact_sha256": {
            "rf": manifest["artifacts"]["rf"]["sha256"],
            "gat": manifest["artifacts"]["gat"]["sha256"],
        },
        "prediction_path": str(prediction_path.relative_to(ROOT)),
        "prediction_sha256": sha256_file(prediction_path),
        "rows": int(len(output)),
        "unique_node_index": int(output["node_index"].nunique()),
        "unique_transaction_id": int(output["transaction_id"].nunique()),
        "rf_class_order": [0, 1],
        "positive_class": "Illicit",
        "fusion_alpha_gat": ALPHA,
        "fusion_threshold": FUSION_THRESHOLD,
        "temporal_protocol": "GAT target at time t is scored on directed graph prefix with both edge endpoints and nodes at time <= t; Validation per-target-time prefixes reproduce the locked bundle vectors.",
        "within_snapshot_transductive": True,
        "train_predictions": "in-sample; not out-of-sample evaluation",
        "test_labels_used_for_inference_or_selection": False,
        "test_metrics_computed": False,
        "regression_gate": gate_report,
        "elapsed_seconds": time.perf_counter() - started,
        "peak_rss_bytes_observed": int(peak_rss),
        "device": str(device),
        "rf_batch_size": int(rf_batch_size),
        "atomic_write": True,
    }
    _atomic_json(result, OUT / "predictions/full_predictions_manifest.json")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--rf-batch-size", type=int, default=4096)
    args = parser.parse_args()
    print(json.dumps(generate(args.device, args.rf_batch_size), indent=2))


if __name__ == "__main__":
    main()
