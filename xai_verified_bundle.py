"""Build a checksummed, Validation-only XAI bundle from existing Week-4 artifacts.

This module never trains models, selects thresholds, writes Week-4 artifacts, or
performs inference on the Test split. Existing bundle artifacts are immutable:
the command reuses byte-identical files and refuses to overwrite different ones.
"""
from __future__ import annotations

import csv
import hashlib
import json
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, Tuple

import joblib
import numpy as np
import pandas as pd
import sklearn
import torch
import torch_geometric
from sklearn.metrics import (average_precision_score, confusion_matrix,
                             f1_score, precision_score, recall_score)
from sklearn.preprocessing import StandardScaler

from data_loader import load_elliptic_data
from models import GNNModel
from run_gnn import build_temporal_prefix


SCRIPT_VERSION = "1.0.0"
ROOT = Path(__file__).resolve().parent
SOURCE_RF = ROOT / "results/week4_temporal_v2/late_fusion/rf_af_seed42_reconstructed.joblib"
SOURCE_GAT = ROOT / "checkpoints/week4_temporal_v2/AF_gat_seed42.pt"
OUTPUT_DIR = ROOT / "results/week5_xai/verified_models"
RF_COPY = OUTPUT_DIR / "rf_af_seed42_reconstructed.joblib"
GAT_COPY = OUTPUT_DIR / "AF_gat_seed42_current.pt"
ALPHA = 0.30
FUSION_THRESHOLD = 0.44
RF_THRESHOLD = 0.44
VALIDATION_CUTOFF = 34


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def sha256_probability_vector(values: Iterable[float]) -> str:
    """Hash ordered probabilities as canonical little-endian float64 bytes."""
    vector = np.asarray(values, dtype="<f8").reshape(-1)
    return hashlib.sha256(vector.tobytes(order="C")).hexdigest()


def fuse_probabilities(p_rf: Iterable[float], p_gat: Iterable[float],
                       alpha: float = ALPHA) -> np.ndarray:
    """Return fixed-weight component probability fusion; does not fit/tune."""
    rf = np.asarray(p_rf, dtype=np.float64).reshape(-1)
    gat = np.asarray(p_gat, dtype=np.float64).reshape(-1)
    if rf.shape != gat.shape:
        raise ValueError("RF and GAT probability vectors must have the same shape.")
    if not np.isfinite(rf).all() or not np.isfinite(gat).all():
        raise ValueError("Fusion inputs must contain only finite probabilities.")
    if np.any((rf < 0) | (rf > 1)) or np.any((gat < 0) | (gat > 1)):
        raise ValueError("Fusion inputs must be probabilities in [0, 1].")
    if not 0.0 <= float(alpha) <= 1.0:
        raise ValueError("alpha must be between 0 and 1.")
    return (1.0 - float(alpha)) * rf + float(alpha) * gat


def _copy_immutable(source: Path, destination: Path) -> str:
    if not source.is_file():
        raise FileNotFoundError("Required source artifact not found: {}".format(source))
    source_hash = sha256_file(source)
    if destination.exists():
        if not destination.is_file() or sha256_file(destination) != source_hash:
            raise FileExistsError(
                "Refusing to overwrite non-identical verified artifact: {}".format(destination)
            )
    else:
        shutil.copy2(str(source), str(destination))
    if sha256_file(destination) != source_hash:
        raise IOError("Copied artifact checksum mismatch: {}".format(destination))
    return source_hash


def _load_rf(path: Path) -> Tuple[Any, Dict[str, Any]]:
    bundle = joblib.load(path)
    if not isinstance(bundle, dict) or not {"model", "scaler_mean", "scaler_scale", "metadata"}.issubset(bundle):
        raise ValueError("RF artifact is missing model/scaler/metadata fields.")
    model = bundle["model"]
    if (model.__class__.__name__ != "RandomForestClassifier"
            or int(model.n_features_in_) != 166
            or list(np.asarray(model.classes_).tolist()) != [0, 1]):
        raise ValueError("RF artifact does not have the expected AF feature/class mapping.")
    metadata = bundle["metadata"]
    if metadata.get("feature_mode") != "AF" or int(metadata.get("seed", -1)) != 42:
        raise ValueError("RF artifact metadata is not AF seed 42.")
    mean = np.asarray(bundle["scaler_mean"], dtype=np.float64)
    scale = np.asarray(bundle["scaler_scale"], dtype=np.float64)
    if mean.shape != (166,) or scale.shape != (166,) or not np.isfinite(mean).all() or not np.isfinite(scale).all():
        raise ValueError("RF scaler metadata must contain 166 finite means and scales.")
    if np.any(scale <= 0):
        raise ValueError("RF scaler scales must be positive.")
    # RandomForestClassifier(n_jobs=-1) can sum per-worker tree votes in a
    # different floating-point order between calls. Single-worker inference is
    # applied only to this in-memory copy and leaves the serialized artifact intact.
    model.set_params(n_jobs=1)
    return bundle, model


def _load_gat(path: Path, device: torch.device) -> Tuple[GNNModel, Dict[str, Any], Dict[str, Any]]:
    checkpoint = torch.load(str(path), map_location="cpu", weights_only=False)
    if not isinstance(checkpoint, dict) or not {"state_dict", "metadata"}.issubset(checkpoint):
        raise ValueError("GAT checkpoint must contain state_dict and metadata.")
    metadata = checkpoint["metadata"]
    expected = {"model_type": "gat", "feature_mode": "AF", "seed": 42,
                "in_channels": 166, "hidden_channels": 96, "out_channels": 2,
                "checkpoint_selection_metric": "validation_f1",
                "preprocessing_fit_split": "Train", "temporal_safe": True}
    for key, value in expected.items():
        if metadata.get(key) != value:
            raise ValueError("GAT checkpoint metadata {}={!r}, expected {!r}.".format(
                key, metadata.get(key), value))
    if len(metadata.get("scaler_mean", [])) != 166 or len(metadata.get("scaler_scale", [])) != 166:
        raise ValueError("GAT checkpoint has incomplete scaler metadata.")
    model = GNNModel(
        in_channels=int(metadata["in_channels"]),
        hidden_channels=int(metadata["hidden_channels"]),
        out_channels=int(metadata["out_channels"]),
        model_type="gat", dropout=float(metadata["dropout"]),
        heads=int(metadata["heads"]),
    )
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    model.to(device).eval()
    return model, checkpoint, metadata


def _scaler_from_saved_statistics(mean: np.ndarray, scale: np.ndarray) -> StandardScaler:
    """Use saved Train-fitted stats only; deliberately does not call fit()."""
    scaler = StandardScaler()
    scaler.mean_ = np.asarray(mean, dtype=np.float64).copy()
    scaler.scale_ = np.asarray(scale, dtype=np.float64).copy()
    scaler.var_ = scaler.scale_ ** 2
    scaler.n_features_in_ = int(scaler.mean_.size)
    scaler.n_samples_seen_ = 1
    return scaler


def _metrics(y_true: np.ndarray, probabilities: np.ndarray, threshold: float) -> Dict[str, Any]:
    labels = np.asarray(y_true, dtype=np.int64).reshape(-1)
    probs = np.asarray(probabilities, dtype=np.float64).reshape(-1)
    if labels.shape != probs.shape:
        raise ValueError("Labels and probability vectors must have the same shape.")
    pred = (probs >= float(threshold)).astype(np.int64)
    tn, fp, fn, tp = confusion_matrix(labels, pred, labels=[0, 1]).ravel()
    return {
        "threshold": float(threshold),
        "pr_auc": float(average_precision_score(labels, probs)),
        "precision": float(precision_score(labels, pred, zero_division=0)),
        "recall": float(recall_score(labels, pred, zero_division=0)),
        "f1": float(f1_score(labels, pred, zero_division=0)),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
        "predicted_illicit_count": int(pred.sum()),
        "probability_summary": {
            "min": float(probs.min()), "max": float(probs.max()),
            "mean": float(probs.mean()), "std": float(probs.std()),
        },
    }


def _write_csv(path: Path, fieldnames: list, rows: Iterable[Dict[str, Any]]) -> None:
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _source_hashes() -> Dict[str, str]:
    files = {
        "xai_verified_bundle.py": ROOT / "xai_verified_bundle.py",
        "data_loader.py": ROOT / "data_loader.py",
        "models.py": ROOT / "models.py",
        "run_gnn.py": ROOT / "run_gnn.py",
        "analyze_late_fusion.py_reference_only": ROOT / "analyze_late_fusion.py",
    }
    return {name: sha256_file(path) for name, path in files.items()}


def build_bundle() -> Dict[str, Any]:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    rf_hash = _copy_immutable(SOURCE_RF, RF_COPY)
    gat_hash = _copy_immutable(SOURCE_GAT, GAT_COPY)
    bundle_id = "week5-xai-af-seed42-" + hashlib.sha256((rf_hash + gat_hash).encode()).hexdigest()[:12]

    rf_bundle, rf = _load_rf(RF_COPY)
    device = torch.device("cpu")
    gat_model, checkpoint, gat_metadata = _load_gat(GAT_COPY, device)
    rf_mean = np.asarray(rf_bundle["scaler_mean"], dtype=np.float64)
    rf_scale = np.asarray(rf_bundle["scaler_scale"], dtype=np.float64)
    gat_mean = np.asarray(gat_metadata["scaler_mean"], dtype=np.float64)
    gat_scale = np.asarray(gat_metadata["scaler_scale"], dtype=np.float64)
    if not np.allclose(rf_mean, gat_mean, rtol=1e-7, atol=1e-8):
        raise ValueError("Copied RF and GAT scaler means differ.")
    if not np.allclose(rf_scale, gat_scale, rtol=1e-7, atol=1e-8):
        raise ValueError("Copied RF and GAT scaler scales differ.")

    data, frame, _ = load_elliptic_data(str(ROOT / "data"), feature_mode="AF")
    raw_features = data.x.detach().cpu().numpy()
    if raw_features.shape[1] != 166 or len(frame) != data.num_nodes:
        raise ValueError("AF data dimensions or DataFrame/node order mismatch.")
    if frame["txId"].duplicated().any():
        raise ValueError("Transaction IDs are not unique; node-index mapping is ambiguous.")
    scaler = _scaler_from_saved_statistics(rf_mean, rf_scale)
    scaled_features = scaler.transform(raw_features).astype(np.float32)
    data.x = torch.from_numpy(scaled_features)

    # Only construct the established <=34 temporal prefix and its Validation targets.
    view = build_temporal_prefix(data, VALIDATION_CUTOFF, device)
    global_indices = np.flatnonzero(data.val_mask.detach().cpu().numpy())
    view_val_global = view["global_nodes"][view["val_mask"]].detach().cpu().numpy()
    if not np.array_equal(global_indices, view_val_global):
        raise ValueError("Validation node ordering differs between data and temporal-prefix maps.")
    if int(data.time_steps[torch.as_tensor(view["global_nodes"])].max()) > VALIDATION_CUTOFF:
        raise ValueError("Temporal prefix contains a node after the Validation cutoff.")
    if not np.array_equal(frame.index.to_numpy()[global_indices], global_indices):
        raise ValueError("DataFrame order is not the global node-index order.")

    with torch.no_grad():
        logits = gat_model(view["x"], view["edge_index"])
        p_gat = torch.softmax(logits[view["val_mask"]], dim=1)[:, 1].cpu().numpy().astype(np.float64)
    if not np.isfinite(p_gat).all():
        raise ValueError("GAT generated non-finite Validation probabilities.")

    p_rf = rf.predict_proba(scaled_features[global_indices])[:, list(rf.classes_).index(1)].astype(np.float64)
    p_fusion = fuse_probabilities(p_rf, p_gat, ALPHA)
    if not np.isfinite(p_rf).all() or not np.isfinite(p_fusion).all():
        raise ValueError("Non-finite RF/fusion probabilities.")
    rf_weighted = (1.0 - ALPHA) * p_rf
    gat_weighted = ALPHA * p_gat
    if not np.allclose(rf_weighted + gat_weighted, p_fusion, rtol=0, atol=1e-15):
        raise AssertionError("Fusion contributions do not sum to the fused probability.")

    ids = frame["txId"].to_numpy()[global_indices]
    steps = frame["time_step"].to_numpy()[global_indices].astype(np.int64)
    labels = data.y.detach().cpu().numpy()[global_indices].astype(np.int64)
    if not np.isin(labels, [0, 1]).all():
        raise ValueError("Validation targets must be labeled Licit/Illicit nodes.")
    rf_pred = (p_rf >= RF_THRESHOLD).astype(np.int64)
    gat_threshold = float(gat_metadata["threshold"])
    gat_pred = (p_gat >= gat_threshold).astype(np.int64)
    fusion_pred = (p_fusion >= FUSION_THRESHOLD).astype(np.int64)

    rf_rows = [{"model_bundle_id": bundle_id,
                "node_index": int(i), "transaction_id": int(tx), "time_step": int(step),
                "validation_label_for_offline_scoring": int(y),
                "p_rf_illicit": float(p), "rf_predicted_class_at_0.44": int(pred)}
               for i, tx, step, y, p, pred in zip(global_indices, ids, steps, labels, p_rf, rf_pred)]
    gat_rows = [{"model_bundle_id": bundle_id,
                 "node_index": int(i), "transaction_id": int(tx), "time_step": int(step),
                 "validation_label_for_offline_scoring": int(y),
                 "p_gat_illicit": float(p), "gat_checkpoint_threshold": gat_threshold,
                 "gat_predicted_class_at_checkpoint_threshold": int(pred)}
                for i, tx, step, y, p, pred in zip(global_indices, ids, steps, labels, p_gat, gat_pred)]
    fusion_rows = [{"model_bundle_id": bundle_id,
                    "node_index": int(i), "transaction_id": int(tx), "time_step": int(step),
                    "validation_label_for_offline_scoring": int(y),
                    "p_rf_illicit": float(pr), "rf_weighted_contribution": float(rw),
                    "p_gat_illicit": float(pg), "gat_weighted_contribution": float(gw),
                    "alpha": ALPHA, "p_fusion_illicit": float(pf),
                    "fusion_threshold": FUSION_THRESHOLD, "fusion_predicted_class": int(pred)}
                   for i, tx, step, y, pr, rw, pg, gw, pf, pred in zip(
                       global_indices, ids, steps, labels, p_rf, rf_weighted, p_gat, gat_weighted,
                       p_fusion, fusion_pred)]

    _write_csv(OUTPUT_DIR / "rf_validation_predictions.csv", list(rf_rows[0]), rf_rows)
    _write_csv(OUTPUT_DIR / "gat_validation_predictions.csv", list(gat_rows[0]), gat_rows)
    _write_csv(OUTPUT_DIR / "fusion_validation_predictions.csv", list(fusion_rows[0]), fusion_rows)

    # Save the exact node-index/transaction-ID mapping present in this temporal prefix.
    prefix_indices = view["global_nodes"].detach().cpu().numpy()
    mapping_rows = [{"node_index": int(i), "transaction_id": int(frame.iloc[int(i)]["txId"]),
                     "time_step": int(frame.iloc[int(i)]["time_step"])} for i in prefix_indices]
    mapping_path = OUTPUT_DIR / "node_index_mapping.csv"
    _write_csv(mapping_path, ["node_index", "transaction_id", "time_step"], mapping_rows)

    rf_metrics = _metrics(labels, p_rf, RF_THRESHOLD)
    gat_metrics = _metrics(labels, p_gat, gat_threshold)
    fusion_metrics = _metrics(labels, p_fusion, FUSION_THRESHOLD)
    scaler_hash = hashlib.sha256(rf_mean.astype("<f8").tobytes() + rf_scale.astype("<f8").tobytes()).hexdigest()
    source_hashes = _source_hashes()
    mapping_hash = sha256_file(mapping_path)
    validation_files = {}
    for name in ("rf_validation_predictions.csv", "gat_validation_predictions.csv",
                 "fusion_validation_predictions.csv"):
        path = OUTPUT_DIR / name
        validation_files[name] = {"bytes": path.stat().st_size, "sha256": sha256_file(path)}
    prediction_hashes = {
        "p_rf_illicit": sha256_probability_vector(p_rf),
        "p_gat_illicit": sha256_probability_vector(p_gat),
        "p_fusion_illicit": sha256_probability_vector(p_fusion),
        "canonicalization": "ordered one-dimensional little-endian float64 bytes; node_index ascending",
    }

    manifest = {
        "model_bundle_id": bundle_id,
        "bundle_kind": "new verified XAI Validation bundle; not a reproduction of historical 2026-11-06 Late Fusion",
        "bundle_created_utc": datetime.now(timezone.utc).isoformat(),
        "script_version": SCRIPT_VERSION,
        "script_and_pipeline_sha256": source_hashes,
        "historical_late_fusion": {
            "run_date": "2026-11-06", "alpha": 0.30, "threshold": 0.44,
            "gat_checkpoint_path_recorded": "checkpoints/week4_temporal_v2/AF_gat_seed42.pt",
            "original_checkpoint_provenance": "UNVERIFIED; original checkpoint not found; no original checkpoint SHA or probability vectors saved",
        },
        "artifacts": {
            "rf": {"copied_path": RF_COPY.name, "source_path": str(SOURCE_RF.resolve()),
                   "bytes": RF_COPY.stat().st_size, "sha256": rf_hash,
                   "class": "RandomForestClassifier", "seed": 42,
                   "n_estimators": int(rf.n_estimators), "max_depth": rf.max_depth,
                   "class_weight": rf.class_weight, "classes": [int(x) for x in rf.classes_],
                   "inference_n_jobs": 1,
                   "inference_n_jobs_note": "temporary in-memory execution setting for stable probability summation; artifact bytes/config remain unchanged"},
            "gat": {"copied_path": GAT_COPY.name, "source_path": str(SOURCE_GAT.resolve()),
                    "bytes": GAT_COPY.stat().st_size, "sha256": gat_hash,
                    "seed": int(gat_metadata["seed"]), "feature_mode": gat_metadata["feature_mode"],
                    "architecture": {"model_type": gat_metadata["model_type"],
                                     "layers": 2, "in_channels": int(gat_metadata["in_channels"]),
                                     "hidden_channels": int(gat_metadata["hidden_channels"]),
                                     "out_channels": int(gat_metadata["out_channels"]),
                                     "attention_heads_first_layer": int(gat_metadata["heads"]),
                                     "second_layer_heads": 1, "dropout": float(gat_metadata["dropout"]),
                                     "skip_projection": True},
                    "metadata_created_utc": gat_metadata.get("created_utc"),
                    "checkpoint_validation_threshold": float(gat_metadata["threshold"]),
                    "checkpoint_validation_f1": float(gat_metadata["val_f1"]),
                    "loss_configuration": gat_metadata.get("configuration", {}),
                    "class_weights": gat_metadata.get("class_weights")},
        },
        "data_and_inference": {
            "feature_mode": "AF", "feature_count": 166,
            "feature_order": [{"index": i, "name": "AF_feature_{}".format(i),
                               "source_column": "time_step" if i == 0 else "f_{}".format(i - 1)}
                              for i in range(166)],
            "transaction_id_column": "txId", "node_index_mapping_file": mapping_path.name,
            "node_index_mapping_sha256": mapping_hash,
            "node_index_mapping_scope": "all nodes in the temporal prefix through time_step 34; no future nodes",
            "node_index_mapping_rule": "load_elliptic_data AF DataFrame row index; transaction IDs unique; Validation indices ascending",
            "class_mapping": {"Licit": 0, "Illicit": 1, "Unknown": -1,
                              "rf_positive_class_index": list(rf.classes_).index(1),
                              "gat_positive_output_column": 1},
            "preprocessing": "apply RF artifact's saved StandardScaler mean/scale to float32 raw AF features; no scaler fit; GAT scaler metadata checked against RF stats",
            "scaler_fit_split": "Train only (metadata); scaler stats are loaded from artifacts",
            "scaler_statistics_sha256": scaler_hash,
            "edge_direction": "Elliptic txId1 -> txId2 retained by the original data loader",
            "temporal_protocol": "full directed graph prefix through time_step 34; Validation target nodes are time steps 31-34",
            "validation_rows": int(len(global_indices)),
            "validation_labeled_illicit_count": int(labels.sum()),
            "validation_node_order": "ascending global node_index from AF feature/DataFrame order",
            "test_inference_or_scoring": False,
        },
        "fusion": {"formula": "P_fusion=(1-alpha)*P_RF+alpha*P_GAT",
                   "alpha": ALPHA, "rf_weight": 1.0 - ALPHA,
                   "threshold": FUSION_THRESHOLD,
                   "rf_individual_threshold": RF_THRESHOLD,
                   "gat_individual_threshold": gat_threshold,
                   "fusion_components_sum_check": "PASS; abs error <= 1e-15 for all Validation rows"},
        "prediction_vectors": prediction_hashes,
        "validation_prediction_files": validation_files,
        "validation_metrics": {"rf": rf_metrics, "gat": gat_metrics, "fusion": fusion_metrics},
        "historical_comparison_warning": "This bundle uses the current checkpoint at its SHA256; its predictions and metrics are not the 2026-11-06 historical Late Fusion result and must not be described as Test F1=0.8116.",
    }
    manifest_path = OUTPUT_DIR / "model_bundle_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    integrity = [
        "# Checkpoint integrity report", "",
        "Both Week-4 source artifacts were copied byte-for-byte; no Week-4 file was changed.", "",
        "| Model | Source | Bundle copy | Bytes | SHA256 | Copy integrity |", "|---|---|---|---:|---|---|",
        "| RF AF seed 42 | `{}` | `{}` | {} | `{}` | PASS |".format(SOURCE_RF.relative_to(ROOT), RF_COPY.name, RF_COPY.stat().st_size, rf_hash),
        "| GAT AF seed 42 current | `{}` | `{}` | {} | `{}` | PASS |".format(SOURCE_GAT.relative_to(ROOT), GAT_COPY.name, GAT_COPY.stat().st_size, gat_hash),
        "", "Historical distinction: the November 6 GAT checkpoint is not available. The bundle copy is explicitly the current checkpoint created November 13; its source path's historical name does not establish identity with the older file.",
        "", "Strict `state_dict` loading into the metadata-defined GAT architecture: PASS.",
        "Saved RF/GAT scaler means and scales agree within `rtol=1e-7, atol=1e-8`: PASS.",
        "No checkpoint was trained, updated, or overwritten by this process.", "",
    ]
    (OUTPUT_DIR / "checkpoint_integrity_report.md").write_text("\n".join(integrity), encoding="utf-8")

    report = [
        "# Verified XAI bundle — Validation report", "",
        "## Identity and scope", "",
        "- Bundle ID: `{}`".format(bundle_id),
        "- This is a new XAI bundle built from the current, checksummed Week-4 artifacts. It is distinct from the historical November 6 Late Fusion result.",
        "- Validation only: {} labeled nodes ({} Illicit), time steps 31–34; node_index ascending.".format(len(labels), int(labels.sum())),
        "- No Test prediction, metric, threshold selection, or training was performed.",
        "- Feature order: `time_step`, then `f_0` through `f_164` (names `AF_feature_0` through `AF_feature_165`).",
        "- Class mapping: Licit=0, Illicit=1, Unknown=-1. RF classes are `[0, 1]`; GAT output column 1 is treated as Illicit.",
        "- Saved scaler stats came from artifact metadata; no fit was performed during bundle inference.", "",
        "- RF probability inference used one worker in memory for reproducible tree-vote summation; the copied estimator artifact was not modified.",
        "## Validation results", "",
        "| Model | Threshold | PR-AUC | Precision | Recall | F1 | TP | FP | FN | TN |", "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, metrics in (("RF", rf_metrics), ("GAT", gat_metrics), ("RF + GAT fusion", fusion_metrics)):
        report.append("| {} | {:.6f} | {:.6f} | {:.6f} | {:.6f} | {:.6f} | {} | {} | {} | {} |".format(
            name, metrics["threshold"], metrics["pr_auc"], metrics["precision"], metrics["recall"], metrics["f1"],
            metrics["tp"], metrics["fp"], metrics["fn"], metrics["tn"]))
    report.extend([
        "", "GAT uses its checkpoint threshold {:.6f}; Fusion uses the requested fixed alpha 0.30 and threshold 0.44. No threshold was reselected.".format(gat_threshold),
        "", "## Probability-vector lock", "",
        "| Vector | Rows | SHA256 |", "|---|---:|---|",
        "| RF Illicit probability | {} | `{}` |".format(len(p_rf), prediction_hashes["p_rf_illicit"]),
        "| GAT Illicit probability | {} | `{}` |".format(len(p_gat), prediction_hashes["p_gat_illicit"]),
        "| Fused probability | {} | `{}` |".format(len(p_fusion), prediction_hashes["p_fusion_illicit"]),
        "", "Node mapping CSV SHA256: `{}`.".format(mapping_hash),
        "Fusion contribution check: PASS; for each row `0.70*P_RF + 0.30*P_GAT = P_fusion` within absolute tolerance 1e-15.",
        "" , "## Historical result boundary", "",
        "A. Historical Late Fusion on 2026-11-06: the original GAT checkpoint is missing and its provenance remains UNVERIFIED.",
        "B. New verified XAI bundle: current GAT checkpoint SHA256 `{}` and RF artifact SHA256 `{}`; Validation probabilities are locked in this bundle.".format(gat_hash, rf_hash),
        "", "This bundle does not reproduce or claim the historical Test F1=0.8116. Its Validation metrics are not Test metrics.",
    ])
    (OUTPUT_DIR / "verified_model_validation_report.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    return manifest


if __name__ == "__main__":
    result = build_bundle()
    print("Built {} with {} Validation nodes.".format(
        result["model_bundle_id"], result["data_and_inference"]["validation_rows"]))
