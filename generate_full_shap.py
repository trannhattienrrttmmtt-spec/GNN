"""Generate resumable full-dataset Tree SHAP values for the verified RF model."""
from __future__ import annotations

import argparse
import json
import os
import tempfile
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import psutil
import shap

from data_loader import load_elliptic_data
from streamlit_xai_backend import EXPECTED_BUNDLE_ID, load_verified_xai_bundle
from xai_rf_shap import _normalize_positive_class_shap
from xai_verified_bundle import _scaler_from_saved_statistics, sha256_file


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results/week6_full_dataset_xai/shap"
CONFIG = {
    "schema_version": "1.0",
    "explainer": "shap.TreeExplainer",
    "shap_version": "0.46.0",
    "model_output": "raw; checked equal to predict_proba class probabilities",
    "feature_perturbation": "tree_path_dependent",
    "positive_class": 1,
    "feature_count": 166,
    "additivity_tolerance": 1.0e-5,
    "raw_probability_equivalence_tolerance": 1.0e-12,
    "top_positive_count": 10,
    "top_negative_count": 10,
}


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


def _new_manifest(model_sha: str, batch_size: int) -> Dict[str, object]:
    return {
        "schema_version": CONFIG["schema_version"],
        "model_bundle_id": EXPECTED_BUNDLE_ID,
        "model_sha256": model_sha,
        "config": CONFIG,
        "batch_size": int(batch_size),
        "total_nodes": 203769,
        "completed_rows": 0,
        "shards": {},
        "status": "IN_PROGRESS",
    }


def _load_or_create_manifest(path: Path, model_sha: str, batch_size: int) -> Dict[str, object]:
    if path.exists():
        try:
            manifest = json.loads(path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, UnicodeDecodeError):
            manifest = _recover_manifest_from_shards(model_sha, batch_size)
            _atomic_json(manifest, path)
        if (manifest.get("model_bundle_id") != EXPECTED_BUNDLE_ID
                or manifest.get("model_sha256") != model_sha
                or manifest.get("config") != CONFIG
                or int(manifest.get("total_nodes", -1)) != 203769):
            raise RuntimeError("Existing SHAP manifest provenance/config mismatch; refusing to resume or overwrite.")
        if int(manifest.get("batch_size", -1)) != batch_size:
            raise RuntimeError("Resume batch size differs from the existing SHAP manifest.")
        return manifest
    return _new_manifest(model_sha, batch_size)


def _recover_manifest_from_shards(model_sha: str, batch_size: int) -> Dict[str, object]:
    """Rebuild an unreadable run manifest from independently verifiable Parquet shards."""
    import re

    manifest = _new_manifest(model_sha, batch_size)
    shard_dir = OUT / "shards"
    pattern = re.compile(r"^shap_(\d{6})_(\d{6})\.parquet$")
    for path in sorted(shard_dir.glob("shap_*.parquet")):
        match = pattern.match(path.name)
        if not match:
            continue
        start_idx, end_idx = map(int, match.groups())
        try:
            frame = pd.read_parquet(path)
            _validate_shard(path, {
                "rows": end_idx - start_idx,
                "bundle_id": EXPECTED_BUNDLE_ID,
                "model_sha256": model_sha,
                "sha256": sha256_file(path),
            }, model_sha)
            nodes = frame["node_index"].to_numpy(dtype=np.int64)
            if not np.array_equal(nodes, np.arange(start_idx, end_idx, dtype=np.int64)):
                raise RuntimeError("SHAP shard node range does not match its filename.")
            errors = frame["additivity_abs_error"].to_numpy(dtype=np.float64)
            if (not np.isfinite(errors).all() or not frame["additivity_valid"].astype(bool).all()
                    or (errors > CONFIG["additivity_tolerance"]).any()):
                raise RuntimeError("SHAP shard additivity validation failed.")
            entry = {
                "node_start_inclusive": start_idx,
                "node_end_exclusive": end_idx,
                "rows": len(frame),
                "sha256": sha256_file(path),
                "bytes": path.stat().st_size,
                "max_additivity_error": float(errors.max(initial=0.0)),
                "max_raw_probability_difference": None,
                "bundle_id": EXPECTED_BUNDLE_ID,
                "model_sha256": model_sha,
            }
            manifest["shards"][path.name] = entry
            manifest["completed_rows"] += len(frame)
        except Exception as exc:
            # The shard is unregistered and failed independent Parquet/schema checks;
            # remove only this clearly corrupt partial output so resume can recompute it.
            path.unlink()
            print("Discarded unverified partial SHAP shard {}: {}".format(path.name, exc), flush=True)
    return manifest


def _top_feature_lists(values: np.ndarray):
    positive_indices = np.full((len(values), 10), -1, dtype=np.int16)
    negative_indices = np.full((len(values), 10), -1, dtype=np.int16)
    positive_values = np.zeros((len(values), 10), dtype=np.float64)
    negative_values = np.zeros((len(values), 10), dtype=np.float64)
    for row_i, row in enumerate(values):
        pos = np.flatnonzero(row > 0)
        neg = np.flatnonzero(row < 0)
        pos = pos[np.argsort(-row[pos], kind="stable")[:10]]
        neg = neg[np.argsort(row[neg], kind="stable")[:10]]
        positive_indices[row_i, :len(pos)] = pos.astype(np.int16)
        negative_indices[row_i, :len(neg)] = neg.astype(np.int16)
        positive_values[row_i, :len(pos)] = row[pos]
        negative_values[row_i, :len(neg)] = row[neg]
    return positive_indices, positive_values, negative_indices, negative_values


def _validate_shard(path: Path, entry: Dict[str, object], model_sha: str) -> None:
    if not path.is_file() or sha256_file(path) != entry.get("sha256"):
        raise RuntimeError("Completed SHAP shard is missing or has a checksum mismatch: {}".format(path))
    if entry.get("model_sha256") != model_sha or entry.get("bundle_id") != EXPECTED_BUNDLE_ID:
        raise RuntimeError("SHAP shard metadata provenance mismatch: {}".format(path))
    frame = pd.read_parquet(path)
    if len(frame) != int(entry["rows"]) or frame["node_index"].duplicated().any():
        raise RuntimeError("SHAP shard row/uniqueness integrity check failed: {}".format(path))
    feature_cols = ["shap_{:03d}".format(i) for i in range(166)]
    if not set(feature_cols).issubset(frame.columns):
        raise RuntimeError("SHAP shard lacks the complete 166-feature vector: {}".format(path))
    if not np.isfinite(frame[feature_cols].to_numpy(dtype=np.float64)).all():
        raise RuntimeError("SHAP shard contains non-finite feature values: {}".format(path))


def _assemble_outputs(shard_paths: List[Path]) -> Dict[str, int]:
    frames = [pd.read_parquet(path) for path in shard_paths]
    combined = pd.concat(frames, ignore_index=True).sort_values("node_index", kind="stable")
    if len(combined) != 203769 or combined["node_index"].nunique() != 203769:
        raise RuntimeError("Full SHAP shard coverage is incomplete or duplicated.")
    _atomic_parquet(combined, OUT / "shap_values.parquet")
    additivity = combined[[
        "node_index", "transaction_id", "time_step", "p_rf_illicit", "base_value_illicit_probability",
        "shap_sum_illicit_probability", "reconstructed_probability", "additivity_abs_error",
        "additivity_tolerance", "additivity_valid",
    ]].copy()
    _atomic_parquet(additivity, OUT / "shap_additivity_results.parquet")
    tops = combined[[
        "node_index", "transaction_id", "time_step", "top_positive_feature_indices",
        "top_positive_shap_values", "top_negative_feature_indices", "top_negative_shap_values",
    ]].copy()
    _atomic_parquet(tops, OUT / "shap_top_features.parquet")
    return {
        "nodes": int(len(combined)),
        "additivity_pass": int(combined["additivity_valid"].astype(bool).sum()),
        "additivity_fail": int((~combined["additivity_valid"].astype(bool)).sum()),
        "shard_count": int(len(shard_paths)),
    }


def generate(batch_size: int = 2048, resume: bool = True) -> Dict[str, object]:
    if batch_size <= 0:
        raise ValueError("batch_size must be positive.")
    if shap.__version__ != "0.46.0":
        raise RuntimeError("This full SHAP pipeline is verified only for SHAP 0.46.0; found {}.".format(shap.__version__))
    start_time = time.perf_counter()
    OUT.mkdir(parents=True, exist_ok=True)
    bundle = load_verified_xai_bundle(ROOT)
    model = bundle["rf_model"]
    model_sha = bundle["manifest"]["artifacts"]["rf"]["sha256"]
    manifest_path = OUT / "shap_manifest.json"
    manifest = _load_or_create_manifest(manifest_path, model_sha, batch_size)
    manifest["status"] = "IN_PROGRESS"
    _atomic_json(manifest, manifest_path)

    prediction_path = ROOT / "results/week6_full_dataset_xai/predictions/full_predictions.parquet"
    prediction_manifest_path = ROOT / "results/week6_full_dataset_xai/predictions/full_predictions_manifest.json"
    if not prediction_path.is_file() or not prediction_manifest_path.is_file():
        raise FileNotFoundError("Verified full-dataset predictions are required before full SHAP.")
    prediction_manifest = json.loads(prediction_manifest_path.read_text(encoding="utf-8"))
    if sha256_file(prediction_path) != prediction_manifest.get("prediction_sha256"):
        raise RuntimeError("Full prediction Parquet checksum mismatch; SHAP stopped.")
    predictions = pd.read_parquet(prediction_path, columns=["node_index", "transaction_id", "time_step", "p_rf"])
    if len(predictions) != 203769 or predictions["node_index"].duplicated().any():
        raise RuntimeError("Full predictions have incomplete or duplicate nodes; SHAP stopped.")

    data, frame, _ = load_elliptic_data(str(ROOT / "data"), feature_mode="AF")
    if (data.num_nodes != 203769 or data.x.size(1) != 166
            or frame["txId"].duplicated().any()):
        raise RuntimeError("Dataset schema/mapping differs from full-prediction artifact.")
    if (not np.array_equal(frame["txId"].to_numpy(dtype=np.int64), predictions["transaction_id"].to_numpy(dtype=np.int64))
            or not np.array_equal(frame["time_step"].to_numpy(dtype=np.int64), predictions["time_step"].to_numpy(dtype=np.int64))):
        raise RuntimeError("Full prediction transaction/time mapping differs from current AF dataset.")
    scaler = _scaler_from_saved_statistics(
        np.asarray(bundle["rf_bundle"]["scaler_mean"], dtype=np.float64),
        np.asarray(bundle["rf_bundle"]["scaler_scale"], dtype=np.float64),
    )
    scaled = scaler.transform(data.x.detach().cpu().numpy()).astype(np.float32)
    if not np.isfinite(scaled).all():
        raise RuntimeError("Scaled feature matrix contains non-finite values.")
    p_rf_full = predictions["p_rf"].to_numpy(dtype=np.float64)

    # Tree path cover is the fixed reference background; this does not use labels.
    explainer = shap.TreeExplainer(
        model, feature_perturbation="tree_path_dependent", model_output="raw",
        feature_names=["AF_feature_{}".format(i) for i in range(166)],
    )
    shard_dir = OUT / "shards"
    shard_dir.mkdir(parents=True, exist_ok=True)
    known = manifest.get("shards", {})
    expected_names = set()
    for start_idx in range(0, 203769, batch_size):
        end_idx = min(start_idx + batch_size, 203769)
        name = "shap_{:06d}_{:06d}.parquet".format(start_idx, end_idx)
        expected_names.add(name)
        shard_path = shard_dir / name
        entry = known.get(name)
        if entry:
            _validate_shard(shard_path, entry, model_sha)
            if resume:
                continue
            raise RuntimeError("Validated SHAP shard already exists; rerun with --resume to skip it safely.")
        if shard_path.exists() and not entry:
            # An atomic worker interruption can leave a complete shard that was
            # renamed successfully just before its manifest update. Verify it
            # against the locked predictions and current model before adopting it.
            orphan = pd.read_parquet(shard_path)
            _validate_shard(shard_path, {
                "rows": end_idx - start_idx,
                "bundle_id": EXPECTED_BUNDLE_ID,
                "model_sha256": model_sha,
                "sha256": sha256_file(shard_path),
            }, model_sha)
            expected_nodes = np.arange(start_idx, end_idx, dtype=np.int64)
            if not np.array_equal(orphan["node_index"].to_numpy(dtype=np.int64), expected_nodes):
                raise RuntimeError("Unregistered SHAP shard has the wrong node range: {}".format(shard_path))
            expected_rows = predictions.iloc[start_idx:end_idx]
            if (not np.array_equal(orphan["transaction_id"].to_numpy(dtype=np.int64), expected_rows["transaction_id"].to_numpy(dtype=np.int64))
                    or not np.array_equal(orphan["time_step"].to_numpy(dtype=np.int64), expected_rows["time_step"].to_numpy(dtype=np.int64))
                    or not np.allclose(orphan["p_rf_illicit"].to_numpy(dtype=np.float64), expected_rows["p_rf"].to_numpy(dtype=np.float64), rtol=0, atol=1e-12)
                    or not orphan["additivity_valid"].astype(bool).all()):
                raise RuntimeError("Unregistered SHAP shard fails mapping/probability/additivity gates: {}".format(shard_path))
            raw_output = np.asarray(explainer.model.predict(scaled[start_idx:end_idx]), dtype=np.float64)
            sklearn_probability = model.predict_proba(scaled[start_idx:end_idx]).astype(np.float64)
            raw_diff = float(np.max(np.abs(raw_output - sklearn_probability)))
            if raw_diff > CONFIG["raw_probability_equivalence_tolerance"]:
                raise RuntimeError("Unregistered SHAP shard raw output is not probability-equivalent: {}".format(shard_path))
            errors = orphan["additivity_abs_error"].to_numpy(dtype=np.float64)
            entry = {
                "node_start_inclusive": start_idx,
                "node_end_exclusive": end_idx,
                "rows": len(orphan),
                "sha256": sha256_file(shard_path),
                "bytes": shard_path.stat().st_size,
                "max_additivity_error": float(errors.max(initial=0.0)),
                "max_raw_probability_difference": raw_diff,
                "bundle_id": EXPECTED_BUNDLE_ID,
                "model_sha256": model_sha,
            }
            manifest["shards"][name] = entry
            manifest["completed_rows"] += len(orphan)
            _atomic_json(manifest, manifest_path)
            print("Adopted independently verified complete SHAP shard {}.".format(name), flush=True)
            continue
        X = scaled[start_idx:end_idx]
        raw = explainer.shap_values(X, check_additivity=True)
        values, base = _normalize_positive_class_shap(raw, explainer.expected_value, len(X), 166, 1)
        raw_model_output = np.asarray(explainer.model.predict(X), dtype=np.float64)
        sklearn_probability = model.predict_proba(X).astype(np.float64)
        if raw_model_output.shape != sklearn_probability.shape:
            raise RuntimeError("SHAP raw output dimensions do not match RF probability output.")
        raw_diff = float(np.max(np.abs(raw_model_output - sklearn_probability)))
        if raw_diff > CONFIG["raw_probability_equivalence_tolerance"]:
            raise RuntimeError("SHAP raw output is not probability-equivalent in rows {}:{} (max diff {}).".format(start_idx, end_idx, raw_diff))
        probability = sklearn_probability[:, 1]
        reconstructed = base + values.sum(axis=1)
        error = np.abs(reconstructed - probability)
        valid = error <= CONFIG["additivity_tolerance"]
        if not np.all(valid):
            raise RuntimeError("SHAP probability-space additivity failed in rows {}:{} (max error {}).".format(start_idx, end_idx, float(error.max())))
        if not np.allclose(probability, p_rf_full[start_idx:end_idx], rtol=0, atol=1e-12):
            raise RuntimeError("RF probability for SHAP batch differs from the saved full prediction artifact.")
        top_pos_i, top_pos_v, top_neg_i, top_neg_v = _top_feature_lists(values)
        shard_columns = {
            "node_index": np.arange(start_idx, end_idx, dtype=np.int64),
            "transaction_id": predictions["transaction_id"].to_numpy(dtype=np.int64)[start_idx:end_idx],
            "time_step": predictions["time_step"].to_numpy(dtype=np.int64)[start_idx:end_idx],
            "p_rf_illicit": probability,
            "base_value_illicit_probability": base,
            "shap_sum_illicit_probability": values.sum(axis=1),
            "reconstructed_probability": reconstructed,
            "additivity_abs_error": error,
            "additivity_tolerance": np.full(len(X), CONFIG["additivity_tolerance"], dtype=np.float64),
            "additivity_valid": valid,
            "top_positive_feature_indices": [r.tolist() for r in top_pos_i],
            "top_positive_shap_values": [r.tolist() for r in top_pos_v],
            "top_negative_feature_indices": [r.tolist() for r in top_neg_i],
            "top_negative_shap_values": [r.tolist() for r in top_neg_v],
        }
        for i in range(166):
            shard_columns["shap_{:03d}".format(i)] = values[:, i]
        # Build columns together; repeated DataFrame insertion fragments each
        # batch and produces avoidable overhead on a 203k-row run.
        shard = pd.DataFrame(shard_columns)
        _atomic_parquet(shard, shard_path)
        entry = {
            "rows": int(len(shard)),
            "node_start_inclusive": int(start_idx),
            "node_end_exclusive": int(end_idx),
            "sha256": sha256_file(shard_path),
            "bytes": int(shard_path.stat().st_size),
            "model_sha256": model_sha,
            "bundle_id": EXPECTED_BUNDLE_ID,
            "max_raw_probability_difference": raw_diff,
            "max_additivity_error": float(error.max(initial=0.0)),
        }
        manifest.setdefault("shards", {})[name] = entry
        manifest["completed_rows"] = int(sum(int(v["rows"]) for v in manifest["shards"].values()))
        _atomic_json(manifest, manifest_path)
        print("SHAP progress: {}/{} nodes; batch max additivity error {:.3g}".format(
            manifest["completed_rows"], manifest["total_nodes"], entry["max_additivity_error"]), flush=True)

    if set(manifest["shards"]) != expected_names:
        raise RuntimeError("SHAP manifest contains unexpected/missing shard ranges.")
    paths = [shard_dir / name for name in sorted(expected_names)]
    for path in paths:
        _validate_shard(path, manifest["shards"][path.name], model_sha)
    coverage = _assemble_outputs(paths)
    manifest["status"] = "COMPLETE" if coverage["nodes"] == 203769 and coverage["additivity_fail"] == 0 else "PARTIAL_OR_FAILED"
    manifest["completed_rows"] = coverage["nodes"]
    manifest["coverage"] = coverage
    manifest["elapsed_seconds_this_run"] = time.perf_counter() - start_time
    manifest["shap_values_sha256"] = sha256_file(OUT / "shap_values.parquet")
    manifest["shap_top_features_sha256"] = sha256_file(OUT / "shap_top_features.parquet")
    manifest["shap_additivity_results_sha256"] = sha256_file(OUT / "shap_additivity_results.parquet")
    _atomic_json(manifest, manifest_path)
    report = [
        "# Full RF Tree SHAP — coverage report", "",
        "- Bundle: `{}`".format(EXPECTED_BUNDLE_ID),
        "- RF checkpoint SHA256: `{}`".format(model_sha),
        "- Method: SHAP 0.46.0 TreeExplainer, tree_path_dependent, raw output independently checked against Illicit `predict_proba`.",
        "- Coverage: {} / 203769 unique nodes ({}%).".format(coverage["nodes"], 100.0 * coverage["nodes"] / 203769),
        "- Per-node probability-space additivity: {}/{} pass; {} fail; tolerance {:.1e}.".format(
            coverage["additivity_pass"], coverage["nodes"], coverage["additivity_fail"], CONFIG["additivity_tolerance"]),
        "- All feature values are stored for 166 AF features; the output also stores base values, node mapping, and top positive/negative features.",
        "- Resume validates each completed shard's model/bundle provenance, schema, node uniqueness, finite values, and SHA256 before skipping it.",
        "- Features are kept anonymous (`AF_feature_0` … `AF_feature_165`); no Test metrics were computed.",
    ]
    (OUT / "shap_coverage_report.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch-size", type=int, default=2048)
    parser.add_argument("--resume", action="store_true", help="validate and skip completed shards")
    args = parser.parse_args()
    print(json.dumps(generate(args.batch_size, args.resume), indent=2))


if __name__ == "__main__":
    main()
