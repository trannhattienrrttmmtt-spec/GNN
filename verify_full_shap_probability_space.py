"""Verify TreeExplainer raw output against verified RF probabilities for every row."""
from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import shap

from data_loader import load_elliptic_data
from streamlit_xai_backend import EXPECTED_BUNDLE_ID, load_verified_xai_bundle
from xai_verified_bundle import _scaler_from_saved_statistics, sha256_file


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results/week6_full_dataset_xai/shap"
TOLERANCE = 1.0e-12
BATCH_SIZE = 2048


def _atomic_json(payload: dict, path: Path) -> None:
    fd, name = tempfile.mkstemp(prefix=path.stem + ".", suffix=".tmp", dir=str(path.parent))
    os.close(fd)
    temp = Path(name)
    try:
        temp.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
        os.replace(str(temp), str(path))
    finally:
        if temp.exists():
            temp.unlink()


def main() -> dict:
    if shap.__version__ != "0.46.0":
        raise RuntimeError("Expected SHAP 0.46.0, found {}.".format(shap.__version__))
    manifest_path = OUT / "shap_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if (manifest.get("status") != "COMPLETE" or manifest.get("completed_rows") != 203769
            or manifest.get("model_bundle_id") != EXPECTED_BUNDLE_ID):
        raise RuntimeError("Full SHAP manifest is incomplete or references a different model bundle.")
    bundle = load_verified_xai_bundle(ROOT)
    model_sha = bundle["manifest"]["artifacts"]["rf"]["sha256"]
    if model_sha != manifest.get("model_sha256"):
        raise RuntimeError("RF artifact SHA256 differs from the SHAP manifest.")
    prediction_path = ROOT / "results/week6_full_dataset_xai/predictions/full_predictions.parquet"
    prediction_manifest = json.loads((prediction_path.parent / "full_predictions_manifest.json").read_text(encoding="utf-8"))
    if sha256_file(prediction_path) != prediction_manifest.get("prediction_sha256"):
        raise RuntimeError("Full prediction Parquet integrity check failed.")
    predictions = pd.read_parquet(prediction_path, columns=["node_index", "transaction_id", "time_step", "p_rf"])
    if len(predictions) != 203769 or predictions["node_index"].duplicated().any():
        raise RuntimeError("Full prediction node mapping is incomplete or duplicated.")

    data, frame, _ = load_elliptic_data(str(ROOT / "data"), feature_mode="AF")
    if (data.num_nodes != 203769 or data.x.size(1) != 166
            or not np.array_equal(frame["txId"].to_numpy(dtype=np.int64), predictions["transaction_id"].to_numpy(dtype=np.int64))
            or not np.array_equal(frame["time_step"].to_numpy(dtype=np.int64), predictions["time_step"].to_numpy(dtype=np.int64))):
        raise RuntimeError("Dataset and locked prediction node mapping differ.")
    scaler = _scaler_from_saved_statistics(
        np.asarray(bundle["rf_bundle"]["scaler_mean"], dtype=np.float64),
        np.asarray(bundle["rf_bundle"]["scaler_scale"], dtype=np.float64),
    )
    scaled = scaler.transform(data.x.detach().cpu().numpy()).astype(np.float32)
    explainer = shap.TreeExplainer(
        bundle["rf_model"], feature_perturbation="tree_path_dependent", model_output="raw",
        feature_names=["AF_feature_{}".format(i) for i in range(166)],
    )

    maximum = 0.0
    checked = 0
    for name, entry in sorted(manifest["shards"].items()):
        path = OUT / "shards" / name
        if sha256_file(path) != entry.get("sha256"):
            raise RuntimeError("SHAP shard SHA256 mismatch: {}".format(name))
        start, end = int(entry["node_start_inclusive"]), int(entry["node_end_exclusive"])
        shard = pd.read_parquet(path)
        expected = predictions.iloc[start:end]
        if (len(shard) != end - start
                or not np.array_equal(shard["node_index"].to_numpy(dtype=np.int64), np.arange(start, end, dtype=np.int64))
                or not np.array_equal(shard["transaction_id"].to_numpy(dtype=np.int64), expected["transaction_id"].to_numpy(dtype=np.int64))
                or not np.array_equal(shard["time_step"].to_numpy(dtype=np.int64), expected["time_step"].to_numpy(dtype=np.int64))):
            raise RuntimeError("SHAP shard node mapping mismatch: {}".format(name))
        X = scaled[start:end]
        raw = np.asarray(explainer.model.predict(X), dtype=np.float64)
        probability = bundle["rf_model"].predict_proba(X).astype(np.float64)
        if raw.shape != probability.shape or probability.shape != (end - start, 2):
            raise RuntimeError("SHAP raw output/class dimensions mismatch: {}".format(name))
        raw_diff = float(np.max(np.abs(raw - probability)))
        locked_diff = float(np.max(np.abs(probability[:, 1] - expected["p_rf"].to_numpy(dtype=np.float64))))
        if raw_diff > TOLERANCE or locked_diff > TOLERANCE:
            raise RuntimeError("SHAP probability-space equivalence failed at shard {}.".format(name))
        entry["max_raw_probability_difference"] = raw_diff
        entry["max_locked_rf_probability_difference"] = locked_diff
        maximum = max(maximum, raw_diff, locked_diff)
        checked += end - start
    if checked != 203769:
        raise RuntimeError("Raw-output verification covered {} of 203769 nodes.".format(checked))

    gate = {
        "status": "PASS", "nodes": checked,
        "shap_raw_vs_rf_predict_proba_max_abs_difference": maximum,
        "tolerance_absolute": TOLERANCE,
        "test_labels_used": False, "labels_used": False,
        "model_bundle_id": EXPECTED_BUNDLE_ID, "rf_sha256": model_sha,
        "method": "TreeExplainer model raw predict vs verified RF predict_proba on saved Train-scaled AF features",
    }
    manifest["raw_probability_equivalence_validation"] = gate
    _atomic_json(manifest, manifest_path)
    return gate


if __name__ == "__main__":
    print(json.dumps(main(), indent=2))
