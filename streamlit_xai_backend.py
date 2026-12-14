"""Verified, cached-by-caller access to saved Week-5 XAI artifacts.

This module only validates/loads saved artifacts. It does not run model
inference or recompute SHAP/GNNExplainer for Streamlit interactions.
"""
from __future__ import annotations

import json
import hashlib
import sqlite3
from pathlib import Path
from typing import Dict, Iterable

import numpy as np
import pandas as pd
import torch

from xai_verified_bundle import (
    _load_gat,
    _load_rf,
    sha256_file,
    sha256_probability_vector,
)


EXPECTED_BUNDLE_ID = "week5-xai-af-seed42-26c2e41d0968"
ALPHA = 0.30
FUSION_THRESHOLD = 0.44

_RELATIVE_ARTIFACTS = [
    "results/week5_xai/verified_models/model_bundle_manifest.json",
    "results/week5_xai/verified_models/rf_af_seed42_reconstructed.joblib",
    "results/week5_xai/verified_models/AF_gat_seed42_current.pt",
    "results/week5_xai/verified_models/rf_validation_predictions.csv",
    "results/week5_xai/verified_models/gat_validation_predictions.csv",
    "results/week5_xai/verified_models/fusion_validation_predictions.csv",
    "results/week5_xai/verified_models/node_index_mapping.csv",
    "results/week5_xai/shap/shap_local_explanations.csv",
    "results/week5_xai/shap/shap_global_feature_importance.csv",
    "results/week5_xai/shap/shap_additivity_check.csv",
    "results/week5_xai/shap/shap_gat_feature_comparison.csv",
    "results/week5_xai/shap/shap_validation_samples.csv",
    "results/week5_xai/shap/shap_summary.png",
    "results/week5_xai/gnnexplainer/gat_explanations.json",
    "results/week5_xai/gnnexplainer/gat_feature_importance.csv",
    "results/week5_xai/gnnexplainer/gat_edge_importance.csv",
    "results/week5_xai/gnnexplainer/explanation_fidelity.csv",
    "results/week5_xai/fidelity_quality/feature_fidelity_summary.csv",
    "results/week5_xai/fidelity_quality/edge_receptive_field_audit.csv",
    "results/week5_xai/fusion_explanations/fusion_component_explanations.csv",
]


def artifact_signature(project_root: str | Path) -> tuple:
    """Content-addressed cache key; detects changed same-size/re-timestamped files."""
    root = Path(project_root)
    signature = []
    for relative in _RELATIVE_ARTIFACTS:
        path = root / relative
        if not path.is_file():
            signature.append((relative, None))
        else:
            signature.append((relative, sha256_file(path)))
    return tuple(signature)


def _require_columns(frame: pd.DataFrame, columns: Iterable[str], name: str) -> None:
    missing = sorted(set(columns) - set(frame.columns))
    if missing:
        raise RuntimeError("{} is missing required columns: {}".format(name, ", ".join(missing)))


def _read_csv(root: Path, relative: str, **kwargs) -> pd.DataFrame:
    path = root / relative
    if not path.is_file():
        raise FileNotFoundError("Required XAI artifact missing: {}".format(path))
    return pd.read_csv(path, **kwargs)


def load_verified_xai_bundle(project_root: str | Path) -> Dict[str, object]:
    """Validate bundle hashes/mappings and return saved predictions/explanations.

    RF and GAT artifacts are loaded once by the Streamlit caller's
    ``cache_resource``. No ``predict``, ``fit``, or explanation method is called.
    """
    root = Path(project_root).resolve()
    bundle_dir = root / "results/week5_xai/verified_models"
    manifest_path = bundle_dir / "model_bundle_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError("Verified XAI bundle manifest missing: {}".format(manifest_path))
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("model_bundle_id") != EXPECTED_BUNDLE_ID:
        raise RuntimeError("Wrong verified XAI bundle ID: {}".format(manifest.get("model_bundle_id")))
    if float(manifest["fusion"].get("alpha", -1)) != ALPHA or float(manifest["fusion"].get("threshold", -1)) != FUSION_THRESHOLD:
        raise RuntimeError("Bundle alpha/threshold differ from the locked XAI configuration.")

    artifact_paths = {
        "rf": bundle_dir / manifest["artifacts"]["rf"]["copied_path"],
        "gat": bundle_dir / manifest["artifacts"]["gat"]["copied_path"],
    }
    for name, path in artifact_paths.items():
        if not path.is_file():
            raise FileNotFoundError("Verified {} model artifact missing: {}".format(name.upper(), path))
        expected = manifest["artifacts"][name]["sha256"]
        actual = sha256_file(path)
        if actual != expected:
            raise RuntimeError("{} artifact SHA256 mismatch; expected {}, found {}.".format(name.upper(), expected, actual))

    # Verify CSV byte hashes and vector hashes before trusting any displayed value.
    prediction_frames = {}
    for name in ("rf", "gat", "fusion"):
        filename = "{}_validation_predictions.csv".format(name)
        path = bundle_dir / filename
        info = manifest["validation_prediction_files"].get(filename)
        if info is None or not path.is_file():
            raise FileNotFoundError("Verified prediction artifact missing: {}".format(path))
        if path.stat().st_size != int(info["bytes"]) or sha256_file(path) != info["sha256"]:
            raise RuntimeError("Locked Validation prediction CSV integrity mismatch: {}".format(path))
        prediction_frames[name] = pd.read_csv(path, float_precision="round_trip")
        column = {"rf": "p_rf_illicit", "gat": "p_gat_illicit", "fusion": "p_fusion_illicit"}[name]
        if sha256_probability_vector(prediction_frames[name][column].to_numpy(dtype=np.float64)) != manifest["prediction_vectors"][column]:
            raise RuntimeError("Locked {} Validation probability vector checksum mismatch.".format(name.upper()))

    mapping_path = bundle_dir / manifest["data_and_inference"]["node_index_mapping_file"]
    if not mapping_path.is_file() or sha256_file(mapping_path) != manifest["data_and_inference"]["node_index_mapping_sha256"]:
        raise RuntimeError("Verified node-index mapping is missing or has a checksum mismatch.")
    node_mapping = pd.read_csv(mapping_path)
    _require_columns(node_mapping, ["node_index", "transaction_id", "time_step"], "node_index_mapping.csv")
    if node_mapping["node_index"].duplicated().any() or node_mapping["transaction_id"].duplicated().any():
        raise RuntimeError("Verified node mapping contains duplicate node or transaction IDs.")
    if (node_mapping["time_step"] > 34).any():
        raise RuntimeError("Verified node mapping contains nodes after the Validation cutoff.")

    rf_rows, gat_rows, fusion_rows = (prediction_frames[name] for name in ("rf", "gat", "fusion"))
    for name, frame in (("RF", rf_rows), ("GAT", gat_rows), ("Fusion", fusion_rows)):
        _require_columns(frame, ["model_bundle_id", "node_index", "transaction_id", "time_step"], name + " predictions")
        if not (frame["model_bundle_id"] == EXPECTED_BUNDLE_ID).all():
            raise RuntimeError("{} prediction CSV contains a different bundle ID.".format(name))
    for frame in (rf_rows, gat_rows, fusion_rows):
        if frame["node_index"].duplicated().any():
            raise RuntimeError("Validation prediction CSV contains duplicate node indices.")
    if not np.array_equal(rf_rows["node_index"].to_numpy(), gat_rows["node_index"].to_numpy()) or not np.array_equal(rf_rows["node_index"].to_numpy(), fusion_rows["node_index"].to_numpy()):
        raise RuntimeError("RF/GAT/Fusion Validation node orders differ.")
    for column in ("transaction_id", "time_step"):
        if not np.array_equal(rf_rows[column].to_numpy(), gat_rows[column].to_numpy()) or not np.array_equal(rf_rows[column].to_numpy(), fusion_rows[column].to_numpy()):
            raise RuntimeError("RF/GAT/Fusion Validation {} mappings differ.".format(column))
    mapping_idx = node_mapping.set_index("node_index")
    idx = rf_rows["node_index"].to_numpy(dtype=np.int64)
    try:
        mapped_tx = mapping_idx.loc[idx, "transaction_id"].to_numpy()
        mapped_time = mapping_idx.loc[idx, "time_step"].to_numpy()
    except KeyError as exc:
        raise RuntimeError("Validation prediction references a node missing from verified mapping.") from exc
    if not np.array_equal(mapped_tx, rf_rows["transaction_id"].to_numpy()) or not np.array_equal(mapped_time, rf_rows["time_step"].to_numpy()):
        raise RuntimeError("Validation prediction transaction/time mapping differs from verified node mapping.")

    p_rf = rf_rows["p_rf_illicit"].to_numpy(dtype=np.float64)
    p_gat = gat_rows["p_gat_illicit"].to_numpy(dtype=np.float64)
    p_fusion = fusion_rows["p_fusion_illicit"].to_numpy(dtype=np.float64)
    if not np.isfinite(p_rf).all() or not np.isfinite(p_gat).all() or not np.isfinite(p_fusion).all():
        raise RuntimeError("Verified prediction CSV contains non-finite probabilities.")
    computed_fusion = (1.0 - ALPHA) * p_rf + ALPHA * p_gat
    if not np.allclose(computed_fusion, p_fusion, rtol=0, atol=1e-15):
        raise RuntimeError("Verified Fusion probabilities do not match locked RF/GAT arithmetic.")
    if not np.array_equal((p_fusion >= FUSION_THRESHOLD).astype(np.int64), fusion_rows["fusion_predicted_class"].to_numpy(dtype=np.int64)):
        raise RuntimeError("Fusion threshold labels do not match the locked 0.44 threshold.")

    # Load actual model artifacts once, using the project's strict loaders.
    rf_bundle, rf_model = _load_rf(artifact_paths["rf"])
    gat_model, gat_checkpoint, gat_metadata = _load_gat(artifact_paths["gat"], torch.device("cpu"))
    if (list(np.asarray(rf_model.classes_).tolist()) != [0, 1]
            or rf_model.__class__.__name__ != "RandomForestClassifier"
            or int(rf_model.n_features_in_) != 166):
        raise RuntimeError("Loaded RF artifact class/schema differs from the verified bundle.")
    if gat_metadata.get("feature_mode") != "AF" or int(gat_metadata.get("seed", -1)) != 42:
        raise RuntimeError("Loaded GAT checkpoint metadata differs from the verified bundle.")
    scaler_mean = np.asarray(rf_bundle["scaler_mean"], dtype="<f8")
    scaler_scale = np.asarray(rf_bundle["scaler_scale"], dtype="<f8")
    scaler_hash = hashlib.sha256(scaler_mean.tobytes() + scaler_scale.tobytes()).hexdigest()
    if scaler_hash != manifest["data_and_inference"]["scaler_statistics_sha256"]:
        raise RuntimeError("RF scaler statistics checksum differs from the verified bundle.")
    if (len(gat_metadata.get("scaler_mean", [])) != 166
            or not np.allclose(scaler_mean, np.asarray(gat_metadata["scaler_mean"], dtype=np.float64), rtol=1e-7, atol=1e-8)
            or not np.allclose(scaler_scale, np.asarray(gat_metadata["scaler_scale"], dtype=np.float64), rtol=1e-7, atol=1e-8)):
        raise RuntimeError("RF/GAT saved scaler metadata does not match.")
    feature_order = [{"index": i, "name": "AF_feature_{}".format(i),
                      "source_column": "time_step" if i == 0 else "f_{}".format(i - 1)}
                     for i in range(166)]
    if manifest["data_and_inference"].get("feature_order") != feature_order:
        raise RuntimeError("Manifest AF feature order differs from the 166-column verified order.")

    shap_local = _read_csv(root, "results/week5_xai/shap/shap_local_explanations.csv", float_precision="round_trip")
    _require_columns(shap_local, [
        "model_bundle_id", "node_index", "transaction_id", "time_step", "feature_index",
        "feature_name", "shap_value_illicit_probability", "shap_base_value_probability",
        "rf_probability_reconstructed", "shap_additivity_abs_error",
        "positive_contribution_rank", "negative_contribution_rank",
    ], "shap_local_explanations.csv")
    if not (shap_local["model_bundle_id"] == EXPECTED_BUNDLE_ID).all():
        raise RuntimeError("SHAP local explanation CSV contains a different bundle ID.")
    if shap_local.duplicated(["node_index", "feature_index"]).any():
        raise RuntimeError("SHAP local explanation has duplicate node-feature rows.")
    local_nodes = shap_local.groupby("node_index", sort=False)
    if not (local_nodes.size() == 166).all() or not local_nodes["feature_index"].apply(lambda s: set(s.astype(int)) == set(range(166))).all():
        raise RuntimeError("SHAP local explanation does not contain exactly 166 features per node.")
    shap_validation_nodes = set(map(int, shap_local["node_index"].unique()))

    additivity = _read_csv(root, "results/week5_xai/shap/shap_additivity_check.csv")
    _require_columns(additivity, ["scope", "node_index", "transaction_id", "absolute_error", "tolerance", "pass"], "shap_additivity_check.csv")
    if not additivity["pass"].astype(bool).all():
        raise RuntimeError("One or more saved SHAP additivity checks failed.")

    shap_global = _read_csv(root, "results/week5_xai/shap/shap_global_feature_importance.csv")
    _require_columns(shap_global, ["feature_index", "feature_name", "mean_abs_shap_illicit_probability", "rank", "is_top_20", "n_validation_observations", "validation_sampling_seed"], "shap_global_feature_importance.csv")
    shap_samples = _read_csv(root, "results/week5_xai/shap/shap_validation_samples.csv")
    _require_columns(shap_samples, ["node_index", "transaction_id", "time_step", "is_gnnexplainer_local_node", "is_global_validation_sample", "global_sampling_seed", "global_sample_size"], "shap_validation_samples.csv")
    if shap_samples["node_index"].duplicated().any():
        raise RuntimeError("SHAP validation sample manifest contains duplicate node indices.")
    shap_comparison = _read_csv(root, "results/week5_xai/shap/shap_gat_feature_comparison.csv")
    _require_columns(shap_comparison, ["node_index", "transaction_id", "rf_top20_by_abs_shap", "gat_top20_by_feature_mask", "top20_jaccard", "p_rf_illicit", "p_gat_illicit", "p_fusion_illicit", "fusion_alpha_gat", "fusion_threshold", "fusion_prediction"], "shap_gat_feature_comparison.csv")

    gnn_path = root / "results/week5_xai/gnnexplainer/gat_explanations.json"
    if not gnn_path.is_file():
        raise FileNotFoundError("Saved GNNExplainer explanations missing: {}".format(gnn_path))
    gnn_payload = json.loads(gnn_path.read_text(encoding="utf-8"))
    if gnn_payload.get("bundle_id") != EXPECTED_BUNDLE_ID:
        raise RuntimeError("GNNExplainer JSON bundle ID mismatch.")
    gnn_by_node = {int(item["node_index"]): item for item in gnn_payload.get("explanations", [])}
    feature_table = _read_csv(root, "results/week5_xai/gnnexplainer/gat_feature_importance.csv")
    _require_columns(feature_table, ["node_index", "transaction_id", "time_step", "feature_index", "feature_name", "importance", "rank"], "gat_feature_importance.csv")
    edge_table = _read_csv(root, "results/week5_xai/gnnexplainer/gat_edge_importance.csv")
    _require_columns(edge_table, ["node_index", "transaction_id", "source_node_index", "source_transaction_id", "target_node_index", "target_transaction_id", "edge_importance", "edge_mask_source"], "gat_edge_importance.csv")
    edge_audit = _read_csv(root, "results/week5_xai/fidelity_quality/edge_receptive_field_audit.csv")
    _require_columns(edge_audit, ["node_index", "transaction_id", "edge_index_in_mask", "edge_is_original_directed_edge", "edge_participates_in_target_2_layer_receptive_field"], "edge_receptive_field_audit.csv")
    summary_image = root / "results/week5_xai/shap/shap_summary.png"
    if not summary_image.is_file():
        raise FileNotFoundError("Saved global SHAP summary image missing: {}".format(summary_image))
    for node, item in gnn_by_node.items():
        if int(item["transaction_id"]) != int(mapping_idx.loc[node, "transaction_id"]):
            raise RuntimeError("GNNExplainer transaction/node mapping mismatch for node {}.".format(node))
        if item.get("bundle_id") != EXPECTED_BUNDLE_ID:
            raise RuntimeError("GNNExplainer per-node bundle ID mismatch for node {}.".format(node))
        for edge in item.get("subgraph_edges", []):
            if edge.get("edge_mask_source") != "GNNExplainer":
                raise RuntimeError("Saved GNN edge value is not sourced from GNNExplainer mask.")
            if int(edge["source_node_index"]) not in mapping_idx.index or int(edge["target_node_index"]) not in mapping_idx.index:
                raise RuntimeError("Saved GNN subgraph edge references a node outside verified mapping.")

    fusion_components = _read_csv(root, "results/week5_xai/fusion_explanations/fusion_component_explanations.csv", float_precision="round_trip")
    _require_columns(fusion_components, ["node_index", "transaction_id", "model_bundle_id", "p_rf_illicit", "rf_weighted_probability_component", "p_gat_illicit", "gat_weighted_probability_component", "p_fusion_illicit_saved", "fusion_threshold", "fusion_predicted_class"], "fusion_component_explanations.csv")
    if not (fusion_components["model_bundle_id"] == EXPECTED_BUNDLE_ID).all():
        raise RuntimeError("Saved Fusion component explanations have a different bundle ID.")
    if not np.allclose(
        fusion_components["rf_weighted_probability_component"].to_numpy(dtype=np.float64)
        + fusion_components["gat_weighted_probability_component"].to_numpy(dtype=np.float64),
        fusion_components["p_fusion_illicit_saved"].to_numpy(dtype=np.float64), rtol=0, atol=1e-15,
    ):
        raise RuntimeError("Saved Fusion component terms fail their sum check.")
    if not (shap_comparison["fusion_alpha_gat"].sub(ALPHA).abs() <= 1e-15).all() or not (shap_comparison["fusion_threshold"].sub(FUSION_THRESHOLD).abs() <= 1e-15).all():
        raise RuntimeError("Saved SHAP/GAT comparison changed alpha or threshold.")

    # Check node and transaction IDs in SHAP/GNN outputs against the same map.
    validation = rf_rows[["node_index", "transaction_id", "time_step", "p_rf_illicit", "rf_predicted_class_at_0.44"]].merge(
        gat_rows[["node_index", "p_gat_illicit", "gat_predicted_class_at_checkpoint_threshold"]], on="node_index", validate="one_to_one")
    validation = validation.merge(
        fusion_rows[["node_index", "p_fusion_illicit", "fusion_threshold", "fusion_predicted_class"]], on="node_index", validate="one_to_one")
    validation = validation.sort_values("node_index", kind="stable").reset_index(drop=True)
    validation_by_node = validation.set_index("node_index", drop=False)
    tx_to_node = {int(row.transaction_id): int(row.node_index) for row in validation.itertuples(index=False)}
    node_to_tx = {int(row.node_index): int(row.transaction_id) for row in validation.itertuples(index=False)}
    node_to_time = {int(row.node_index): int(row.time_step) for row in validation.itertuples(index=False)}
    selected = _read_csv(root, "results/week5_xai/gnnexplainer/selected_validation_nodes.csv")
    _require_columns(selected, ["node_index", "transaction_id", "time_step"], "selected_validation_nodes.csv")
    if set(map(int, selected["node_index"].unique())) != shap_validation_nodes:
        raise RuntimeError("Saved local SHAP nodes differ from the GNNExplainer selected-node set.")
    global_sample = shap_samples[shap_samples["is_global_validation_sample"].astype(bool)]
    if len(global_sample) != 512 or not (global_sample["global_sampling_seed"] == 20261114).all():
        raise RuntimeError("SHAP global sample size/seed differs from the validated run.")
    if set(map(int, global_sample["node_index"])) - set(map(int, validation["node_index"])):
        raise RuntimeError("SHAP global sample contains a non-Validation node.")
    for row in shap_samples.itertuples(index=False):
        node = int(row.node_index)
        if node not in node_to_tx or int(row.transaction_id) != node_to_tx[node] or int(row.time_step) != node_to_time[node]:
            raise RuntimeError("SHAP sample manifest transaction/node/time mapping mismatch.")
    flagged_local = set(map(int, shap_samples.loc[shap_samples["is_gnnexplainer_local_node"].astype(bool), "node_index"]))
    if flagged_local != shap_validation_nodes:
        raise RuntimeError("SHAP sample manifest local-node flags are inconsistent.")
    for row in selected.itertuples(index=False):
        node = int(row.node_index)
        if int(row.transaction_id) != node_to_tx.get(node, -1) or int(row.time_step) != node_to_time.get(node, -1):
            raise RuntimeError("Selected GNN explanation transaction/node mapping mismatch.")
    for node in shap_validation_nodes:
        if node not in validation_by_node.index:
            raise RuntimeError("SHAP explanation references a node outside Validation.")
        rows = shap_local[shap_local["node_index"] == node]
        if rows["transaction_id"].nunique() != 1 or int(rows["transaction_id"].iloc[0]) != node_to_tx[node]:
            raise RuntimeError("SHAP transaction/node mapping mismatch for node {}.".format(node))
        if int(rows["time_step"].iloc[0]) != node_to_time[node]:
            raise RuntimeError("SHAP time-step/node mapping mismatch for node {}.".format(node))
        val_row = validation_by_node.loc[node]
        if not np.allclose(rows["p_rf_illicit"].to_numpy(dtype=np.float64), float(val_row["p_rf_illicit"]), rtol=0, atol=1e-15):
            raise RuntimeError("SHAP local RF probability differs from locked vector for node {}.".format(node))
        if not np.allclose(rows["rf_probability_reconstructed"].to_numpy(dtype=np.float64), float(val_row["p_rf_illicit"]), rtol=0, atol=1e-5):
            raise RuntimeError("SHAP reconstructed probability differs from locked vector for node {}.".format(node))
        item = gnn_by_node.get(node)
        if item is not None and not np.isclose(float(item["p_gat_illicit_full_prefix"]), float(val_row["p_gat_illicit"]), rtol=0, atol=1e-5):
            raise RuntimeError("GNNExplainer GAT probability differs from locked vector for node {}.".format(node))
    for node, item in gnn_by_node.items():
        if node not in validation_by_node.index:
            raise RuntimeError("GNNExplainer references a node outside Validation.")
    for row in fusion_components.itertuples(index=False):
        if int(row.node_index) not in validation_by_node.index:
            raise RuntimeError("Fusion component row references a non-Validation node.")
        if int(row.transaction_id) != int(node_to_tx.get(int(row.node_index), -1)):
            raise RuntimeError("Fusion component transaction/node mapping mismatch.")
        vrow = validation_by_node.loc[int(row.node_index)]
        if (not np.isclose(float(row.p_rf_illicit), float(vrow["p_rf_illicit"]), rtol=0, atol=1e-15)
                or not np.isclose(float(row.p_gat_illicit), float(vrow["p_gat_illicit"]), rtol=0, atol=1e-15)
                or not np.isclose(float(row.p_fusion_illicit_saved), float(vrow["p_fusion_illicit"]), rtol=0, atol=1e-15)
                or int(row.fusion_predicted_class) != int(vrow["fusion_predicted_class"])):
            raise RuntimeError("Fusion component explanation differs from locked Validation vector.")
    if set(map(int, shap_comparison["node_index"].unique())) != shap_validation_nodes:
        raise RuntimeError("SHAP/GAT comparison node set does not match saved local SHAP nodes.")
    for row in shap_comparison.itertuples(index=False):
        node = int(row.node_index)
        vrow = validation_by_node.loc[node]
        if int(row.transaction_id) != node_to_tx[node]:
            raise RuntimeError("SHAP/GAT comparison transaction mapping mismatch.")
        for column, saved_value in (("p_rf_illicit", row.p_rf_illicit),
                                    ("p_gat_illicit", row.p_gat_illicit),
                                    ("p_fusion_illicit", row.p_fusion_illicit)):
            if not np.isclose(float(saved_value), float(vrow[column]), rtol=0, atol=1e-15):
                raise RuntimeError("SHAP/GAT comparison {} differs from locked vector for node {}.".format(column, node))

    feature_fidelity = _read_csv(root, "results/week5_xai/fidelity_quality/feature_fidelity_summary.csv")
    edge_fidelity = _read_csv(root, "results/week5_xai/gnnexplainer/explanation_fidelity.csv")
    _require_columns(feature_fidelity, ["top_abs_delta_predicted_class", "random_abs_delta_pred_mean"], "feature_fidelity_summary.csv")
    _require_columns(edge_fidelity, ["status", "abs_delta_predicted_class_top", "abs_delta_predicted_class_random"], "explanation_fidelity.csv")
    nonempty_edge = edge_fidelity[edge_fidelity["status"] == "PASS"]
    reliability = {
        "feature_top_mean": float(feature_fidelity["top_abs_delta_predicted_class"].mean()),
        "feature_random_mean": float(feature_fidelity["random_abs_delta_pred_mean"].mean()),
        "feature_top_better_count": int((feature_fidelity["top_abs_delta_predicted_class"] > feature_fidelity["random_abs_delta_pred_mean"]).sum()),
        "feature_node_count": int(len(feature_fidelity)),
        "edge_top_mean": float(nonempty_edge["abs_delta_predicted_class_top"].mean()),
        "edge_random_mean": float(nonempty_edge["abs_delta_predicted_class_random"].mean()),
        "edge_node_count": int(len(nonempty_edge)),
        "edge_unavailable_count": int((edge_fidelity["status"] != "PASS").sum()),
    }

    gat_masks = {node: np.asarray(item["target_feature_importance"], dtype=np.float64)
                 for node, item in gnn_by_node.items()}
    if any(mask.shape != (166,) or not np.isfinite(mask).all() for mask in gat_masks.values()):
        raise RuntimeError("GNNExplainer feature mask shape/value integrity failure.")
    gat_mean = np.mean(np.vstack(list(gat_masks.values())), axis=0) if gat_masks else np.zeros(166)
    gat_global = pd.DataFrame({
        "feature_index": np.arange(166, dtype=np.int64),
        "feature_name": ["AF_feature_{}".format(i) for i in range(166)],
        "mean_gnnexplainer_mask": gat_mean,
    }).sort_values("mean_gnnexplainer_mask", ascending=False, kind="stable").reset_index(drop=True)
    gat_global["rank"] = np.arange(1, len(gat_global) + 1)

    report_path = root / "results/week5_xai/shap/shap_validation_report.md"
    if not report_path.is_file():
        raise FileNotFoundError("SHAP validation report missing: {}".format(report_path))
    return {
        "root": root,
        "manifest": manifest,
        "rf_bundle": rf_bundle,
        "rf_model": rf_model,
        "gat_model": gat_model,
        "gat_checkpoint": gat_checkpoint,
        "gat_metadata": gat_metadata,
        "node_mapping": node_mapping,
        "validation": validation,
        "validation_by_node": validation_by_node,
        "tx_to_node": tx_to_node,
        "node_to_tx": node_to_tx,
        "node_to_time": node_to_time,
        "shap_local": shap_local,
        "shap_global": shap_global.sort_values("rank", kind="stable"),
        "shap_additivity": additivity,
        "shap_comparison": shap_comparison,
        "shap_samples": shap_samples,
        "gnn_by_node": gnn_by_node,
        "gat_feature_table": feature_table,
        "gat_edge_table": edge_table,
        "gat_global": gat_global,
        "fusion_components": fusion_components,
        "feature_fidelity": feature_fidelity,
        "edge_fidelity": edge_fidelity,
        "reliability": reliability,
        "shap_summary_path": root / "results/week5_xai/shap/shap_summary.png",
    }


def get_transaction_record(bundle: Dict[str, object], transaction_id: int) -> Dict[str, object] | None:
    """Return data for a selected Validation transaction, no cross-ID cache."""
    node = bundle["tx_to_node"].get(int(transaction_id))
    if node is None:
        return None
    row = bundle["validation_by_node"].loc[int(node)].to_dict()
    shap_rows = bundle["shap_local"]
    local = shap_rows[shap_rows["node_index"] == int(node)].copy()
    gnn = bundle["gnn_by_node"].get(int(node))
    fusion = bundle["fusion_components"]
    fusion_row = fusion[fusion["node_index"] == int(node)]
    comparison = bundle["shap_comparison"]
    comparison_row = comparison[comparison["node_index"] == int(node)]
    return {
        "node_index": int(node),
        "transaction_id": int(transaction_id),
        "time_step": int(row["time_step"]),
        "prediction": row,
        "shap": local if not local.empty else None,
        "gnn": gnn,
        "fusion_component": fusion_row.iloc[0].to_dict() if not fusion_row.empty else None,
        "comparison": comparison_row.iloc[0].to_dict() if not comparison_row.empty else None,
    }


def full_dataset_artifact_signature(project_root: str | Path) -> tuple:
    """Small cache key for full prediction/explanation manifests and bundle ID."""
    root = Path(project_root)
    relative = (
        "results/week5_xai/verified_models/model_bundle_manifest.json",
        "results/week6_full_dataset_xai/predictions/full_predictions.parquet",
        "results/week6_full_dataset_xai/predictions/full_predictions_manifest.json",
        "results/week6_full_dataset_xai/shap/shap_manifest.json",
        "results/week6_full_dataset_xai/gnnexplainer/progress_manifest.json",
    )
    result = []
    for rel in relative:
        path = root / rel
        result.append((rel, sha256_file(path) if path.is_file() else None))
    return tuple(result)


def load_full_dataset_xai_index(project_root: str | Path) -> Dict[str, object]:
    """Load and integrity-check prediction rows; explanations remain on disk."""
    root = Path(project_root).resolve()
    prediction_path = root / "results/week6_full_dataset_xai/predictions/full_predictions.parquet"
    manifest_path = root / "results/week6_full_dataset_xai/predictions/full_predictions_manifest.json"
    if not prediction_path.is_file() or not manifest_path.is_file():
        raise FileNotFoundError("Full-dataset verified predictions are not available.")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("model_bundle_id") != EXPECTED_BUNDLE_ID:
        raise RuntimeError("Full predictions reference an unexpected model bundle.")
    verified_bundle = load_verified_xai_bundle(root)
    model_hashes = {
        "rf": verified_bundle["manifest"]["artifacts"]["rf"]["sha256"],
        "gat": verified_bundle["manifest"]["artifacts"]["gat"]["sha256"],
    }
    if manifest.get("model_artifact_sha256") != model_hashes:
        raise RuntimeError("Full predictions do not match the currently verified RF/GAT checkpoint hashes.")
    if sha256_file(prediction_path) != manifest.get("prediction_sha256"):
        raise RuntimeError("Full-prediction Parquet SHA256 mismatch.")
    full = pd.read_parquet(prediction_path)
    required = [
        "node_index", "transaction_id", "time_step", "split", "ground_truth_status",
        "p_rf", "p_gat", "rf_weighted", "gat_weighted", "p_fusion", "threshold",
        "predicted_class", "bundle_id",
    ]
    _require_columns(full, required, "full_predictions.parquet")
    if len(full) != 203769 or full["node_index"].nunique() != 203769 or full["transaction_id"].nunique() != 203769:
        raise RuntimeError("Full predictions do not contain 203,769 unique node/transaction mappings.")
    if full[required].isna().any().any():
        raise RuntimeError("Full prediction file contains missing required values.")
    for column in ("p_rf", "p_gat", "rf_weighted", "gat_weighted", "p_fusion", "threshold"):
        values = full[column].to_numpy(dtype=np.float64)
        if not np.isfinite(values).all():
            raise RuntimeError("Full prediction column {} contains non-finite values.".format(column))
    for column in ("p_rf", "p_gat", "p_fusion"):
        values = full[column].to_numpy(dtype=np.float64)
        if np.any((values < 0) | (values > 1)):
            raise RuntimeError("Full prediction column {} is outside [0,1].".format(column))
    if not np.allclose(full["rf_weighted"] + full["gat_weighted"], full["p_fusion"], rtol=0, atol=1e-15):
        raise RuntimeError("Full-dataset Fusion decomposition integrity check failed.")
    if not (full["bundle_id"] == EXPECTED_BUNDLE_ID).all():
        raise RuntimeError("Full predictions contain a different bundle ID.")
    if not np.array_equal((full["p_fusion"].to_numpy(dtype=np.float64) >= FUSION_THRESHOLD).astype(int),
                          (full["predicted_class"].astype(str) == "Illicit").astype(int).to_numpy()):
        raise RuntimeError("Full prediction Fusion labels do not match threshold 0.44.")
    if set(full["ground_truth_status"].astype(str).unique()) - {"Illicit", "Licit", "Unknown"}:
        raise RuntimeError("Full prediction ground-truth status mapping is invalid.")
    # Never pass labeled Test targets to the prediction-serving UI layer.
    full.loc[full["split"].astype(str) == "test", "ground_truth_status"] = "Hidden for Test split"

    shap_manifest_path = root / "results/week6_full_dataset_xai/shap/shap_manifest.json"
    gnn_progress_path = root / "results/week6_full_dataset_xai/gnnexplainer/progress_manifest.json"
    shap_manifest = json.loads(shap_manifest_path.read_text(encoding="utf-8")) if shap_manifest_path.is_file() else None
    gnn_progress = json.loads(gnn_progress_path.read_text(encoding="utf-8")) if gnn_progress_path.is_file() else None
    if shap_manifest and (shap_manifest.get("model_bundle_id") != EXPECTED_BUNDLE_ID
                          or shap_manifest.get("model_sha256") != model_hashes["rf"]):
        raise RuntimeError("Full SHAP manifest provenance differs from the verified RF artifact.")
    if gnn_progress and (gnn_progress.get("bundle_id") != EXPECTED_BUNDLE_ID
                         or gnn_progress.get("gat_sha256") != model_hashes["gat"]):
        raise RuntimeError("Full GNNExplainer manifest provenance differs from the verified GAT artifact.")
    tx_to_node = dict(zip(full["transaction_id"].astype(int), full["node_index"].astype(int)))
    node_to_tx = dict(zip(full["node_index"].astype(int), full["transaction_id"].astype(int)))
    if len(tx_to_node) != 203769 or len(node_to_tx) != 203769:
        raise RuntimeError("Full transaction/node lookup contains duplicates.")
    return {
        "root": root,
        "manifest": manifest,
        "model_hashes": model_hashes,
        "predictions": full.set_index("node_index", drop=False),
        "tx_to_node": tx_to_node,
        "node_to_tx": node_to_tx,
        "shap_manifest": shap_manifest,
        "gnn_progress": gnn_progress,
        "prediction_count": int(len(full)),
    }


def _full_shap_record(bundle: Dict[str, object], node_index: int):
    manifest = bundle.get("shap_manifest")
    root = bundle["root"]
    if not manifest:
        return "NOT_YET_GENERATED", None
    batch_size = int(manifest.get("batch_size", 2048))
    start = (int(node_index) // batch_size) * batch_size
    end = min(start + batch_size, 203769)
    filename = "shap_{:06d}_{:06d}.parquet".format(start, end)
    entry = manifest.get("shards", {}).get(filename)
    if not entry:
        return ("PROCESSING" if manifest.get("status") == "IN_PROGRESS" else "NOT_YET_GENERATED"), None
    path = root / "results/week6_full_dataset_xai/shap/shards" / filename
    if not path.is_file() or sha256_file(path) != entry.get("sha256"):
        raise RuntimeError("Selected SHAP shard is missing or has a SHA256 mismatch.")
    frame = pd.read_parquet(path)
    row = frame[frame["node_index"] == int(node_index)]
    if len(row) != 1:
        raise RuntimeError("Selected node does not occur exactly once in its SHAP shard.")
    record = row.iloc[0]
    feature_cols = ["shap_{:03d}".format(i) for i in range(166)]
    values = record[feature_cols].to_numpy(dtype=np.float64)
    if values.shape != (166,) or not np.isfinite(values).all():
        raise RuntimeError("Selected full SHAP explanation is invalid.")
    if not bool(record["additivity_valid"]):
        raise RuntimeError("Selected full SHAP explanation failed its saved additivity check.")
    return "READY", {
        "node_index": int(node_index),
        "transaction_id": int(record["transaction_id"]),
        "time_step": int(record["time_step"]),
        "feature_values": values,
        "feature_names": ["AF_feature_{}".format(i) for i in range(166)],
        "base_value": float(record["base_value_illicit_probability"]),
        "p_rf_illicit": float(record["p_rf_illicit"]),
        "reconstructed_probability": float(record["reconstructed_probability"]),
        "additivity_abs_error": float(record["additivity_abs_error"]),
        "additivity_tolerance": float(record["additivity_tolerance"]),
    }


def _full_gnn_record(bundle: Dict[str, object], node_index: int):
    root = bundle["root"]
    db_path = root / "results/week6_full_dataset_xai/gnnexplainer/node_checkpoint.sqlite3"
    if not db_path.is_file():
        progress = bundle.get("gnn_progress") or {}
        return ("PROCESSING" if progress.get("processing", 0) else "NOT_YET_GENERATED"), None
    uri = "file:{}?mode=ro".format(db_path.as_posix())
    try:
        with sqlite3.connect(uri, uri=True, timeout=5) as connection:
            row = connection.execute(
                "SELECT status,record_json,record_sha256,bundle_id,config_id,error FROM nodes WHERE node_index=?",
                (int(node_index),),
            ).fetchone()
    except sqlite3.OperationalError as exc:
        # A live writer may hold SQLite briefly. Treat only lock contention as
        # processing; a malformed/unreadable DB is an integrity failure.
        message = str(exc).lower()
        if "locked" in message or "busy" in message:
            progress = bundle.get("gnn_progress") or {}
            return ("PROCESSING" if progress.get("processing", 0) else "NOT_YET_GENERATED"), None
        raise RuntimeError("Selected GNNExplainer checkpoint database is missing/corrupt or unreadable.") from exc
    except sqlite3.DatabaseError as exc:
        raise RuntimeError("Selected GNNExplainer checkpoint database is corrupt or unreadable.") from exc
    if row is None:
        return "NOT_YET_GENERATED", None
    status, text, digest, bundle_id, config_id, error = row
    if status == "PROCESSING":
        return "PROCESSING", None
    if status == "FAILED":
        return "FAILED", {"error": error}
    if status not in ("READY", "NO_MESSAGE_EDGES") or not text or hashlib.sha256(text.encode("utf-8")).hexdigest() != digest:
        raise RuntimeError("Selected GNNExplainer checkpoint record failed integrity checks.")
    record = json.loads(text)
    if bundle_id != EXPECTED_BUNDLE_ID or record.get("bundle_id") != EXPECTED_BUNDLE_ID:
        raise RuntimeError("Selected GNNExplainer record belongs to a different model bundle.")
    if record.get("explanation_config_id") != config_id or record.get("node_index") != int(node_index):
        raise RuntimeError("Selected GNNExplainer record mapping/configuration mismatch.")
    mask = np.asarray(record.get("feature_mask", []), dtype=np.float64)
    if mask.shape != (166,) or not np.isfinite(mask).all():
        raise RuntimeError("Selected GNNExplainer feature mask is invalid.")
    edge_mask = record.get("edge_mask")
    edges = record.get("subgraph_edges", [])
    if status == "READY":
        edge_values = np.asarray(edge_mask, dtype=np.float64)
        if edge_values.ndim != 1 or len(edge_values) != len(edges) or not np.isfinite(edge_values).all():
            raise RuntimeError("Selected GNNExplainer edge mask is invalid.")
        for edge, importance in zip(edges, edge_values):
            edge.setdefault("edge_importance", float(importance))
            edge.setdefault("edge_mask_source", "GNNExplainer mask; not GAT attention")
    elif edge_mask is not None or edges:
        raise RuntimeError("NO_MESSAGE_EDGES record must not contain a fabricated edge mask or edge list.")
    record.setdefault("subgraph_nodes", record.get("node_mapping", []))
    record.setdefault("target_feature_importance", record.get("feature_mask", []))
    record.setdefault("p_gat_illicit_full_prefix", record.get("p_gat_illicit"))
    node_map = record.get("node_mapping", [])
    target_local = int(record.get("target_local_index", -1))
    if (target_local < 0 or target_local >= len(node_map)
            or int(node_map[target_local].get("node_index", -1)) != int(node_index)):
        raise RuntimeError("Selected GNNExplainer local/global target-node mapping is invalid.")
    return status, record


def get_full_dataset_transaction_record(bundle: Dict[str, object], transaction_id: int) -> Dict[str, object] | None:
    try:
        txid = int(transaction_id)
    except (TypeError, ValueError):
        return None
    node = bundle["tx_to_node"].get(txid)
    if node is None:
        return None
    row = bundle["predictions"].loc[int(node)]
    shap_status, shap_record = _full_shap_record(bundle, int(node))
    gnn_status, gnn_record = _full_gnn_record(bundle, int(node))
    if shap_record is not None and shap_status == "READY":
        if (int(shap_record["transaction_id"]) != txid
                or int(shap_record["time_step"]) != int(row["time_step"])
                or not np.isclose(float(shap_record["p_rf_illicit"]), float(row["p_rf"]), rtol=0, atol=1e-12)):
            raise RuntimeError("Selected SHAP node/transaction/time/probability mapping mismatch.")
    if gnn_record is not None and gnn_status in ("READY", "NO_MESSAGE_EDGES"):
        if (int(gnn_record["transaction_id"]) != txid
                or int(gnn_record["time_step"]) != int(row["time_step"])
                or not np.isclose(float(gnn_record["p_gat_illicit_full_prefix"]), float(row["p_gat"]), rtol=0, atol=1e-5)):
            raise RuntimeError("Selected GNNExplainer node/transaction/time/probability mapping mismatch.")
    return {
        "node_index": int(node),
        "transaction_id": txid,
        "time_step": int(row["time_step"]),
        "split": str(row["split"]),
        "ground_truth_status": str(row["ground_truth_status"]),
        "prediction": row.to_dict(),
        "shap_status": shap_status,
        "shap": shap_record,
        "gnn_status": gnn_status,
        "gnn": gnn_record,
        "bundle_id": EXPECTED_BUNDLE_ID,
    }


def get_full_dataset_record_by_node(bundle: Dict[str, object], node_index: int) -> Dict[str, object] | None:
    try:
        node = int(node_index)
    except (TypeError, ValueError):
        return None
    txid = bundle["node_to_tx"].get(node)
    if txid is None:
        return None
    return get_full_dataset_transaction_record(bundle, int(txid))

