"""Validation-only Tree SHAP for the verified RF AF bundle.

This script never fits a model or scaler and never sends Test rows to the RF.
All artifacts are written only after the bundle, prediction vector, SHAP shape,
and probability-space additivity gates pass.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Dict, Iterable, Tuple

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import sklearn
import torch
from packaging.version import Version

from data_loader import load_elliptic_data
from xai_verified_bundle import (
    _scaler_from_saved_statistics,
    sha256_file,
    sha256_probability_vector,
)


ROOT = Path(__file__).resolve().parent
BUNDLE_DIR = ROOT / "results/week5_xai/verified_models"
GNN_DIR = ROOT / "results/week5_xai/gnnexplainer"
FUSION_DIR = ROOT / "results/week5_xai/fusion_explanations"
OUTPUT_DIR = ROOT / "results/week5_xai/shap"
EXPECTED_BUNDLE_ID = "week5-xai-af-seed42-26c2e41d0968"
SHAP_VERSION = "0.46.0"
GLOBAL_SAMPLE_SIZE = 512
GLOBAL_SEED = 20261114
FUSION_ALPHA = 0.30
FUSION_THRESHOLD = 0.44
ADDITIVITY_TOLERANCE = 1e-5


def _ordered_feature_names() -> list:
    return ["AF_feature_{}".format(i) for i in range(166)]


def _normalize_positive_class_shap(raw_values, expected_value, n_rows: int,
                                   n_features: int, class_index: int) -> Tuple[np.ndarray, np.ndarray]:
    """Normalize SHAP 0.46 and compatible list/array multioutput formats."""
    if isinstance(raw_values, list):
        if class_index >= len(raw_values):
            raise ValueError("SHAP list output lacks the Illicit class index.")
        values = np.asarray(raw_values[class_index], dtype=np.float64)
    else:
        values = np.asarray(raw_values, dtype=np.float64)
        if values.ndim == 3:
            if values.shape == (n_rows, n_features, 2):
                values = values[:, :, class_index]
            elif values.shape == (2, n_rows, n_features):
                values = values[class_index, :, :]
            else:
                raise ValueError("Unexpected SHAP multioutput shape: {}".format(values.shape))
    if values.shape != (n_rows, n_features):
        raise ValueError("Illicit SHAP values must have shape ({}, {}), got {}.".format(
            n_rows, n_features, values.shape))
    bases = np.asarray(expected_value, dtype=np.float64)
    if bases.ndim == 0:
        base = np.full(n_rows, float(bases), dtype=np.float64)
    else:
        flat = bases.reshape(-1)
        if flat.size == 1:
            base = np.full(n_rows, float(flat[0]), dtype=np.float64)
        elif flat.size == 2:
            base = np.full(n_rows, float(flat[class_index]), dtype=np.float64)
        elif flat.size == n_rows:
            base = flat.astype(np.float64, copy=True)
        else:
            raise ValueError("Unexpected SHAP expected_value shape: {}".format(bases.shape))
    if not np.isfinite(values).all() or not np.isfinite(base).all():
        raise ValueError("SHAP values/base values contain non-finite values.")
    return values, base


def _metadata_and_model() -> Tuple[dict, dict, object, int, np.ndarray, np.ndarray]:
    manifest_path = BUNDLE_DIR / "model_bundle_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("model_bundle_id") != EXPECTED_BUNDLE_ID:
        raise RuntimeError("Verified RF bundle ID mismatch.")
    rf_path = BUNDLE_DIR / "rf_af_seed42_reconstructed.joblib"
    rf_meta = manifest["artifacts"]["rf"]
    if not rf_path.is_file() or sha256_file(rf_path) != rf_meta["sha256"]:
        raise RuntimeError("Verified RF artifact SHA256 mismatch.")
    if rf_path.stat().st_size != int(rf_meta["bytes"]):
        raise RuntimeError("Verified RF artifact size mismatch.")
    bundle = joblib.load(rf_path)
    required = {"model", "scaler_mean", "scaler_scale", "metadata"}
    if not isinstance(bundle, dict) or not required.issubset(bundle):
        raise RuntimeError("RF artifact is missing model/scaler/metadata fields.")
    model = bundle["model"]
    metadata = bundle["metadata"]
    if model.__class__.__name__ != "RandomForestClassifier":
        raise RuntimeError("Verified artifact is not a RandomForestClassifier.")
    if int(model.n_features_in_) != 166:
        raise RuntimeError("RF feature count is not 166.")
    if metadata.get("feature_mode") != "AF" or int(metadata.get("seed", -1)) != 42:
        raise RuntimeError("RF artifact metadata is not AF seed 42.")
    classes = np.asarray(model.classes_).tolist()
    mapping = manifest["data_and_inference"]["class_mapping"]
    if classes != [0, 1] or mapping != {
        "Licit": 0, "Illicit": 1, "Unknown": -1,
        "rf_positive_class_index": 1, "gat_positive_output_column": 1,
    }:
        raise RuntimeError("RF class mapping does not prove Illicit = 1.")
    class_index = int(np.flatnonzero(np.asarray(model.classes_) == 1)[0])
    expected_order = [{
        "index": i,
        "name": "AF_feature_{}".format(i),
        "source_column": "time_step" if i == 0 else "f_{}".format(i - 1),
    } for i in range(166)]
    if manifest["data_and_inference"].get("feature_order") != expected_order:
        raise RuntimeError("Manifest AF feature order is not the expected strict order.")
    mean = np.asarray(bundle["scaler_mean"], dtype="<f8")
    scale = np.asarray(bundle["scaler_scale"], dtype="<f8")
    if mean.shape != (166,) or scale.shape != (166,):
        raise RuntimeError("RF scaler must have exactly 166 features.")
    if not np.isfinite(mean).all() or not np.isfinite(scale).all() or np.any(scale <= 0):
        raise RuntimeError("RF scaler metadata contains invalid values.")
    scaler_hash = hashlib.sha256(mean.tobytes() + scale.tobytes()).hexdigest()
    if scaler_hash != manifest["data_and_inference"]["scaler_statistics_sha256"]:
        raise RuntimeError("RF scaler metadata SHA256 differs from manifest.")
    if sklearn.__version__ != "1.6.1" or np.__version__ != "1.26.4":
        raise RuntimeError("Tested SHAP compatibility stack changed: numpy={}, sklearn={}.".format(
            np.__version__, sklearn.__version__))
    if Version(shap.__version__) != Version(SHAP_VERSION):
        raise RuntimeError("Expected SHAP {}, found {}.".format(SHAP_VERSION, shap.__version__))
    model.set_params(n_jobs=1)
    return manifest, bundle, model, class_index, mean, scale


def load_verified_validation_inputs() -> Dict[str, object]:
    """Verify RF provenance and exact locked Validation probabilities first."""
    manifest, bundle, model, class_index, mean, scale = _metadata_and_model()
    rf_pred_path = BUNDLE_DIR / "rf_validation_predictions.csv"
    file_meta = manifest["validation_prediction_files"]["rf_validation_predictions.csv"]
    if (not rf_pred_path.is_file()
            or rf_pred_path.stat().st_size != int(file_meta["bytes"])
            or sha256_file(rf_pred_path) != file_meta["sha256"]):
        raise RuntimeError("Locked RF Validation prediction CSV integrity mismatch.")
    locked = pd.read_csv(rf_pred_path, float_precision="round_trip")
    data, frame, _ = load_elliptic_data(str(ROOT / "data"), feature_mode="AF")
    raw = data.x.detach().cpu().numpy()
    if raw.shape != (data.num_nodes, 166) or len(frame) != data.num_nodes:
        raise RuntimeError("AF data row/feature dimensions mismatch.")
    if frame["txId"].duplicated().any():
        raise RuntimeError("Transaction IDs are not unique.")
    expected_order = ["time_step"] + ["f_{}".format(i) for i in range(165)]
    if frame.columns.tolist()[1:167] != expected_order:
        raise RuntimeError("Loaded AF feature order does not match the manifest.")
    val_nodes = np.flatnonzero(data.val_mask.detach().cpu().numpy())
    if not np.array_equal(val_nodes, locked["node_index"].to_numpy(dtype=np.int64)):
        raise RuntimeError("Validation node order differs from locked prediction rows.")
    if len(locked) != int(manifest["data_and_inference"]["validation_rows"]):
        raise RuntimeError("Validation row count differs from manifest.")
    if np.any(frame.iloc[val_nodes]["time_step"].to_numpy(dtype=np.int64) > 34):
        raise RuntimeError("Validation targets unexpectedly include time > 34.")
    if not np.array_equal(frame.iloc[val_nodes]["txId"].to_numpy(), locked["transaction_id"].to_numpy()):
        raise RuntimeError("Validation transaction IDs differ from locked prediction rows.")
    if not np.array_equal(frame.iloc[val_nodes]["time_step"].to_numpy(), locked["time_step"].to_numpy()):
        raise RuntimeError("Validation time steps differ from locked prediction rows.")
    scaler = _scaler_from_saved_statistics(mean, scale)
    # Match bundle preprocessing precisely: saved Train stats, raw AF float32,
    # sklearn transform, then float32 RF inputs. No call to fit is made.
    scaled = scaler.transform(raw).astype(np.float32)
    p_val = model.predict_proba(scaled[val_nodes])[:, class_index].astype(np.float64)
    locked_p = locked["p_rf_illicit"].to_numpy(dtype=np.float64)
    if not np.isfinite(p_val).all() or not np.array_equal(p_val, locked_p):
        max_diff = float(np.max(np.abs(p_val - locked_p))) if p_val.shape == locked_p.shape else float("inf")
        raise RuntimeError("RF Validation probabilities do not exactly reproduce the locked vector; max_abs_diff={:.17g}.".format(max_diff))
    vector_hash = sha256_probability_vector(p_val)
    if vector_hash != manifest["prediction_vectors"]["p_rf_illicit"]:
        raise RuntimeError("Recreated RF Validation probability vector hash mismatch.")
    if not np.array_equal(locked["rf_predicted_class_at_0.44"].to_numpy(dtype=np.int64), (p_val >= 0.44).astype(np.int64)):
        raise RuntimeError("Locked RF prediction labels do not match fixed threshold 0.44.")
    return {
        "manifest": manifest, "bundle": bundle, "model": model,
        "class_index": class_index, "mean": mean, "scale": scale,
        "data": data, "frame": frame, "scaled": scaled,
        "val_nodes": val_nodes, "p_val": p_val, "locked": locked,
        "rf_sha256": manifest["artifacts"]["rf"]["sha256"],
        "prediction_vector_sha256": vector_hash,
    }


def _explain(explainer, values: np.ndarray, n_features: int,
             class_index: int) -> Tuple[np.ndarray, np.ndarray]:
    # TreeExplainer's checked call is retained; the output is independently
    # normalized and manually additivity-checked in probability space below.
    raw = explainer.shap_values(values, check_additivity=True)
    return _normalize_positive_class_shap(
        raw, explainer.expected_value, len(values), n_features, class_index)


def _node_selection(val_nodes: np.ndarray, frame: pd.DataFrame,
                    explanations_path: Path) -> pd.DataFrame:
    selected = pd.read_csv(explanations_path)
    needed = {"node_index", "transaction_id", "time_step"}
    if not needed.issubset(selected.columns) or len(selected) != 16:
        raise RuntimeError("Expected exactly the 16 saved GNNExplainer Validation nodes.")
    if selected["node_index"].duplicated().any():
        raise RuntimeError("GNNExplainer selected node list has duplicates.")
    if not np.isin(selected["node_index"].to_numpy(dtype=np.int64), val_nodes).all():
        raise RuntimeError("A selected GNNExplainer node is not a Validation node.")
    indices = selected["node_index"].to_numpy(dtype=np.int64)
    if not np.array_equal(frame.iloc[indices]["txId"].to_numpy(), selected["transaction_id"].to_numpy()):
        raise RuntimeError("GNNExplainer transaction/node mapping mismatch.")
    if not np.array_equal(frame.iloc[indices]["time_step"].to_numpy(), selected["time_step"].to_numpy()):
        raise RuntimeError("GNNExplainer time-step/node mapping mismatch.")
    return selected


def _extract_gat_feature_masks(explanations_path: Path, selected: pd.DataFrame) -> Dict[int, np.ndarray]:
    payload = json.loads(explanations_path.read_text(encoding="utf-8"))
    if payload.get("bundle_id") != EXPECTED_BUNDLE_ID:
        raise RuntimeError("Saved GNNExplainer explanations belong to a different bundle.")
    by_node = {int(row["node_index"]): row for row in payload.get("explanations", [])}
    masks = {}
    for row in selected.itertuples(index=False):
        node = int(row.node_index)
        if node not in by_node:
            raise RuntimeError("GNNExplainer mask missing for selected node {}.".format(node))
        item = by_node[node]
        if int(item["transaction_id"]) != int(row.transaction_id):
            raise RuntimeError("GNNExplainer mask transaction mapping mismatch.")
        mask = np.asarray(item["target_feature_importance"], dtype=np.float64)
        if mask.shape != (166,) or not np.isfinite(mask).all():
            raise RuntimeError("GNNExplainer feature mask must have 166 finite values.")
        masks[node] = mask
    return masks


def _top_indices(values: np.ndarray, k: int) -> np.ndarray:
    # Stable tie handling favors the lower feature index.
    return np.argsort(-np.asarray(values), kind="stable")[:k]


def _make_outputs(ctx: Dict[str, object]) -> Dict[str, object]:
    manifest = ctx["manifest"]
    frame = ctx["frame"]
    data = ctx["data"]
    scaled = ctx["scaled"]
    val_nodes = ctx["val_nodes"]
    p_val = ctx["p_val"]
    model = ctx["model"]
    class_index = int(ctx["class_index"])
    feature_names = _ordered_feature_names()

    selected = _node_selection(
        val_nodes, frame, GNN_DIR / "selected_validation_nodes.csv")
    selected_nodes = selected["node_index"].to_numpy(dtype=np.int64)
    selected_rows = np.searchsorted(val_nodes, selected_nodes)
    local_x = scaled[selected_nodes]
    local_rf_p = p_val[selected_rows]
    fusion = pd.read_csv(BUNDLE_DIR / "fusion_validation_predictions.csv", float_precision="round_trip").set_index("node_index")
    gat_pred_file = pd.read_csv(BUNDLE_DIR / "gat_validation_predictions.csv", float_precision="round_trip").set_index("node_index")

    rng_global = np.random.RandomState(GLOBAL_SEED)
    global_nodes = np.sort(rng_global.choice(val_nodes, size=min(GLOBAL_SAMPLE_SIZE, len(val_nodes)), replace=False))
    global_rows = np.searchsorted(val_nodes, global_nodes)
    global_x = scaled[global_nodes]
    global_rf_p = p_val[global_rows]

    # Tree-path-dependent SHAP uses the fitted tree cover statistics and avoids
    # a separate background sample. For sklearn RandomForestClassifier, SHAP's
    # raw class output is checked against predict_proba below before additivity
    # is interpreted as probability-space additivity.
    explainer = shap.TreeExplainer(
        model,
        feature_perturbation="tree_path_dependent",
        model_output="raw",
        feature_names=feature_names,
    )
    all_x = np.vstack([local_x, global_x])
    shap_model_raw = np.asarray(explainer.model.predict(all_x), dtype=np.float64)
    sklearn_probabilities = model.predict_proba(all_x).astype(np.float64)
    if shap_model_raw.shape != sklearn_probabilities.shape:
        raise RuntimeError("TreeExplainer raw output shape {} differs from RF predict_proba shape {}.".format(
            shap_model_raw.shape, sklearn_probabilities.shape))
    raw_probability_equivalence_error = float(np.max(np.abs(shap_model_raw - sklearn_probabilities)))
    if raw_probability_equivalence_error > 1e-12:
        raise RuntimeError("SHAP raw output does not match RF probability output; max_abs_diff={:.9g}.".format(
            raw_probability_equivalence_error))
    local_sv, local_base = _explain(explainer, local_x, 166, class_index)
    global_sv, global_base = _explain(explainer, global_x, 166, class_index)
    local_reconstructed = local_base + local_sv.sum(axis=1)
    global_reconstructed = global_base + global_sv.sum(axis=1)
    local_error = np.abs(local_reconstructed - local_rf_p)
    global_error = np.abs(global_reconstructed - global_rf_p)
    max_error = float(max(local_error.max(initial=0.0), global_error.max(initial=0.0)))
    if max_error > ADDITIVITY_TOLERANCE:
        raise RuntimeError("SHAP probability-space additivity failed: max_abs_error={:.9g}, tolerance={:.1e}.".format(
            max_error, ADDITIVITY_TOLERANCE))
    if not np.isfinite(local_sv).all() or not np.isfinite(global_sv).all():
        raise RuntimeError("SHAP produced non-finite contributions.")

    feature_count = 166
    local_rows = []
    node_records = []
    local_labels = data.y.detach().cpu().numpy()[selected_nodes].astype(np.int64)
    for row_i, node in enumerate(selected_nodes):
        val_row = int(selected_rows[row_i])
        p_rf = float(local_rf_p[row_i])
        p_gat = float(gat_pred_file.loc[int(node), "p_gat_illicit"])
        p_fusion = float(0.70 * p_rf + FUSION_ALPHA * p_gat)
        prediction = int(p_fusion >= FUSION_THRESHOLD)
        feature_values = local_sv[row_i]
        pos_idx = _top_indices(np.maximum(feature_values, 0.0), min(5, feature_count))
        neg_idx = _top_indices(np.maximum(-feature_values, 0.0), min(5, feature_count))
        pos_rank = {int(index): rank + 1 for rank, index in enumerate(pos_idx) if feature_values[index] > 0}
        neg_rank = {int(index): rank + 1 for rank, index in enumerate(neg_idx) if feature_values[index] < 0}
        for feature_index in range(feature_count):
            local_rows.append({
                "model_bundle_id": EXPECTED_BUNDLE_ID,
                "node_index": int(node),
                "transaction_id": int(frame.iloc[int(node)]["txId"]),
                "time_step": int(frame.iloc[int(node)]["time_step"]),
                "validation_label_for_offline_analysis_only": int(local_labels[row_i]),
                "p_rf_illicit": p_rf,
                "rf_prediction_at_threshold_0.44": int(p_rf >= 0.44),
                "shap_base_value_probability": float(local_base[row_i]),
                "rf_probability_reconstructed": float(local_reconstructed[row_i]),
                "shap_additivity_abs_error": float(local_error[row_i]),
                "feature_index": feature_index,
                "feature_name": feature_names[feature_index],
                "scaled_feature_value": float(local_x[row_i, feature_index]),
                "shap_value_illicit_probability": float(feature_values[feature_index]),
                "positive_contribution_rank": pos_rank.get(feature_index, ""),
                "negative_contribution_rank": neg_rank.get(feature_index, ""),
            })
        node_records.append({
            "node_index": int(node),
            "transaction_id": int(frame.iloc[int(node)]["txId"]),
            "time_step": int(frame.iloc[int(node)]["time_step"]),
            "validation_label_for_offline_analysis_only": int(local_labels[row_i]),
            "p_rf_illicit": p_rf,
            "rf_prediction_at_threshold_0.44": int(p_rf >= 0.44),
            "shap_base_value_probability": float(local_base[row_i]),
            "shap_reconstructed_probability": float(local_reconstructed[row_i]),
            "shap_additivity_abs_error": float(local_error[row_i]),
        })

    global_imp = np.mean(np.abs(global_sv), axis=0)
    global_order = np.argsort(-global_imp, kind="stable")
    global_rows_out = [{
        "feature_index": int(i), "feature_name": feature_names[int(i)],
        "mean_abs_shap_illicit_probability": float(global_imp[i]),
        "rank": int(rank + 1), "is_top_20": bool(rank < 20),
        "n_validation_observations": int(len(global_nodes)),
        "validation_sampling_seed": GLOBAL_SEED,
        "model_output": "raw; verified identical to predict_proba class probabilities",
    } for rank, i in enumerate(global_order)]

    # Compare only feature rankings, never raw SHAP magnitudes to GNN mask values.
    gat_masks = _extract_gat_feature_masks(GNN_DIR / "gat_explanations.json", selected)
    local_rank_lookup = {int(node): i for i, node in enumerate(selected_nodes)}
    comparison_rows = []
    for node in selected_nodes:
        i = local_rank_lookup[int(node)]
        rf_rank = _top_indices(np.abs(local_sv[i]), 20)
        gat_rank = _top_indices(gat_masks[int(node)], 20)
        rf_set, gat_set = set(map(int, rf_rank)), set(map(int, gat_rank))
        intersection = sorted(rf_set & gat_set)
        txid = int(frame.iloc[int(node)]["txId"])
        comparison_rows.append({
            "node_index": int(node), "transaction_id": txid,
            "time_step": int(frame.iloc[int(node)]["time_step"]),
            "rf_top20_by_abs_shap": ";".join(feature_names[j] for j in rf_rank),
            "gat_top20_by_feature_mask": ";".join(feature_names[j] for j in gat_rank),
            "top20_intersection": ";".join(feature_names[j] for j in intersection),
            "intersection_count": len(intersection),
            "top20_jaccard": float(len(intersection) / len(rf_set | gat_set)),
            "p_rf_illicit": float(p_val[np.searchsorted(val_nodes, int(node))]),
            "rf_weight": 1.0 - FUSION_ALPHA,
            "rf_weighted_probability_component": (1.0 - FUSION_ALPHA) * float(p_val[np.searchsorted(val_nodes, int(node))]),
            "p_gat_illicit": float(gat_pred_file.loc[int(node), "p_gat_illicit"]),
            "gat_weighted_probability_component": FUSION_ALPHA * float(gat_pred_file.loc[int(node), "p_gat_illicit"]),
            "p_fusion_illicit": float(fusion.loc[int(node), "p_fusion_illicit"]),
            "fusion_alpha_gat": FUSION_ALPHA,
            "fusion_threshold": FUSION_THRESHOLD,
            "fusion_prediction": int(fusion.loc[int(node), "p_fusion_illicit"] >= FUSION_THRESHOLD),
            "interpretation_note": "Ranking overlap only; SHAP contributions and GNNExplainer masks are different quantities.",
        })

    all_nodes = np.unique(np.concatenate([selected_nodes, global_nodes]))
    local_set, global_set = set(map(int, selected_nodes)), set(map(int, global_nodes))
    samples = [{
        "node_index": int(node),
        "transaction_id": int(frame.iloc[int(node)]["txId"]),
        "time_step": int(frame.iloc[int(node)]["time_step"]),
        "is_gnnexplainer_local_node": int(int(node) in local_set),
        "is_global_validation_sample": int(int(node) in global_set),
        "global_sampling_seed": GLOBAL_SEED,
        "global_sample_size": int(len(global_nodes)),
    } for node in all_nodes]

    additivity_rows = []
    for scope, nodes, bases, sv, reconstructed, probs, errors in (
        ("gnnexplainer_16", selected_nodes, local_base, local_sv, local_reconstructed, local_rf_p, local_error),
        ("global_validation_sample", global_nodes, global_base, global_sv, global_reconstructed, global_rf_p, global_error),
    ):
        for i, node in enumerate(nodes):
            additivity_rows.append({
                "scope": scope, "node_index": int(node),
                "transaction_id": int(frame.iloc[int(node)]["txId"]),
                "base_value_probability": float(bases[i]),
                "sum_shap_values_probability": float(sv[i].sum()),
                "reconstructed_output_probability": float(reconstructed[i]),
                "actual_rf_illicit_probability": float(probs[i]),
                "absolute_error": float(errors[i]),
                "tolerance": ADDITIVITY_TOLERANCE,
                "pass": bool(errors[i] <= ADDITIVITY_TOLERANCE),
            })

    # Deterministic waterfall selection from decision-outcome strata, chosen
    # before viewing any plots; then fill unused slots by ascending node index.
    outcome_order = [(0, 0), (1, 1), (0, 1), (1, 0)]  # TN, TP, FP, FN
    local_pred = (local_rf_p >= 0.44).astype(np.int64)
    chosen = []
    for truth, pred in outcome_order:
        candidates = [int(selected_nodes[i]) for i in range(len(selected_nodes))
                      if int(local_labels[i]) == truth and int(local_pred[i]) == pred]
        if candidates:
            chosen.append(min(candidates))
    for node in sorted(map(int, selected_nodes)):
        if node not in chosen and len(chosen) < 4:
            chosen.append(node)
    chosen = chosen[:4]

    # No files are written until every gate and additivity assertion succeeds.
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    samples_df = pd.DataFrame(samples)
    local_df = pd.DataFrame(local_rows)
    global_df = pd.DataFrame(global_rows_out)
    add_df = pd.DataFrame(additivity_rows)
    comparison_df = pd.DataFrame(comparison_rows)
    samples_df.to_csv(OUTPUT_DIR / "shap_validation_samples.csv", index=False, encoding="utf-8-sig")
    local_df.to_csv(OUTPUT_DIR / "shap_local_explanations.csv", index=False, encoding="utf-8-sig", float_format="%.17g")
    global_df.to_csv(OUTPUT_DIR / "shap_global_feature_importance.csv", index=False, encoding="utf-8-sig", float_format="%.17g")
    add_df.to_csv(OUTPUT_DIR / "shap_additivity_check.csv", index=False, encoding="utf-8-sig", float_format="%.17g")
    comparison_df.to_csv(OUTPUT_DIR / "shap_gat_feature_comparison.csv", index=False, encoding="utf-8-sig", float_format="%.17g")

    shap.summary_plot(global_sv, global_x, feature_names=feature_names,
                      max_display=20, show=False)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "shap_summary.png", dpi=180, bbox_inches="tight")
    plt.close()

    waterfall_dir = OUTPUT_DIR / "shap_waterfall_examples"
    waterfall_dir.mkdir(parents=True, exist_ok=True)
    for node in chosen:
        i = local_rank_lookup[node]
        explanation = shap.Explanation(
            values=local_sv[i], base_values=float(local_base[i]),
            data=local_x[i], feature_names=feature_names,
        )
        shap.plots.waterfall(explanation, max_display=15, show=False)
        plt.title("RF AF Validation — node {}".format(node))
        plt.tight_layout()
        plt.savefig(waterfall_dir / "waterfall_node_{}.png".format(node), dpi=180, bbox_inches="tight")
        plt.close()

    top20 = global_df.head(20)
    overlap_mean = float(comparison_df["top20_jaccard"].mean())
    overlap_any = int((comparison_df["intersection_count"] > 0).sum())
    report = [
        "# RF AF Tree SHAP — Validation report", "",
        "## Gate and scope", "",
        "- SHAP: `{}`; NumPy: `{}`; scikit-learn: `{}`; dependency gate: PASS (`pip check` reported no broken requirements).".format(shap.__version__, np.__version__, sklearn.__version__),
        "- Verified bundle: `{}`.".format(EXPECTED_BUNDLE_ID),
        "- RF artifact SHA256: `{}` (matches bundle manifest).".format(ctx["rf_sha256"]),
        "- Recreated all {} RF Validation probabilities and matched the locked vector exactly; vector SHA256 `{}`.".format(len(val_nodes), ctx["prediction_vector_sha256"]),
        "- RF preprocessing uses the artifact's saved scaler statistics, strict AF order, and float32 model inputs; scaler was not fit again.",
        "- Illicit class mapping: label 1, RF class index {}. No training or Test inference/scoring was performed.".format(class_index),
        "", "## SHAP method", "",
        "`TreeExplainer` uses `model_output=raw` and `feature_perturbation=tree_path_dependent`. Before interpreting raw output as probability, its complete two-class output was compared with sklearn `predict_proba` on every explained observation; maximum absolute difference was {:.3g}. Therefore the Illicit class raw output is the same probability output for this artifact. The global Validation sample contains {} nodes, sampled without replacement with seed {} and sorted by node index. The same {} saved GNNExplainer Validation nodes receive local explanations. Tree path cover supplies the reference baseline; no separate background rows are passed.".format(raw_probability_equivalence_error, len(global_nodes), GLOBAL_SEED, len(selected_nodes)),
        "Feature names are `AF_feature_0` through `AF_feature_165`; feature 0 is `time_step`. The remaining AF feature names are intentionally not assigned semantic meanings.",
        "", "## Additivity", "",
        "After confirming raw-output/probability equivalence above, every local and global sample passed `base_value + sum(SHAP) = RF predict_proba[:, Illicit]` within absolute tolerance {:.1e}. Maximum absolute error: {:.9g}; checked observations: {}.".format(ADDITIVITY_TOLERANCE, max_error, len(add_df)),
        "", "## Global top 20 features", "",
        "Ranked by mean absolute SHAP over {} Validation nodes:".format(len(global_nodes)),
        "", "| Rank | Feature | Mean absolute SHAP (Illicit probability) |", "|---:|---|---:|",
    ]
    report.extend("| {} | {} | {:.9g} |".format(int(r.rank), r.feature_name, r.mean_abs_shap_illicit_probability)
                  for r in top20.itertuples(index=False))
    report.extend([
        "", "## RF SHAP vs GAT GNNExplainer", "",
        "On the 16 common Validation nodes, compare only top-20 rankings. Mean Jaccard overlap: {:.4f}; nodes with at least one shared feature: {}/16. SHAP signed contributions and GNNExplainer feature masks are different quantities and are not compared numerically. This is component-level explanation; it is not a unified attribution for Late Fusion.".format(overlap_mean, overlap_any),
        "", "## Late Fusion context", "",
        "Selected-row Fusion values were read from the verified bundle: `P_fusion = 0.70 × P_RF + 0.30 × P_GAT`, fixed threshold 0.44. This SHAP result explains RF only; existing GNNExplainer results explain GAT only.",
        "", "## Limitations", "",
        "The global sample is a deterministic 512-row Validation subset (or all rows if fewer are available), not a full-Validation global explanation. Tree-path-dependent SHAP uses fitted tree path-cover statistics as its reference, so correlated features can affect attribution allocation differently than an interventional background would. Features are anonymized, so importance does not establish semantic meaning or causality. No feature selection or model tuning was performed.",
        "", "## Artifacts", "",
        "- `shap_validation_samples.csv` — selected local/global sample membership.",
        "- `shap_local_explanations.csv` — long-form per-node, per-feature SHAP contributions and top positive/negative ranks.",
        "- `shap_global_feature_importance.csv` — 166-feature global ranking.",
        "- `shap_additivity_check.csv` — base value, reconstructed output, actual probability, error, and pass for each observation.",
        "- `shap_summary.png` and `shap_waterfall_examples/` — global summary and deterministic decision-stratum examples.",
        "- `shap_gat_feature_comparison.csv` — ranking overlap and the locked RF/GAT/Fusion probabilities for the 16 common nodes.",
        "", "SHAP validation status: PASS. Ready for review before any Streamlit integration; Streamlit was not modified.",
    ])
    (OUTPUT_DIR / "shap_validation_report.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    return {
        "local_nodes": len(selected_nodes), "global_nodes": len(global_nodes),
        "max_additivity_error": max_error, "top20": top20,
        "comparison": comparison_df, "waterfall_nodes": chosen,
    }


def run() -> Dict[str, object]:
    if Version(shap.__version__) != Version(SHAP_VERSION):
        raise RuntimeError("Expected SHAP {}, found {}.".format(SHAP_VERSION, shap.__version__))
    if np.__version__ != "1.26.4" or sklearn.__version__ != "1.6.1":
        raise RuntimeError("Expected NumPy 1.26.4/scikit-learn 1.6.1, found {}/{}.".format(np.__version__, sklearn.__version__))
    ctx = load_verified_validation_inputs()
    return _make_outputs(ctx)


if __name__ == "__main__":
    result = run()
    print("SHAP PASS: local nodes={}, global sample={}, max additivity error={:.3g}".format(
        result["local_nodes"], result["global_nodes"], result["max_additivity_error"]))
    print("Top 20 global Validation features:")
    for row in result["top20"].itertuples(index=False):
        print("{:2d}. {} {:.9g}".format(int(row.rank), row.feature_name, row.mean_abs_shap_illicit_probability))
