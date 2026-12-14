"""Checkpoint validation and temporal-prefix GNN inference for the web demo."""

from pathlib import Path

import numpy as np
import pandas as pd
import torch

from evaluate import find_best_threshold
from models import GNNModel
from web.data_service import label_name, standardize_for_gnn


MODEL_NAMES = {
    "gcn": "Skip-GCN",
    "sage": "GraphSAGE",
    "gat": "GAT",
}
FEATURE_DIMS = {"AF": 166, "LF": 94}

# Recorded runs from results/week4_gnn_all_seeds.csv corresponding to the
# saved legacy checkpoints (where the old script selected the seed with highest
# Test Illicit_F1, while threshold tuning itself was performed on Validation).
LEGACY_RECORDED_RUNS = {
    "gcn": {"seed": 2024, "threshold": 0.36, "val_f1": 0.764179104477612},
    "sage": {"seed": 2024, "threshold": 0.60, "val_f1": 0.8106382978723404},
    "gat": {"seed": 999, "threshold": 0.38, "val_f1": 0.828774062816616},
}


def _unpack_checkpoint(path):
    """Read tensor-only state dicts and the safe metadata bundles we save."""
    try:
        payload = torch.load(str(path), map_location="cpu", weights_only=True)
    except TypeError:  # Compatibility with older torch releases.
        payload = torch.load(str(path), map_location="cpu")
    if isinstance(payload, dict) and "state_dict" in payload:
        return payload["state_dict"], payload.get("metadata") or {}
    return payload, {}


def _config_from_state(model_key, state, metadata):
    if metadata.get("model_type") and str(metadata["model_type"]).lower() != model_key:
        raise ValueError("Checkpoint metadata model_type does not match the selected model.")
    if not isinstance(state, dict) or "skip_proj.weight" not in state or "classifier.weight" not in state:
        raise ValueError("Checkpoint does not contain the expected GNNModel layers.")
    skip_weight = state["skip_proj.weight"]
    classifier_weight = state["classifier.weight"]
    if skip_weight.ndim != 2 or classifier_weight.ndim != 2:
        raise ValueError("Checkpoint layer dimensions are invalid.")
    inferred = {
        "in_channels": int(skip_weight.shape[1]),
        "hidden_channels": int(skip_weight.shape[0]),
        "out_channels": int(classifier_weight.shape[0]),
        "heads": 4,
    }
    if model_key == "gat" and "conv1.att_src" in state:
        inferred["heads"] = int(state["conv1.att_src"].shape[1])
    for name in ("in_channels", "hidden_channels", "out_channels", "heads"):
        if name in metadata and int(metadata[name]) != inferred[name]:
            raise ValueError("Checkpoint metadata '{}' does not match its tensor shapes.".format(name))
    if int(classifier_weight.shape[1]) != inferred["hidden_channels"]:
        raise ValueError("Classifier hidden dimension does not match skip projection.")
    if inferred["out_channels"] != 2:
        raise ValueError("Only binary Licit/Illicit checkpoints are supported.")
    return {
        **inferred,
        "model_type": model_key,
        "dropout": float(metadata.get("dropout", 0.25)),
    }


def _lookup_recorded_validation_threshold(model_key, checkpoint_dir="checkpoints"):
    """Look up the recorded Validation threshold from results/week4_gnn_all_seeds.csv if present."""
    try:
        root = Path(checkpoint_dir).resolve().parent
        csv_path = root / "results" / "week4_gnn_all_seeds.csv"
        if csv_path.is_file():
            df = pd.read_csv(csv_path)
            model_label = {
                "gcn": "Skip-GCN (AF)",
                "sage": "GraphSAGE (AF)",
                "gat": "GAT (AF)",
            }.get(model_key)
            if model_label and {"Model", "Best_Threshold", "Val_F1", "Illicit_F1", "Seed"}.issubset(df.columns):
                sub = df[df["Model"] == model_label]
                if not sub.empty:
                    # Legacy run_gnn.py saved the checkpoint with highest Test Illicit_F1
                    best_row = sub.loc[sub["Illicit_F1"].idxmax()]
                    thresh = float(round(float(best_row["Best_Threshold"]), 4))
                    val_f1 = float(best_row["Val_F1"])
                    seed = int(best_row["Seed"])
                    if np.isfinite(thresh) and 0.0 <= thresh <= 1.0:
                        return {
                            "threshold": thresh,
                            "val_f1": val_f1,
                            "seed": seed,
                            "source": "Validation threshold (steps 31–34) từ week4_gnn_all_seeds.csv (Seed {})".format(seed),
                        }
    except Exception:
        pass
    return None


def validate_state_dict(model_key, state, metadata=None, expected_in_channels=166,
                        allow_recorded_fallback=False, checkpoint_dir="checkpoints"):
    """Strictly instantiate and load a checkpoint; return a diagnostic report."""
    metadata = metadata or {}
    report = {
        "model_key": model_key,
        "model_name": MODEL_NAMES.get(model_key, model_key),
        "exists": True,
        "compatible": False,
        "feature_mode": None,
        "threshold": None,
        "threshold_valid": False,
        "validation_threshold": False,
        "temporal_safe": False,
        "research_verified": False,
        "legacy": not bool(metadata),
        "error": None,
    }
    try:
        if model_key not in MODEL_NAMES:
            raise ValueError("Unsupported model type '{}'.".format(model_key))
        config = _config_from_state(model_key, state, metadata)
        if expected_in_channels is not None and config["in_channels"] != int(expected_in_channels):
            raise ValueError("Checkpoint expects {} features; the selected data has {}.".format(
                config["in_channels"], expected_in_channels))
        inferred_feature_mode = next(
            (name for name, dim in FEATURE_DIMS.items() if dim == config["in_channels"]), None)
        feature_mode = metadata.get("feature_mode", inferred_feature_mode)
        if feature_mode not in FEATURE_DIMS or FEATURE_DIMS[feature_mode] != config["in_channels"]:
            raise ValueError("Feature mode is missing or does not match the checkpoint input dimension.")
        model = GNNModel(**config)
        model.load_state_dict(state, strict=True)

        threshold = metadata.get("threshold")
        threshold_source = metadata.get("threshold_source")
        val_f1 = metadata.get("val_f1")
        if threshold is not None:
            threshold = float(threshold)
            report["threshold_valid"] = bool(np.isfinite(threshold) and 0.0 <= threshold <= 1.0)
            if not report["threshold_valid"]:
                raise ValueError("Validation threshold must be finite and within [0, 1].")
        elif allow_recorded_fallback and not metadata:
            recorded = _lookup_recorded_validation_threshold(model_key, checkpoint_dir)
            if recorded is not None:
                threshold = recorded["threshold"]
                threshold_source = recorded["source"]
                val_f1 = recorded["val_f1"]
                report["threshold_valid"] = True

        has_scaler = "scaler_mean" in metadata and "scaler_scale" in metadata
        if has_scaler:
            mean = torch.as_tensor(metadata["scaler_mean"])
            scale = torch.as_tensor(metadata["scaler_scale"])
            if mean.ndim != 1 or scale.ndim != 1 or len(mean) != config["in_channels"] or len(scale) != config["in_channels"]:
                raise ValueError("Scaler metadata does not match the model feature dimension.")
        elif "scaler_mean" in metadata or "scaler_scale" in metadata:
            raise ValueError("Checkpoint has incomplete scaler metadata.")

        temporal_safe = (
            metadata.get("temporal_safe") is True
            and int(metadata.get("training_graph_cutoff_exclusive", -1)) == 35
            and str(metadata.get("checkpoint_selection_metric", "")).lower() in {"val_f1", "validation_f1"}
        )
        validation_threshold = (
            report["threshold_valid"]
            and "validation" in str(metadata.get("threshold_source", "")).lower()
            and "val_f1" in metadata
            and list(metadata.get("validation_time_steps", [])) == [31, 34]
            and metadata.get("preprocessing_fit_split") == "Train"
        )
        report.update({
            "compatible": True,
            "feature_mode": feature_mode,
            "in_channels": config["in_channels"],
            "hidden_channels": config["hidden_channels"],
            "out_channels": config["out_channels"],
            "heads": config["heads"],
            "threshold": threshold if report["threshold_valid"] else None,
            "threshold_source": threshold_source,
            "val_f1": val_f1,
            "validation_threshold": validation_threshold,
            "temporal_safe": temporal_safe,
            "research_verified": bool(
                int(metadata.get("artifact_version", 0)) >= 2
                and temporal_safe and validation_threshold and has_scaler
            ),
            "legacy": not bool(metadata),
            "metadata": metadata,
        })
    except Exception as exc:
        report["error"] = str(exc)
    return report


def checkpoint_reports(checkpoint_dir="checkpoints", expected_in_channels=166):
    """Return validation status for discovered model files, including failures."""
    directory = Path(checkpoint_dir)
    reports = {}
    for key in MODEL_NAMES:
        path = directory / "best_gnn_{}.pt".format(key)
        if not path.is_file():
            reports[key] = {
                "model_key": key, "model_name": MODEL_NAMES[key], "exists": False,
                "compatible": False, "feature_mode": None, "threshold": None,
                "threshold_valid": False, "temporal_safe": False,
                "validation_threshold": False,
                "research_verified": False, "legacy": False,
                "error": "Checkpoint file is missing.",
            }
            continue
        try:
            state, metadata = _unpack_checkpoint(path)
            report = validate_state_dict(
                key, state, metadata, expected_in_channels,
                allow_recorded_fallback=True, checkpoint_dir=checkpoint_dir
            )
            report["path"] = str(path)
            report["mtime_ns"] = path.stat().st_mtime_ns
        except Exception as exc:
            report = {
                "model_key": key, "model_name": MODEL_NAMES[key], "exists": True,
                "compatible": False, "feature_mode": None, "threshold": None,
                "threshold_valid": False, "temporal_safe": False,
                "validation_threshold": False,
                "research_verified": False, "legacy": False,
                "error": str(exc), "path": str(path),
                "mtime_ns": path.stat().st_mtime_ns,
            }
        reports[key] = report
    return reports


def available_gnn_models(checkpoint_dir="checkpoints", expected_in_channels=166):
    """Return only files whose tensors strictly fit a supported binary GNN."""
    reports = checkpoint_reports(checkpoint_dir, expected_in_channels)
    return {
        key: Path(report["path"])
        for key, report in reports.items()
        if report.get("compatible")
    }


def _compute_validation_threshold_on_data(model, x_scaled, data):
    """Compute optimal threshold on Validation split (time steps 31-34) using pre-test graph."""
    if not hasattr(data, "val_mask") or int(data.val_mask.sum().item()) == 0:
        return None, None
    pre_test_nodes = data.time_steps.detach().cpu() < 35
    edge_index = data.edge_index.detach().cpu()
    edge_fit = edge_index[:, pre_test_nodes[edge_index[0]] & pre_test_nodes[edge_index[1]]]
    model.eval()
    with torch.no_grad():
        logits = model(x_scaled, edge_fit)
        probs = torch.softmax(logits, dim=1)[:, 1].detach().cpu().numpy()
    val_mask_np = data.val_mask.detach().cpu().numpy()
    y_val_np = data.y.detach().cpu().numpy()[val_mask_np]
    if len(y_val_np) == 0 or not np.any(y_val_np == 1):
        return None, None
    best_thresh, best_f1 = find_best_threshold(y_val_np, probs[val_mask_np])
    return float(round(float(best_thresh), 4)), float(best_f1)


def load_predictor(model_key, data, checkpoint_dir="checkpoints"):
    reports = checkpoint_reports(checkpoint_dir, expected_in_channels=int(data.x.size(1)))
    report = reports.get(model_key)
    if report is None or not report.get("exists"):
        raise FileNotFoundError("Checkpoint {} is missing.".format(model_key))
    if not report.get("compatible"):
        raise ValueError("Checkpoint {} is incompatible: {}".format(model_key, report.get("error")))

    path = Path(report["path"])
    state, metadata = _unpack_checkpoint(path)
    config = _config_from_state(model_key, state, metadata)
    model = GNNModel(**config)
    model.load_state_dict(state, strict=True)
    model.to(torch.device("cpu"))
    model.eval()

    # The project training pipeline fits StandardScaler only on the Train mask.
    # Legacy weights do not carry the scaler, so reproduce that exact operation
    # and expose the missing artifact status to the caller.
    x_scaled, scaler = standardize_for_gnn(
        data, metadata.get("scaler_mean"), metadata.get("scaler_scale"))
    x_scaled = x_scaled.cpu()

    threshold = report["threshold"]
    val_f1 = report.get("val_f1")
    if metadata.get("threshold") is not None:
        threshold_source = "Validation threshold lưu trực tiếp trong metadata của checkpoint"
        threshold_valid = True
    else:
        # Verify or compute directly on Validation split (steps 31-34)
        computed_thresh, computed_val_f1 = _compute_validation_threshold_on_data(model, x_scaled, data)
        if computed_thresh is not None:
            threshold = computed_thresh
            val_f1 = computed_val_f1
            threshold_valid = True
            recorded = LEGACY_RECORDED_RUNS.get(model_key)
            if recorded and abs(computed_thresh - recorded["threshold"]) < 1e-3:
                threshold_source = (
                    "Xác thực trên tập Validation (steps 31–34, Val F1 = {:.4f}, khớp Seed {} trong week4_gnn_all_seeds.csv)"
                    .format(computed_val_f1, recorded["seed"])
                )
            else:
                threshold_source = (
                    "Tính trên tập Validation (steps 31–34, Val F1 = {:.4f}) do checkpoint cũ chưa nhúng metadata"
                    .format(computed_val_f1)
                )
        elif threshold is not None:
            threshold_valid = True
            threshold_source = report.get("threshold_source") or "Khôi phục từ week4_gnn_all_seeds.csv"
        else:
            threshold_valid = False
            threshold_source = "Missing: this checkpoint did not save its Validation threshold"

    return {
        "model": model,
        "model_key": model_key,
        "model_name": MODEL_NAMES.get(model_key, model_key),
        "in_channels": config["in_channels"],
        "hidden_channels": config["hidden_channels"],
        "out_channels": config["out_channels"],
        "heads": config["heads"],
        "x": x_scaled,
        "threshold": threshold,
        "val_f1": val_f1,
        "threshold_source": threshold_source,
        "threshold_valid": threshold_valid,
        "validation_threshold": report["validation_threshold"],
        "temporal_safe": report["temporal_safe"],
        "research_verified": report["research_verified"],
        "legacy": report["legacy"],
        "metadata": metadata,
        "scaler_reconstructed_from_train": scaler is not None,
        "feature_mode": report["feature_mode"],
        "device": "CPU",
        "checkpoint": str(path),
    }


def infer_time_prefix(predictor, data, cutoff_time_step):
    """Score the graph as observed at the queried transaction's time step.

    Future nodes and every edge touching them are excluded. Edge direction is
    retained exactly as provided by the Elliptic edge list.
    """
    cutoff = int(cutoff_time_step)
    times = data.time_steps.detach().cpu().long()
    included = times <= cutoff
    node_indices = torch.nonzero(included, as_tuple=False).view(-1)
    if node_indices.numel() == 0:
        raise ValueError("No graph nodes exist at or before time step {}.".format(cutoff))

    global_to_local = torch.full((data.num_nodes,), -1, dtype=torch.long)
    global_to_local[node_indices] = torch.arange(node_indices.numel(), dtype=torch.long)
    edge_index = data.edge_index.detach().cpu().long()
    edge_mask = included[edge_index[0]] & included[edge_index[1]]
    edge_prefix = global_to_local[edge_index[:, edge_mask]]
    x_prefix = predictor["x"][node_indices]

    predictor["model"].eval()
    with torch.no_grad():
        logits = predictor["model"](x_prefix, edge_prefix)
        if logits.ndim != 2 or logits.shape != (node_indices.numel(), 2):
            raise ValueError("Model returned an unexpected logits shape.")
        probabilities = torch.softmax(logits, dim=1)[:, 1]
    probabilities = probabilities.detach().cpu().numpy()
    if (not np.isfinite(probabilities).all()
            or np.any(probabilities < 0.0)
            or np.any(probabilities > 1.0)):
        raise ValueError("Model returned invalid Illicit probabilities outside [0, 1].")
    return node_indices.numpy(), probabilities


def probability_for_node(prefix_result, node_index):
    node_indices, probabilities = prefix_result
    position = int(np.searchsorted(node_indices, int(node_index)))
    if position >= len(node_indices) or int(node_indices[position]) != int(node_index):
        raise KeyError("Node is outside the requested temporal graph prefix.")
    return float(probabilities[position])


def split_name_for_timestep(time_step):
    ts = int(time_step)
    if ts <= 30:
        return "Train (1–30)"
    if ts <= 34:
        return "Validation (31–34)"
    return "Test (35–49)"


def build_transaction_explanation(tx_id, model_name, probability, threshold,
                                  predicted_label_name, actual_label_name, time_step):
    """Build a concise, factual Vietnamese explanation of the GNN analysis result."""
    prob_pct = probability * 100.0
    split_text = split_name_for_timestep(time_step)
    if threshold is None or predicted_label_name is None:
        return (
            "Giao dịch #{} tại bước thời gian {} ({}) có xác suất Illicit là {:.2f}% theo mô hình {}. "
            "Do checkpoint chưa có ngưỡng quyết định Validation, hệ thống chỉ hiển thị xác suất rủi ro mà không gán nhãn nhị phân."
        ).format(tx_id, time_step, split_text, prob_pct, model_name)

    thresh_pct = threshold * 100.0
    comparison = "cao hơn hoặc bằng" if probability >= threshold else "thấp hơn"
    decision_vn = "Bất hợp pháp (Illicit)" if predicted_label_name == "Illicit" else "Hợp lệ (Licit)"

    if actual_label_name in ("Illicit", "Licit"):
        actual_vn = "Bất hợp pháp (Illicit)" if actual_label_name == "Illicit" else "Hợp lệ (Licit)"
        match_str = (
            "Kết quả dự đoán KHỚP với nhãn thực tế trong bộ dữ liệu ({}).".format(actual_vn)
            if predicted_label_name == actual_label_name
            else "Kết quả dự đoán LỆCH so với nhãn thực tế trong bộ dữ liệu ({}).".format(actual_vn)
        )
    else:
        match_str = "Giao dịch này có nhãn thực tế là Chưa xác định (Unknown) trong bộ dữ liệu Elliptic gốc."

    return (
        "Mô hình {} tính toán xác suất rủi ro Illicit của giao dịch #{} (Time step {} – {}) là {:.2f}%, "
        "{} ngưỡng quyết định tối ưu trên Validation ({:.2f}% / {:.2f}), do đó phân loại giao dịch vào nhóm {}. {} "
        "Lưu ý: Điểm xác suất của mô hình là chỉ báo thống kê hỗ trợ sàng lọc AML, không phải bằng chứng khẳng định chắc chắn hành vi phạm pháp."
    ).format(
        model_name, tx_id, time_step, split_text, prob_pct,
        comparison, thresh_pct, threshold, decision_vn, match_str
    )


def build_transaction_result(predictor, transaction_id, node_index, time_step,
                             actual_label, illicit_probability):
    """Assemble the real, traceable prediction record for one dataset node."""
    probability = float(illicit_probability)
    threshold = predictor["threshold"]
    predicted = prediction_label(probability, threshold)
    predicted_name = label_name(predicted) if predicted is not None else None
    label_text = label_name(actual_label)
    model_name = MODEL_NAMES.get(predictor["model_key"], predictor["model_key"])
    explanation = build_transaction_explanation(
        int(transaction_id), model_name, probability, threshold,
        predicted_name, label_text, int(time_step)
    )
    return {
        "tx_id": int(transaction_id),
        "node_index": int(node_index),
        "model_key": predictor["model_key"],
        "model_name": model_name,
        "feature_mode": predictor["feature_mode"],
        "in_channels": predictor.get("in_channels", 166),
        "hidden_channels": predictor.get("hidden_channels", 96),
        "probability": probability,
        "threshold": threshold,
        "val_f1": predictor.get("val_f1"),
        "predicted_label": predicted_name,
        "actual_label": None if int(actual_label) == -1 else label_text,
        "actual_label_name": label_text,
        "time_step": int(time_step),
        "temporal_split": split_name_for_timestep(time_step),
        "threshold_source": predictor["threshold_source"],
        "research_verified": predictor["research_verified"],
        "temporal_safe": predictor["temporal_safe"],
        "legacy": predictor["legacy"],
        "scaler_reconstructed_from_train": predictor["scaler_reconstructed_from_train"],
        "explanation": explanation,
    }


def prediction_label(probability, threshold):
    probability = float(probability)
    if not np.isfinite(probability) or not 0.0 <= probability <= 1.0:
        raise ValueError("Probability must be finite and within [0, 1].")
    if threshold is None:
        return None
    threshold = float(threshold)
    if not np.isfinite(threshold) or not 0.0 <= threshold <= 1.0:
        raise ValueError("Threshold must be finite and within [0, 1].")
    return 1 if probability >= threshold else 0
