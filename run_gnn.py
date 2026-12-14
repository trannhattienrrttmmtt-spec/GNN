"""Reproducible temporal-prefix GNN experiments for the Elliptic dataset.

The old results remain untouched. Versioned runs are written to
results/week4_temporal_v2/ and checkpoints/week4_temporal_v2/.
"""
import argparse
import json
import os
import random
import shutil
import time
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from data_loader import load_elliptic_data
from evaluate import evaluate_predictions, find_best_threshold
from models import FocalLoss, GNNModel


SEEDS = [42, 100, 2024, 777, 999]
ARCHITECTURES = ("gcn", "sage", "gat")
MODEL_LABELS = {
    "gcn": "Skip-GCN",
    "sage": "GraphSAGE",
    "gat": "GAT",
}
HIDDEN_DIM = 96
DROPOUT = 0.25
FOCAL_GAMMA = 1.5
LEARNING_RATE = 0.002
WEIGHT_DECAY = 1e-4
VALIDATION_INTERVAL = 10
THRESHOLD_GRID = "0.10..0.88 step 0.02; maximize Illicit F1 on Validation"


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    # Record deterministic intent. PyG CUDA scatter can still be nondeterministic.
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_pyg_data(data_dir="./data", feature_mode="AF"):
    """Load real Elliptic data and fit scaling on labeled Train nodes only."""
    data, _, _ = load_elliptic_data(data_dir=data_dir, feature_mode=feature_mode)
    x_raw = data.x.detach().cpu().numpy().copy()
    train_mask = data.train_mask.detach().cpu().numpy()
    scaler = StandardScaler().fit(x_raw[train_mask])
    data.x = torch.from_numpy(scaler.transform(x_raw).astype(np.float32))
    return data, x_raw, scaler


def build_temporal_prefix(data, cutoff, device):
    """Return a compact graph with only nodes and directed edges observed by cutoff."""
    times = data.time_steps.detach().cpu().long()
    global_nodes = torch.nonzero(times <= int(cutoff), as_tuple=False).view(-1)
    if global_nodes.numel() == 0:
        raise ValueError("No nodes are present at or before time step {}.".format(cutoff))

    global_to_local = torch.full((data.num_nodes,), -1, dtype=torch.long)
    global_to_local[global_nodes] = torch.arange(global_nodes.numel(), dtype=torch.long)
    all_edges = data.edge_index.detach().cpu().long()
    keep_edges = (times[all_edges[0]] <= int(cutoff)) & (times[all_edges[1]] <= int(cutoff))
    local_edges = global_to_local[all_edges[:, keep_edges]]
    if local_edges.numel() and torch.any(local_edges < 0):
        raise RuntimeError("Temporal prefix contains an edge whose endpoint is outside the prefix.")

    return {
        "global_nodes": global_nodes,
        "global_to_local": global_to_local,
        "x": data.x.detach().cpu()[global_nodes].to(device),
        "y": data.y.detach().cpu()[global_nodes].to(device),
        "edge_index": local_edges.to(device),
        "train_mask": data.train_mask.detach().cpu()[global_nodes].to(device),
        "val_mask": data.val_mask.detach().cpu()[global_nodes].to(device),
        "test_mask": data.test_mask.detach().cpu()[global_nodes].to(device),
    }


def _checkpoint_metadata(data, scaler, model_type, feature_mode, seed, threshold,
                         val_f1, epochs, lr, hidden_dim, gamma):
    return {
        "artifact_version": 2,
        "model_type": model_type,
        "seed": int(seed),
        "feature_mode": feature_mode,
        "in_channels": int(data.x.size(1)),
        "hidden_channels": int(hidden_dim),
        "out_channels": 2,
        "heads": 4,
        "dropout": float(DROPOUT),
        "threshold": float(threshold),
        "val_f1": float(val_f1),
        "threshold_source": "Validation steps 31-34; threshold selected by Illicit F1",
        "validation_time_steps": [31, 34],
        "checkpoint_selection_metric": "validation_f1",
        "training_graph_cutoff_exclusive": 35,
        "temporal_safe": True,
        "preprocessing_fit_split": "Train",
        "scaler_mean": scaler.mean_.astype(float).tolist(),
        "scaler_scale": scaler.scale_.astype(float).tolist(),
        "class_weights": data.class_weights.detach().cpu().tolist(),
        "configuration": {
            "optimizer": "AdamW",
            "learning_rate": float(lr),
            "weight_decay": float(WEIGHT_DECAY),
            "epochs": int(epochs),
            "validation_interval": int(VALIDATION_INTERVAL),
            "loss": "class-weighted focal loss",
            "focal_gamma": float(gamma),
            "threshold_grid": THRESHOLD_GRID,
            "unknown_nodes": "excluded from loss/metrics; retained as unlabeled message-passing nodes within temporal prefix",
            "graph_protocol": "compact prefix <=30 for training; <=34 for validation; per-time-step prefix for test",
            "edge_direction": "Elliptic txId1 -> txId2 retained",
        },
        "software": {
            "torch": str(torch.__version__),
            "cuda_available": bool(torch.cuda.is_available()),
            "numpy": np.__version__,
        },
        "created_utc": datetime.now(timezone.utc).isoformat(),
    }


def _save_checkpoint(path, model_state, metadata):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "state_dict": {key: value.detach().cpu().clone()
                       for key, value in model_state.items()},
        "metadata": metadata,
    }, str(path))


def _collect_test_predictions(model, data, threshold, device):
    """Predict each test time step from its own graph prefix; labels are read after scoring."""
    times = data.time_steps.detach().cpu().numpy()
    test_mask = data.test_mask.detach().cpu().numpy()
    test_indices = np.flatnonzero(test_mask)
    test_probs_by_global = np.full(data.num_nodes, np.nan, dtype=np.float32)
    model.eval()

    for step in sorted(np.unique(times[test_mask]).tolist()):
        view = build_temporal_prefix(data, int(step), device)
        targets = np.flatnonzero(test_mask & (times == step))
        local_targets = view["global_to_local"][torch.as_tensor(targets, dtype=torch.long)].to(device)
        with torch.no_grad():
            logits = model(view["x"], view["edge_index"])
            probs = torch.softmax(logits[local_targets], dim=1)[:, 1]
        test_probs_by_global[targets] = probs.detach().cpu().numpy()

    probabilities = test_probs_by_global[test_indices]
    if not np.isfinite(probabilities).all():
        raise RuntimeError("Some Test nodes were not scored by their temporal prefix.")
    # Test labels are accessed only after the selected checkpoint and threshold are fixed.
    labels = data.y.detach().cpu().numpy()[test_indices]
    predictions = (probabilities >= float(threshold)).astype(np.int64)
    return labels, predictions, probabilities


def _collect_temporal_embeddings(model, data, device):
    """Extract train/validation/test embeddings using each split's valid prefix."""
    times = data.time_steps.detach().cpu().numpy()
    train_mask = data.train_mask.detach().cpu().numpy()
    val_mask = data.val_mask.detach().cpu().numpy()
    test_mask = data.test_mask.detach().cpu().numpy()
    embeddings = np.zeros((data.num_nodes, HIDDEN_DIM), dtype=np.float32)
    targets_by_cutoff = [(30, np.flatnonzero(train_mask)),
                         (34, np.flatnonzero(val_mask))]
    targets_by_cutoff.extend(
        (int(step), np.flatnonzero(test_mask & (times == step)))
        for step in sorted(np.unique(times[test_mask]).tolist())
    )
    model.eval()
    for cutoff, targets in targets_by_cutoff:
        if len(targets) == 0:
            continue
        view = build_temporal_prefix(data, cutoff, device)
        local_targets = view["global_to_local"][torch.as_tensor(targets, dtype=torch.long)].to(device)
        with torch.no_grad():
            encoded = model.get_embeddings(view["x"], view["edge_index"])[local_targets]
        embeddings[targets] = encoded.detach().cpu().numpy()
    return embeddings


def train_single_gnn(data, model_type="sage", seed=42, epochs=150, lr=LEARNING_RATE,
                     hidden_dim=HIDDEN_DIM, feature_mode="AF", scaler=None,
                     save_path=None, device=None, evaluate_test=True,
                     compute_embeddings=False):
    """Train on Train prefix, choose epoch/threshold on Validation, then evaluate Test."""
    set_seed(seed)
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_view = build_temporal_prefix(data, 30, device)
    val_view = build_temporal_prefix(data, 34, device)
    model = GNNModel(
        in_channels=int(data.x.size(1)), hidden_channels=hidden_dim,
        out_channels=2, model_type=model_type, dropout=DROPOUT,
    ).to(device)
    class_weights = data.class_weights.detach().to(device)
    criterion = FocalLoss(alpha=class_weights, gamma=FOCAL_GAMMA).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=WEIGHT_DECAY)
    train_mask = train_view["train_mask"]
    val_mask = val_view["val_mask"]
    if not train_mask.any() or not val_mask.any():
        raise ValueError("Chronological Train/Validation split is empty.")

    best_val_f1 = -1.0
    best_threshold = 0.5
    best_state = None
    started = time.perf_counter()
    for epoch in range(1, int(epochs) + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        logits = model(train_view["x"], train_view["edge_index"])
        loss = criterion(logits[train_mask], train_view["y"][train_mask])
        loss.backward()
        optimizer.step()

        if epoch % VALIDATION_INTERVAL == 0 or epoch == int(epochs):
            model.eval()
            with torch.no_grad():
                val_logits = model(val_view["x"], val_view["edge_index"])
                val_probs = torch.softmax(val_logits[val_mask], dim=1)[:, 1].cpu().numpy()
            val_labels = val_view["y"][val_mask].cpu().numpy()
            threshold, val_f1 = find_best_threshold(val_labels, val_probs)
            if val_f1 > best_val_f1:
                best_val_f1 = float(val_f1)
                best_threshold = float(threshold)
                best_state = {key: tensor.detach().cpu().clone()
                              for key, tensor in model.state_dict().items()}

    train_seconds = time.perf_counter() - started
    if best_state is None:
        raise RuntimeError("Validation did not produce a checkpoint candidate.")
    model.load_state_dict(best_state, strict=True)
    model.eval()
    if scaler is None:
        raise ValueError("A train-fitted StandardScaler is required for checkpoint metadata.")
    metadata = _checkpoint_metadata(
        data, scaler, model_type, feature_mode, seed, best_threshold,
        best_val_f1, epochs, lr, hidden_dim, FOCAL_GAMMA,
    )
    if save_path is not None:
        _save_checkpoint(save_path, best_state, metadata)

    metrics = {
        "Val_F1": float(best_val_f1),
        "Threshold": float(best_threshold),
        "Best_Threshold": float(best_threshold),
    }
    if evaluate_test:
        y_test, y_pred, y_prob = _collect_test_predictions(model, data, best_threshold, device)
        metrics.update(evaluate_predictions(y_test, y_pred, y_prob))
        metrics["TP_Illicit"] = int(((y_pred == 1) & (y_test == 1)).sum())
    embeddings = _collect_temporal_embeddings(model, data, device) if compute_embeddings else None
    return model, embeddings, metrics, best_state, metadata, train_seconds


def run_hybrid_gnn_xgb(data, x_raw, embeddings, seed=42, n_estimators=200,
                       evaluate_test=True):
    """Train the supported GraphSAGE-embedding + RF/XGBoost validation-threshold ensemble."""
    x_hybrid = np.hstack([x_raw, embeddings * 0.25]).astype(np.float32, copy=False)
    y = data.y.detach().cpu().numpy()
    train_idx = data.train_mask.detach().cpu().numpy()
    val_idx = data.val_mask.detach().cpu().numpy()
    test_idx = data.test_mask.detach().cpu().numpy()
    y_train, y_val = y[train_idx], y[val_idx]
    pos_weight = float((y_train == 0).sum() / max((y_train == 1).sum(), 1))

    rf = RandomForestClassifier(
        n_estimators=int(n_estimators), max_depth=16,
        class_weight="balanced_subsample", random_state=seed, n_jobs=-1,
    )
    xgb = XGBClassifier(
        n_estimators=int(n_estimators), max_depth=6, learning_rate=0.08,
        subsample=0.85, colsample_bytree=0.8, scale_pos_weight=pos_weight,
        random_state=seed, n_jobs=-1, eval_metric="logloss", tree_method="hist",
    )
    started = time.perf_counter()
    rf.fit(x_hybrid[train_idx], y_train)
    xgb.fit(x_hybrid[train_idx], y_train)
    val_probs = (0.65 * rf.predict_proba(x_hybrid[val_idx])[:, 1]
                 + 0.35 * xgb.predict_proba(x_hybrid[val_idx])[:, 1])
    threshold, val_f1 = find_best_threshold(y_val, val_probs)
    elapsed = time.perf_counter() - started
    metrics = {"Val_F1": float(val_f1), "Threshold": float(threshold),
               "Best_Threshold": float(threshold)}
    if evaluate_test:
        y_test = y[test_idx]
        test_probs = (0.65 * rf.predict_proba(x_hybrid[test_idx])[:, 1]
                      + 0.35 * xgb.predict_proba(x_hybrid[test_idx])[:, 1])
        y_pred = (test_probs >= threshold).astype(np.int64)
        metrics.update(evaluate_predictions(y_test, y_pred, test_probs))
        metrics["TP_Illicit"] = int(((y_pred == 1) & (y_test == 1)).sum())
    return {"rf": rf, "xgb": xgb}, metrics, elapsed


def _configuration_json(model_type, feature_mode, seed, epochs, hybrid=False,
                        xgb_estimators=200):
    config = {
        "architecture": MODEL_LABELS[model_type],
        "model_type": model_type,
        "feature_mode": feature_mode,
        "feature_dim": 166 if feature_mode == "AF" else 94,
        "seed": int(seed),
        "gnn_epochs": int(epochs),
        "hidden_dim": HIDDEN_DIM,
        "dropout": DROPOUT,
        "optimizer": "AdamW",
        "learning_rate": LEARNING_RATE,
        "weight_decay": WEIGHT_DECAY,
        "loss": "class-weighted focal loss",
        "focal_gamma": FOCAL_GAMMA,
        "validation_interval": VALIDATION_INTERVAL,
        "threshold_grid": THRESHOLD_GRID,
        "temporal_protocol": "Train prefix <=30; Validation prefix <=34; test scored at each test time-step prefix",
        "unknown_nodes": "excluded from labeled loss/metrics; unlabeled features may participate in prefix message passing",
    }
    if hybrid:
        config.update({
            "hybrid": "GraphSAGE embeddings concatenated with raw features; 0.65 RF + 0.35 XGBoost probability blend",
            "rf_estimators": int(xgb_estimators),
            "xgb_estimators": int(xgb_estimators),
            "rf_max_depth": 16,
            "xgb_max_depth": 6,
            "xgb_learning_rate": 0.08,
            "embedding_scale": 0.25,
        })
    return json.dumps(config, sort_keys=True)


def _result_row(name, architecture, feature_mode, seed, metrics, config, checkpoint):
    return {
        "Model": name,
        "Architecture": architecture,
        "Feature_Mode": feature_mode,
        "Feature_Set": "AF (166)" if feature_mode == "AF" else "LF (94)",
        "Seed": int(seed),
        "Illicit_Precision": metrics.get("Illicit_Precision"),
        "Illicit_Recall": metrics.get("Illicit_Recall"),
        "Illicit_F1": metrics.get("Illicit_F1"),
        "PR_AUC": metrics.get("PR_AUC"),
        "Val_F1": metrics["Val_F1"],
        "Threshold": metrics["Threshold"],
        "TP_Illicit": metrics.get("TP_Illicit"),
        "Training_Configuration": config,
        "Checkpoint": str(checkpoint),
    }


def _write_outputs(rows, output_dir):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    runs_path = output_dir / "week4_gnn_v2_all_seeds.csv"
    summary_path = output_dir / "week4_gnn_v2_summary.csv"
    df = pd.DataFrame(rows)
    temp_runs = runs_path.with_suffix(".tmp")
    df.to_csv(temp_runs, index=False)
    os.replace(temp_runs, runs_path)
    if not df.empty:
        metrics = ["Illicit_Precision", "Illicit_Recall", "Illicit_F1", "PR_AUC", "Val_F1", "TP_Illicit"]
        agg = df.groupby(["Model", "Feature_Mode", "Feature_Set"], sort=False)[metrics].agg(["mean", "std"])
        agg.columns = ["{}_{}".format(metric, stat.title()) for metric, stat in agg.columns]
        counts = df.groupby(["Model", "Feature_Mode", "Feature_Set"], sort=False).size().rename("Seed_Count")
        summary = agg.join(counts).reset_index()
        temp_summary = summary_path.with_suffix(".tmp")
        summary.to_csv(temp_summary, index=False)
        os.replace(temp_summary, summary_path)
    return runs_path, summary_path


def _check_temporal_edges(data):
    times = data.time_steps.detach().cpu()
    edges = data.edge_index.detach().cpu()
    different = times[edges[0]] != times[edges[1]]
    count = int(different.sum().item())
    return count


def run_experiments(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.smoke:
        models = ["sage"]
        feature_modes = ["AF"]
        seeds = [42]
        epochs = 2
        test_metrics = False
        hybrid_estimators = 10
        save_artifacts = False
    else:
        models = list(args.models)
        feature_modes = list(args.feature_modes)
        seeds = list(args.seeds)
        epochs = int(args.epochs)
        test_metrics = True
        hybrid_estimators = 200
        save_artifacts = True

    result_rows = []
    checkpoint_dir = Path(args.checkpoint_dir)
    output_dir = Path(args.output_dir)
    if save_artifacts:
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
    epoch_rates = []
    hybrid_smoke_seconds = None
    print("Device: {}".format(torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"))
    print("Run plan: models={} features={} seeds={} epochs={}".format(models, feature_modes, seeds, epochs))

    for feature_mode in feature_modes:
        data, x_raw, scaler = get_pyg_data(args.data_dir, feature_mode)
        cross_time_edges = _check_temporal_edges(data)
        print("Temporal integrity: {} cross-time edges; prefix filtering remains enabled.".format(cross_time_edges))

        for model_type in models:
            for seed in seeds:
                run_path = checkpoint_dir / "{}_{}_seed{}.pt".format(feature_mode, model_type, seed)
                compute_embeddings = model_type == "sage" and not args.skip_hybrid
                started = time.perf_counter()
                model, embeddings, metrics, state, metadata, train_seconds = train_single_gnn(
                    data, model_type=model_type, seed=seed, epochs=epochs,
                    feature_mode=feature_mode, scaler=scaler,
                    save_path=run_path if save_artifacts else None,
                    device=device, evaluate_test=test_metrics,
                    compute_embeddings=compute_embeddings,
                )
                elapsed = time.perf_counter() - started
                epoch_rates.append(train_seconds / max(epochs, 1))
                print("[{} {} seed={}] Val F1={:.4f} threshold={:.2f} elapsed={:.1f}s".format(
                    MODEL_LABELS[model_type], feature_mode, seed,
                    metrics["Val_F1"], metrics["Threshold"], elapsed,
                ))

                if not args.smoke:
                    config = _configuration_json(model_type, feature_mode, seed, epochs)
                    row = _result_row(MODEL_LABELS[model_type], model_type, feature_mode,
                                      seed, metrics, config, run_path)
                    result_rows.append(row)
                    _write_outputs(result_rows, output_dir)

                if model_type == "sage" and not args.skip_hybrid:
                    if embeddings is None:
                        embeddings = _collect_temporal_embeddings(model, data, device)
                    hybrid_models, hybrid_metrics, hybrid_seconds = run_hybrid_gnn_xgb(
                        data, x_raw, embeddings, seed=seed,
                        n_estimators=hybrid_estimators,
                        evaluate_test=test_metrics,
                    )
                    hybrid_smoke_seconds = hybrid_seconds if args.smoke else hybrid_smoke_seconds
                    print("[Hybrid GraphSAGE+RF/XGBoost {} seed={}] Val F1={:.4f} threshold={:.2f} elapsed={:.1f}s".format(
                        feature_mode, seed, hybrid_metrics["Val_F1"],
                        hybrid_metrics["Threshold"], hybrid_seconds,
                    ))
                    if not args.smoke:
                        hybrid_path = checkpoint_dir / "{}_sage_hybrid_seed{}.joblib".format(feature_mode, seed)
                        hybrid_config = _configuration_json(
                            model_type, feature_mode, seed, epochs,
                            hybrid=True, xgb_estimators=hybrid_estimators,
                        )
                        joblib.dump({
                            **hybrid_models,
                            "metadata": {
                                "feature_mode": feature_mode,
                                "seed": int(seed),
                                "threshold": hybrid_metrics["Threshold"],
                                "val_f1": hybrid_metrics["Val_F1"],
                                "threshold_source": "Validation steps 31-34",
                                "gnn_encoder_checkpoint": str(run_path),
                                "configuration": hybrid_config,
                            },
                        }, hybrid_path)
                        result_rows.append(_result_row(
                            "Hybrid GraphSAGE + RF/XGBoost", "sage+rf+xgb",
                            feature_mode, seed, hybrid_metrics, hybrid_config, hybrid_path,
                        ))
                        _write_outputs(result_rows, output_dir)

    if args.smoke:
        measured_epoch = float(np.mean(epoch_rates)) if epoch_rates else 0.0
        full_gnn_count = len(ARCHITECTURES) * 2 * len(SEEDS)
        full_epochs = int(args.epochs)
        gnn_estimate = measured_epoch * full_epochs * full_gnn_count * 1.4
        hybrid_estimate = (hybrid_smoke_seconds or 0.0) * 20 * 2 * len(SEEDS)
        print("SMOKE COMPLETE: {:.2f}s per measured GNN epoch.".format(measured_epoch))
        print("Estimated full 3-architecture x LF/AF x 5-seed run ({} epochs): {:.1f} hours, including rough hybrid estimate.".format(
            full_epochs, (gnn_estimate + hybrid_estimate) / 3600.0,
        ))
        print("Smoke did not write checkpoints or use Test labels/metrics.")
        return

    runs_path, summary_path = _write_outputs(result_rows, output_dir)
    # Promote only Validation-selected AF runs to the legacy inference aliases.
    # Test metrics are never used to select an alias.
    selected = {}
    for model_type in models:
        candidates = [row for row in result_rows
                      if row["Architecture"] == model_type and row["Feature_Mode"] == "AF"]
        if not candidates:
            continue
        best = max(candidates, key=lambda row: float(row["Val_F1"]))
        source = Path(best["Checkpoint"])
        alias = Path("checkpoints") / "best_gnn_{}.pt".format(model_type)
        alias.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, alias)
        selected[model_type] = {
            "checkpoint": str(alias), "seed": int(best["Seed"]),
            "feature_mode": "AF", "val_f1": float(best["Val_F1"]),
            "threshold": float(best["Threshold"]),
            "selection_metric": "Validation F1",
        }
    if selected:
        selected_path = output_dir / "selected_checkpoints.json"
        selected_path.write_text(json.dumps(selected, indent=2), encoding="utf-8")
    print("Saved run results: {}".format(runs_path))
    print("Saved seed summary: {}".format(summary_path))
    print("Promoted Validation-selected AF checkpoints: {}".format(json.dumps(selected, sort_keys=True)))


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true", help="Run 2-epoch GraphSAGE AF + small hybrid sanity check; no artifacts/test metrics.")
    parser.add_argument("--data-dir", default="./data")
    parser.add_argument("--output-dir", default="./results/week4_temporal_v2")
    parser.add_argument("--checkpoint-dir", default="./checkpoints/week4_temporal_v2")
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    parser.add_argument("--feature-modes", nargs="+", choices=["AF", "LF"], default=["AF", "LF"])
    parser.add_argument("--models", nargs="+", choices=ARCHITECTURES, default=list(ARCHITECTURES))
    parser.add_argument("--skip-hybrid", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    run_experiments(parse_args())
