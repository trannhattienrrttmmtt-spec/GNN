"""Exploratory seed-42 graph contribution ablation; never trains/evaluates on Test for selection."""
from __future__ import annotations

import json
import random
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
from run_gnn import (
    DROPOUT,
    FOCAL_GAMMA,
    HIDDEN_DIM,
    LEARNING_RATE,
    VALIDATION_INTERVAL,
    WEIGHT_DECAY,
    _collect_temporal_embeddings,
    build_temporal_prefix,
)


ROOT = Path(__file__).resolve().parent
ARTIFACT_DIR = ROOT / "checkpoints" / "week4_temporal_v2"
HYBRID_PATH = ARTIFACT_DIR / "AF_sage_hybrid_seed42.joblib"
ENCODER_PATH = ARTIFACT_DIR / "AF_sage_seed42.pt"
RESULT_DIR = ROOT / "results" / "week4_temporal_v2" / "graph_ablation"
SEED = 42
EMBEDDING_SCALE = 0.25
RF_WEIGHT = 0.65
XGB_WEIGHT = 0.35
EPOCHS = 150
TREE_ESTIMATORS = 200


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def positive_probability(estimator, matrix: np.ndarray) -> np.ndarray:
    classes = np.asarray(estimator.classes_)
    idx = np.flatnonzero(classes == 1)
    if len(idx) != 1:
        raise ValueError("Estimator must expose a unique Illicit=1 class.")
    prob = np.asarray(estimator.predict_proba(matrix)[:, int(idx[0])], dtype=np.float64)
    if not np.isfinite(prob).all() or np.any((prob < 0.0) | (prob > 1.0)):
        raise ValueError("Invalid estimator probabilities.")
    return prob


def load_and_validate(data, x_raw: np.ndarray):
    if not HYBRID_PATH.is_file() or not ENCODER_PATH.is_file():
        raise FileNotFoundError("Seed-42 AF Hybrid/GraphSAGE artifacts are required.")
    hybrid = joblib.load(HYBRID_PATH)
    encoder = torch.load(str(ENCODER_PATH), map_location="cpu", weights_only=False)
    hmd = hybrid.get("metadata", {})
    emd = encoder.get("metadata", {})
    if (hmd.get("feature_mode") != "AF" or int(hmd.get("seed", -1)) != SEED
            or Path(hmd.get("gnn_encoder_checkpoint", "")).as_posix().lower()
            != ENCODER_PATH.relative_to(ROOT).as_posix().lower()):
        raise ValueError("Hybrid artifact does not match AF seed 42 encoder metadata.")
    if (emd.get("feature_mode") != "AF" or int(emd.get("seed", -1)) != SEED
            or emd.get("model_type") != "sage" or int(emd.get("in_channels", -1)) != 166
            or int(emd.get("hidden_channels", -1)) != 96 or not emd.get("temporal_safe")):
        raise ValueError("Seed-42 encoder metadata is incompatible with GraphSAGE AF.")
    config = json.loads(hmd["configuration"])
    if (not np.isclose(float(config.get("embedding_scale", np.nan)), EMBEDDING_SCALE)
            or "0.65 RF + 0.35 XGBoost" not in config.get("hybrid", "")):
        raise ValueError("Saved Hybrid configuration does not match expected feature scale/blend.")
    if x_raw.shape[1] != 166 or int(hybrid["rf"].n_features_in_) != 262 or int(hybrid["xgb"].n_features_in_) != 262:
        raise ValueError("Saved AF feature/estimator dimensions do not match 166 + 96 = 262.")
    if len(emd.get("scaler_mean", [])) != 166 or len(emd.get("scaler_scale", [])) != 166:
        raise ValueError("Saved encoder does not contain AF Train-scaler parameters.")

    # Confirm that the saved scaler equals a fresh Train-only fit. The tree
    # estimator itself receives raw AF columns followed by scaled embeddings.
    train_mask = data.train_mask.detach().cpu().numpy()
    scaler = StandardScaler().fit(x_raw[train_mask])
    if not np.allclose(scaler.mean_, np.asarray(emd["scaler_mean"]), rtol=1e-7, atol=1e-8):
        raise ValueError("Saved GraphSAGE scaler mean differs from current Train-only fit.")
    if not np.allclose(scaler.scale_, np.asarray(emd["scaler_scale"]), rtol=1e-7, atol=1e-8):
        raise ValueError("Saved GraphSAGE scaler scale differs from current Train-only fit.")
    return hybrid, encoder, scaler, config


def standardized_data(data, x_raw: np.ndarray, scaler: StandardScaler):
    data.x = torch.from_numpy(scaler.transform(x_raw).astype(np.float32))


def train_no_message_encoder(data, scaler: StandardScaler, device: torch.device):
    """Train the same GraphSAGE dimensions with an empty edge_index at every epoch."""
    set_seed(SEED)
    train_view = build_temporal_prefix(data, 30, device)
    val_view = build_temporal_prefix(data, 34, device)
    empty_edges = torch.empty((2, 0), dtype=torch.long, device=device)
    model = GNNModel(166, HIDDEN_DIM, 2, model_type="sage", dropout=DROPOUT).to(device)
    criterion = FocalLoss(alpha=data.class_weights.detach().to(device), gamma=FOCAL_GAMMA).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    train_mask, val_mask = train_view["train_mask"], val_view["val_mask"]
    if not train_mask.any() or not val_mask.any():
        raise ValueError("Training or Validation mask is empty.")
    best_state, best_f1, best_threshold = None, -1.0, 0.5
    started = time.perf_counter()
    for epoch in range(1, EPOCHS + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        logits = model(train_view["x"], empty_edges)
        loss = criterion(logits[train_mask], train_view["y"][train_mask])
        loss.backward()
        optimizer.step()
        if epoch % VALIDATION_INTERVAL == 0 or epoch == EPOCHS:
            model.eval()
            with torch.no_grad():
                val_logits = model(val_view["x"], empty_edges)
                val_probs = torch.softmax(val_logits[val_mask], dim=1)[:, 1].cpu().numpy()
            val_labels = val_view["y"][val_mask].cpu().numpy()
            threshold, val_f1 = find_best_threshold(val_labels, val_probs)
            if val_f1 > best_f1:
                best_f1 = float(val_f1)
                best_threshold = float(threshold)
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    elapsed = time.perf_counter() - started
    if best_state is None:
        raise RuntimeError("No graphless encoder checkpoint selected on Validation.")
    model.load_state_dict(best_state, strict=True)
    model.eval()
    metadata = {
        "artifact_version": 1,
        "experiment": "Graph contribution ablation; no-message-passing GraphSAGE encoder",
        "model_type": "sage",
        "feature_mode": "AF",
        "seed": SEED,
        "in_channels": 166,
        "hidden_channels": HIDDEN_DIM,
        "out_channels": 2,
        "dropout": DROPOUT,
        "heads": 4,
        "epochs": EPOCHS,
        "validation_interval": VALIDATION_INTERVAL,
        "best_validation_f1": best_f1,
        "encoder_validation_threshold": best_threshold,
        "threshold_grid": "0.10..0.88 step 0.02; maximize Illicit F1 on Validation",
        "preprocessing_fit_split": "Train",
        "scaler_mean": scaler.mean_.astype(float).tolist(),
        "scaler_scale": scaler.scale_.astype(float).tolist(),
        "message_passing": "disabled: edge_index is empty for every train/validation/inference prefix",
        "temporal_protocol": "Train prefix <=30; Validation prefix <=34; per-time-step Test prefix; no cross-node messages",
        "loss": "class-weighted focal loss",
        "focal_gamma": FOCAL_GAMMA,
        "class_weights": [float(v) for v in data.class_weights.detach().cpu().tolist()],
        "optimizer": "AdamW",
        "learning_rate": LEARNING_RATE,
        "weight_decay": WEIGHT_DECAY,
        "training_seconds": elapsed,
        "created_utc": datetime.now(timezone.utc).isoformat(),
    }
    return model, best_state, metadata, elapsed


def extract_no_message_embeddings(model, data, device: torch.device) -> np.ndarray:
    """Respect the split prefixes while ensuring no source node sends a message."""
    times = data.time_steps.detach().cpu().numpy()
    train = data.train_mask.detach().cpu().numpy()
    val = data.val_mask.detach().cpu().numpy()
    test = data.test_mask.detach().cpu().numpy()
    targets_by_cutoff = [(30, np.flatnonzero(train)), (34, np.flatnonzero(val))]
    targets_by_cutoff.extend((int(ts), np.flatnonzero(test & (times == ts)))
                             for ts in sorted(np.unique(times[test]).tolist()))
    empty_edges = torch.empty((2, 0), dtype=torch.long, device=device)
    output = np.zeros((data.num_nodes, HIDDEN_DIM), dtype=np.float32)
    model.eval()
    for cutoff, targets in targets_by_cutoff:
        if not len(targets):
            continue
        view = build_temporal_prefix(data, cutoff, device)
        local = view["global_to_local"][torch.as_tensor(targets, dtype=torch.long)].to(device)
        if torch.any(local < 0):
            raise RuntimeError("A target node is outside its temporal prefix.")
        with torch.no_grad():
            embedding = model.get_embeddings(view["x"], empty_edges)[local]
        output[targets] = embedding.detach().cpu().numpy()
    if not np.isfinite(output).all():
        raise ValueError("No-message embeddings contain non-finite values.")
    return output


def fit_trees(x: np.ndarray, data, seed: int):
    y = data.y.detach().cpu().numpy()
    train = data.train_mask.detach().cpu().numpy()
    pos_weight = float((y[train] == 0).sum() / max((y[train] == 1).sum(), 1))
    rf = RandomForestClassifier(
        n_estimators=TREE_ESTIMATORS, max_depth=16,
        class_weight="balanced_subsample", random_state=seed, n_jobs=-1,
    )
    xgb = XGBClassifier(
        n_estimators=TREE_ESTIMATORS, max_depth=6, learning_rate=0.08,
        subsample=0.85, colsample_bytree=0.8, scale_pos_weight=pos_weight,
        random_state=seed, n_jobs=-1, eval_metric="logloss", tree_method="hist",
    )
    started = time.perf_counter()
    rf.fit(x[train], y[train])
    xgb.fit(x[train], y[train])
    return {"rf": rf, "xgb": xgb}, time.perf_counter() - started


def val_blend(estimators: dict, val_x: np.ndarray):
    rf = positive_probability(estimators["rf"], val_x)
    xgb = positive_probability(estimators["xgb"], val_x)
    return RF_WEIGHT * rf + XGB_WEIGHT * xgb


def make_metadata(name: str, feature_dim: int, gnn_seconds, tree_seconds, encoder_metadata=None):
    return {
        "experiment": "Exploratory graph contribution ablation; post-hoc after prior Test observation",
        "configuration": name,
        "feature_mode": "AF",
        "seed": SEED,
        "input_feature_dim": int(feature_dim),
        "feature_order": "AF node features (time_step, f_0..f_164), then 96 embeddings * 0.25 when present",
        "preprocessing": "Train-only StandardScaler for GNN input; raw AF features passed to RF/XGB, matching existing hybrid training",
        "split": "Train <=30; Validation 31-34; Test >=35; Unknown excluded from labeled loss/metrics",
        "blend": {"rf_weight": RF_WEIGHT, "xgb_weight": XGB_WEIGHT},
        "tree_configuration": {
            "estimators": TREE_ESTIMATORS, "rf_max_depth": 16,
            "rf_class_weight": "balanced_subsample", "xgb_max_depth": 6,
            "xgb_learning_rate": 0.08, "xgb_subsample": 0.85,
            "xgb_colsample_bytree": 0.8, "xgb_scale_pos_weight": "Train negative/positive ratio",
        },
        "gnn_encoder": encoder_metadata,
        "training_seconds_gnn": gnn_seconds,
        "training_seconds_trees": tree_seconds,
        "test_status": "post-hoc diagnostic; not an independent model-selection estimate",
    }


def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu",
                        help="Device for GraphSAGE inference/training; trees use CPU.")
    args = parser.parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA requested but unavailable.")
    device = torch.device(args.device)
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    artifact_dir = RESULT_DIR / "artifacts"
    artifact_dir.mkdir(parents=True, exist_ok=True)

    data, _, edges = load_elliptic_data(str(ROOT / "data"), feature_mode="AF")
    x_raw = data.x.detach().cpu().numpy().copy()
    y = data.y.detach().cpu().numpy()
    train = data.train_mask.detach().cpu().numpy()
    val = data.val_mask.detach().cpu().numpy()
    test = data.test_mask.detach().cpu().numpy()
    hybrid, encoder, scaler, hybrid_config = load_and_validate(data, x_raw)
    standardized_data(data, x_raw, scaler)

    # B reuses the pre-existing trained GraphSAGE encoder and RF/XGB estimators.
    b_model = GNNModel(166, HIDDEN_DIM, 2, model_type="sage", dropout=DROPOUT).to(device)
    b_model.load_state_dict(encoder["state_dict"], strict=True)
    b_model.eval()
    with torch.no_grad():
        b_embeddings = _collect_temporal_embeddings(b_model, data, device)
    b_x = np.hstack([x_raw, b_embeddings * EMBEDDING_SCALE]).astype(np.float32, copy=False)
    if b_x.shape[1] != 262:
        raise ValueError("Existing Hybrid features do not reproduce the 262-column input.")

    # C trains a new GraphSAGE encoder with all graph edges suppressed at train,
    # validation and embedding extraction. This is intentionally a real retrain.
    print("[C] Training seed-42 no-message-passing GraphSAGE encoder for {} epochs...".format(EPOCHS), flush=True)
    c_model, c_state, c_encoder_metadata, c_gnn_seconds = train_no_message_encoder(data, scaler, device)
    c_embeddings = extract_no_message_embeddings(c_model, data, device)
    c_x = np.hstack([x_raw, c_embeddings * EMBEDDING_SCALE]).astype(np.float32, copy=False)
    if c_x.shape != b_x.shape:
        raise ValueError("No-message input dimensions do not match B.")

    # Train A and C trees with the same fixed estimators, seed and Train rows.
    # B is reused; its original training duration was not persisted.
    print("[A] Training RF and XGBoost on AF-only features...", flush=True)
    a_estimators, a_tree_seconds = fit_trees(x_raw.astype(np.float32, copy=False), data, SEED)
    print("[C] Training RF and XGBoost on AF + no-message embeddings...", flush=True)
    c_estimators, c_tree_seconds = fit_trees(c_x, data, SEED)
    b_estimators = {"rf": hybrid["rf"], "xgb": hybrid["xgb"]}
    configs = {
        "A_AF_only": (x_raw.astype(np.float32, copy=False), a_estimators, a_tree_seconds, None),
        "B_AF_plus_GraphSAGE": (b_x, b_estimators, np.nan, np.nan),
        "C_AF_plus_no_message_embeddings": (c_x, c_estimators, c_tree_seconds, c_gnn_seconds),
    }

    # First select all thresholds from Validation. Only after this loop is Test
    # accessed to calculate the requested post-hoc metrics.
    validation = {}
    for name, (matrix, estimators, tree_seconds, gnn_seconds) in configs.items():
        p_val = val_blend(estimators, matrix[val])
        threshold, val_f1 = find_best_threshold(y[val], p_val)
        val_metrics = evaluate_predictions(y[val], (p_val >= threshold).astype(np.int64), p_val)
        validation[name] = {
            "threshold": float(threshold),
            "val_f1": float(val_f1),
            "val_pr_auc": float(val_metrics["PR_AUC"]),
            "p_val": p_val,
            "tree_seconds": tree_seconds,
            "gnn_seconds": gnn_seconds,
            "estimators": estimators,
        }
    if not np.isclose(validation["B_AF_plus_GraphSAGE"]["threshold"], float(hybrid["metadata"]["threshold"]), atol=1e-9, rtol=0):
        raise RuntimeError("Recomputed B validation threshold differs from saved Hybrid metadata.")
    if not np.isclose(validation["B_AF_plus_GraphSAGE"]["val_f1"], float(hybrid["metadata"]["val_f1"]), atol=1e-6, rtol=1e-6):
        raise RuntimeError("Recomputed B Validation F1 differs from saved Hybrid metadata.")

    rows = []
    saved_metadata = {}
    for name, (matrix, _estimators, _tree_seconds, _gnn_seconds) in configs.items():
        selected = validation[name]
        p_test = val_blend(selected["estimators"], matrix[test])
        test_pred = (p_test >= selected["threshold"]).astype(np.int64)
        metrics = evaluate_predictions(y[test], test_pred, p_test)
        if name == "A_AF_only":
            feature_dim = 166
            encoder_meta = None
            model_path = artifact_dir / "seed42_af_only_estimators.joblib"
            joblib.dump({**selected["estimators"], "metadata": make_metadata(name, feature_dim,
                        selected["gnn_seconds"], selected["tree_seconds"])}, model_path)
        elif name == "B_AF_plus_GraphSAGE":
            feature_dim = 262
            encoder_meta = {"checkpoint": str(ENCODER_PATH.relative_to(ROOT)), "model_type": "sage",
                            "message_passing": "Elliptic directed edges, temporal prefixes"}
            model_path = HYBRID_PATH
        else:
            feature_dim = 262
            encoder_meta = c_encoder_metadata
            model_path = artifact_dir / "seed42_graphless_estimators.joblib"
            joblib.dump({**selected["estimators"], "metadata": make_metadata(name, feature_dim,
                        selected["gnn_seconds"], selected["tree_seconds"], encoder_meta)}, model_path)
            torch.save({"state_dict": {k: v.detach().cpu().clone() for k, v in c_state.items()},
                        "metadata": encoder_meta}, artifact_dir / "seed42_no_message_encoder.pt")
        metadata = make_metadata(name, feature_dim, selected["gnn_seconds"], selected["tree_seconds"], encoder_meta)
        saved_metadata[name] = metadata
        rows.append({
            "Configuration": name,
            "Description": {
                "A_AF_only": "166 raw AF node features; no embeddings",
                "B_AF_plus_GraphSAGE": "166 raw AF node features + 96 directed temporal GraphSAGE embeddings * 0.25; saved artifacts reused",
                "C_AF_plus_no_message_embeddings": "166 raw AF node features + 96 embeddings from newly trained GraphSAGE with empty edge_index * 0.25",
            }[name],
            "Feature_Dim": feature_dim,
            "Seed": SEED,
            "Threshold_Validation": selected["threshold"],
            "Validation_Illicit_F1": selected["val_f1"],
            "Validation_PR_AUC": selected["val_pr_auc"],
            "Test_Illicit_Precision": float(metrics["Illicit_Precision"]),
            "Test_Illicit_Recall": float(metrics["Illicit_Recall"]),
            "Test_Illicit_F1": float(metrics["Illicit_F1"]),
            "Test_PR_AUC": float(metrics["PR_AUC"]),
            "Test_TP_Illicit": int(metrics["TP_Illicit"]),
            "Test_FP_FalseAlarm": int(metrics["FP_FalseAlarm"]),
            "Test_FN_Missed": int(metrics["FN_Missed"]),
            "GNN_Training_Seconds": selected["gnn_seconds"],
            "Tree_Training_Seconds": selected["tree_seconds"],
            "Training_Configuration_JSON": json.dumps(metadata, sort_keys=True),
            "Model_Artifact": str(model_path.relative_to(ROOT)),
            "Evaluation_Note": "Exploratory post-hoc Test analysis; Test previously observed; no Test-based selection",
        })
        print("[{}] threshold={:.2f} Val F1={:.4f} Val PR-AUC={:.4f}; Test P/R/F1/PR-AUC={:.4f}/{:.4f}/{:.4f}/{:.4f}".format(
            name, selected["threshold"], selected["val_f1"], selected["val_pr_auc"],
            metrics["Illicit_Precision"], metrics["Illicit_Recall"], metrics["Illicit_F1"], metrics["PR_AUC"]), flush=True)

    pd.DataFrame(rows).to_csv(RESULT_DIR / "graph_ablation_seed42.csv", index=False)
    (artifact_dir / "graph_ablation_seed42_metadata.json").write_text(
        json.dumps(saved_metadata, indent=2, sort_keys=True), encoding="utf-8")
    report = make_report(pd.DataFrame(rows), edges.shape[0], hybrid_config, c_encoder_metadata,
                         a_tree_seconds, c_gnn_seconds, c_tree_seconds)
    (RESULT_DIR / "graph_ablation_report.md").write_text(report, encoding="utf-8")
    print("[saved] {}".format(RESULT_DIR), flush=True)


def make_report(rows: pd.DataFrame, edge_count: int, hybrid_config: dict,
                c_encoder_metadata: dict, a_tree_seconds: float,
                c_gnn_seconds: float, c_tree_seconds: float) -> str:
    r = rows.set_index("Configuration")
    def v(config, col):
        return float(r.loc[config, col])
    lines = [
        "# Graph Contribution Ablation — AF, Seed 42",
        "",
        "**Trạng thái:** phân tích bổ sung mang tính khám phá. Test đã được quan sát ở các thí nghiệm trước; không dùng Test để chọn checkpoint, threshold, cấu hình hoặc trọng số Blend. Kết luận trên Test không phải xác nhận tổng quát hóa độc lập.",
        "",
        "## Protocol và kiểm soát",
        "",
        "- Cùng split thời gian: Train ≤30, Validation 31–34, Test ≥35; Unknown không tham gia loss/metric có nhãn.",
        "- Dùng cùng seed 42, StandardScaler fit trên Train cho đầu vào GNN, class-weighted Focal Loss (γ=1.5), GraphSAGE 166→96→2, dropout 0.25, AdamW lr=0.002, weight decay=0.0001, 150 epochs; checkpoint C chọn bằng Validation F1 mỗi 10 epochs.",
        "- RF/XGBoost cùng ngân sách 200 cây và tham số như Hybrid hiện tại; Blend cố định 0.65 RF + 0.35 XGBoost. Threshold từng cấu hình chọn bằng Validation theo cùng lưới 0.10–0.88 bước 0.02.",
        "- A dùng 166 raw AF features. B tái sử dụng Hybrid AF seed 42. C huấn luyện lại GraphSAGE seed 42 với `edge_index` rỗng ở mỗi epoch và khi trích xuất embedding; không phải encoder graph đã huấn luyện rồi bỏ cạnh lúc inference.",
        "- B và C đều có 262 cột (166 raw AF + 96 embedding × 0.25), giúp đối chiếu chiều đặc trưng. C là learned node-wise representation control; khác biệt B–C kiểm tra giá trị của message passing trong giao thức này.",
        "- Train embeddings của B/C là in-sample embeddings từ encoder đã học trên Train labels, giống cách Hybrid hiện tại được huấn luyện. Không có nhãn Validation/Test đưa vào encoder hoặc embedding; Validation chỉ chọn checkpoint/threshold.",
        "- B được tái tạo và đối chiếu threshold/Validation F1 với metadata Hybrid đã lưu trước khi mở Test; scaler, seed, model type, số chiều và hệ số embedding đã được xác minh.",
        "",
        "## Kết quả seed 42",
        "",
        "| Cấu hình | Chiều | Val Illicit F1 | Val PR-AUC | Test Precision | Test Recall | Test Illicit F1 | Test PR-AUC | GNN time (s) | Tree time (s) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name in ("A_AF_only", "B_AF_plus_GraphSAGE", "C_AF_plus_no_message_embeddings"):
        row = r.loc[name]
        if pd.isna(row["GNN_Training_Seconds"]):
            gnn = "n/a (no GNN)" if name == "A_AF_only" else "n/a (artifact reused)"
        else:
            gnn = "{:.1f}".format(float(row["GNN_Training_Seconds"]))
        trees = "n/a (artifact reused)" if pd.isna(row["Tree_Training_Seconds"]) else "{:.1f}".format(float(row["Tree_Training_Seconds"]))
        lines.append("| {} | {} | {:.4f} | {:.4f} | {:.4f} | {:.4f} | {:.4f} | {:.4f} | {} | {} |".format(
            name, int(row["Feature_Dim"]), float(row["Validation_Illicit_F1"]), float(row["Validation_PR_AUC"]),
            float(row["Test_Illicit_Precision"]), float(row["Test_Illicit_Recall"]), float(row["Test_Illicit_F1"]),
            float(row["Test_PR_AUC"]), gnn, trees))
    delta_ab = v("B_AF_plus_GraphSAGE", "Test_Illicit_F1") - v("A_AF_only", "Test_Illicit_F1")
    delta_bc = v("B_AF_plus_GraphSAGE", "Test_Illicit_F1") - v("C_AF_plus_no_message_embeddings", "Test_Illicit_F1")
    lines += ["", "## Diễn giải", "",
              "- B − A (thay đổi gồm cả thêm embedding và tăng số cột từ 166 lên 262): Test F1 thay đổi {:+.4f}. Đây là tổng tác động của biểu diễn + tăng chiều, chưa tách riêng tác động message passing.".format(delta_ab),
              "- B − C (cùng 262 chiều, C được huấn luyện không cạnh): Test F1 thay đổi {:+.4f}. Đây là đối chiếu trực tiếp hơn về message passing, nhưng chỉ có một seed và Test đã được quan sát; không đủ để khẳng định lợi ích tổng quát.".format(delta_bc),
              "- C − A kiểm tra learned node-wise embedding không dùng cạnh so với raw AF; chênh lệch này không phải đóng góp của graph.",
              "- Training time B không có trong metadata của artifact cũ nên ghi n/a; A/C được đo trong lần chạy này. Các thời gian phụ thuộc CPU và môi trường.",
              "",
              "## Artifact và khả năng tái lập",
              "",
              "- Estimator artifact và metadata riêng được lưu trong `artifacts/`; C encoder checkpoint được lưu riêng.",
              "- Tham số gốc, số cạnh Elliptic ({:,}), feature mode AF, scaler Train-only và protocol temporal được giữ nguyên.".format(edge_count),
              "- Chạy lại bằng `python analyze_graph_ablation.py --device cpu`.",
              "- Muốn xác nhận cải thiện tổng quát hóa cần protocol độc lập được định trước, chẳng hạn holdout thời gian mới chưa từng dùng để chọn mô hình, hoặc đánh giá lặp qua seeds trên protocol cố định.",
              ""]
    return "\n".join(lines)


if __name__ == "__main__":
    main()
