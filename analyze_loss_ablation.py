"""Seed-42 GraphSAGE AF loss ablation: saved weighted focal vs weighted CE."""
from __future__ import annotations

import argparse
import json
import math
import random
import time
from datetime import datetime, timezone
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import average_precision_score

from data_loader import load_elliptic_data
from evaluate import evaluate_predictions, find_best_threshold
from models import FocalLoss, GNNModel
from run_gnn import (
    DROPOUT, FOCAL_GAMMA, HIDDEN_DIM, LEARNING_RATE, VALIDATION_INTERVAL,
    WEIGHT_DECAY, _collect_test_predictions, build_temporal_prefix, get_pyg_data,
)


ROOT = Path(__file__).resolve().parent
CHECKPOINT_DIR = ROOT / "checkpoints" / "week4_temporal_v2"
V2_RESULTS = ROOT / "results" / "week4_temporal_v2" / "week4_gnn_v2_all_seeds.csv"
FOCAL_PATH = CHECKPOINT_DIR / "AF_sage_seed42.pt"
OUTPUT_DIR = ROOT / "results" / "week4_temporal_v2" / "loss_ablation"
SEED = 42
EPOCHS = 150


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def build_model(data, metadata, device):
    model = GNNModel(
        in_channels=int(metadata["in_channels"]),
        hidden_channels=int(metadata["hidden_channels"]),
        out_channels=int(metadata["out_channels"]),
        model_type=metadata["model_type"],
        dropout=float(metadata["dropout"]),
        heads=int(metadata.get("heads", 4)),
    ).to(device)
    return model


def validation_probabilities(model, data, device):
    view = build_temporal_prefix(data, 34, device)
    val_mask = view["val_mask"]
    with torch.no_grad():
        logits = model(view["x"], view["edge_index"])
        probs = torch.softmax(logits[val_mask], dim=1)[:, 1].detach().cpu().numpy()
    labels = view["y"][val_mask].detach().cpu().numpy()
    if not np.isfinite(probs).all():
        raise ValueError("Validation probabilities contain non-finite values.")
    return labels, probs


def validate_focal_artifact(data, scaler, device):
    if not FOCAL_PATH.is_file() or not V2_RESULTS.is_file():
        raise FileNotFoundError("Saved seed-42 GraphSAGE checkpoint or v2 results CSV is missing.")
    checkpoint = torch.load(str(FOCAL_PATH), map_location="cpu", weights_only=False)
    if not isinstance(checkpoint, dict) or not {"state_dict", "metadata"}.issubset(checkpoint):
        raise ValueError("Focal checkpoint has an unsupported structure.")
    metadata = checkpoint["metadata"]
    expected = {"model_type": "sage", "feature_mode": "AF", "seed": SEED,
                "in_channels": 166, "hidden_channels": 96, "out_channels": 2,
                "checkpoint_selection_metric": "validation_f1", "temporal_safe": True,
                "preprocessing_fit_split": "Train"}
    for key, value in expected.items():
        if metadata.get(key) != value:
            raise ValueError("Focal checkpoint metadata {}={!r}; expected {!r}.".format(
                key, metadata.get(key), value))
    if not np.allclose(scaler.mean_, np.asarray(metadata.get("scaler_mean", [])), rtol=1e-7, atol=1e-8):
        raise ValueError("Focal checkpoint scaler mean differs from current Train-only preprocessing.")
    if not np.allclose(scaler.scale_, np.asarray(metadata.get("scaler_scale", [])), rtol=1e-7, atol=1e-8):
        raise ValueError("Focal checkpoint scaler scale differs from current Train-only preprocessing.")
    weights = np.asarray(data.class_weights.detach().cpu(), dtype=np.float64)
    if not np.allclose(weights, np.asarray(metadata.get("class_weights", [])), rtol=1e-6, atol=1e-7):
        raise ValueError("Focal checkpoint class weights do not match current Train split.")
    if metadata.get("configuration", {}).get("loss") != "class-weighted focal loss":
        raise ValueError("Checkpoint metadata does not confirm class-weighted Focal Loss.")

    model = build_model(data, metadata, device)
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    model.eval()
    y_val, val_probs = validation_probabilities(model, data, device)
    threshold, val_f1 = find_best_threshold(y_val, val_probs)
    val_pr_auc = float(average_precision_score(y_val, val_probs))
    if not math.isclose(threshold, float(metadata["threshold"]), rel_tol=0, abs_tol=1e-9):
        raise RuntimeError("Focal Validation threshold does not reproduce checkpoint metadata.")
    if not math.isclose(val_f1, float(metadata["val_f1"]), rel_tol=1e-6, abs_tol=1e-6):
        raise RuntimeError("Focal Validation F1 does not reproduce checkpoint metadata.")

    results = pd.read_csv(V2_RESULTS)
    matching = results[(results["Model"] == "GraphSAGE") & (results["Feature_Mode"] == "AF")
                       & (results["Seed"].astype(int) == SEED)]
    if len(matching) != 1:
        raise ValueError("Expected one GraphSAGE AF seed-42 result in v2 CSV.")
    ref = matching.iloc[0]
    comparisons = {
        "threshold": (threshold, float(ref["Threshold"])),
        "Validation_F1": (val_f1, float(ref["Val_F1"])),
    }
    mismatches = {key: pair for key, pair in comparisons.items()
                  if not math.isclose(pair[0], pair[1], rel_tol=1e-6, abs_tol=1e-6)}
    if mismatches:
        raise RuntimeError("Focal artifact does not reproduce v2 CSV within 1e-6: {}".format(mismatches))
    return model, metadata, {
        "threshold": float(threshold),
        "val_f1": float(val_f1),
        "val_pr_auc": val_pr_auc,
        # Reuse the existing v2 row. This avoids opening Test before the new
        # Cross-Entropy model and its Validation threshold are fixed.
        "test_metrics": {
            "Illicit_Precision": float(ref["Illicit_Precision"]),
            "Illicit_Recall": float(ref["Illicit_Recall"]),
            "Illicit_F1": float(ref["Illicit_F1"]),
            "PR_AUC": float(ref["PR_AUC"]),
        },
        "epoch": None,
        "training_seconds": None,
        "checkpoint": str(FOCAL_PATH.relative_to(ROOT)),
    }


def train_weighted_ce(data, scaler, device):
    set_seed(SEED)
    train_view = build_temporal_prefix(data, 30, device)
    val_view = build_temporal_prefix(data, 34, device)
    train_mask, val_mask = train_view["train_mask"], val_view["val_mask"]
    if not train_mask.any() or not val_mask.any():
        raise ValueError("Chronological Train/Validation split is empty.")
    model = GNNModel(166, HIDDEN_DIM, 2, model_type="sage", dropout=DROPOUT).to(device)
    class_weights = data.class_weights.detach().to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    best_f1, best_threshold, best_epoch, best_state = -1.0, 0.5, None, None
    history = []
    started = time.perf_counter()
    for epoch in range(1, EPOCHS + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        logits = model(train_view["x"], train_view["edge_index"])
        loss = criterion(logits[train_mask], train_view["y"][train_mask])
        train_loss = float(loss.detach().cpu())
        loss.backward()
        optimizer.step()

        record = {
            "Loss_Function": "Class-weighted Cross-Entropy",
            "Seed": SEED,
            "Epoch": epoch,
            "Train_Weighted_Loss": train_loss,
            "Validation_Evaluated": True,
            "Checkpoint_Candidate": bool(epoch % VALIDATION_INTERVAL == 0 or epoch == EPOCHS),
            "Validation_F1": np.nan,
            "Validation_PR_AUC": np.nan,
            "Validation_Threshold": np.nan,
        }
        model.eval()
        with torch.no_grad():
            val_logits = model(val_view["x"], val_view["edge_index"])
            val_probs = torch.softmax(val_logits[val_mask], dim=1)[:, 1].cpu().numpy()
        y_val = val_view["y"][val_mask].detach().cpu().numpy()
        threshold, val_f1 = find_best_threshold(y_val, val_probs)
        val_pr_auc = float(average_precision_score(y_val, val_probs))
        record.update({
            "Validation_F1": float(val_f1),
            "Validation_PR_AUC": val_pr_auc,
            "Validation_Threshold": float(threshold),
        })
        if record["Checkpoint_Candidate"] and val_f1 > best_f1:
            best_f1 = float(val_f1)
            best_threshold = float(threshold)
            best_epoch = epoch
            best_state = {key: tensor.detach().cpu().clone()
                          for key, tensor in model.state_dict().items()}
        history.append(record)

    training_seconds = time.perf_counter() - started
    if best_state is None:
        raise RuntimeError("Validation did not select a Cross-Entropy checkpoint.")
    model.load_state_dict(best_state, strict=True)
    model.eval()
    metadata = {
        "artifact_version": 1,
        "experiment": "Week 4 seed-42 loss ablation; exploratory post-hoc Test analysis",
        "model_type": "sage",
        "feature_mode": "AF",
        "seed": SEED,
        "in_channels": 166,
        "hidden_channels": HIDDEN_DIM,
        "out_channels": 2,
        "dropout": DROPOUT,
        "heads": 4,
        "loss": "class-weighted Cross-Entropy",
        "class_weights": [float(v) for v in class_weights.detach().cpu().tolist()],
        "optimizer": "AdamW",
        "learning_rate": LEARNING_RATE,
        "weight_decay": WEIGHT_DECAY,
        "max_epochs": EPOCHS,
        "validation_interval": VALIDATION_INTERVAL,
        "validation_history_interval": 1,
        "checkpoint_candidate_interval": VALIDATION_INTERVAL,
        "checkpoint_selection_metric": "validation_illicit_f1",
        "best_epoch": int(best_epoch),
        "best_validation_f1": float(best_f1),
        "threshold": float(best_threshold),
        "threshold_source": "Validation steps 31-34; existing threshold grid, maximize Illicit F1",
        "preprocessing_fit_split": "Train",
        "scaler_mean": scaler.mean_.astype(float).tolist(),
        "scaler_scale": scaler.scale_.astype(float).tolist(),
        "temporal_protocol": "Train prefix <=30; Validation prefix <=34; each Test timestep scored from its own prefix",
        "unknown_nodes": "excluded from loss/metrics; unlabeled nodes remain in temporal prefix for message passing",
        "training_seconds": training_seconds,
        "history_csv": "loss_ablation_training_history.csv",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "test_used_for_selection": False,
        "determinism_note": "PyTorch Geometric CUDA scatter may be nondeterministic; same-seed GPU runs can vary slightly.",
    }
    return model, best_state, metadata, history, training_seconds


def make_result_row(loss_name, details, metadata, device_name):
    test = details["test_metrics"]
    return {
        "Loss_Function": loss_name,
        "Model": "GraphSAGE",
        "Feature_Mode": "AF",
        "Seed": SEED,
        "Threshold_Validation": details["threshold"],
        "Validation_Illicit_F1": details["val_f1"],
        "Validation_PR_AUC": details["val_pr_auc"],
        "Test_Illicit_Precision": float(test["Illicit_Precision"]),
        "Test_Illicit_Recall": float(test["Illicit_Recall"]),
        "Test_Illicit_F1": float(test["Illicit_F1"]),
        "Test_PR_AUC": float(test["PR_AUC"]),
        "Best_Epoch": details["epoch"],
        "Training_Time_Seconds": details["training_seconds"],
        "Training_Device": device_name if details["epoch"] is not None else "historical artifact; original device/time not saved",
        "Checkpoint": details["checkpoint"],
        "Metadata_JSON": json.dumps(metadata, sort_keys=True),
        "Evaluation_Note": "Exploratory post-hoc; Test previously observed; no Test-based selection",
    }


def write_plot(history_df: pd.DataFrame, focal_val_f1: float, best_epoch: int):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    epochs = history_df["Epoch"].to_numpy()
    axes[0].plot(epochs, history_df["Train_Weighted_Loss"], color="#22D3EE", linewidth=2)
    axes[0].set_title("Weighted Cross-Entropy · Train Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].grid(alpha=0.22)

    val_rows = history_df[history_df["Validation_Evaluated"]]
    axes[1].plot(val_rows["Epoch"], val_rows["Validation_F1"], marker="o",
                 color="#8B5CF6", linewidth=2, label="Cross-Entropy · Validation F1")
    axes[1].axhline(focal_val_f1, color="#22C55E", linestyle="--", linewidth=1.8,
                    label="Focal checkpoint Validation F1 (history unavailable)")
    axes[1].axvline(best_epoch, color="#F59E0B", linestyle=":", linewidth=1.4,
                    label="Selected CE epoch {}".format(best_epoch))
    axes[1].set_title("Validation checkpoint selection")
    axes[1].set_xlabel("Epoch (validation each epoch; checkpoint candidate every 10)")
    axes[1].set_ylabel("Illicit F1")
    axes[1].set_ylim(0, 1)
    axes[1].grid(alpha=0.22)
    axes[1].legend(fontsize=8)
    fig.suptitle("GraphSAGE AF · Seed 42 · Learning curves", fontsize=13)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "loss_ablation_learning_curves.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def write_report(results: pd.DataFrame, history_df: pd.DataFrame, focal_meta: dict,
                 ce_meta: dict, reference_csv: str, device_name: str):
    r = results.set_index("Loss_Function")
    focal = r.loc["Class-weighted Focal Loss"]
    ce = r.loc["Class-weighted Cross-Entropy"]
    lines = [
        "# Loss Function Ablation — GraphSAGE AF, Seed 42",
        "",
        "**Protocol:** exploratory add-on; the chronological Test split was already observed in prior work. No Test labels were used to choose checkpoints or thresholds. Only seed 42 was run.",
        "",
        "## Metrics",
        "",
        "| Loss | Val F1 | Val PR-AUC | Test Precision | Test Recall | Test F1 | Test PR-AUC | Best epoch | Training time (s) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name in ("Class-weighted Focal Loss", "Class-weighted Cross-Entropy"):
        row = r.loc[name]
        epoch = "not recorded" if pd.isna(row["Best_Epoch"]) else str(int(row["Best_Epoch"]))
        duration = "not recorded" if pd.isna(row["Training_Time_Seconds"]) else "{:.1f}".format(float(row["Training_Time_Seconds"]))
        lines.append("| {} | {:.4f} | {:.4f} | {:.4f} | {:.4f} | {:.4f} | {:.4f} | {} | {} |".format(
            name, row["Validation_Illicit_F1"], row["Validation_PR_AUC"], row["Test_Illicit_Precision"],
            row["Test_Illicit_Recall"], row["Test_Illicit_F1"], row["Test_PR_AUC"], epoch, duration))
    deltas = {
        "Validation F1": float(ce["Validation_Illicit_F1"] - focal["Validation_Illicit_F1"]),
        "Validation PR-AUC": float(ce["Validation_PR_AUC"] - focal["Validation_PR_AUC"]),
        "Test Precision": float(ce["Test_Illicit_Precision"] - focal["Test_Illicit_Precision"]),
        "Test Recall": float(ce["Test_Illicit_Recall"] - focal["Test_Illicit_Recall"]),
        "Test F1": float(ce["Test_Illicit_F1"] - focal["Test_Illicit_F1"]),
        "Test PR-AUC": float(ce["Test_PR_AUC"] - focal["Test_PR_AUC"]),
    }
    lines += ["", "## Kết luận cho seed 42", "",
              "Weighted Cross-Entropy {} F1 Test so với Focal Loss (Δ = {:+.4f}); Precision Δ={:+.4f}, Recall Δ={:+.4f}, PR-AUC Δ={:+.4f}. Kết luận này chỉ mô tả lần chạy seed 42, không chứng minh ưu thế tổng quát.".format(
                  "cải thiện" if deltas["Test F1"] > 0 else ("giảm" if deltas["Test F1"] < 0 else "không đổi"),
                  deltas["Test F1"], deltas["Test Precision"], deltas["Test Recall"], deltas["Test PR-AUC"]),
              "Validation F1 Δ={:+.4f}; Validation PR-AUC Δ={:+.4f}. Cấu hình/checkpoint được chọn bằng Validation F1; threshold cũng chỉ được chọn trên Validation.".format(
                  deltas["Validation F1"], deltas["Validation PR-AUC"]),
              "",
              "## Quy trình và giới hạn lịch sử",
              "",
              "- Cùng seed 42, split thời gian, GraphSAGE AF (166 input, 96 hidden), dropout 0.25, AdamW lr=0.002, weight decay=0.0001, 150 epoch tối đa, validation mỗi 10 epoch, scaler fit trên Train và class weights Train-only.",
              "- A dùng weighted Focal Loss (γ=1.5); B thay riêng loss bằng `CrossEntropyLoss(weight=class_weights)`. Không thay kiến trúc, dữ liệu hay ngưỡng chọn.",
              "- Checkpoint Focal có metadata hợp lệ; threshold và Validation F1 tái tạo khớp CSV v2 (sai số không quá 1e-6). Chỉ số Test Focal được dùng lại từ CSV v2. Metadata không lưu best epoch, thời gian huấn luyện hoặc learning history; không thể khôi phục các đại lượng này từ state_dict.",
              "- `loss_ablation_training_history.csv` ghi Train loss và Validation F1 thực tế mỗi epoch cho Cross-Entropy. Checkpoint chỉ được xét mỗi 10 epoch và epoch cuối, khớp cadence chọn checkpoint gốc. Không tạo lịch sử Focal giả.",
              "- Biểu đồ hiển thị loss/F1 theo epoch của Cross-Entropy và đường ngang là Validation F1 duy nhất từ checkpoint Focal, không phải đường learning curve của Focal.",
              "- CUDA scatter của PyTorch Geometric có thể không xác định tuyệt đối. Hai lần chạy cùng seed 42 trong quá trình ghi history dao động Test F1 từ 0.5393 (threshold 0.48) tới 0.5422 (threshold 0.52); báo cáo/checkpoint ở đây dùng lần cuối, tương ứng history đầy đủ từng epoch. Đây là dao động của cùng seed, không phải thêm seed.",
              "- Đánh giá Test là post-hoc vì split này đã được quan sát. Cần seed lặp và/hoặc holdout thời gian độc lập được xác định trước để xác nhận kết luận.",
              "",
              "## Artifact",
              "",
              "- Checkpoint Focal tái sử dụng: `checkpoints/week4_temporal_v2/AF_sage_seed42.pt`.",
              "- Checkpoint weighted Cross-Entropy và metadata nằm cùng thư mục kết quả.",
              "- Thiết bị Cross-Entropy: {}. Nguồn CSV đối chiếu Focal: `{}`.".format(device_name, reference_csv),
              ""]
    (OUTPUT_DIR / "loss_ablation_report.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA requested but unavailable.")
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available()
                          else ("cpu" if args.device == "auto" else args.device))
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    data, x_raw, scaler = get_pyg_data(str(ROOT / "data"), feature_mode="AF")
    focal_model, focal_metadata, focal = validate_focal_artifact(data, scaler, device)
    print("[validated] Existing Focal checkpoint seed 42 matches v2 result; threshold {:.2f}, Val F1 {:.6f}.".format(
        focal["threshold"], focal["val_f1"]), flush=True)

    print("[train] Weighted Cross-Entropy GraphSAGE AF seed 42, max {} epochs on {}...".format(EPOCHS, device), flush=True)
    ce_model, ce_state, ce_metadata, history, ce_seconds = train_weighted_ce(data, scaler, device)
    ce_history = pd.DataFrame(history)
    ce_history.to_csv(OUTPUT_DIR / "loss_ablation_training_history.csv", index=False)
    y_val, ce_val_probs = validation_probabilities(ce_model, data, device)
    threshold, val_f1 = find_best_threshold(y_val, ce_val_probs)
    val_pr_auc = float(average_precision_score(y_val, ce_val_probs))
    if not np.isclose(threshold, ce_metadata["threshold"], atol=1e-9, rtol=0):
        raise RuntimeError("Reloaded best CE checkpoint threshold does not match selected metadata.")
    if not np.isclose(val_f1, ce_metadata["best_validation_f1"], atol=1e-6, rtol=1e-6):
        raise RuntimeError("Reloaded best CE checkpoint Validation F1 does not match metadata.")

    test_y, test_pred, test_probs = _collect_test_predictions(ce_model, data, threshold, device)
    ce_test_metrics = evaluate_predictions(test_y, test_pred, test_probs)
    ce_details = {
        "threshold": float(threshold), "val_f1": float(val_f1), "val_pr_auc": val_pr_auc,
        "test_metrics": ce_test_metrics, "epoch": int(ce_metadata["best_epoch"]),
        "training_seconds": float(ce_seconds),
        "checkpoint": "loss_ablation_seed42_weighted_ce.pt",
    }
    focal_model_row = make_result_row("Class-weighted Focal Loss", focal, focal_metadata, str(device))
    ce_row = make_result_row("Class-weighted Cross-Entropy", ce_details, ce_metadata, str(device))
    results = pd.DataFrame([focal_model_row, ce_row])

    checkpoint_payload = {
        "state_dict": {key: tensor.detach().cpu().clone() for key, tensor in ce_state.items()},
        "metadata": ce_metadata,
    }
    torch.save(checkpoint_payload, OUTPUT_DIR / ce_details["checkpoint"])
    (OUTPUT_DIR / "loss_ablation_seed42_metadata.json").write_text(
        json.dumps({"focal_reused": focal_metadata, "weighted_cross_entropy": ce_metadata},
                   indent=2, sort_keys=True), encoding="utf-8")
    results.to_csv(OUTPUT_DIR / "loss_ablation_seed42.csv", index=False)
    write_plot(ce_history, focal["val_f1"], ce_details["epoch"])
    write_report(results, ce_history, focal_metadata, ce_metadata,
                 str(V2_RESULTS.relative_to(ROOT)), str(device))
    print("[Focal] Val F1={:.4f} Val PR-AUC={:.4f} Test P/R/F1/PR-AUC={:.4f}/{:.4f}/{:.4f}/{:.4f}".format(
        focal["val_f1"], focal["val_pr_auc"], focal["test_metrics"]["Illicit_Precision"],
        focal["test_metrics"]["Illicit_Recall"], focal["test_metrics"]["Illicit_F1"],
        focal["test_metrics"]["PR_AUC"]), flush=True)
    print("[Weighted CE] best epoch={} threshold={:.2f} Val F1={:.4f} Val PR-AUC={:.4f} "
          "Test P/R/F1/PR-AUC={:.4f}/{:.4f}/{:.4f}/{:.4f} training={:.1f}s".format(
              ce_details["epoch"], ce_details["threshold"], ce_details["val_f1"], ce_details["val_pr_auc"],
              ce_test_metrics["Illicit_Precision"], ce_test_metrics["Illicit_Recall"],
              ce_test_metrics["Illicit_F1"], ce_test_metrics["PR_AUC"], ce_seconds), flush=True)
    print("[saved] {}".format(OUTPUT_DIR), flush=True)


if __name__ == "__main__":
    main()
