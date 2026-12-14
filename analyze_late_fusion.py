"""Seed-42 RF/GNN late-fusion experiment with alpha/threshold selection on Validation only."""
from __future__ import annotations

import argparse
import json
import math
import random
import time
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score
from sklearn.preprocessing import StandardScaler

from data_loader import load_elliptic_data
from evaluate import evaluate_predictions, find_best_threshold
from models import GNNModel
from run_gnn import build_temporal_prefix


ROOT = Path(__file__).resolve().parent
CHECKPOINT_DIR = ROOT / "checkpoints" / "week4_temporal_v2"
RESULTS_V2 = ROOT / "results" / "week4_temporal_v2" / "week4_gnn_v2_all_seeds.csv"
RESULTS_W3 = ROOT / "results" / "week3_baselines_comparison.csv"
OUTPUT_DIR = ROOT / "results" / "week4_temporal_v2" / "late_fusion"
SEED = 42
ALPHAS = (0.0, 0.05, 0.10, 0.15, 0.20, 0.30, 0.40, 0.50, 0.75, 1.0)
RF_CONFIG = {
    "n_estimators": 200,
    "max_depth": 16,
    "class_weight": "balanced_subsample",
    "random_state": SEED,
    "n_jobs": -1,
}
VARIANTS = ("RF-only", "GraphSAGE-only", "GAT-only", "RF + GraphSAGE late fusion", "RF + GAT late fusion")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def validate_gnn_artifact(path: Path, expected_type: str, scaler: StandardScaler):
    if not path.is_file():
        raise FileNotFoundError("Required GNN checkpoint missing: {}".format(path))
    checkpoint = torch.load(str(path), map_location="cpu", weights_only=False)
    if not isinstance(checkpoint, dict) or not {"state_dict", "metadata"}.issubset(checkpoint):
        raise ValueError("Unsupported checkpoint structure: {}".format(path.name))
    metadata = checkpoint["metadata"]
    required = {
        "model_type": expected_type,
        "feature_mode": "AF",
        "seed": SEED,
        "in_channels": 166,
        "hidden_channels": 96,
        "out_channels": 2,
        "checkpoint_selection_metric": "validation_f1",
        "temporal_safe": True,
        "preprocessing_fit_split": "Train",
    }
    for key, expected in required.items():
        if metadata.get(key) != expected:
            raise ValueError("{} metadata {}={!r}; expected {!r}.".format(
                path.name, key, metadata.get(key), expected))
    if metadata.get("threshold_source") != "Validation steps 31-34; threshold selected by Illicit F1":
        raise ValueError("{} lacks expected Validation-only threshold metadata.".format(path.name))
    if len(metadata.get("scaler_mean", [])) != 166 or len(metadata.get("scaler_scale", [])) != 166:
        raise ValueError("{} has incomplete scaler metadata.".format(path.name))
    if not np.allclose(scaler.mean_, np.asarray(metadata["scaler_mean"]), rtol=1e-7, atol=1e-8):
        raise ValueError("{} scaler mean differs from current Train-only AF preprocessing.".format(path.name))
    if not np.allclose(scaler.scale_, np.asarray(metadata["scaler_scale"]), rtol=1e-7, atol=1e-8):
        raise ValueError("{} scaler scale differs from current Train-only AF preprocessing.".format(path.name))
    model = GNNModel(
        in_channels=int(metadata["in_channels"]),
        hidden_channels=int(metadata["hidden_channels"]),
        out_channels=int(metadata["out_channels"]),
        model_type=metadata["model_type"],
        dropout=float(metadata["dropout"]),
        heads=int(metadata.get("heads", 4)),
    )
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    model.eval()
    return model, checkpoint, metadata


def infer_validation(model, data, device):
    view = build_temporal_prefix(data, 34, device)
    mask = view["val_mask"]
    with torch.no_grad():
        logits = model(view["x"], view["edge_index"])
        probs = torch.softmax(logits[mask], dim=1)[:, 1].cpu().numpy()
    labels = view["y"][mask].cpu().numpy()
    if not np.isfinite(probs).all():
        raise ValueError("Validation probabilities are not finite.")
    return labels, np.asarray(probs, dtype=np.float64)


def infer_test(model, data, device):
    times = data.time_steps.detach().cpu().numpy()
    test_mask = data.test_mask.detach().cpu().numpy()
    indices = np.flatnonzero(test_mask)
    probabilities = np.full(data.num_nodes, np.nan, dtype=np.float32)
    model.eval()
    for step in sorted(np.unique(times[test_mask]).tolist()):
        view = build_temporal_prefix(data, int(step), device)
        targets = np.flatnonzero(test_mask & (times == step))
        local = view["global_to_local"][torch.as_tensor(targets, dtype=torch.long)].to(device)
        with torch.no_grad():
            logits = model(view["x"], view["edge_index"])
            probs = torch.softmax(logits[local], dim=1)[:, 1]
        probabilities[targets] = probs.detach().cpu().numpy()
    result = probabilities[indices].astype(np.float64)
    if not np.isfinite(result).all():
        raise ValueError("Some Test nodes were not scored by their temporal prefix.")
    return data.y.detach().cpu().numpy()[indices], result


def select_validation_threshold(y, probs):
    threshold, f1 = find_best_threshold(y, probs)
    metrics = evaluate_predictions(y, (probs >= threshold).astype(np.int64), probs)
    return float(threshold), float(f1), metrics


def check_gnn_reference(model_name: str, metadata: dict, y_val, probs, v2: pd.DataFrame):
    threshold, val_f1, _ = select_validation_threshold(y_val, probs)
    ref = v2[(v2["Model"] == model_name) & (v2["Feature_Mode"] == "AF")
             & (v2["Seed"].astype(int) == SEED)]
    if len(ref) != 1:
        raise ValueError("Expected a single {} AF seed-42 v2 CSV row.".format(model_name))
    row = ref.iloc[0]
    expected = {"checkpoint threshold": (float(metadata["threshold"]), threshold),
                "metadata Validation F1": (float(metadata["val_f1"]), val_f1),
                "CSV threshold": (float(row["Threshold"]), threshold),
                "CSV Validation F1": (float(row["Val_F1"]), val_f1)}
    mismatch = {k: x for k, x in expected.items()
                if not math.isclose(x[0], x[1], rel_tol=1e-6, abs_tol=1e-6)}
    if mismatch:
        raise RuntimeError("{} checkpoint does not reproduce Validation: {}".format(model_name, mismatch))
    return threshold, val_f1


def build_validation_grid(y_val, rf_probs, gnn_probs, gnn_name: str):
    rows = []
    for alpha in ALPHAS:
        fused = (1.0 - alpha) * rf_probs + alpha * gnn_probs
        threshold, val_f1, metrics = select_validation_threshold(y_val, fused)
        rows.append({
            "GNN": gnn_name,
            "Alpha": alpha,
            "Threshold_Validation": threshold,
            "Validation_Illicit_Precision": float(metrics["Illicit_Precision"]),
            "Validation_Illicit_Recall": float(metrics["Illicit_Recall"]),
            "Validation_Illicit_F1": val_f1,
            "Validation_PR_AUC": float(metrics["PR_AUC"]),
            "Validation_TP_Illicit": int(metrics["TP_Illicit"]),
            "Validation_FP_FalseAlarm": int(metrics["FP_FalseAlarm"]),
            "Validation_FN_Missed": int(metrics["FN_Missed"]),
        })
    frame = pd.DataFrame(rows)
    # Required tie-break: max F1, then max PR-AUC, then smallest alpha.
    winner = frame.sort_values(
        ["Validation_Illicit_F1", "Validation_PR_AUC", "Alpha"],
        ascending=[False, False, True], kind="mergesort",
    ).iloc[0]
    return frame, winner.to_dict()


def test_row(name, alpha, threshold, y_test, probs, val_f1, val_pr_auc, extras=None):
    metrics = evaluate_predictions(y_test, (probs >= threshold).astype(np.int64), probs)
    result = {
        "Variant": name,
        "Seed": SEED,
        "Alpha": alpha,
        "Threshold_Validation": threshold,
        "Validation_Illicit_F1": val_f1,
        "Validation_PR_AUC": val_pr_auc,
        "Test_Illicit_Precision": float(metrics["Illicit_Precision"]),
        "Test_Illicit_Recall": float(metrics["Illicit_Recall"]),
        "Test_Illicit_F1": float(metrics["Illicit_F1"]),
        "Test_PR_AUC": float(metrics["PR_AUC"]),
        "Test_TP_Illicit": int(metrics["TP_Illicit"]),
        "Test_FP_FalseAlarm": int(metrics["FP_FalseAlarm"]),
        "Test_FN_Missed": int(metrics["FN_Missed"]),
        "Status": "Exploratory/post-hoc; Test previously observed; no Test-based selection",
    }
    if extras:
        result.update(extras)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA requested but unavailable.")
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available()
                          else ("cpu" if args.device == "auto" else args.device))
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    set_seed(SEED)

    # Single source of truth for node ordering, labels, splits, and AF columns.
    data, _, _ = load_elliptic_data(str(ROOT / "data"), feature_mode="AF")
    x = data.x.detach().cpu().numpy().copy()
    y = data.y.detach().cpu().numpy()
    train = data.train_mask.detach().cpu().numpy()
    val = data.val_mask.detach().cpu().numpy()
    test = data.test_mask.detach().cpu().numpy()
    scaler = StandardScaler().fit(x[train])
    x_scaled = scaler.transform(x).astype(np.float32)
    data.x = torch.from_numpy(x_scaled)
    if x.shape[1] != 166 or not (train.sum() and val.sum() and test.sum()):
        raise ValueError("Unexpected AF dimensions or empty chronological split.")

    # RF AF artifact was not saved in Week 3. Refit the original documented
    # RF configuration on Train AF with the original Train-fitted scaler.
    rf = RandomForestClassifier(**RF_CONFIG)
    start = time.perf_counter()
    rf.fit(x_scaled[train], y[train])
    rf_seconds = time.perf_counter() - start
    rf_val = np.asarray(rf.predict_proba(x_scaled[val])[:, list(rf.classes_).index(1)], dtype=np.float64)
    if not np.isfinite(rf_val).all():
        raise ValueError("RF Validation probabilities are invalid.")
    rf_threshold, rf_val_f1, rf_val_metrics = select_validation_threshold(y[val], rf_val)
    rf_val_pr = float(average_precision_score(y[val], rf_val))
    rf_metadata = {
        "experiment": "Late fusion seed-42; reconstructed Week-3 RF AF because no estimator artifact exists",
        "model": "RandomForestClassifier",
        "feature_mode": "AF",
        "feature_dim": 166,
        "seed": SEED,
        "split": "Train <=30; Validation 31-34; Test >=35",
        "preprocessing": "StandardScaler fit on labeled Train nodes only, same as run_baselines.py",
        "rf_params": RF_CONFIG,
        "training_seconds": rf_seconds,
        "threshold_source": "Validation steps 31-34 using project threshold grid",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "reproduction_note": "The original AF RF model was not saved; this is a fresh reconstruction from documented code/config and may differ slightly by library/runtime version.",
    }
    rf_artifact_path = OUTPUT_DIR / "rf_af_seed42_reconstructed.joblib"
    joblib.dump({"model": rf, "scaler_mean": scaler.mean_, "scaler_scale": scaler.scale_,
                 "metadata": rf_metadata}, rf_artifact_path)

    v2 = pd.read_csv(RESULTS_V2)
    w3 = pd.read_csv(RESULTS_W3)
    rf_ref = w3[(w3["Model"] == "Random Forest") & (w3["Features"] == "AF")]
    if len(rf_ref) != 1:
        raise ValueError("Week-3 RF AF reference row missing or ambiguous.")
    rf_ref_row = rf_ref.iloc[0]

    # Load only the exact AF seed-42 GNN checkpoints and require strict metadata/scaler match.
    models = {}
    artifacts = {}
    val_probabilities = {"RF": rf_val}
    gnn_meta = {}
    for gnn, model_label in (("GraphSAGE", "GraphSAGE"), ("GAT", "GAT")):
        checkpoint_path = CHECKPOINT_DIR / "AF_{}_seed42.pt".format("sage" if gnn == "GraphSAGE" else "gat")
        model, checkpoint, metadata = validate_gnn_artifact(
            checkpoint_path, "sage" if gnn == "GraphSAGE" else "gat", scaler)
        model = model.to(device).eval()
        y_val, probs = infer_validation(model, data, device)
        if not np.array_equal(y_val, y[val]):
            raise RuntimeError("{} validation node ordering differs from dataset masks.".format(gnn))
        check_gnn_reference(model_label, metadata, y_val, probs, v2)
        models[gnn] = model
        artifacts[gnn] = str(checkpoint_path.relative_to(ROOT))
        gnn_meta[gnn] = metadata
        val_probabilities[gnn] = probs

    # Baseline reproducibility against Week-3 rounded CSV (not used for selection).
    rf_ref_diff = {
        "threshold": rf_threshold - float(rf_ref_row["Threshold"]),
        "Val_F1": rf_val_f1 - float(rf_ref_row["Val_F1"]),
    }

    # Validation complementarity statistics: count Illicit missed by RF and how
    # many are called positive by each GNN at that GNN's own Validation threshold.
    rf_val_pred = rf_val >= rf_threshold
    rf_missed_mask = (y[val] == 1) & (~rf_val_pred)
    rf_missed_illicit = int(rf_missed_mask.sum())
    complementarity = {}
    correlations = {}
    selected = {}
    all_grids = []
    for gnn in ("GraphSAGE", "GAT"):
        probs = val_probabilities[gnn]
        corr = float(np.corrcoef(rf_val, probs)[0, 1])
        correlations[gnn] = corr
        gnn_threshold, gnn_f1, gnn_metrics = select_validation_threshold(y[val], probs)
        complementarity[gnn] = {
            "RF_missed_illicit_count": rf_missed_illicit,
            "GNN_true_positives_among_RF_missed": int(((probs >= gnn_threshold) & rf_missed_mask).sum()),
            "GNN_standalone_threshold": gnn_threshold,
            "RF_vs_GNN_probability_Pearson_correlation": corr,
        }
        grid, winner = build_validation_grid(y[val], rf_val, probs, gnn)
        all_grids.append(grid)
        selected[gnn] = {
            "alpha": float(winner["Alpha"]),
            "threshold": float(winner["Threshold_Validation"]),
            "val_f1": float(winner["Validation_Illicit_F1"]),
            "val_pr_auc": float(winner["Validation_PR_AUC"]),
            "val_precision": float(winner["Validation_Illicit_Precision"]),
            "val_recall": float(winner["Validation_Illicit_Recall"]),
        }

    grid_frame = pd.concat(all_grids, ignore_index=True)
    grid_frame.to_csv(OUTPUT_DIR / "late_fusion_validation_grid.csv", index=False)

    # Lock the complete configuration set from Validation before opening Test.
    standalone = {}
    _, rf_val_f1, _ = select_validation_threshold(y[val], rf_val)
    standalone["RF-only"] = {
        "alpha": 0.0, "threshold": rf_threshold, "val_f1": rf_val_f1,
        "val_pr_auc": rf_val_pr,
    }
    for gnn in ("GraphSAGE", "GAT"):
        threshold, val_f1, _ = select_validation_threshold(y[val], val_probabilities[gnn])
        standalone[gnn + "-only"] = {
            "alpha": 1.0, "threshold": threshold, "val_f1": val_f1,
            "val_pr_auc": float(average_precision_score(y[val], val_probabilities[gnn])),
        }

    print("[Validation locked] RF alpha=0 threshold={:.2f} F1={:.4f}; RF reconstruction delta vs Week3: {}".format(
        rf_threshold, rf_val_f1, rf_ref_diff), flush=True)
    for gnn in ("GraphSAGE", "GAT"):
        print("[Validation locked] {} fusion alpha={:.2f} threshold={:.2f} F1={:.4f} PR-AUC={:.4f}; correlation={:.4f}; RF-missed illicit={} recovered by GNN={}".format(
            gnn, selected[gnn]["alpha"], selected[gnn]["threshold"], selected[gnn]["val_f1"],
            selected[gnn]["val_pr_auc"], correlations[gnn], rf_missed_illicit,
            complementarity[gnn]["GNN_true_positives_among_RF_missed"]), flush=True)

    # One final Test inference per model; only selected fusion alpha/thresholds
    # are scored. No unselected alpha is evaluated on Test.
    rf_test = np.asarray(rf.predict_proba(x_scaled[test])[:, list(rf.classes_).index(1)], dtype=np.float64)
    y_test = y[test]
    test_probs = {}
    for gnn in ("GraphSAGE", "GAT"):
        y_test_gnn, test_probs[gnn] = infer_test(models[gnn], data, device)
        if not np.array_equal(y_test_gnn, y_test):
            raise RuntimeError("{} Test node order differs from RF/data mask.".format(gnn))

    rows = []
    rf_row = test_row("RF-only", 0.0, rf_threshold, y_test, rf_test,
                      rf_val_f1, rf_val_pr, {
                          "Model_Artifact": str(rf_artifact_path.relative_to(ROOT)),
                          "Week3_RF_F1": float(rf_ref_row["Illicit_F1"]),
                          "Week3_RF_PR_AUC": float(rf_ref_row["PR_AUC"]),
                          "RF_Reproduction_F1_Delta_vs_Week3": None,
                          "RF_Training_Seconds": rf_seconds,
                      })
    rows.append(rf_row)
    for gnn in ("GraphSAGE", "GAT"):
        gnn_val = standalone[gnn + "-only"]
        rows.append(test_row(gnn + "-only", 1.0, gnn_val["threshold"], y_test,
                             test_probs[gnn], gnn_val["val_f1"], gnn_val["val_pr_auc"], {
                                 "Model_Artifact": artifacts[gnn],
                                 "RF_Missed_Illicit_Validation": rf_missed_illicit,
                                 "GNN_Correct_Among_RF_Missed_Validation": complementarity[gnn]["GNN_true_positives_among_RF_missed"],
                                 "RF_GNN_Probability_Correlation_Validation": correlations[gnn],
                             }))
        alpha = selected[gnn]["alpha"]
        fused_test = (1.0 - alpha) * rf_test + alpha * test_probs[gnn]
        rows.append(test_row("RF + {} late fusion".format(gnn), alpha,
                             selected[gnn]["threshold"], y_test, fused_test,
                             selected[gnn]["val_f1"], selected[gnn]["val_pr_auc"], {
                                 "Model_Artifact": "RF reconstruction + " + artifacts[gnn],
                                 "RF_Missed_Illicit_Validation": rf_missed_illicit,
                                 "GNN_Correct_Among_RF_Missed_Validation": complementarity[gnn]["GNN_true_positives_among_RF_missed"],
                                 "RF_GNN_Probability_Correlation_Validation": correlations[gnn],
                             }))

    # Baseline RF reproduction metrics can only be confirmed after this single Test evaluation.
    saved_rf_row = next(row for row in rows if row["Variant"] == "RF-only")
    saved_rf_row["RF_Reproduction_F1_Delta_vs_Week3"] = (
        saved_rf_row["Test_Illicit_F1"] - float(rf_ref_row["Illicit_F1"]))
    out = pd.DataFrame(rows)
    out.to_csv(OUTPUT_DIR / "late_fusion_seed42.csv", index=False)

    metadata = {
        "experiment": "Week 4 late fusion; seed 42; exploratory/post-hoc because Test was previously observed",
        "seed": SEED,
        "feature_mode": "AF",
        "feature_dim": 166,
        "node_order_and_labels": "data_loader.py order; Licit=0, Illicit=1, Unknown=-1; Unknown excluded from supervised metrics",
        "split": {"train": "time_step<=30", "validation": "31<=time_step<=34", "test": "time_step>=35"},
        "preprocessing": "StandardScaler fit only on labeled Train nodes; matches run_baselines.py and GNN checkpoint scaler metadata",
        "rf": {"artifact_before_experiment": "not found; reconstructed fresh from documented Week-3 config",
               "configuration": RF_CONFIG, "trained_seconds": rf_seconds,
               "week3_metrics_reference": rf_ref_row.to_dict(),
               "week3_reproduction_val_threshold_delta": rf_ref_diff["threshold"],
               "week3_reproduction_val_f1_delta": rf_ref_diff["Val_F1"],
               "saved_artifact": str(rf_artifact_path.relative_to(ROOT))},
        "gnn_checkpoints": artifacts,
        "gnn_checkpoint_metadata": {name: {k: md.get(k) for k in (
            "model_type", "feature_mode", "seed", "in_channels", "hidden_channels",
            "threshold", "val_f1", "checkpoint_selection_metric", "temporal_safe",
            "preprocessing_fit_split", "threshold_source")} for name, md in gnn_meta.items()},
        "alpha_grid": list(ALPHAS),
        "alpha_selection": "maximize Validation Illicit F1; ties by higher Validation PR-AUC, then smaller alpha; threshold separately selected on Validation via project threshold grid",
        "selected_fusions": selected,
        "validation_complementarity": complementarity,
        "validation_probability_correlation": correlations,
        "test_protocol": "Test predictions/metrics computed only after all selected alpha and threshold values were locked on Validation; no unselected alpha Test metrics",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "software": {"torch": str(torch.__version__), "device": str(device), "numpy": np.__version__},
    }
    (OUTPUT_DIR / "late_fusion_metadata.json").write_text(json.dumps(metadata, indent=2, sort_keys=True), encoding="utf-8")
    write_report(out, grid_frame, metadata, rf_ref_row)
    print("[Test evaluated once for locked configurations]")
    print(out[["Variant", "Alpha", "Threshold_Validation", "Validation_Illicit_F1",
               "Validation_PR_AUC", "Test_Illicit_Precision", "Test_Illicit_Recall",
               "Test_Illicit_F1", "Test_PR_AUC"]].to_string(index=False))
    print("[saved] {}".format(OUTPUT_DIR), flush=True)


def write_report(results: pd.DataFrame, grid: pd.DataFrame, metadata: dict, rf_ref: pd.Series):
    rows = results.set_index("Variant")
    rf = rows.loc["RF-only"]
    lines = [
        "# Late Fusion — RF AF + GraphSAGE/GAT AF, Seed 42",
        "",
        "**Trạng thái:** exploratory/post-hoc. Test đã được quan sát trong các thí nghiệm trước. Alpha và threshold chỉ được chọn trên Validation; không chọn alpha bằng Test. Chỉ chạy seed 42.",
        "",
        "## Artifact và khả năng tái tạo",
        "",
        "- Không tìm thấy artifact estimator RF AF Tuần 3 đã lưu. Vì vậy RF được huấn luyện lại từ đầu theo `run_baselines.py`: 166 AF features, StandardScaler fit trên Train, 200 cây, max_depth=16, `balanced_subsample`, seed 42. Kết quả có thể lệch nhẹ do phiên bản thư viện/runtime.",
        "- RF mới khớp Validation threshold với CSV Tuần 3: Δ={:+.4f}; Validation F1 Δ={:+.4f}. RF Test F1 mới {:.4f}; giá trị CSV Tuần 3 {:.4f}.".format(
            metadata["rf"]["week3_reproduction_val_threshold_delta"],
            metadata["rf"]["week3_reproduction_val_f1_delta"],
            rf["Test_Illicit_F1"], float(rf_ref["Illicit_F1"])),
        "- GraphSAGE và GAT AF seed 42 checkpoint hợp lệ; kiến trúc, scaler Train-only, feature mode, class mapping, threshold source và Validation metrics được kiểm tra. Inference dùng đúng node order và temporal prefixes.",
        "- Unknown không tham gia supervised metrics; Illicit=1, Licit=0. Train ≤30, Validation 31–34, Test ≥35.",
        "",
        "## Chọn alpha trên Validation",
        "",
        "Alpha được quét trên lưới cố định: {}. Với mỗi alpha, threshold được chọn bằng Validation Illicit F1 theo grid dự án; alpha được chọn bằng F1 cao nhất, tie-break theo PR-AUC rồi alpha nhỏ hơn.".format(
            ", ".join(map(str, ALPHAS))),
        "| GNN | Alpha | Threshold | Val Precision | Val Recall | Val F1 | Val PR-AUC |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for gnn in ("GraphSAGE", "GAT"):
        winner = metadata["selected_fusions"][gnn]
        row = grid[(grid["GNN"] == gnn) & (grid["Alpha"] == winner["alpha"])].iloc[0]
        lines.append("| RF + {} | {:.2f} | {:.2f} | {:.4f} | {:.4f} | {:.4f} | {:.4f} |".format(
            gnn, winner["alpha"], winner["threshold"], row["Validation_Illicit_Precision"],
            row["Validation_Illicit_Recall"], winner["val_f1"], winner["val_pr_auc"]))
    lines += ["", "## Metrics", "",
              "| Variant | Alpha | Threshold | Val F1 | Val PR-AUC | Test Precision | Test Recall | Test F1 | Test PR-AUC |",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for variant in VARIANTS:
        row = rows.loc[variant]
        lines.append("| {} | {:.2f} | {:.2f} | {:.4f} | {:.4f} | {:.4f} | {:.4f} | {:.4f} | {:.4f} |".format(
            variant, row["Alpha"], row["Threshold_Validation"], row["Validation_Illicit_F1"],
            row["Validation_PR_AUC"], row["Test_Illicit_Precision"], row["Test_Illicit_Recall"],
            row["Test_Illicit_F1"], row["Test_PR_AUC"]))
    lines += ["", "## Tín hiệu bổ sung trên Validation", "",
              "RF bỏ sót {} giao dịch Illicit trên Validation ở threshold RF-only {:.2f}.".format(
                  metadata["validation_complementarity"]["GraphSAGE"]["RF_missed_illicit_count"], rf["Threshold_Validation"])]
    for gnn in ("GraphSAGE", "GAT"):
        info = metadata["validation_complementarity"][gnn]
        lines.append("- {} gọi đúng {} trong số các giao dịch Illicit RF bỏ sót, khi dùng threshold standalone GNN {:.2f}; Pearson correlation RF/GNN probability = {:.4f}.".format(
            gnn, info["GNN_true_positives_among_RF_missed"], info["GNN_standalone_threshold"],
            info["RF_vs_GNN_probability_Pearson_correlation"]))
    lines.append("")
    for gnn in ("GraphSAGE", "GAT"):
        pair_grid = grid[grid["GNN"] == gnn].sort_values("Alpha")
        lines.append("### Precision/Recall theo alpha — {}".format(gnn))
        lines.append("")
        lines.append("| Alpha | Threshold | Precision | Recall | F1 | PR-AUC |")
        lines.append("|---:|---:|---:|---:|---:|---:|")
        for _, row in pair_grid.iterrows():
            lines.append("| {:.2f} | {:.2f} | {:.4f} | {:.4f} | {:.4f} | {:.4f} |".format(
                row["Alpha"], row["Threshold_Validation"], row["Validation_Illicit_Precision"],
                row["Validation_Illicit_Recall"], row["Validation_Illicit_F1"], row["Validation_PR_AUC"]))
        lines.append("")
    for gnn in ("GraphSAGE", "GAT"):
        alpha0 = grid[(grid.GNN == gnn) & (grid.Alpha == 0.0)].iloc[0]
        best = metadata["selected_fusions"][gnn]
        delta = best["val_f1"] - float(alpha0["Validation_Illicit_F1"])
        lines.append("- RF + {}: selected fusion Validation F1 change vs RF-only (alpha=0) = {:+.4f}; PR-AUC change = {:+.4f}. {}".format(
            gnn, delta, best["val_pr_auc"] - float(alpha0["Validation_PR_AUC"]),
            "Fusion improves Validation under the fixed search." if delta > 0 else "GNN does not improve Validation F1 under the selected rule."))
    lines += ["", "### So sánh Test post-hoc với RF AF-only", ""]
    for gnn in ("GraphSAGE", "GAT"):
        fusion = rows.loc["RF + {} late fusion".format(gnn)]
        lines.append("- RF + {}: Test F1 Δ={:+.4f}, PR-AUC Δ={:+.4f}, Precision Δ={:+.4f}, Recall Δ={:+.4f} so với RF-only. Đây là quan sát post-hoc, không phải bằng chứng xác nhận độc lập.".format(
            gnn, fusion["Test_Illicit_F1"] - rf["Test_Illicit_F1"],
            fusion["Test_PR_AUC"] - rf["Test_PR_AUC"],
            fusion["Test_Illicit_Precision"] - rf["Test_Illicit_Precision"],
            fusion["Test_Illicit_Recall"] - rf["Test_Illicit_Recall"]))
    lines += ["", "## Kết luận và giới hạn", "",
              "- Validation alpha and threshold were jointly searched on the same Validation set, so the winning Validation score is subject to selection bias and is not an independent performance estimate.",
              "- Test was scored only for RF-only, both standalone GNNs, and the alpha selected on Validation for each fusion. No unselected alpha was evaluated on Test.",
              "- Because Test was previously observed, all Test comparisons are exploratory/post-hoc. Do not interpret them as independent confirmation or select a deployment winner from them.",
              "- If selected alpha is 0, GNN contributed no Validation improvement under this search. If alpha>0 but metrics do not improve, do not claim useful extra signal.",
              "- A more conclusive estimate requires a pre-registered independent temporal holdout or repeated future-time evaluation; no seeds beyond 42 were run here.",
              ""]
    (OUTPUT_DIR / "late_fusion_report.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
