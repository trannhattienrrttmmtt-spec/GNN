"""Stability check of fixed reconstructed RF AF + five saved GAT AF checkpoints."""
from __future__ import annotations

import argparse
import json
import math
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score
from sklearn.preprocessing import StandardScaler

from data_loader import load_elliptic_data
from evaluate import evaluate_predictions, find_best_threshold
from models import GNNModel
from analyze_late_fusion import (
    ALPHAS,
    CHECKPOINT_DIR,
    RESULTS_V2,
    ROOT,
    SEED,
    build_validation_grid,
    infer_test,
    infer_validation,
    select_validation_threshold,
)


OUTPUT_DIR = ROOT / "results" / "week4_temporal_v2" / "late_fusion_5seeds"
RF_ARTIFACT = ROOT / "results" / "week4_temporal_v2" / "late_fusion" / "rf_af_seed42_reconstructed.joblib"
W3_RESULTS = ROOT / "results" / "week3_baselines_comparison.csv"
SEEDS = (42, 100, 2024, 777, 999)


def score(y, probability, threshold):
    prediction = (probability >= float(threshold)).astype(np.int64)
    return evaluate_predictions(y, prediction, probability)


def load_gat_checkpoint(path: Path, seed: int, scaler: StandardScaler, device):
    if not path.is_file():
        raise FileNotFoundError("Missing GAT checkpoint: {}".format(path))
    checkpoint = torch.load(str(path), map_location="cpu", weights_only=False)
    if not isinstance(checkpoint, dict) or not {"state_dict", "metadata"}.issubset(checkpoint):
        raise ValueError("Invalid GAT checkpoint structure: {}".format(path.name))
    metadata = checkpoint["metadata"]
    expected = {"model_type": "gat", "feature_mode": "AF", "seed": seed,
                "in_channels": 166, "hidden_channels": 96, "out_channels": 2,
                "checkpoint_selection_metric": "validation_f1", "temporal_safe": True,
                "preprocessing_fit_split": "Train"}
    for key, value in expected.items():
        if metadata.get(key) != value:
            raise ValueError("{} metadata {}={!r}; expected {!r}.".format(
                path.name, key, metadata.get(key), value))
    if metadata.get("threshold_source") != "Validation steps 31-34; threshold selected by Illicit F1":
        raise ValueError("Unexpected threshold provenance in {}.".format(path.name))
    if not np.allclose(scaler.mean_, np.asarray(metadata.get("scaler_mean", [])), rtol=1e-7, atol=1e-8):
        raise ValueError("{} scaler mean differs from current Train-only fit.".format(path.name))
    if not np.allclose(scaler.scale_, np.asarray(metadata.get("scaler_scale", [])), rtol=1e-7, atol=1e-8):
        raise ValueError("{} scaler scale differs from current Train-only fit.".format(path.name))
    model = GNNModel(166, 96, 2, model_type="gat", dropout=float(metadata["dropout"]),
                     heads=int(metadata.get("heads", 4)))
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    model.to(device).eval()
    return model, checkpoint, metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA requested but unavailable.")
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available()
                          else ("cpu" if args.device == "auto" else args.device))
    for path in (RF_ARTIFACT, RESULTS_V2, W3_RESULTS):
        if not path.is_file():
            raise FileNotFoundError("Required input missing: {}".format(path))
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # The RF model/scaler are reused unchanged across all five GAT seeds.
    rf_bundle = joblib.load(RF_ARTIFACT)
    if not isinstance(rf_bundle, dict) or not {"model", "scaler_mean", "scaler_scale", "metadata"}.issubset(rf_bundle):
        raise ValueError("Reconstructed AF RF artifact is incomplete.")
    rf, rf_meta = rf_bundle["model"], rf_bundle["metadata"]
    if (rf.__class__.__name__ != "RandomForestClassifier" or int(rf.n_features_in_) != 166
            or list(np.asarray(rf.classes_).tolist()) != [0, 1]):
        raise ValueError("RF artifact is not the expected 166-feature AF Random Forest.")
    if rf_meta.get("feature_mode") != "AF" or int(rf_meta.get("seed", -1)) != SEED:
        raise ValueError("RF artifact metadata does not match reconstructed seed-42 AF baseline.")

    data, _, _ = load_elliptic_data(str(ROOT / "data"), feature_mode="AF")
    x_raw = data.x.detach().cpu().numpy().copy()
    y = data.y.detach().cpu().numpy()
    train = data.train_mask.detach().cpu().numpy()
    val = data.val_mask.detach().cpu().numpy()
    test = data.test_mask.detach().cpu().numpy()
    if x_raw.shape[1] != 166 or not (train.any() and val.any() and test.any()):
        raise ValueError("Unexpected AF dimensions or empty temporal split.")

    scaler = StandardScaler().fit(x_raw[train])
    saved_mean = np.asarray(rf_bundle["scaler_mean"], dtype=np.float64)
    saved_scale = np.asarray(rf_bundle["scaler_scale"], dtype=np.float64)
    if not np.allclose(scaler.mean_, saved_mean, rtol=1e-7, atol=1e-8):
        raise ValueError("Saved RF scaler mean differs from current Train-only AF fit.")
    if not np.allclose(scaler.scale_, saved_scale, rtol=1e-7, atol=1e-8):
        raise ValueError("Saved RF scaler scale differs from current Train-only AF fit.")
    x_scaled = scaler.transform(x_raw).astype(np.float32)
    # GNN checkpoints consume the same Train-standardized AF feature matrix;
    # RF was also trained/predicted on this scaled matrix in run_baselines.py.
    data.x = torch.from_numpy(x_scaled)
    rf_val = np.asarray(rf.predict_proba(x_scaled[val])[:, list(rf.classes_).index(1)], dtype=np.float64)
    rf_threshold, rf_val_f1, rf_val_metrics = select_validation_threshold(y[val], rf_val)
    rf_val_pr = float(average_precision_score(y[val], rf_val))

    v2 = pd.read_csv(RESULTS_V2)
    w3 = pd.read_csv(W3_RESULTS)
    w3_rf = w3[(w3["Model"] == "Random Forest") & (w3["Features"] == "AF")]
    if len(w3_rf) != 1:
        raise ValueError("Week-3 AF RF reference row is absent or ambiguous.")
    w3_rf = w3_rf.iloc[0]
    late_seed42_path = ROOT / "results" / "week4_temporal_v2" / "late_fusion" / "late_fusion_seed42.csv"
    previous_late = pd.read_csv(late_seed42_path) if late_seed42_path.is_file() else None
    if not math.isclose(rf_threshold, float(w3_rf["Threshold"]), rel_tol=0, abs_tol=1e-9):
        raise RuntimeError("Reused RF threshold does not reproduce Week-3 AF RF Validation threshold.")
    if not math.isclose(rf_val_f1, float(w3_rf["Val_F1"]), rel_tol=1e-5, abs_tol=1e-5):
        raise RuntimeError("Reused RF Validation F1 does not reproduce Week-3 baseline.")
    if previous_late is not None:
        previous_rf = previous_late[previous_late["Variant"] == "RF-only"]
        if len(previous_rf) != 1 or not math.isclose(
                rf_val_f1, float(previous_rf.iloc[0]["Validation_Illicit_F1"]),
                rel_tol=1e-6, abs_tol=1e-6):
            raise RuntimeError("RF artifact differs from the previously validated late-fusion RF baseline.")

    # Validate every saved GAT artifact and lock alpha/threshold on Validation.
    models, checkpoints, gat_metadata = {}, {}, {}
    selected, grid_parts, val_rows = {}, [], []
    y_val_reference = y[val]
    for seed in SEEDS:
        path = CHECKPOINT_DIR / "AF_gat_seed{}.pt".format(seed)
        model, checkpoint, metadata = load_gat_checkpoint(path, seed, scaler, device)
        y_val, p_gat_val = infer_validation(model, data, device)
        if not np.array_equal(y_val, y_val_reference):
            raise RuntimeError("GAT seed {} Validation node order mismatch.".format(seed))
        saved = v2[(v2["Model"] == "GAT") & (v2["Feature_Mode"] == "AF")
                   & (v2["Seed"].astype(int) == seed)]
        if len(saved) != 1:
            raise ValueError("No unique Temporal v2 GAT AF row for seed {}.".format(seed))
        saved = saved.iloc[0]
        threshold_gat, val_f1_gat, _ = select_validation_threshold(y[val], p_gat_val)
        for field, a, b in (
            ("checkpoint threshold", float(metadata["threshold"]), threshold_gat),
            ("metadata Validation F1", float(metadata["val_f1"]), val_f1_gat),
            ("CSV threshold", float(saved["Threshold"]), threshold_gat),
            ("CSV Validation F1", float(saved["Val_F1"]), val_f1_gat),
        ):
            if not math.isclose(a, b, rel_tol=1e-6, abs_tol=1e-6):
                raise RuntimeError("GAT seed {} {} mismatch: {} vs {}".format(seed, field, a, b))

        grid, winner = build_validation_grid(y[val], rf_val, p_gat_val, "GAT_seed{}".format(seed))
        selected[seed] = {
            "alpha": float(winner["Alpha"]),
            "threshold": float(winner["Threshold_Validation"]),
            "val_f1": float(winner["Validation_Illicit_F1"]),
            "val_pr_auc": float(winner["Validation_PR_AUC"]),
            "val_precision": float(winner["Validation_Illicit_Precision"]),
            "val_recall": float(winner["Validation_Illicit_Recall"]),
        }
        grid_parts.append(grid.assign(Seed=seed))
        models[seed] = model
        checkpoints[seed] = str(path.relative_to(ROOT))
        gat_metadata[seed] = metadata
        val_rows.append({
            "Seed": seed,
            "GAT_Threshold_Standalone_Validation": threshold_gat,
            "GAT_Validation_F1_Standalone": val_f1_gat,
            "GAT_Validation_PR_AUC_Standalone": float(average_precision_score(y[val], p_gat_val)),
            "Selected_Alpha": selected[seed]["alpha"],
            "Selected_Threshold": selected[seed]["threshold"],
            "Selected_Validation_F1": selected[seed]["val_f1"],
            "Selected_Validation_PR_AUC": selected[seed]["val_pr_auc"],
        })
    grid = pd.concat(grid_parts, ignore_index=True)
    grid.to_csv(OUTPUT_DIR / "late_fusion_gat_validation_grid.csv", index=False)

    print("[Validation locked] fixed RF threshold {:.2f}, RF Val F1 {:.4f}; selected GAT fusion configs:".format(
        rf_threshold, rf_val_f1), flush=True)
    for seed in SEEDS:
        choice = selected[seed]
        print("  seed {} alpha={:.2f}, threshold={:.2f}, Val F1={:.4f}, PR-AUC={:.4f}".format(
            seed, choice["alpha"], choice["threshold"], choice["val_f1"], choice["val_pr_auc"]), flush=True)

    # All model/alpha/threshold choices are now frozen. Test is evaluated once
    # for the fixed RF baseline, then each GAT seed's one Validation-selected fusion.
    rf_test = np.asarray(rf.predict_proba(x_scaled[test])[:, list(rf.classes_).index(1)], dtype=np.float64)
    y_test = y[test]
    rf_test_metrics = score(y_test, rf_test, rf_threshold)
    baseline_f1 = float(rf_test_metrics["Illicit_F1"])
    baseline_pr = float(rf_test_metrics["PR_AUC"])
    if not math.isclose(baseline_f1, float(w3_rf["Illicit_F1"]), rel_tol=0, abs_tol=1e-4):
        raise RuntimeError("Fixed RF Test F1 does not match Week-3 RF AF CSV after rounding.")

    result_rows = []
    for seed in SEEDS:
        y_test_gat, gat_test = infer_test(models[seed], data, device)
        if not np.array_equal(y_test_gat, y_test):
            raise RuntimeError("GAT seed {} Test node order mismatch.".format(seed))
        choice = selected[seed]
        fused_test = (1.0 - choice["alpha"]) * rf_test + choice["alpha"] * gat_test
        fusion_metrics = score(y_test, fused_test, choice["threshold"])
        delta = {
            "Precision": float(fusion_metrics["Illicit_Precision"] - rf_test_metrics["Illicit_Precision"]),
            "Recall": float(fusion_metrics["Illicit_Recall"] - rf_test_metrics["Illicit_Recall"]),
            "F1": float(fusion_metrics["Illicit_F1"] - baseline_f1),
            "PR_AUC": float(fusion_metrics["PR_AUC"] - baseline_pr),
        }
        result_rows.append({
            "Seed": seed,
            "GNN": "GAT",
            "Alpha": choice["alpha"],
            "Threshold_Validation": choice["threshold"],
            "Validation_Illicit_F1": choice["val_f1"],
            "Validation_PR_AUC": choice["val_pr_auc"],
            "Test_Illicit_Precision": float(fusion_metrics["Illicit_Precision"]),
            "Test_Illicit_Recall": float(fusion_metrics["Illicit_Recall"]),
            "Test_Illicit_F1": float(fusion_metrics["Illicit_F1"]),
            "Test_PR_AUC": float(fusion_metrics["PR_AUC"]),
            "RF_Test_F1_Fixed": baseline_f1,
            "RF_Test_PR_AUC_Fixed": baseline_pr,
            "Delta_Precision_vs_RF": delta["Precision"],
            "Delta_Recall_vs_RF": delta["Recall"],
            "Delta_F1_vs_RF": delta["F1"],
            "Delta_PR_AUC_vs_RF": delta["PR_AUC"],
            "GAT_Checkpoint": checkpoints[seed],
            "Status": "Exploratory/post-hoc; fixed RF reused; Test previously observed",
        })

    all_seeds = pd.DataFrame(result_rows).sort_values("Seed")
    all_seeds.to_csv(OUTPUT_DIR / "late_fusion_gat_all_seeds.csv", index=False)
    summary_rows = []
    summary_rows.append({
        "Variant": "RF-only fixed baseline",
        "N": 1,
        "Test_Precision_Mean": float(rf_test_metrics["Illicit_Precision"]),
        "Test_Precision_Std": np.nan,
        "Test_Recall_Mean": float(rf_test_metrics["Illicit_Recall"]),
        "Test_Recall_Std": np.nan,
        "Test_F1_Mean": baseline_f1,
        "Test_F1_Std": np.nan,
        "Test_PR_AUC_Mean": baseline_pr,
        "Test_PR_AUC_Std": np.nan,
        "Delta_F1_vs_RF_Mean": 0.0,
        "Delta_F1_vs_RF_Std": np.nan,
        "Seeds_Better_Than_RF": 0,
        "Seeds_Worse_Than_RF": 0,
        "Alpha_Mean": 0.0,
        "Alpha_Std": np.nan,
        "Threshold_Mean": rf_threshold,
        "Threshold_Std": np.nan,
    })
    def add_summary(label, subset):
        summary_rows.append({
            "Variant": label,
            "N": len(subset),
            "Test_Precision_Mean": subset["Test_Illicit_Precision"].mean(),
            "Test_Precision_Std": subset["Test_Illicit_Precision"].std(ddof=1),
            "Test_Recall_Mean": subset["Test_Illicit_Recall"].mean(),
            "Test_Recall_Std": subset["Test_Illicit_Recall"].std(ddof=1),
            "Test_F1_Mean": subset["Test_Illicit_F1"].mean(),
            "Test_F1_Std": subset["Test_Illicit_F1"].std(ddof=1),
            "Test_PR_AUC_Mean": subset["Test_PR_AUC"].mean(),
            "Test_PR_AUC_Std": subset["Test_PR_AUC"].std(ddof=1),
            "Delta_F1_vs_RF_Mean": subset["Delta_F1_vs_RF"].mean(),
            "Delta_F1_vs_RF_Std": subset["Delta_F1_vs_RF"].std(ddof=1),
            "Seeds_Better_Than_RF": int((subset["Delta_F1_vs_RF"] > 1e-12).sum()),
            "Seeds_Worse_Than_RF": int((subset["Delta_F1_vs_RF"] < -1e-12).sum()),
            "Alpha_Mean": subset["Alpha"].mean(),
            "Alpha_Std": subset["Alpha"].std(ddof=1),
            "Threshold_Mean": subset["Threshold_Validation"].mean(),
            "Threshold_Std": subset["Threshold_Validation"].std(ddof=1),
        })
    add_summary("RF + GAT late fusion", all_seeds)
    summary = pd.DataFrame(summary_rows)
    summary.to_csv(OUTPUT_DIR / "late_fusion_gat_summary.csv", index=False)

    validation_summary = pd.DataFrame(val_rows).sort_values("Seed")
    metadata = {
        "experiment": "RF AF + GAT AF late fusion; stability across existing five GAT checkpoints",
        "seeds": list(SEEDS),
        "exploratory_post_hoc": True,
        "test_previously_observed": True,
        "rf_artifact": str(RF_ARTIFACT.relative_to(ROOT)),
        "rf_was_retrained": False,
        "rf_is_fixed_across_gat_seeds": True,
        "rf_baseline_test_f1": baseline_f1,
        "rf_baseline_test_pr_auc": baseline_pr,
        "alpha_grid": list(ALPHAS),
        "selection_rule": "per seed, maximize Validation Illicit F1; ties by Validation PR-AUC, then smaller alpha; threshold is chosen on Validation using the project's fixed threshold grid",
        "selected_validation_configs": validation_summary.to_dict(orient="records"),
        "gat_checkpoints": {str(k): v for k, v in checkpoints.items()},
        "test_protocol": "After all per-seed alpha and threshold values were locked on Validation, score the fixed RF baseline and exactly one selected fusion per GAT seed; no unselected alpha tested on Test.",
        "paired_analysis": "Per-seed Fusion minus one fixed RF estimate on the same fixed Test set. GAT seeds vary; RF is not refit per seed, so paired deltas are correlated/descriptive, not independent paired trials.",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "device": str(device),
    }
    (OUTPUT_DIR / "late_fusion_gat_metadata.json").write_text(
        json.dumps(metadata, indent=2, sort_keys=True,
                   default=lambda value: value.item() if hasattr(value, "item") else str(value)),
        encoding="utf-8")
    write_report(all_seeds, summary, validation_summary, rf_test_metrics, w3_rf)

    print("[Test evaluated for the fixed RF and one selected fusion per seed]")
    print(all_seeds[["Seed", "Alpha", "Threshold_Validation", "Test_Illicit_Precision",
                     "Test_Illicit_Recall", "Test_Illicit_F1", "Test_PR_AUC", "Delta_F1_vs_RF"]].to_string(index=False))
    print("[saved] {}".format(OUTPUT_DIR), flush=True)


def write_report(all_seeds: pd.DataFrame, summary: pd.DataFrame,
                 validation_summary: pd.DataFrame, rf_test_metrics: dict,
                 w3_rf: pd.Series):
    fusion = summary[summary["Variant"] == "RF + GAT late fusion"].iloc[0]
    rf_p = float(rf_test_metrics["Illicit_Precision"])
    rf_r = float(rf_test_metrics["Illicit_Recall"])
    rf_f1 = float(rf_test_metrics["Illicit_F1"])
    rf_pr = float(rf_test_metrics["PR_AUC"])
    lines = [
        "# Độ ổn định Late Fusion RF AF + GAT AF",
        "",
        "**Phạm vi:** 5 checkpoint GAT AF đã huấn luyện, seed 42/100/2024/777/999. Đây là phân tích exploratory/post-hoc vì Test đã được quan sát trong quá trình phát triển. RF được giữ cố định; không huấn luyện lại GNN.",
        "",
        "## Kiểm tra artifact và giao thức",
        "",
        "- Tái sử dụng RF AF seed 42 đã tái tạo/kiểm chứng; cùng một estimator và scaler được dùng cho cả 5 GAT seed. RF-only Test F1 {:.4f} (CSV Tuần 3 {:.4f}).".format(rf_f1, float(w3_rf["Illicit_F1"])),
        "- Năm checkpoint GAT AF có metadata hợp lệ, seed/model/feature mode/chiều/scaler và Validation threshold khớp CSV Temporal v2.",
        "- Giữ nguyên node ordering, Illicit=1/Licit=0, split Train ≤30, Validation 31–34, Test ≥35; StandardScaler chỉ fit Train; inference Test theo temporal prefix từng time step.",
        "- Với mỗi seed, alpha được chọn từ lưới {} và threshold bằng Validation. Tie-break: F1 cao nhất, sau đó PR-AUC, rồi alpha thấp nhất.".format(", ".join(map(str, ALPHAS))),
        "- Sau khi khóa đủ 5 cấu hình trên Validation, Test được chấm cho RF cố định và đúng một fusion đã chọn trên mỗi seed. Alpha chưa chọn không được thử trên Test.",
        "",
        "## Kết quả từng seed",
        "",
        "| Seed | Alpha | Threshold | Val F1 | Val PR-AUC | Test Precision | Test Recall | Test F1 | Test PR-AUC | Δ F1 so với RF |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for _, row in all_seeds.sort_values("Seed").iterrows():
        val = validation_summary[validation_summary["Seed"] == row["Seed"]].iloc[0]
        lines.append("| {} | {:.2f} | {:.2f} | {:.4f} | {:.4f} | {:.4f} | {:.4f} | {:.4f} | {:.4f} | {:+.4f} |".format(
            int(row["Seed"]), row["Alpha"], row["Threshold_Validation"],
            val["Selected_Validation_F1"], val["Selected_Validation_PR_AUC"],
            row["Test_Illicit_Precision"], row["Test_Illicit_Recall"], row["Test_Illicit_F1"],
            row["Test_PR_AUC"], row["Delta_F1_vs_RF"]))
    lines += ["", "## Mean ± std và paired differences", "",
              "| Mô hình | Precision | Recall | F1 | PR-AUC | Δ F1 vs RF | Seed tốt hơn RF | Seed kém hơn RF |",
              "|---|---:|---:|---:|---:|---:|---:|---:|"]
    lines.append("| RF AF-only (cố định) | {:.4f} | {:.4f} | {:.4f} | {:.4f} | — | — | — |".format(rf_p, rf_r, rf_f1, rf_pr))
    lines.append("| RF + GAT late fusion | {:.4f} ± {:.4f} | {:.4f} ± {:.4f} | {:.4f} ± {:.4f} | {:.4f} ± {:.4f} | {:+.4f} ± {:.4f} | {} / 5 | {} / 5 |".format(
        fusion["Test_Precision_Mean"], fusion["Test_Precision_Std"],
        fusion["Test_Recall_Mean"], fusion["Test_Recall_Std"],
        fusion["Test_F1_Mean"], fusion["Test_F1_Std"],
        fusion["Test_PR_AUC_Mean"], fusion["Test_PR_AUC_Std"],
        fusion["Delta_F1_vs_RF_Mean"], fusion["Delta_F1_vs_RF_Std"],
        int(fusion["Seeds_Better_Than_RF"]), int(fusion["Seeds_Worse_Than_RF"])))
    lines += ["", "RF baseline trên Test: Precision {:.4f}, Recall {:.4f}, F1 {:.4f}, PR-AUC {:.4f}.".format(rf_p, rf_r, rf_f1, rf_pr),
              "",
              "## Đánh giá độ ổn định",
              "",
              "- Late Fusion F1 vượt RF ở {}/5 seed và thấp hơn ở {}/5 seed; mean paired ΔF1={:+.4f} ± {:.4f}.".format(
                  int(fusion["Seeds_Better_Than_RF"]), int(fusion["Seeds_Worse_Than_RF"]),
                  fusion["Delta_F1_vs_RF_Mean"], fusion["Delta_F1_vs_RF_Std"]),
              "- Mean F1 fusion {:.4f} ± {:.4f}; mean PR-AUC {:.4f} ± {:.4f}. RF baseline là một model cố định, không có std qua seed.".format(
                  fusion["Test_F1_Mean"], fusion["Test_F1_Std"], fusion["Test_PR_AUC_Mean"], fusion["Test_PR_AUC_Std"]),
              "- Paired difference nghĩa là so sánh từng GAT seed với cùng RF predictions trên cùng Test. Các năm delta không độc lập: Test giống nhau và RF không đổi giữa seed.",
              "- Do Test đã được quan sát trong phát triển, đây không phải xác nhận độc lập; không chọn mô hình triển khai dựa trên bảng này.",
              "- Xem `late_fusion_gat_validation_grid.csv` để kiểm tra đầy đủ 10 alpha cho từng seed; lựa chọn chỉ dựa trên Validation.",
              ""]
    (OUTPUT_DIR / "late_fusion_gat_report.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
