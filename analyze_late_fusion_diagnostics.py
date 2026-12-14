"""Post-hoc diagnostics for the fixed RF AF + five GAT AF late-fusion runs."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score
from sklearn.preprocessing import StandardScaler

from data_loader import load_elliptic_data
from evaluate import evaluate_predictions, find_best_threshold
from analyze_late_fusion import ALPHAS, build_validation_grid, infer_test, infer_validation
from analyze_late_fusion_5seeds import load_gat_checkpoint


ROOT = Path(__file__).resolve().parent
BASE_DIR = ROOT / "results" / "week4_temporal_v2" / "late_fusion"
STABILITY_DIR = ROOT / "results" / "week4_temporal_v2" / "late_fusion_5seeds"
OUTPUT_DIR = ROOT / "results" / "week4_temporal_v2" / "late_fusion_diagnostics"
RF_ARTIFACT = BASE_DIR / "rf_af_seed42_reconstructed.joblib"
STABILITY_CSV = STABILITY_DIR / "late_fusion_gat_all_seeds.csv"
STABILITY_GRID = STABILITY_DIR / "late_fusion_gat_validation_grid.csv"
V2_CSV = ROOT / "results" / "week4_temporal_v2" / "week4_gnn_v2_all_seeds.csv"
W3_CSV = ROOT / "results" / "week3_baselines_comparison.csv"
SEEDS = (42, 100, 2024, 777, 999)


def metrics(y, probabilities, threshold):
    pred = (probabilities >= float(threshold)).astype(np.int64)
    out = evaluate_predictions(y, pred, probabilities)
    return pred, out


def distribution_stats(values, labels, prefix):
    record = {}
    for label, label_name in ((0, "Licit"), (1, "Illicit")):
        vals = values[labels == label]
        record[prefix + "_P_{}_Mean".format(label_name)] = float(np.mean(vals)) if len(vals) else np.nan
        record[prefix + "_P_{}_Std".format(label_name)] = float(np.std(vals, ddof=1)) if len(vals) > 1 else np.nan
        record[prefix + "_P_{}_N".format(label_name)] = int(len(vals))
    return record


def overlap_counts(y, rf_pred, gat_pred, fusion_pred):
    rf_correct = rf_pred == y
    gat_correct = gat_pred == y
    fusion_correct = fusion_pred == y
    rf_missed_illicit = (y == 1) & (rf_pred == 0)
    return {
        "RF_FN_Illicit": int(rf_missed_illicit.sum()),
        "GAT_TP_among_RF_FN": int((rf_missed_illicit & (gat_pred == 1)).sum()),
        "Fusion_TP_among_RF_FN": int((rf_missed_illicit & (fusion_pred == 1)).sum()),
        "RF_correct_GAT_wrong": int((rf_correct & ~gat_correct).sum()),
        "RF_wrong_GAT_correct": int((~rf_correct & gat_correct).sum()),
        "RF_correct_Fusion_wrong": int((rf_correct & ~fusion_correct).sum()),
        "RF_wrong_Fusion_correct": int((~rf_correct & fusion_correct).sum()),
        "Fusion_new_FP_vs_RF": int(((y == 0) & (rf_pred == 0) & (fusion_pred == 1)).sum()),
        "Fusion_fixed_RF_FP": int(((y == 0) & (rf_pred == 1) & (fusion_pred == 0)).sum()),
        "Fusion_new_FN_vs_RF": int(((y == 1) & (rf_pred == 1) & (fusion_pred == 0)).sum()),
        "Fusion_fixed_RF_FN": int(((y == 1) & (rf_pred == 0) & (fusion_pred == 1)).sum()),
    }


def confusion_row(split, seed, model_name, y, pred, threshold, alpha):
    tn = int(((y == 0) & (pred == 0)).sum())
    fp = int(((y == 0) & (pred == 1)).sum())
    fn = int(((y == 1) & (pred == 0)).sum())
    tp = int(((y == 1) & (pred == 1)).sum())
    return {"Split": split, "Seed": seed, "Model": model_name, "Alpha": alpha,
            "Threshold": threshold, "TN": tn, "FP": fp, "FN": fn, "TP": tp}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA requested but unavailable.")
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available()
                          else ("cpu" if args.device == "auto" else args.device))
    for path in (RF_ARTIFACT, STABILITY_CSV, STABILITY_GRID, V2_CSV, W3_CSV):
        if not path.is_file():
            raise FileNotFoundError("Required diagnostics input is missing: {}".format(path))
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    rf_bundle = joblib.load(RF_ARTIFACT)
    rf = rf_bundle["model"]
    if (rf.__class__.__name__ != "RandomForestClassifier" or int(rf.n_features_in_) != 166
            or list(np.asarray(rf.classes_).tolist()) != [0, 1]):
        raise ValueError("RF artifact is not the expected 166-feature AF model.")
    data, _, _ = load_elliptic_data(str(ROOT / "data"), feature_mode="AF")
    x_raw = data.x.detach().cpu().numpy().copy()
    y_all = data.y.detach().cpu().numpy()
    train = data.train_mask.detach().cpu().numpy()
    val = data.val_mask.detach().cpu().numpy()
    test = data.test_mask.detach().cpu().numpy()
    scaler = StandardScaler().fit(x_raw[train])
    if not np.allclose(scaler.mean_, np.asarray(rf_bundle["scaler_mean"]), rtol=1e-7, atol=1e-8):
        raise ValueError("RF scaler mean differs from Train-only preprocessing.")
    if not np.allclose(scaler.scale_, np.asarray(rf_bundle["scaler_scale"]), rtol=1e-7, atol=1e-8):
        raise ValueError("RF scaler scale differs from Train-only preprocessing.")
    data.x = torch.from_numpy(scaler.transform(x_raw).astype(np.float32))
    x_scaled = data.x.numpy()

    rf_val = np.asarray(rf.predict_proba(x_scaled[val])[:, list(rf.classes_).index(1)], dtype=np.float64)
    y_val = y_all[val]
    rf_threshold, rf_val_f1 = find_best_threshold(y_val, rf_val)
    rf_val_pred, rf_val_metrics = metrics(y_val, rf_val, rf_threshold)

    saved_rows = pd.read_csv(STABILITY_CSV).set_index("Seed")
    saved_grid = pd.read_csv(STABILITY_GRID)
    v2 = pd.read_csv(V2_CSV)
    if sorted(saved_grid["Alpha"].unique().tolist()) != sorted(list(ALPHAS)):
        raise RuntimeError("Previously saved alpha grid does not match the fixed project grid.")
    if not math.isclose(rf_threshold, 0.44, rel_tol=0, abs_tol=1e-9):
        raise RuntimeError("Reused RF baseline threshold does not match the saved late-fusion experiment.")

    val_cache, models, checkpoint_metadata = {}, {}, {}
    validation_rows, overlap_rows, confusion_rows = [], [], []
    alpha_recomputed = {}
    rf_missed_val = {}
    for seed in SEEDS:
        checkpoint_path = ROOT / "checkpoints" / "week4_temporal_v2" / "AF_gat_seed{}.pt".format(seed)
        model, checkpoint, metadata = load_gat_checkpoint(checkpoint_path, seed, scaler, device)
        y_val_gat, p_gat_val = infer_validation(model, data, device)
        if not np.array_equal(y_val_gat, y_val):
            raise RuntimeError("Validation node ordering differs for GAT seed {}.".format(seed))
        v2_row = v2[(v2["Model"] == "GAT") & (v2["Feature_Mode"] == "AF")
                    & (v2["Seed"].astype(int) == seed)]
        if len(v2_row) != 1:
            raise ValueError("Missing Temporal v2 GAT AF row for seed {}.".format(seed))
        v2_row = v2_row.iloc[0]
        gat_threshold = float(metadata["threshold"])
        if not math.isclose(gat_threshold, float(v2_row["Threshold"]), rel_tol=1e-6, abs_tol=1e-6):
            raise RuntimeError("Saved GAT threshold/CSV mismatch for seed {}.".format(seed))
        gat_val_pred, gat_val_metrics = metrics(y_val, p_gat_val, gat_threshold)
        if not math.isclose(float(gat_val_metrics["Illicit_F1"]), float(metadata["val_f1"]), rel_tol=1e-6, abs_tol=1e-6):
            raise RuntimeError("GAT Validation F1/metadata mismatch for seed {}.".format(seed))

        grid, winner = build_validation_grid(y_val, rf_val, p_gat_val, "GAT_seed{}".format(seed))
        prior = saved_rows.loc[seed]
        if not math.isclose(float(winner["Alpha"]), float(prior["Alpha"]), rel_tol=0, abs_tol=1e-12):
            raise RuntimeError("Recomputed selected alpha differs from locked result for seed {}.".format(seed))
        if not math.isclose(float(winner["Threshold_Validation"]), float(prior["Threshold_Validation"]), rel_tol=0, abs_tol=1e-12):
            raise RuntimeError("Recomputed fusion threshold differs from locked result for seed {}.".format(seed))
        alpha_recomputed[seed] = grid
        alpha = float(prior["Alpha"])
        threshold = float(prior["Threshold_Validation"])
        p_fusion_val = (1.0 - alpha) * rf_val + alpha * p_gat_val
        fusion_val_pred, fusion_val_metrics = metrics(y_val, p_fusion_val, threshold)
        val_cache[seed] = {
            "p_gat_val": p_gat_val,
            "p_fusion_val": p_fusion_val,
            "fusion_val_pred": fusion_val_pred,
            "gat_val_pred": gat_val_pred,
            "rf_val_pred": rf_val_pred,
            "gat_threshold": gat_threshold,
            "fusion_threshold": threshold,
            "alpha": alpha,
            "metadata": metadata,
            "fusion_val_metrics": fusion_val_metrics,
            "gat_val_metrics": gat_val_metrics,
        }
        models[seed] = model
        checkpoint_metadata[seed] = metadata

        overlap_rows.append({
            "Seed": seed, "Split": "Validation", "Alpha": alpha,
            "RF_Threshold": float(rf_threshold), "GAT_Threshold": gat_threshold,
            "Fusion_Threshold": threshold,
            **overlap_counts(y_val, rf_val_pred, gat_val_pred, fusion_val_pred),
        })

        validation_record = {
            "Seed": seed,
            "RF_Threshold": float(rf_threshold),
            "RF_Validation_Precision": float(rf_val_metrics["Illicit_Precision"]),
            "RF_Validation_Recall": float(rf_val_metrics["Illicit_Recall"]),
            "RF_Validation_F1": float(rf_val_metrics["Illicit_F1"]),
            "RF_Validation_PR_AUC": float(rf_val_metrics["PR_AUC"]),
            "GAT_Threshold": gat_threshold,
            "GAT_Validation_Precision": float(gat_val_metrics["Illicit_Precision"]),
            "GAT_Validation_Recall": float(gat_val_metrics["Illicit_Recall"]),
            "GAT_Validation_F1": float(gat_val_metrics["Illicit_F1"]),
            "GAT_Validation_PR_AUC": float(gat_val_metrics["PR_AUC"]),
            "Fusion_Alpha": alpha,
            "Fusion_Threshold": threshold,
            "Fusion_Validation_Precision": float(fusion_val_metrics["Illicit_Precision"]),
            "Fusion_Validation_Recall": float(fusion_val_metrics["Illicit_Recall"]),
            "Fusion_Validation_F1": float(fusion_val_metrics["Illicit_F1"]),
            "Fusion_Validation_PR_AUC": float(fusion_val_metrics["PR_AUC"]),
            "Fusion_Val_Delta_F1_vs_RF": float(fusion_val_metrics["Illicit_F1"] - rf_val_metrics["Illicit_F1"]),
            "Pearson_RF_GAT_Probability": float(np.corrcoef(rf_val, p_gat_val)[0, 1]),
            "Spearman_RF_GAT_Probability": float(pd.Series(rf_val).corr(pd.Series(p_gat_val), method="spearman")),
            "GAT_Standalone_True_Among_RF_FN": overlap_counts(y_val, rf_val_pred, gat_val_pred, fusion_val_pred)["GAT_TP_among_RF_FN"],
            "Fusion_True_Among_RF_FN": overlap_counts(y_val, rf_val_pred, gat_val_pred, fusion_val_pred)["Fusion_TP_among_RF_FN"],
            "RF_FN_Illicit_Validation": int(((y_val == 1) & (rf_val_pred == 0)).sum()),
        }
        validation_record.update(distribution_stats(rf_val, y_val, "RF"))
        validation_record.update(distribution_stats(p_gat_val, y_val, "GAT"))
        validation_record.update(distribution_stats(p_fusion_val, y_val, "Fusion"))
        validation_rows.append(validation_record)

    # All alpha/threshold choices are now verified and locked for all five
    # seeds. Only now access Test labels/probabilities for diagnostics.
    y_test = y_all[test]
    rf_test = np.asarray(rf.predict_proba(x_scaled[test])[:, list(rf.classes_).index(1)], dtype=np.float64)
    rf_test_pred, rf_test_metrics = metrics(y_test, rf_test, rf_threshold)
    test_cache = {}
    for seed in SEEDS:
        y_gat_check, p_gat_test = infer_test(models[seed], data, device)
        if not np.array_equal(y_gat_check, y_test):
            raise RuntimeError("Test node ordering differs for GAT seed {}.".format(seed))
        current = val_cache[seed]
        alpha, threshold = current["alpha"], current["fusion_threshold"]
        gat_test_pred, gat_test_metrics = metrics(y_test, p_gat_test, current["gat_threshold"])
        p_fusion_test = (1.0 - alpha) * rf_test + alpha * p_gat_test
        fusion_test_pred, fusion_test_metrics = metrics(y_test, p_fusion_test, threshold)
        test_cache[seed] = {"p_gat_test": p_gat_test, "p_fusion_test": p_fusion_test,
                            "gat_pred": gat_test_pred, "fusion_pred": fusion_test_pred,
                            "gat_metrics": gat_test_metrics, "fusion_metrics": fusion_test_metrics}
        overlap_rows.append({
            "Seed": seed, "Split": "Test", "Alpha": alpha,
            "RF_Threshold": float(rf_threshold), "GAT_Threshold": current["gat_threshold"],
            "Fusion_Threshold": threshold,
            **overlap_counts(y_test, rf_test_pred, gat_test_pred, fusion_test_pred),
        })
        if seed == 999:
            confusion_rows.extend([
                confusion_row("Test", seed, "RF-only", y_test, rf_test_pred, float(rf_threshold), 0.0),
                confusion_row("Test", seed, "GAT-only", y_test, gat_test_pred, current["gat_threshold"], 1.0),
                confusion_row("Test", seed, "RF + GAT fusion", y_test, fusion_test_pred, threshold, alpha),
            ])

    # Test metrics are checked against the previously locked table only after
    # this post-hoc diagnostic pass; no parameter selection is done here.
    stability = pd.read_csv(STABILITY_CSV).set_index("Seed")
    for seed in SEEDS:
        test_metrics = test_cache[seed]["fusion_metrics"]
        prior = stability.loc[seed]
        for key, actual, expected in (
            ("Test F1", test_metrics["Illicit_F1"], prior["Test_Illicit_F1"]),
            ("Test PR-AUC", test_metrics["PR_AUC"], prior["Test_PR_AUC"]),
            ("Test Precision", test_metrics["Illicit_Precision"], prior["Test_Illicit_Precision"]),
            ("Test Recall", test_metrics["Illicit_Recall"], prior["Test_Illicit_Recall"]),
        ):
            if not math.isclose(float(actual), float(expected), rel_tol=1e-6, abs_tol=1e-6):
                raise RuntimeError("Diagnostics Test {} mismatch for seed {}.".format(key, seed))

    val_diag = pd.DataFrame(validation_rows).sort_values("Seed")
    val_diag.to_csv(OUTPUT_DIR / "late_fusion_validation_diagnostics.csv", index=False)
    overlap_df = pd.DataFrame(overlap_rows).sort_values(["Split", "Seed"])
    overlap_df.to_csv(OUTPUT_DIR / "late_fusion_error_overlap.csv", index=False)
    pd.DataFrame(confusion_rows).to_csv(OUTPUT_DIR / "late_fusion_seed999_confusion_matrix.csv", index=False)
    plot_alpha_curves(alpha_recomputed)
    plot_seed999_distributions(y_val, rf_val, val_cache[999]["p_gat_val"], val_cache[999]["p_fusion_val"])
    write_reports(val_diag, overlap_df, pd.DataFrame(confusion_rows), stability, rf_val_metrics,
                  rf_test_metrics, rf_threshold, saved_grid)
    print("[diagnostics saved] {}".format(OUTPUT_DIR), flush=True)


def plot_alpha_curves(grids):
    fig, ax = plt.subplots(figsize=(8.5, 5.2))
    colors = {42: "#0891B2", 100: "#8B5CF6", 2024: "#F59E0B", 777: "#16A34A", 999: "#EF4444"}
    for seed in SEEDS:
        grid = grids[seed].sort_values("Alpha")
        ax.plot(grid["Alpha"], grid["Validation_Illicit_F1"], marker="o",
                linewidth=1.8 if seed == 999 else 1.2,
                color=colors[seed], alpha=1.0 if seed == 999 else 0.72,
                label="Seed {}{}".format(seed, " (focus)" if seed == 999 else ""))
    chosen = grids[999].sort_values(["Validation_Illicit_F1", "Validation_PR_AUC", "Alpha"],
                                    ascending=[False, False, True]).iloc[0]
    ax.scatter([chosen["Alpha"]], [chosen["Validation_Illicit_F1"]], s=100,
               facecolors="none", edgecolors="#991B1B", linewidths=2, zorder=5)
    ax.set_title("RF + GAT · Validation F1 by fixed alpha grid")
    ax.set_xlabel("GAT weight α")
    ax.set_ylabel("Validation Illicit F1 (threshold tuned on Validation)")
    ax.set_xticks(ALPHAS)
    ax.set_ylim(0.75, 1.0)
    ax.grid(alpha=0.25)
    ax.legend(frameon=False, ncol=2)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "late_fusion_validation_alpha_curves.png", dpi=170)
    plt.close(fig)


def plot_seed999_distributions(y_val, rf_prob, gat_prob, fusion_prob):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8), sharey=True)
    colors = {"RF": "#2563EB", "GAT seed 999": "#EF4444", "Fusion α=0.05": "#8B5CF6"}
    series = {"RF": rf_prob, "GAT seed 999": gat_prob, "Fusion α=0.05": fusion_prob}
    for ax, label, code in ((axes[0], "Licit", 0), (axes[1], "Illicit", 1)):
        for name, prob in series.items():
            ax.hist(prob[y_val == code], bins=np.linspace(0, 1, 31), density=True,
                    histtype="step", linewidth=2, color=colors[name], label=name)
        ax.set_title("Validation probability distribution · {}".format(label))
        ax.set_xlabel("P(Illicit)")
        ax.grid(alpha=0.2)
    axes[0].set_ylabel("Density")
    axes[1].legend(frameon=False)
    fig.suptitle("Seed 999 · RF vs GAT vs locked late fusion (Validation only)")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "late_fusion_probability_distributions.png", dpi=170)
    plt.close(fig)


def write_reports(val_diag, overlap, confusion, stability, rf_val_metrics,
                  rf_test_metrics, rf_threshold, saved_grid):
    val999 = val_diag[val_diag.Seed == 999].iloc[0]
    s999 = stability.loc[999]
    c999 = confusion.set_index("Model")
    rf_cm = c999.loc["RF-only"]
    gat_cm = c999.loc["GAT-only"]
    fusion_cm = c999.loc["RF + GAT fusion"]
    seed999_val_error = overlap[(overlap.Seed == 999) & (overlap.Split == "Validation")].iloc[0]
    seed999_test_error = overlap[(overlap.Seed == 999) & (overlap.Split == "Test")].iloc[0]
    selected_grid = saved_grid[(saved_grid.Seed == 999) if "Seed" in saved_grid else (saved_grid.GNN == "GAT_seed999")].sort_values("Alpha")

    stability_val_rows = []
    for _, row in val_diag.sort_values("Seed").iterrows():
        stability_val_rows.append("| {} | {:.2f} | {:.2f} | {:.4f} | {:.4f} | {:.4f} | {:.4f} | {:.4f} | {:.4f} |".format(
            int(row.Seed), row.Fusion_Alpha, row.Fusion_Threshold,
            row.GAT_Validation_F1, row.GAT_Validation_PR_AUC,
            row.Fusion_Validation_F1, row.Fusion_Validation_PR_AUC,
            row.Pearson_RF_GAT_Probability, row.Spearman_RF_GAT_Probability))
    stability_csv = pd.read_csv(STABILITY_DIR / "late_fusion_gat_summary.csv")
    fusion_summary = stability_csv[stability_csv.Variant == "RF + GAT late fusion"].iloc[0]
    val_f1_mean, val_f1_std = val_diag["Fusion_Validation_F1"].mean(), val_diag["Fusion_Validation_F1"].std(ddof=1)
    val_pr_mean, val_pr_std = val_diag["Fusion_Validation_PR_AUC"].mean(), val_diag["Fusion_Validation_PR_AUC"].std(ddof=1)
    pearson_mean, pearson_std = val_diag["Pearson_RF_GAT_Probability"].mean(), val_diag["Pearson_RF_GAT_Probability"].std(ddof=1)
    spearman_mean, spearman_std = val_diag["Spearman_RF_GAT_Probability"].mean(), val_diag["Spearman_RF_GAT_Probability"].std(ddof=1)
    improved = int((pd.read_csv(STABILITY_DIR / "late_fusion_gat_all_seeds.csv")["Delta_F1_vs_RF"] > 0).sum())
    declined = int((pd.read_csv(STABILITY_DIR / "late_fusion_gat_all_seeds.csv")["Delta_F1_vs_RF"] < 0).sum())
    all_errors = overlap[overlap.Split == "Test"]

    seed_report = [
        "# Chẩn đoán Late Fusion seed 999",
        "",
        "**Phạm vi:** phân tích hậu nghiệm; không huấn luyện model, không đổi alpha/threshold, không tìm kiếm lại trên Test. Kết quả Test chỉ mô tả cấu hình đã khóa từ thí nghiệm trước.",
        "",
        "## Kiểm tra tính nhất quán",
        "",
        "- Cùng RF AF tái tạo, scaler Train-only, node order, class mapping và split thời gian. GAT checkpoint từng seed khớp metadata và Validation CSV Temporal v2.",
        "- Alpha/threshold được đọc từ kết quả đã khóa và được tái tính bằng cùng lưới cố định. Test metrics tái tạo khớp CSV late-fusion 5 seeds.",
        "- Seed 999 cấu hình cố định: α={:.2f}, threshold Fusion={:.2f}; RF threshold={:.2f}; GAT standalone threshold={:.2f}.".format(
            val999["Fusion_Alpha"], val999["Fusion_Threshold"], rf_threshold, val999["GAT_Threshold"]),
        "",
        "## Validation: seed 999 và các seed khác",
        "",
        "| Seed | α | threshold | GAT F1 | GAT PR-AUC | Fusion F1 | Fusion PR-AUC | Pearson | Spearman |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ] + stability_val_rows + [
        "",
        "Seed 999 GAT standalone Validation F1={:.4f}, PR-AUC={:.4f}; đây không phải seed yếu trên Validation. Fusion F1={:.4f} so với RF-only F1={:.4f}, chênh lệch chỉ {:+.4f}; PR-AUC chênh lệch {:+.4f}. Alpha và threshold cùng được chọn trên Validation nên gain nhỏ này có nguy cơ selection bias.".format(
            val999["GAT_Validation_F1"], val999["GAT_Validation_PR_AUC"],
            val999["Fusion_Validation_F1"], val999["RF_Validation_F1"],
            val999["Fusion_Val_Delta_F1_vs_RF"],
            val999["Fusion_Validation_PR_AUC"] - val999["RF_Validation_PR_AUC"]),
        "",
        "## Seed 999: lưới alpha Validation",
        "",
        "| α | threshold | Precision | Recall | F1 | PR-AUC |",
        "|---:|---:|---:|---:|---:|---:|",
    ]
    for _, row in selected_grid.iterrows():
        seed_report.append("| {:.2f} | {:.2f} | {:.4f} | {:.4f} | {:.4f} | {:.4f} |".format(
            row.Alpha, row.Threshold_Validation, row.Validation_Illicit_Precision,
            row.Validation_Illicit_Recall, row.Validation_Illicit_F1, row.Validation_PR_AUC))
    seed_report += [
        "",
        "- α=0 (RF-only) Validation F1={:.4f}. α=0.05 được chọn vì F1 cao nhất trong lưới theo quy tắc đã định; chênh lệch so với α=0 chỉ {:+.4f}, không lớn về thực tế. Threshold Fusion 0.38 thấp hơn RF threshold 0.44; lựa chọn này có thể làm quyết định dương tính nhạy hơn, nhưng không chứng minh nguyên nhân Test giảm.".format(
            float(selected_grid[selected_grid.Alpha == 0.0].iloc[0].Validation_Illicit_F1),
            val999["Fusion_Val_Delta_F1_vs_RF"]),
        "",
        "## Xác suất và tương quan trên Validation",
        "",
        "- Seed 999 Pearson corr(P_RF, P_GAT)={:.4f}; Spearman={:.4f}. Across five seeds, Pearson mean±std={:.4f}±{:.4f}, Spearman={:.4f}±{:.4f}. Tương quan cao nghĩa là hai bộ điểm thường cùng biến thiên; không loại trừ một số giao dịch bổ sung.".format(
            val999["Pearson_RF_GAT_Probability"], val999["Spearman_RF_GAT_Probability"],
            pearson_mean, pearson_std, spearman_mean, spearman_std),
        "",
        "| P(Illicit) trên Validation, seed 999 | Nhãn Licit mean±std | Nhãn Illicit mean±std |",
        "|---|---:|---:|",
        "| RF | {:.4f} ± {:.4f} | {:.4f} ± {:.4f} |".format(
            val999["RF_P_Licit_Mean"], val999["RF_P_Licit_Std"], val999["RF_P_Illicit_Mean"], val999["RF_P_Illicit_Std"]),
        "| GAT | {:.4f} ± {:.4f} | {:.4f} ± {:.4f} |".format(
            val999["GAT_P_Licit_Mean"], val999["GAT_P_Licit_Std"], val999["GAT_P_Illicit_Mean"], val999["GAT_P_Illicit_Std"]),
        "| Fusion | {:.4f} ± {:.4f} | {:.4f} ± {:.4f} |".format(
            val999["Fusion_P_Licit_Mean"], val999["Fusion_P_Licit_Std"], val999["Fusion_P_Illicit_Mean"], val999["Fusion_P_Illicit_Std"]),
        "- Các mean/std xác suất theo nhãn Licit/Illicit được lưu theo từng seed trong `late_fusion_validation_diagnostics.csv`; biểu đồ phân phối tập trung vào seed 999 và chỉ dùng Validation.",
        "",
        "## Overlap lỗi Validation",
        "",
        "- RF bỏ sót {} Illicit; GAT standalone nhận diện đúng {} trong số đó; Fusion nhận diện đúng {} ở alpha/threshold đã chọn.".format(
            int(seed999_val_error["RF_FN_Illicit"]), int(seed999_val_error["GAT_TP_among_RF_FN"]),
            int(seed999_val_error["Fusion_TP_among_RF_FN"])),
        "- RF đúng nhưng GAT sai: {}; RF sai nhưng GAT đúng: {}. RF đúng nhưng Fusion sai: {}; RF sai nhưng Fusion sửa đúng: {}.".format(
            int(seed999_val_error["RF_correct_GAT_wrong"]), int(seed999_val_error["RF_wrong_GAT_correct"]),
            int(seed999_val_error["RF_correct_Fusion_wrong"]), int(seed999_val_error["RF_wrong_Fusion_correct"])),
        "",
        "## Test seed 999: chỉ mô tả cấu hình đã khóa",
        "",
        "| Model | α | threshold | TN | FP | FN | TP | Precision | Recall | F1 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for _, row in confusion.iterrows():
        tp, fp, fn = int(row.TP), int(row.FP), int(row.FN)
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        seed_report.append("| {} | {:.2f} | {:.2f} | {} | {} | {} | {} | {:.4f} | {:.4f} | {:.4f} |".format(
            row.Model, row.Alpha, row.Threshold, tp * 0 + int(row.TN), fp, fn, tp, precision, recall, f1))
    seed_report += [
        "",
        "- RF Test F1={:.4f}, Fusion Test F1={:.4f} (Δ={:+.4f}); Precision thay đổi {:+.4f}, Recall {:+.4f}. Chênh lệch số lỗi: FP RF={} → Fusion={} (Δ={:+d}); FN RF={} → Fusion={} (Δ={:+d}).".format(
            float(rf_test_metrics["Illicit_F1"]), float(s999["Test_Illicit_F1"]), float(s999["Delta_F1_vs_RF"]),
            float(s999["Test_Illicit_Precision"] - rf_test_metrics["Illicit_Precision"]),
            float(s999["Test_Illicit_Recall"] - rf_test_metrics["Illicit_Recall"]),
            int(rf_cm.FP), int(fusion_cm.FP), int(fusion_cm.FP - rf_cm.FP),
            int(rf_cm.FN), int(fusion_cm.FN), int(fusion_cm.FN - rf_cm.FN)),
        "- GAT standalone nhận diện đúng {} trong 302 Illicit mà RF bỏ sót; Fusion giữ lại {} trường hợp đó. Fusion tạo {} false positive mới và sửa {} RF false positive ở cấu hình đã khóa. Seed999 Fusion PR-AUC {:.4f} so với RF {:.4f}; thứ hạng xác suất không suy giảm rõ, nhưng điểm quyết định tạo nhiều FP hơn. Không thể quy nguyên nhân chỉ cho threshold vì alpha và xác suất cũng khác.".format(
            int(seed999_test_error["GAT_TP_among_RF_FN"]), int(seed999_test_error["Fusion_TP_among_RF_FN"]),
            int(seed999_test_error["Fusion_new_FP_vs_RF"]), int(seed999_test_error["Fusion_fixed_RF_FP"]),
            float(s999["Test_PR_AUC"]), float(rf_test_metrics["PR_AUC"])),
        "- RF đúng nhưng Fusion sai: {}; RF sai nhưng Fusion sửa đúng: {}. GAT standalone threshold={:.2f}; fusion dùng alpha={:.2f}, threshold={:.2f}. Test không được dùng để thử threshold khác.".format(
            int(seed999_test_error["RF_correct_Fusion_wrong"]),
            int(seed999_test_error["RF_wrong_Fusion_correct"]),
            float(gat_cm.Threshold), float(fusion_cm.Alpha), float(fusion_cm.Threshold)),
        "",
        "## Độ ổn định và kết luận",
        "",
        "- Late Fusion Test F1 mean±std={:.4f}±{:.4f}; Validation F1 mean±std={:.4f}±{:.4f}. RF F1 cố định={:.4f}; fusion cao hơn ở {}/5 seed, thấp hơn ở {}/5. Paired ΔF1 mean±std={:+.4f}±{:.4f}.".format(
            fusion_summary["Test_F1_Mean"], fusion_summary["Test_F1_Std"],
            val_f1_mean, val_f1_std, float(rf_test_metrics["Illicit_F1"]),
            int(fusion_summary["Seeds_Better_Than_RF"]), int(fusion_summary["Seeds_Worse_Than_RF"]),
            fusion_summary["Delta_F1_vs_RF_Mean"], fusion_summary["Delta_F1_vs_RF_Std"]),
        "- Seed 999 không có dấu hiệu yếu rõ trên Validation: GAT Validation F1 cao nhất trong nhóm seed; alpha fusion nhỏ và validation gain gần 0. Sự giảm Test gắn với kết quả vận hành cụ thể: precision giảm và số FP tăng so với RF, trong khi Recall tăng nhẹ và FN giảm nhẹ.",
        "- Giả thuyết hợp lý nhưng chưa chứng minh: temporal distribution/calibration shift làm threshold đã chọn trên Validation kém phù hợp hơn ở Test; alpha nhỏ khiến Fusion vẫn gần RF, còn threshold 0.38 khác RF 0.44. Muốn phân biệt nguyên nhân cần dữ liệu tương lai độc lập hoặc phân tích calibration đã định trước.",
        "- GAT có một lượng bổ sung trên Validation (nhận diện một số RF FN), nhưng tương quan xác suất cao và Validation F1 gain chỉ rất nhỏ. Lợi ích không ổn định đủ để chọn làm phương pháp chính đã xác nhận; nên trình bày Late Fusion là phương pháp kết hợp thử nghiệm.",
        "- Không kiểm định thống kê coi năm seed là năm Test độc lập. Test đã được quan sát; toàn bộ Test diagnostics là post-hoc.",
        ""]
    (OUTPUT_DIR / "late_fusion_seed999_analysis.md").write_text("\n".join(seed_report), encoding="utf-8")

    stability_report = [
        "# Stability report — RF AF + GAT AF Late Fusion",
        "",
        "## Validation summary",
        "",
        "- Fusion Validation F1 mean±std {:.4f}±{:.4f}; PR-AUC {:.4f}±{:.4f}. RF-GAT probability Pearson {:.4f}±{:.4f}; Spearman {:.4f}±{:.4f}.".format(
            val_f1_mean, val_f1_std, val_pr_mean, val_pr_std, pearson_mean, pearson_std, spearman_mean, spearman_std),
        "- Alpha/threshold per seed: " + "; ".join("{}: α={:.2f}, t={:.2f}".format(
            int(row.Seed), row.Fusion_Alpha, row.Fusion_Threshold) for _, row in val_diag.sort_values("Seed").iterrows()),
        "",
        "## Test stability summary",
        "",
        "- Fusion Test F1 mean±std {:.4f}±{:.4f}; PR-AUC {:.4f}±{:.4f}. Fixed RF Test F1 {:.4f}, PR-AUC {:.4f}.".format(
            fusion_summary["Test_F1_Mean"], fusion_summary["Test_F1_Std"],
            fusion_summary["Test_PR_AUC_Mean"], fusion_summary["Test_PR_AUC_Std"],
            float(rf_test_metrics["Illicit_F1"]), float(rf_test_metrics["PR_AUC"])),
        "- F1 higher than RF: {}/5; lower: {}/5. Paired ΔF1 mean±std {:+.4f}±{:.4f}.".format(
            int(fusion_summary["Seeds_Better_Than_RF"]), int(fusion_summary["Seeds_Worse_Than_RF"]),
            fusion_summary["Delta_F1_vs_RF_Mean"], fusion_summary["Delta_F1_vs_RF_Std"]),
        "- Fusion FP/FN transitions across seeds (Test): {} RF-correct→Fusion-wrong cases mean per seed; {} RF-wrong→Fusion-correct cases mean per seed.".format(
            all_errors["RF_correct_Fusion_wrong"].mean(), all_errors["RF_wrong_Fusion_correct"].mean()),
        "",
        "## Conclusions",
        "",
        "Observed: GAT sometimes corrects RF errors on Validation, but probability scores are strongly correlated; selected validation gains are small. The fusion F1 advantage is seed-sensitive: seed 999 is the sole Test regression, with a precision/false-positive penalty.",
        "Possible but unconfirmed explanation: time distribution and probability calibration shift between steps 31–34 and Test steps 35–49. These observations do not establish that alpha or threshold alone caused the regression.",
        "Recommendation: keep RF as the established baseline and describe RF+GAT as an exploratory late-fusion method, not the confirmed main method. A new independent temporal holdout or a pre-registered future-period study is needed for confirmation.",
        "",
        "All Test results are exploratory/post-hoc. The five GAT seeds share one Test split and one fixed RF; do not treat them as five independent Test datasets or run statistical significance tests on that assumption.",
        ""]
    (OUTPUT_DIR / "late_fusion_stability_report.md").write_text("\n".join(stability_report), encoding="utf-8")


if __name__ == "__main__":
    main()
