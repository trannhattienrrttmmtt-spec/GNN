"""Post-hoc, no-retraining ablation of saved AF GraphSAGE/RF/XGBoost artifacts.

The first run defaults to seed 42 as a reproduction gate. Use ``--all`` only
after that gate passes. Test labels are used solely for final metrics; all
thresholds are selected on Validation using the project's existing helper.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import joblib
import numpy as np
import pandas as pd
import torch

from data_loader import load_elliptic_data
from evaluate import evaluate_predictions, find_best_threshold
from models import GNNModel
from run_gnn import _collect_temporal_embeddings


ROOT = Path(__file__).resolve().parent
ARTIFACT_DIR = ROOT / "checkpoints" / "week4_temporal_v2"
RESULT_DIR = ROOT / "results" / "week4_temporal_v2"
OUTPUT_DIR = RESULT_DIR / "hybrid_ablation"
V2_RESULTS = RESULT_DIR / "week4_gnn_v2_all_seeds.csv"
SEEDS = (42, 100, 2024, 777, 999)
BLEND_RF_WEIGHT = 0.65
BLEND_XGB_WEIGHT = 0.35
EMBEDDING_SCALE = 0.25
METRIC_NAMES = (
    "Illicit_Precision", "Illicit_Recall", "Illicit_F1", "PR_AUC",
)
VARIANTS = ("RF-only", "XGB-only", "Blend 0.65 RF + 0.35 XGBoost")


def _read_artifacts(seed: int):
    hybrid_path = ARTIFACT_DIR / "AF_sage_hybrid_seed{}.joblib".format(seed)
    if not hybrid_path.is_file():
        raise FileNotFoundError("Missing Hybrid artifact: {}".format(hybrid_path))
    hybrid = joblib.load(hybrid_path)
    if not isinstance(hybrid, dict) or not {"rf", "xgb", "metadata"}.issubset(hybrid):
        raise ValueError("{} must contain rf, xgb and metadata.".format(hybrid_path.name))
    md = hybrid["metadata"]
    required = ("feature_mode", "seed", "threshold", "val_f1",
                "threshold_source", "gnn_encoder_checkpoint", "configuration")
    missing = [key for key in required if key not in md]
    if missing:
        raise ValueError("{} metadata is missing: {}".format(hybrid_path.name, missing))
    if md["feature_mode"] != "AF" or int(md["seed"]) != seed:
        raise ValueError("Hybrid artifact mode/seed mismatch in {}.".format(hybrid_path.name))
    if md["threshold_source"] != "Validation steps 31-34":
        raise ValueError("Unexpected threshold source in {}: {}".format(
            hybrid_path.name, md["threshold_source"]))

    try:
        config = json.loads(md["configuration"])
    except (TypeError, json.JSONDecodeError) as exc:
        raise ValueError("Invalid training configuration in {}.".format(hybrid_path.name)) from exc
    if config.get("feature_mode") != "AF" or int(config.get("feature_dim", -1)) != 166:
        raise ValueError("Hybrid config does not specify AF/166 features.")
    if int(config.get("seed", -1)) != seed or config.get("model_type") != "sage":
        raise ValueError("Hybrid config seed or GraphSAGE model type does not match.")
    if not math.isclose(float(config.get("embedding_scale", float("nan"))), EMBEDDING_SCALE):
        raise ValueError("Unrecognized embedding scale in hybrid metadata.")
    if "0.65 RF + 0.35 XGBoost" not in config.get("hybrid", ""):
        raise ValueError("Blend weights are not documented as 0.65/0.35.")

    encoder_raw = Path(str(md["gnn_encoder_checkpoint"]))
    encoder_path = encoder_raw if encoder_raw.is_absolute() else ROOT / encoder_raw
    if not encoder_path.is_file():
        raise FileNotFoundError("Metadata encoder checkpoint is missing: {}".format(encoder_path))
    encoder = torch.load(str(encoder_path), map_location="cpu", weights_only=False)
    if not isinstance(encoder, dict) or not {"state_dict", "metadata"}.issubset(encoder):
        raise ValueError("Invalid encoder checkpoint format: {}".format(encoder_path.name))
    emd = encoder["metadata"]
    for key, expected in (("model_type", "sage"), ("feature_mode", "AF"),
                          ("seed", seed), ("in_channels", 166), ("hidden_channels", 96)):
        if emd.get(key) != expected:
            raise ValueError("Encoder metadata {}={!r}; expected {!r}.".format(
                key, emd.get(key), expected))
    if not emd.get("temporal_safe"):
        raise ValueError("Encoder is not marked temporal_safe.")
    if emd.get("preprocessing_fit_split") != "Train":
        raise ValueError("Encoder scaler was not documented as Train-fitted.")
    if len(emd.get("scaler_mean", [])) != 166 or len(emd.get("scaler_scale", [])) != 166:
        raise ValueError("Encoder checkpoint does not contain a 166-feature scaler.")
    if hybrid["rf"].__class__.__name__ != "RandomForestClassifier":
        raise TypeError("Saved rf estimator is not RandomForestClassifier.")
    if hybrid["xgb"].__class__.__name__ != "XGBClassifier":
        raise TypeError("Saved xgb estimator is not XGBClassifier.")
    for name in ("rf", "xgb"):
        estimator = hybrid[name]
        if int(getattr(estimator, "n_features_in_", -1)) != 262:
            raise ValueError("{} expects {} columns; expected 166 raw + 96 embedding = 262.".format(
                name, getattr(estimator, "n_features_in_", None)))
        if list(np.asarray(estimator.classes_).tolist()) != [0, 1]:
            raise ValueError("{} class order is not [Licit=0, Illicit=1].".format(name))
    return hybrid, encoder, encoder_path


def _make_inputs(data, x_raw: np.ndarray, encoder: dict, device: torch.device):
    metadata = encoder["metadata"]
    # Reuse the exact scaler arrays persisted by the trained encoder. The tree
    # models were trained on raw node features followed by scaled embeddings.
    mean = np.asarray(metadata["scaler_mean"], dtype=np.float64)
    scale = np.asarray(metadata["scaler_scale"], dtype=np.float64)
    if x_raw.shape[1] != len(mean) or not np.isfinite(scale).all() or np.any(scale <= 0):
        raise ValueError("Raw AF feature matrix is incompatible with saved scaler.")
    data.x = torch.from_numpy(((x_raw - mean) / scale).astype(np.float32))
    model = GNNModel(
        in_channels=int(metadata["in_channels"]),
        hidden_channels=int(metadata["hidden_channels"]),
        out_channels=int(metadata["out_channels"]),
        model_type=metadata["model_type"],
        dropout=float(metadata["dropout"]),
        heads=int(metadata.get("heads", 4)),
    ).to(device)
    model.load_state_dict(encoder["state_dict"], strict=True)
    model.eval()
    with torch.no_grad():
        embeddings = _collect_temporal_embeddings(model, data, device)
    if embeddings.shape != (data.num_nodes, 96) or not np.isfinite(embeddings).all():
        raise ValueError("Temporal embeddings have invalid shape or non-finite values.")
    hybrid_x = np.hstack([x_raw, embeddings * EMBEDDING_SCALE]).astype(np.float32, copy=False)
    if hybrid_x.shape[1] != 262:
        raise ValueError("Recreated hybrid feature matrix has {} columns, expected 262.".format(
            hybrid_x.shape[1]))
    return hybrid_x


def _positive_probability(estimator, matrix: np.ndarray) -> np.ndarray:
    classes = np.asarray(estimator.classes_)
    positive = np.flatnonzero(classes == 1)
    if len(positive) != 1:
        raise ValueError("Cannot find unique Illicit=1 probability column.")
    probabilities = np.asarray(estimator.predict_proba(matrix)[:, int(positive[0])], dtype=np.float64)
    if not np.isfinite(probabilities).all() or np.any((probabilities < 0) | (probabilities > 1)):
        raise ValueError("Estimator produced invalid probabilities.")
    return probabilities


def _score_seed(seed: int, data, x_raw: np.ndarray, device: torch.device,
                reference: pd.DataFrame) -> Tuple[List[dict], dict]:
    artifact, encoder, encoder_path = _read_artifacts(seed)
    hybrid_x = _make_inputs(data, x_raw, encoder, device)
    val_mask = data.val_mask.detach().cpu().numpy()
    test_mask = data.test_mask.detach().cpu().numpy()
    y = data.y.detach().cpu().numpy()
    if not val_mask.any() or not test_mask.any():
        raise ValueError("Validation or Test split has no labeled nodes.")
    val_x, test_x = hybrid_x[val_mask], hybrid_x[test_mask]
    y_val, y_test = y[val_mask], y[test_mask]

    rf_val = _positive_probability(artifact["rf"], val_x)
    xgb_val = _positive_probability(artifact["xgb"], val_x)
    rf_test = _positive_probability(artifact["rf"], test_x)
    xgb_test = _positive_probability(artifact["xgb"], test_x)
    probs = {
        "RF-only": (rf_val, rf_test),
        "XGB-only": (xgb_val, xgb_test),
        VARIANTS[2]: (
            BLEND_RF_WEIGHT * rf_val + BLEND_XGB_WEIGHT * xgb_val,
            BLEND_RF_WEIGHT * rf_test + BLEND_XGB_WEIGHT * xgb_test,
        ),
    }
    rows = []
    variant_metrics = {}
    for variant, (p_val, p_test) in probs.items():
        threshold, val_f1 = find_best_threshold(y_val, p_val)
        test_pred = (p_test >= threshold).astype(np.int64)
        metrics = evaluate_predictions(y_test, test_pred, p_test)
        row = {
            "Feature_Mode": "AF",
            "Seed": int(seed),
            "Variant": variant,
            "Threshold": float(threshold),
            "Validation_F1": float(val_f1),
            "Illicit_Precision": float(metrics["Illicit_Precision"]),
            "Illicit_Recall": float(metrics["Illicit_Recall"]),
            "Illicit_F1": float(metrics["Illicit_F1"]),
            "PR_AUC": float(metrics["PR_AUC"]),
            "TP_Illicit": int(metrics["TP_Illicit"]),
            "FP_FalseAlarm": int(metrics["FP_FalseAlarm"]),
            "FN_Missed": int(metrics["FN_Missed"]),
            "Status": "Post-hoc ablation; Test previously observed",
            "Hybrid_Artifact": str((ARTIFACT_DIR / "AF_sage_hybrid_seed{}.joblib".format(seed)).relative_to(ROOT)),
            "Encoder_Checkpoint": str(encoder_path.relative_to(ROOT)),
        }
        rows.append(row)
        variant_metrics[variant] = (float(threshold), float(val_f1), metrics, p_val, p_test)

    blend_result = variant_metrics[VARIANTS[2]]
    if not math.isclose(blend_result[0], float(artifact["metadata"]["threshold"]),
                        rel_tol=0.0, abs_tol=1e-9):
        raise RuntimeError("Seed-{} recreated Validation threshold differs from artifact metadata.".format(seed))
    if not math.isclose(blend_result[1], float(artifact["metadata"]["val_f1"]),
                        rel_tol=1e-6, abs_tol=1e-6):
        raise RuntimeError("Seed-{} recreated Validation F1 differs from artifact metadata.".format(seed))

    # Mandatory reproduction gate: original saved Blend row must match before
    # any other seed is summarized. Comparison uses no threshold or weight from Test.
    if seed == 42:
        saved = reference[(reference["Model"] == "Hybrid GraphSAGE + RF/XGBoost")
                          & (reference["Feature_Mode"] == "AF")
                          & (reference["Seed"].astype(int) == seed)]
        if len(saved) != 1:
            raise ValueError("Expected exactly one seed-42 Hybrid AF row in the v2 CSV.")
        saved_row = saved.iloc[0]
        blend = variant_metrics[VARIANTS[2]]
        comparisons = {
            "Threshold": (blend[0], float(saved_row["Threshold"])),
            "Validation_F1": (blend[1], float(saved_row["Val_F1"])),
            "Illicit_Precision": (float(blend[2]["Illicit_Precision"]), float(saved_row["Illicit_Precision"])),
            "Illicit_Recall": (float(blend[2]["Illicit_Recall"]), float(saved_row["Illicit_Recall"])),
            "Illicit_F1": (float(blend[2]["Illicit_F1"]), float(saved_row["Illicit_F1"])),
            "PR_AUC": (float(blend[2]["PR_AUC"]), float(saved_row["PR_AUC"])),
        }
        mismatches = {k: values for k, values in comparisons.items()
                      if not math.isclose(values[0], values[1], rel_tol=1e-6, abs_tol=1e-6)}
        if mismatches:
            raise RuntimeError("Seed-42 Blend reproduction failed; stopping before remaining seeds. "
                               "Recreated vs CSV: {}".format(mismatches))
    return rows, {"seed": seed, "encoder": str(encoder_path), "blend_threshold": variant_metrics[VARIANTS[2]][0],
                  "blend_val_f1": variant_metrics[VARIANTS[2]][1],
                  "blend_test_f1": float(variant_metrics[VARIANTS[2]][2]["Illicit_F1"])}


def _summary_table(results: pd.DataFrame) -> pd.DataFrame:
    metrics = ("Threshold", "Validation_F1", "Illicit_Precision", "Illicit_Recall", "Illicit_F1", "PR_AUC")
    rows = []
    for variant in VARIANTS:
        subset = results[results["Variant"] == variant]
        row = {"Variant": variant, "Seeds": int(subset["Seed"].nunique())}
        for metric in metrics:
            vals = pd.to_numeric(subset[metric], errors="coerce")
            row[metric + "_Mean"] = float(vals.mean())
            row[metric + "_Std"] = float(vals.std(ddof=1)) if len(vals) > 1 else float("nan")
        rows.append(row)
    return pd.DataFrame(rows)


def _write_report(results: pd.DataFrame, summary: pd.DataFrame, gate: dict) -> None:
    lines = [
        "# Hybrid GraphSAGE AF Ablation",
        "",
        "**Protocol:** Post-hoc ablation. Blend Test results had been observed before this analysis. "
        "No model was retrained, no blend weight was selected from Test, and each variant threshold "
        "was selected using Validation steps 31–34 only.",
        "",
        "## Artifact and reproduction check",
        "",
        "- Evaluated seeds: {}".format(", ".join(map(str, sorted(results["Seed"].unique())))),
        "- Per seed, the saved `.joblib` contains RF and XGBoost estimators and metadata pointing to a matching GraphSAGE encoder.",
        "- Estimator input: 166 raw AF features in `data_loader.py` order followed by 96 GraphSAGE embeddings scaled by 0.25 (262 columns total).",
        "- GraphSAGE inputs use the Train-fitted scaler persisted in the encoder checkpoint. Embeddings follow the stored temporal prefix protocol.",
        "- Seed-42 Blend reproduced the v2 CSV row: threshold {:.2f}, Validation F1 {:.6f}, Test F1 {:.6f}.".format(
            gate["blend_threshold"], gate["blend_val_f1"], gate["blend_test_f1"]),
        "",
        "## Mean ± standard deviation",
        "",
        "| Variant | Seeds | Precision | Recall | Illicit F1 | PR-AUC | Threshold |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for _, row in summary.iterrows():
        lines.append("| {} | {} | {:.4f} ± {:.4f} | {:.4f} ± {:.4f} | {:.4f} ± {:.4f} | {:.4f} ± {:.4f} | {:.2f} ± {:.2f} |".format(
            row["Variant"], int(row["Seeds"]), row["Illicit_Precision_Mean"], row["Illicit_Precision_Std"],
            row["Illicit_Recall_Mean"], row["Illicit_Recall_Std"], row["Illicit_F1_Mean"], row["Illicit_F1_Std"],
            row["PR_AUC_Mean"], row["PR_AUC_Std"], row["Threshold_Mean"], row["Threshold_Std"]))
    paired = results.pivot(index="Seed", columns="Variant", values=["Illicit_F1", "PR_AUC"])
    lines += ["", "## Paired component differences from the Blend", "",
              "Positive values mean that standalone component exceeds the Blend for that metric on the same seed; "
              "these are descriptive post-hoc comparisons, not independent confirmation.", "",
              "| Variant minus Blend | Δ Illicit F1 mean ± std | Δ PR-AUC mean ± std |", "|---|---:|---:|"]
    blend_name = VARIANTS[2]
    for variant in VARIANTS[:2]:
        df1 = paired[("Illicit_F1", variant)] - paired[("Illicit_F1", blend_name)]
        dpr = paired[("PR_AUC", variant)] - paired[("PR_AUC", blend_name)]
        lines.append("| {} | {:.4f} ± {:.4f} | {:.4f} ± {:.4f} |".format(
            variant, df1.mean(), df1.std(ddof=1) if len(df1) > 1 else float("nan"),
            dpr.mean(), dpr.std(ddof=1) if len(dpr) > 1 else float("nan")))
    rf_row = summary[summary["Variant"] == VARIANTS[0]].iloc[0]
    xgb_row = summary[summary["Variant"] == VARIANTS[1]].iloc[0]
    blend_row = summary[summary["Variant"] == VARIANTS[2]].iloc[0]
    xgb_f1_delta = xgb_row["Illicit_F1_Mean"] - blend_row["Illicit_F1_Mean"]
    blend_pr_delta = blend_row["PR_AUC_Mean"] - xgb_row["PR_AUC_Mean"]
    lines += ["", "## Findings from these five post-hoc seeds", "",
              "- RF-only is {:.4f} mean Test F1, {:.4f} below Blend; its F1 std is {:.4f} (the lowest of the three), so it is the most stable by F1 in this small paired set.".format(
                  rf_row["Illicit_F1_Mean"], blend_row["Illicit_F1_Mean"] - rf_row["Illicit_F1_Mean"], rf_row["Illicit_F1_Std"]),
              "- XGB-only is {:.4f} mean Test F1, {:.4f} above Blend; Blend has {:.4f} higher mean PR-AUC than XGB-only. Therefore the blend did not improve thresholded F1 over XGB-only on average, while its ranking metric was slightly higher.".format(
                  xgb_row["Illicit_F1_Mean"], xgb_f1_delta, blend_pr_delta),
              "- XGB-only has the largest cross-seed variability (F1 std {:.4f}, PR-AUC std {:.4f}); Blend is intermediate (F1 std {:.4f}, PR-AUC std {:.4f}). These differences are descriptive and do not establish which method generalizes best beyond this already-observed Test set.".format(
                  xgb_row["Illicit_F1_Std"], xgb_row["PR_AUC_Std"], blend_row["Illicit_F1_Std"], blend_row["PR_AUC_Std"]),
              ""]
    lines += ["", "## Interpretation limits", "",
              "- A component contributes positively to the Blend only if its paired results support that claim; the blended probabilities are nonlinear after thresholding, so standalone F1 is not an additive contribution.",
              "- The five seeds share one fixed Test split and the Blend Test result was already observed. Treat all Test comparisons here as post-hoc diagnostics, not a fresh unbiased model-selection result.",
              "- Full per-seed values and confusion counts are in `hybrid_ablation_all_seeds.csv`.", ""]
    (OUTPUT_DIR / "hybrid_ablation_report.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--all", action="store_true", help="After seed 42 passes the reproduction gate, evaluate all other AF seeds.")
    parser.add_argument("--seed", type=int, choices=SEEDS, default=42, help="Evaluate one seed; default is the seed-42 reproduction gate.")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu", help="Device used only for embedding inference.")
    args = parser.parse_args()
    if args.all and args.seed != 42:
        parser.error("--all always runs seed 42 first as the reproduction gate.")
    if not args.all and args.seed != 42:
        parser.error("A single-seed run is reserved for the seed-42 reproduction gate; use --all for the complete ablation.")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA was requested but is unavailable.")
    if not V2_RESULTS.is_file():
        raise FileNotFoundError("Reference v2 results are missing: {}".format(V2_RESULTS))
    reference = pd.read_csv(V2_RESULTS)
    data, _, _ = load_elliptic_data(data_dir=str(ROOT / "data"), feature_mode="AF")
    x_raw = data.x.detach().cpu().numpy().copy()
    device = torch.device(args.device)
    seeds = SEEDS if args.all else (args.seed,)
    all_rows = []
    gate = None
    for seed in seeds:
        print("[ablation] Loading saved AF artifacts and extracting temporal embeddings for seed {} on {}...".format(seed, device))
        rows, seed_info = _score_seed(seed, data, x_raw, device, reference)
        all_rows.extend(rows)
        if seed == 42:
            gate = seed_info
            print("[gate passed] Seed 42 Blend matches saved v2 CSV (threshold {:.2f}, Test F1 {:.6f}).".format(
                gate["blend_threshold"], gate["blend_test_f1"]))
        for row in rows:
            print("  {}: Val F1={:.4f} threshold={:.2f}; Test F1={:.4f}, PR-AUC={:.4f}".format(
                row["Variant"], row["Validation_F1"], row["Threshold"], row["Illicit_F1"], row["PR_AUC"]))

    results = pd.DataFrame(all_rows)
    summary = _summary_table(results)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    results.to_csv(OUTPUT_DIR / "hybrid_ablation_all_seeds.csv", index=False)
    summary.to_csv(OUTPUT_DIR / "hybrid_ablation_summary.csv", index=False)
    _write_report(results, summary, gate)
    print("[saved] {}".format(OUTPUT_DIR))


if __name__ == "__main__":
    main()
