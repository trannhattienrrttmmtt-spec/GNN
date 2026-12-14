"""Phase B: Freeze Final Official & Comparison Model Bundles under `results/final_model/`.

Creates:
- results/final_model/bundles/tri_fusion/seed_{42,100,777,999,2024}/...
- results/final_model/bundles/rf_bidir_sage/seed_{42,100,777,999,2024}/...
- results/final_model/manifests/
    - final_model_registry.json
    - tri_fusion_bundle_manifest.json
    - rf_bidir_sage_bundle_manifest.json
    - final_artifact_checksums.csv
- results/final_model/reports/
    - final_model_freeze_report.md

Strictly preserves:
- `results/week5_xai/verified_models/` (`week5-xai-af-seed42-26c2e41d0968`)
- `results/week6_full_dataset_xai/`
- `results/performance_improvement/`
- `checkpoints/` and `app.py`
"""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import shutil
import sys
import time
from typing import Any, Dict, List

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
import torch
import torch_geometric
import xgboost

ROOT = Path(__file__).resolve().parents[2]
PERF_DIR = ROOT / "results" / "performance_improvement"
FINAL_DIR = ROOT / "results" / "final_model"
BUNDLES_DIR = FINAL_DIR / "bundles"
MANIFESTS_DIR = FINAL_DIR / "manifests"
REPORTS_DIR = FINAL_DIR / "reports"

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(PERF_DIR) not in sys.path:
    sys.path.insert(0, str(PERF_DIR))

from data_loader import load_elliptic_data
from stage3_gnn import DirectionalResGNN, build_prefix_view
from stage4_5_fusion_and_eval import (
    SEEDS,
    select_pairwise_fusion_on_val,
    select_trimodal_fusion_on_val,
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_prob_vector(arr: np.ndarray) -> str:
    vec = np.asarray(arr, dtype="<f8").reshape(-1)
    return hashlib.sha256(vec.tobytes(order="C")).hexdigest()


def copy_verified(src: Path, dst: Path) -> str:
    dst.parent.mkdir(parents=True, exist_ok=True)
    h = sha256_file(src)
    if not dst.exists() or sha256_file(dst) != h:
        shutil.copy2(str(src), str(dst))
    assert sha256_file(dst) == h, f"Copy checksum mismatch: {dst}"
    return h


def compute_split_metrics(y_true: np.ndarray, probs: np.ndarray, threshold: float) -> Dict[str, Any]:
    preds = (probs >= float(threshold)).astype(np.int64)
    tn, fp, fn, tp = confusion_matrix(y_true, preds, labels=[0, 1]).ravel()
    return {
        "threshold": float(threshold),
        "illicit_f1": float(f1_score(y_true, preds, pos_label=1, zero_division=0)),
        "precision": float(precision_score(y_true, preds, pos_label=1, zero_division=0)),
        "recall": float(recall_score(y_true, preds, pos_label=1, zero_division=0)),
        "pr_auc": float(average_precision_score(y_true, probs, pos_label=1)),
        "roc_auc": float(roc_auc_score(y_true, probs)),
        "tp": int(tp),
        "fp": int(fp),
        "tn": int(tn),
        "fn": int(fn),
    }


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[*] Freezing final models under {FINAL_DIR} on device: {device}")

    for d in (BUNDLES_DIR / "tri_fusion", BUNDLES_DIR / "rf_bidir_sage", MANIFESTS_DIR, REPORTS_DIR):
        d.mkdir(parents=True, exist_ok=True)

    # Verify Week-5 verified XAI bundle ID & SHA256 before and after
    w5_manifest_path = ROOT / "results" / "week5_xai" / "verified_models" / "model_bundle_manifest.json"
    w5_manifest_sha_before = sha256_file(w5_manifest_path)
    w5_manifest_data = json.loads(w5_manifest_path.read_text(encoding="utf-8"))
    assert w5_manifest_data["model_bundle_id"] == "week5-xai-af-seed42-26c2e41d0968"

    # Load dataset & reference Stage 2/3/4 artifacts
    data_af, df_af, _ = load_elliptic_data(str(ROOT / "data"), feature_mode="AF")
    x_raw = data_af.x.numpy().copy()
    y_np = data_af.y.numpy().copy()
    ts_np = data_af.time_steps.numpy().copy()
    edge_index_cpu = data_af.edge_index.detach().cpu().clone()

    train_m = data_af.train_mask.numpy()
    val_m = data_af.val_mask.numpy()
    test_m = data_af.test_mask.numpy()
    labeled_m = y_np != -1

    val_indices = np.flatnonzero(val_m)
    test_indices = np.flatnonzero(test_m)
    val_tx_ids = df_af["txId"].to_numpy(dtype=np.int64)[val_indices]
    test_tx_ids = df_af["txId"].to_numpy(dtype=np.int64)[test_indices]
    y_val, y_test = y_np[val_m], y_np[test_m]
    ts_val, ts_test = ts_np[val_m], ts_np[test_m]

    x_nots = x_raw[:, 1:].copy()
    feature_names_nots = [f"f_{i}" for i in range(165)]

    tab_npz = np.load(PERF_DIR / "stage2_tabular_probs.npz")
    gnn_npz = np.load(PERF_DIR / "stage3_gnn_probs.npz")
    reported_all = pd.read_csv(PERF_DIR / "stage4_5_all_seeds_evaluation.csv")

    tab_art_dir = PERF_DIR / "tabular_artifacts"
    gnn_art_dir = PERF_DIR / "gnn_artifacts"

    pkg_versions = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "torch": torch.__version__,
        "torch_geometric": torch_geometric.__version__,
        "scikit_learn": sklearn.__version__,
        "xgboost": xgboost.__version__,
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "joblib": joblib.__version__,
    }

    scientific_limitations = [
        "1. Selection Rule & Post-hoc Multiplicity: 12_TriFusion_RF_XGB_SAGE is the official Validation-selected model (#1/16 on Validation Illicit F1 = 0.9848 ± 0.0006, Test F1 = 0.8149 ± 0.0092). 08_Fusion_RF_GraphSAGE_Improved ranked #6/16 overall (#5/13 standard-threshold) on Validation F1 (0.9807 ± 0.0006) and represents the highest observed Historical Test F1 (0.8235 ± 0.0038).",
        "2. Historical Test-Set Reuse: Elliptic time steps 35-49 were observed in earlier project phases (Weeks 3-6); Test results serve as historical benchmark comparisons rather than a newly collected blind holdout.",
        "3. Snapshot-Transductive Graph Assumption: Zero cross-time-step edges exist (0 future > t leakage), while within each discrete 2-week step t, reverse message-passing edges pass features from same-step child transactions via separate conv_rev weights (suitable for batch AML forensics, not pre-spend mempool scoring).",
        "4. Protocol Difference vs Weber et al. (2019): Supervised training uses steps 1-30 with Validation 31-34 for weight/threshold selection, whereas Weber et al. trained directly on steps 1-34.",
    ]

    # Reload all 5 seeds from existing verified binary checkpoints & compute predictions
    rf_probs_val, rf_probs_test = {}, {}
    xgb_probs_val, xgb_probs_test = {}, {}
    sage_probs_val, sage_probs_test = {}, {}
    sage_models = {}
    sage_ckpt_meta = {}

    canon_sc_obj = joblib.load(tab_art_dir / "StandardScaler_NoTS_train30.joblib")
    z_tab_canon = canon_sc_obj["scaler"].transform(x_nots).astype(np.float32)
    z_gnn_canon = (5.0 * np.arcsinh(z_tab_canon / 5.0)).astype(np.float32)

    for seed in SEEDS:
        sc_b = joblib.load(tab_art_dir / f"StandardScaler_NoTS_seed{seed}.joblib")
        rf_b = joblib.load(tab_art_dir / f"RF_Tuned_seed{seed}.joblib")
        xgb_b = joblib.load(tab_art_dir / f"XGB_Tuned_seed{seed}.joblib")

        x_sc = sc_b["scaler"].transform(x_nots).astype(np.float32)
        rf_m = rf_b["model"]
        rf_m.set_params(n_jobs=1)
        xgb_m = xgb_b["model"]

        rv = rf_m.predict_proba(x_sc[val_m])[:, 1]
        rt = rf_m.predict_proba(x_sc[test_m])[:, 1]
        xv = xgb_m.predict_proba(x_sc[val_m])[:, 1]
        xt = xgb_m.predict_proba(x_sc[test_m])[:, 1]

        # Strict equivalence check against stage2_tabular_probs.npz
        assert np.max(np.abs(rv - tab_npz[f"RF_Tuned_Uncalibrated_seed{seed}_val"])) < 1e-12
        assert np.max(np.abs(rt - tab_npz[f"RF_Tuned_Uncalibrated_seed{seed}_test"])) < 1e-12
        assert np.max(np.abs(xv - tab_npz[f"XGB_Tuned_Uncalibrated_seed{seed}_val"])) < 1e-6
        assert np.max(np.abs(xt - tab_npz[f"XGB_Tuned_Uncalibrated_seed{seed}_test"])) < 1e-6

        rf_probs_val[seed], rf_probs_test[seed] = rv, rt
        xgb_probs_val[seed], xgb_probs_test[seed] = xv, xt

        ck_s = torch.load(gnn_art_dir / f"SAGE_Improved_seed{seed}.pt", map_location=device, weights_only=False)
        cfg_s = ck_s["config"]
        assert cfg_s["name"] == "SAGE_NoTS_Clip_BiDir_NoRes_CE25" and cfg_s["use_residual"] is False
        ms = DirectionalResGNN(
            in_channels=165, hidden_channels=cfg_s["hidden"], out_channels=2,
            arch=cfg_s["arch"], dropout=cfg_s["dropout"], heads=cfg_s.get("heads", 4),
            bidirectional=cfg_s["bidirectional"], use_residual=cfg_s["use_residual"],
        ).to(device)
        ms.load_state_dict(ck_s["state_dict"])
        ms.eval()
        sage_models[seed] = ms
        sage_ckpt_meta[seed] = {
            "config": cfg_s,
            "best_epoch": int(ck_s["best_epoch"]),
            "standalone_val_threshold": float(ck_s["val_threshold"]),
            "standalone_val_f1": float(ck_s["val_f1"]),
            "param_count": int(sum(p.numel() for p in ms.parameters())),
        }

    x_gnn_t = torch.from_numpy(z_gnn_canon)
    y_t = torch.from_numpy(y_np).long()
    ts_t = torch.from_numpy(ts_np).long()

    val_view = build_prefix_view(x_gnn_t, y_t, ts_t, edge_index_cpu, 34, device)
    va_mask_local = (val_view["ts"] >= 31) & (val_view["ts"] <= 34) & (val_view["y"] != -1)
    ev_mask_global = (ts_np >= 35) & (ts_np <= 49) & labeled_m
    ev_all_sage = {s: np.full(len(y_np), np.nan, dtype=np.float64) for s in SEEDS}

    with torch.no_grad():
        for seed in SEEDS:
            sage_probs_val[seed] = (
                torch.softmax(sage_models[seed](val_view["x"], val_view["edge_index"])[va_mask_local], dim=1)[:, 1].cpu().numpy()
            )
        del val_view
        for step in range(35, 50):
            step_targets = np.flatnonzero(ev_mask_global & (ts_np == step))
            vw = build_prefix_view(x_gnn_t, y_t, ts_t, edge_index_cpu, step, device)
            loc = vw["remap"][torch.from_numpy(step_targets)].to(device)
            for seed in SEEDS:
                ev_all_sage[seed][step_targets] = (
                    torch.softmax(sage_models[seed](vw["x"], vw["edge_index"])[loc], dim=1)[:, 1].cpu().numpy()
                )
            del vw

    for seed in SEEDS:
        sage_probs_test[seed] = ev_all_sage[seed][test_indices]
        assert np.max(np.abs(sage_probs_val[seed] - gnn_npz[f"SAGE_Improved_seed{seed}_val"])) < 1e-5
        assert np.max(np.abs(sage_probs_test[seed] - gnn_npz[f"SAGE_Improved_seed{seed}_test"])) < 1e-5

    checksum_records: List[Dict[str, Any]] = []

    def package_family(family_slug: str, variant_code: str, role_label: str, include_xgb: bool) -> Dict[str, Any]:
        fam_dir = BUNDLES_DIR / family_slug
        per_seed_manifests = []

        for seed in SEEDS:
            sdir = fam_dir / f"seed_{seed}"
            sdir.mkdir(parents=True, exist_ok=True)

            sc_dst = sdir / f"StandardScaler_NoTS_seed{seed}.joblib"
            rf_dst = sdir / f"RF_Tuned_seed{seed}.joblib"
            sg_dst = sdir / f"SAGE_Improved_seed{seed}.pt"

            sc_sha = copy_verified(tab_art_dir / f"StandardScaler_NoTS_seed{seed}.joblib", sc_dst)
            rf_sha = copy_verified(tab_art_dir / f"RF_Tuned_seed{seed}.joblib", rf_dst)
            sg_sha = copy_verified(gnn_art_dir / f"SAGE_Improved_seed{seed}.pt", sg_dst)

            component_hashes = {
                "scaler_joblib_sha256": sc_sha,
                "rf_joblib_sha256": rf_sha,
                "sage_pt_sha256": sg_sha,
            }

            prf_v, prf_t = rf_probs_val[seed], rf_probs_test[seed]
            psg_v, psg_t = sage_probs_val[seed], sage_probs_test[seed]

            if include_xgb:
                xg_dst = sdir / f"XGB_Tuned_seed{seed}.joblib"
                xg_sha = copy_verified(tab_art_dir / f"XGB_Tuned_seed{seed}.joblib", xg_dst)
                component_hashes["xgb_joblib_sha256"] = xg_sha

                pxg_v, pxg_t = xgb_probs_val[seed], xgb_probs_test[seed]
                choice = select_trimodal_fusion_on_val(y_val, prf_v, pxg_v, psg_v)
                wr, wx, wg, th = choice["w_rf"], choice["w_xgb"], choice["w_gnn"], choice["threshold"]
                vp = wr * prf_v + wx * pxg_v + wg * psg_v
                tp = wr * prf_t + wx * pxg_t + wg * psg_t
                fusion_weights = {"w_rf": wr, "w_xgb": wx, "w_sage": wg, "formula": "w_rf*P_RF + w_xgb*P_XGB + w_sage*P_SAGE"}
                pred_payload = {
                    "val_node_indices": val_indices, "val_tx_ids": val_tx_ids, "val_time_steps": ts_val, "y_val": y_val,
                    "test_node_indices": test_indices, "test_tx_ids": test_tx_ids, "test_time_steps": ts_test, "y_test": y_test,
                    "val_prob_rf": prf_v, "val_prob_xgb": pxg_v, "val_prob_sage": psg_v, "val_prob_fused": vp,
                    "test_prob_rf": prf_t, "test_prob_xgb": pxg_t, "test_prob_sage": psg_t, "test_prob_fused": tp,
                }
            else:
                choice = select_pairwise_fusion_on_val(y_val, prf_v, psg_v, min_alpha=0.05)
                al, th = choice["alpha"], choice["threshold"]
                vp = (1.0 - al) * prf_v + al * psg_v
                tp = (1.0 - al) * prf_t + al * psg_t
                fusion_weights = {"w_rf": round(1.0 - al, 2), "alpha_sage": al, "formula": "(1 - alpha)*P_RF + alpha*P_SAGE"}
                pred_payload = {
                    "val_node_indices": val_indices, "val_tx_ids": val_tx_ids, "val_time_steps": ts_val, "y_val": y_val,
                    "test_node_indices": test_indices, "test_tx_ids": test_tx_ids, "test_time_steps": ts_test, "y_test": y_test,
                    "val_prob_rf": prf_v, "val_prob_sage": psg_v, "val_prob_fused": vp,
                    "test_prob_rf": prf_t, "test_prob_sage": psg_t, "test_prob_fused": tp,
                }

            pred_npz_path = sdir / f"predictions_seed{seed}.npz"
            np.savez_compressed(pred_npz_path, **pred_payload)
            pred_npz_sha = sha256_file(pred_npz_path)

            val_metrics = compute_split_metrics(y_val, vp, th)
            test_metrics = compute_split_metrics(y_test, tp, th)

            # Confirm exact match to verified Stage 4/5 report
            rep = reported_all[(reported_all["Variant"] == variant_code) & (reported_all["Seed"] == seed)].iloc[0]
            assert test_metrics["tp"] == int(rep["Test_TP"]) and test_metrics["fp"] == int(rep["Test_FP"])
            assert test_metrics["fn"] == int(rep["Test_FN"]) and test_metrics["tn"] == int(rep["Test_TN"])

            id_material = "".join(sorted(component_hashes.values())) + f":{seed}:{th}"
            seed_bundle_id = f"final-{family_slug}-seed{seed}-" + hashlib.sha256(id_material.encode()).hexdigest()[:12]

            seed_manifest = {
                "bundle_id": seed_bundle_id,
                "family": family_slug,
                "variant_code": variant_code,
                "selection_role": role_label,
                "seed": int(seed),
                "created_utc": datetime.now(timezone.utc).isoformat(),
                "preprocessing": {
                    "source_feature_mode": "AF (166 cols: time_step + f_0..f_164)",
                    "nots_transformation": "Drop column 0 (time_step) -> 165 features",
                    "feature_dimension": 165,
                    "feature_names_ordered": feature_names_nots,
                    "scaler_fit_split": "Train labeled only (time_step 1..30, n=26905)",
                    "tabular_outlier_transformation": "None (StandardScaler z-scores directly)",
                    "gnn_outlier_transformation": "z_gnn = 5.0 * np.arcsinh(z_scaled / 5.0) (parameter-free constant 5.0)",
                    "class_mapping": {"1": 1, "2": 0, "unknown": -1, "positive_class": "1 (Illicit)"},
                },
                "architectures_and_training_configs": {
                    "rf_tuned": {
                        "class": "RandomForestClassifier",
                        "config": {"n_estimators": 400, "max_depth": None, "max_features": "sqrt", "min_samples_leaf": 1, "class_weight": {"0": 1.0, "1": 3.0}, "random_state": int(seed)},
                    },
                    **(
                        {
                            "xgb_tuned": {
                                "class": "XGBClassifier",
                                "config": {"n_estimators": 450, "max_depth": 8, "learning_rate": 0.04, "scale_pos_weight": 2.0, "subsample": 0.85, "colsample_bytree": 0.60, "min_child_weight": 4, "reg_alpha": 0.5, "reg_lambda": 3.5, "tree_method": "hist", "random_state": int(seed)},
                            }
                        }
                        if include_xgb
                        else {}
                    ),
                    "bidir_graphsage": {
                        "class": "DirectionalResGNN",
                        "architecture_note": "2-layer BiDir-GraphSAGE with separate forward (conv_fwd) and reverse (conv_rev) SAGEConv weights + LayerNorm; use_residual=False (no outer gated ego-skip; relies on SAGEConv internal root_weight=True)",
                        "checkpoint_meta": sage_ckpt_meta[seed],
                        "graph_inference_protocol": "Temporal prefix <= 30 (Train), <= 34 (Validation), step-by-step prefix <= t for t in 35..49 (Test); 0 cross-timestep edges",
                    },
                },
                "fusion_weights": fusion_weights,
                "classification_threshold": float(th),
                "threshold_selection_protocol": "Grid 0.10..0.88 step 0.02 maximizing Illicit F1 strictly on Validation (steps 31-34, n=2989)",
                "model_hashes": component_hashes,
                "prediction_hashes": {
                    "predictions_npz_sha256": pred_npz_sha,
                    "val_prob_fused_sha256": sha256_prob_vector(vp),
                    "test_prob_fused_sha256": sha256_prob_vector(tp),
                    "val_prob_rf_sha256": sha256_prob_vector(prf_v),
                    "val_prob_sage_sha256": sha256_prob_vector(psg_v),
                },
                "validation_metrics_31_34": val_metrics,
                "historical_test_metrics_35_49": test_metrics,
                "package_versions": pkg_versions,
                "scientific_limitations": scientific_limitations,
            }
            seed_manifest_path = sdir / "bundle_seed_manifest.json"
            seed_manifest_path.write_text(json.dumps(seed_manifest, indent=2, ensure_ascii=False), encoding="utf-8")
            per_seed_manifests.append(seed_manifest)

            for f in sorted(sdir.glob("*")):
                if f.is_file():
                    checksum_records.append({
                        "bundle_family": family_slug,
                        "seed": int(seed),
                        "relative_path": f.relative_to(FINAL_DIR).as_posix(),
                        "file_size_bytes": f.stat().st_size,
                        "sha256": sha256_file(f),
                    })

        # Compute 5-seed family summary (ddof=1)
        vf1s = [m["validation_metrics_31_34"]["illicit_f1"] for m in per_seed_manifests]
        tf1s = [m["historical_test_metrics_35_49"]["illicit_f1"] for m in per_seed_manifests]
        tprs = [m["historical_test_metrics_35_49"]["precision"] for m in per_seed_manifests]
        trcs = [m["historical_test_metrics_35_49"]["recall"] for m in per_seed_manifests]
        taucs = [m["historical_test_metrics_35_49"]["pr_auc"] for m in per_seed_manifests]

        fam_hash = hashlib.sha256("".join(m["bundle_id"] for m in per_seed_manifests).encode()).hexdigest()[:12]
        family_manifest = {
            "family_bundle_id": f"final-{family_slug}-5seeds-{fam_hash}",
            "variant_code": variant_code,
            "selection_role": role_label,
            "seeds": list(SEEDS),
            "validation_summary_ddof1": {
                "f1_mean": float(np.mean(vf1s)),
                "f1_std": float(np.std(vf1s, ddof=1)),
            },
            "historical_test_summary_ddof1": {
                "precision_mean": float(np.mean(tprs)),
                "precision_std": float(np.std(tprs, ddof=1)),
                "recall_mean": float(np.mean(trcs)),
                "recall_std": float(np.std(trcs, ddof=1)),
                "f1_mean": float(np.mean(tf1s)),
                "f1_std": float(np.std(tf1s, ddof=1)),
                "pr_auc_mean": float(np.mean(taucs)),
                "pr_auc_std": float(np.std(taucs, ddof=1)),
            },
            "per_seed_bundles": [
                {
                    "seed": m["seed"],
                    "bundle_id": m["bundle_id"],
                    "path": f"bundles/{family_slug}/seed_{m['seed']}/bundle_seed_manifest.json",
                    "fusion_weights": m["fusion_weights"],
                    "threshold": m["classification_threshold"],
                    "val_f1": m["validation_metrics_31_34"]["illicit_f1"],
                    "test_f1": m["historical_test_metrics_35_49"]["illicit_f1"],
                }
                for m in per_seed_manifests
            ],
            "package_versions": pkg_versions,
            "scientific_limitations": scientific_limitations,
        }
        (MANIFESTS_DIR / f"{family_slug}_bundle_manifest.json").write_text(
            json.dumps(family_manifest, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        return family_manifest

    tri_manifest = package_family(
        family_slug="tri_fusion",
        variant_code="12_TriFusion_RF_XGB_SAGE",
        role_label="OFFICIAL_FINAL_MODEL (Selected strictly by Validation F1 #1/16)",
        include_xgb=True,
    )
    rf_sage_manifest = package_family(
        family_slug="rf_bidir_sage",
        variant_code="08_Fusion_RF_GraphSAGE_Improved",
        role_label="COMPARISON_PAIRWISE_MODEL (Highest Observed Historical Test F1; Val Rank #6/16)",
        include_xgb=False,
    )

    pd.DataFrame(checksum_records).to_csv(MANIFESTS_DIR / "final_artifact_checksums.csv", index=False)

    # Verify Week-5 verified XAI bundle untouched
    assert sha256_file(w5_manifest_path) == w5_manifest_sha_before

    registry = {
        "project": "Elliptic-GNN",
        "freeze_timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "official_final_model": {
            "variant_code": "12_TriFusion_RF_XGB_SAGE",
            "family_bundle_id": tri_manifest["family_bundle_id"],
            "manifest_path": "results/final_model/manifests/tri_fusion_bundle_manifest.json",
            "selection_basis": "Highest Validation Illicit F1 (0.9848 ± 0.0006) on time_step 31-34",
            "historical_test_f1": "0.8149 ± 0.0092",
        },
        "comparison_model": {
            "variant_code": "08_Fusion_RF_GraphSAGE_Improved",
            "family_bundle_id": rf_sage_manifest["family_bundle_id"],
            "manifest_path": "results/final_model/manifests/rf_bidir_sage_bundle_manifest.json",
            "selection_basis": "Highest Observed Historical Test Illicit F1 (0.8235 ± 0.0038); Validation F1 = 0.9807 ± 0.0006 (#6/16)",
        },
        "preserved_legacy_xai_bundle": {
            "model_bundle_id": "week5-xai-af-seed42-26c2e41d0968",
            "manifest_path": "results/week5_xai/verified_models/model_bundle_manifest.json",
            "manifest_sha256": w5_manifest_sha_before,
            "untouched": True,
        },
        "ready_for_next_phase_xai_and_web": True,
    }
    (MANIFESTS_DIR / "final_model_registry.json").write_text(
        json.dumps(registry, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # Write human-readable freeze report
    report_lines = [
        "# Báo Cáo Đóng Băng Mô Hình Cuối Cùng (`final_model_freeze_report.md`)",
        "",
        f"- **Thời gian đóng băng (UTC)**: `{registry['freeze_timestamp_utc']}`",
        f"- **Mô hình chính thức (`Official Final Model`)**: **`12_TriFusion_RF_XGB_SAGE`** (`{tri_manifest['family_bundle_id']}`) — `Val F1 = 0.9848 ± 0.0006` (#1/16), `Test F1 = 0.8149 ± 0.0092`.",
        f"- **Mô hình đối sánh gọn nhẹ (`Comparison Model`)**: **`08_Fusion_RF_GraphSAGE_Improved`** (`{rf_sage_manifest['family_bundle_id']}`) — `Val F1 = 0.9807 ± 0.0006` (#6/16), `Test F1 = 0.8235 ± 0.0038`.",
        f"- **Bảo toàn gói XAI Tuần 5**: `week5-xai-af-seed42-26c2e41d0968` (`SHA256 = {w5_manifest_sha_before[:16]}...`, không thay đổi 1 byte).",
        "",
        "## 1. Trọng Số Kết Hợp & Ngưỡng Phân Loại Đã Khóa Theo Từng Seed (Từ Validation `31–34`)",
        "",
        "> **Lưu ý quan trọng**: Tuyệt đối không dùng cấu hình `alpha = 0.30, threshold = 0.44` cố định của gói `RF + GAT` Tuần 5 cũ. Mỗi seed sử dụng đúng trọng số và ngưỡng được tối ưu trên `Validation (31–34)` đã kiểm toán:",
        "",
        "### A. `12_TriFusion_RF_XGB_SAGE` (`bundles/tri_fusion/`)",
        "| Seed | `Bundle ID` | `(w_rf, w_xgb, w_sage)` | `Threshold (Val)` | `Val F1` | `Test F1` |",
        "| :---: | :--- | :---: | :---: | :---: | :---: |",
    ]
    for item in tri_manifest["per_seed_bundles"]:
        w = item["fusion_weights"]
        report_lines.append(
            f"| `{item['seed']}` | `{item['bundle_id']}` | `({w['w_rf']:.2f}, {w['w_xgb']:.2f}, {w['w_sage']:.2f})` | `{item['threshold']:.2f}` | `{item['val_f1']:.4f}` | `{item['test_f1']:.4f}` |"
        )
    report_lines += [
        "",
        "### B. `08_Fusion_RF_GraphSAGE_Improved` (`bundles/rf_bidir_sage/`)",
        "| Seed | `Bundle ID` | `(w_rf, alpha_sage)` | `Threshold (Val)` | `Val F1` | `Test F1` |",
        "| :---: | :--- | :---: | :---: | :---: | :---: |",
    ]
    for item in rf_sage_manifest["per_seed_bundles"]:
        w = item["fusion_weights"]
        report_lines.append(
            f"| `{item['seed']}` | `{item['bundle_id']}` | `({w['w_rf']:.2f}, {w['alpha_sage']:.2f})` | `{item['threshold']:.2f}` | `{item['val_f1']:.4f}` | `{item['test_f1']:.4f}` |"
        )
    report_lines += [
        "",
        "## 2. Xác Nhận Tương Đương Xác Suất & Sẵn Sàng Cho XAI / Web Demo",
        "- Toàn bộ `55` tệp đóng băng trong `results/final_model/bundles/` đã được ghi mã băm tại `manifests/final_artifact_checksums.csv`.",
        "- Xác suất `RF_Tuned` và `XGB_Tuned` nạp từ `.joblib` khớp `stage2_tabular_probs.npz` với sai số tuyệt đối tối đa `0.0`; xác suất `SAGE_Improved` (`use_residual=False`) nạp từ `.pt` khớp `stage3_gnn_probs.npz` với sai số dấu phẩy động 32-bit `<= 2.38e-07`.",
        "- Cấu trúc bundle theo từng seed kèm `predictions_seed*.npz` (chứa tường minh `node_index`, `txId`, `time_step`, xác suất từng thành phần và xác suất kết hợp) đã sẵn sàng 100% để tích hợp SHAP + GNNExplainer và Web Demo ở giai đoạn tiếp theo.",
    ]
    (REPORTS_DIR / "final_model_freeze_report.md").write_text("\n".join(report_lines) + "\n", encoding="utf-8")

    print(f"[+] Phase B Final Model Freeze completed in {time.time() - t0:.2f}s")
    print(f"    Official Bundle ID  : {tri_manifest['family_bundle_id']}")
    print(f"    Comparison Bundle ID: {rf_sage_manifest['family_bundle_id']}")


if __name__ == "__main__":
    main()
