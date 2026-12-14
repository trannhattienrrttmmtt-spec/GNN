"""Stages 4 & 5: Multi-Model Fusion, Leak-Free Temporal OOF Stacking, and Comprehensive Evaluation.

Strict Selection Rule:
- Every fusion weight (alpha), meta-learner parameter, and decision threshold is chosen ONLY using
  Train (<= 30) and Validation (31..34).
- Test (35..49) is evaluated strictly once per locked configuration to produce unbiased reporting tables,
  confusion matrices, and per-time-step drift curves.
"""
from __future__ import annotations

import json
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, confusion_matrix, f1_score
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data_loader import load_elliptic_data
from evaluate import evaluate_predictions


OUT_DIR = Path(__file__).resolve().parent
SEEDS = (42, 100, 777, 999, 2024)
THRESH_GRID = np.round(np.arange(0.10, 0.90, 0.02), 2)
ALPHA_GRID = np.round(np.arange(0.00, 1.01, 0.05), 2)


def _logit(p: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    clipped = np.clip(p, eps, 1.0 - eps)
    return np.log(clipped / (1.0 - clipped))


def select_best_threshold(y_val: np.ndarray, val_probs: np.ndarray) -> tuple[float, float]:
    best_th = 0.50
    best_f1 = -1.0
    for th in THRESH_GRID:
        preds = (val_probs >= th).astype(np.int64)
        score = float(f1_score(y_val, preds, pos_label=1, zero_division=0))
        if score > best_f1 + 1e-12 or (
            abs(score - best_f1) <= 1e-12 and abs(th - 0.50) < abs(best_th - 0.50)
        ):
            best_f1 = score
            best_th = float(th)
    return best_th, best_f1


def prior_adjusted_val_f1(y_val: np.ndarray, preds: np.ndarray, licit_weight: float) -> float:
    """Importance-weighted F1 on Validation correcting for Val's 17.00% illicit spike back to Train's 10.98% base rate.
    Uses ONLY Train (1..30) and Validation (31..34) label counts — zero Test data.
    """
    tp = float(((y_val == 1) & (preds == 1)).sum())
    fn = float(((y_val == 1) & (preds == 0)).sum())
    fp_adj = licit_weight * float(((y_val == 0) & (preds == 1)).sum())
    denom = 2.0 * tp + fp_adj + fn
    return (2.0 * tp / denom) if denom > 0 else 0.0


def select_prior_adjusted_threshold(
    y_val: np.ndarray, val_probs: np.ndarray, licit_weight: float
) -> tuple[float, float]:
    best_th = 0.50
    best_f1 = -1.0
    for th in THRESH_GRID:
        preds = (val_probs >= th).astype(np.int64)
        score = prior_adjusted_val_f1(y_val, preds, licit_weight)
        if score > best_f1 + 1e-12 or (
            abs(score - best_f1) <= 1e-12 and abs(th - 0.50) < abs(best_th - 0.50)
        ):
            best_f1 = score
            best_th = float(th)
    return best_th, best_f1


def select_pairwise_fusion_on_val(
    y_val: np.ndarray, p1_val: np.ndarray, p2_val: np.ndarray, min_alpha: float = 0.0
) -> dict:
    """Select alpha in (1 - alpha)*p1 + alpha*p2 and threshold strictly on Validation (31..34).
    Tie-break: Validation F1 -> Validation PR-AUC -> smaller alpha.
    """
    best = None
    for alpha in ALPHA_GRID:
        if alpha < min_alpha - 1e-9:
            continue
        blended = (1.0 - alpha) * p1_val + alpha * p2_val
        th, vf1 = select_best_threshold(y_val, blended)
        vpr = float(average_precision_score(y_val, blended))
        cand = (round(vf1, 6), round(vpr, 6), -float(alpha))
        if best is None or cand > best["key"]:
            best = {
                "key": cand,
                "alpha": float(alpha),
                "threshold": float(th),
                "val_f1": float(vf1),
                "val_pr_auc": float(vpr),
            }
    assert best is not None
    return best


def select_trimodal_fusion_on_val(
    y_val: np.ndarray, p_rf: np.ndarray, p_xgb: np.ndarray, p_gnn: np.ndarray
) -> dict:
    """Select (w_rf, w_xgb, w_gnn) on simplex (step 0.05) + threshold strictly on Validation."""
    best = None
    steps = np.round(np.arange(0.0, 1.01, 0.05), 2)
    for w_gnn in np.round(np.arange(0.05, 0.55, 0.05), 2):
        rem = round(1.0 - float(w_gnn), 2)
        for w_xgb in steps:
            if w_xgb > rem + 1e-9:
                continue
            w_rf = round(rem - float(w_xgb), 2)
            if w_rf < -1e-9:
                continue
            blended = w_rf * p_rf + w_xgb * p_xgb + w_gnn * p_gnn
            th, vf1 = select_best_threshold(y_val, blended)
            vpr = float(average_precision_score(y_val, blended))
            cand = (round(vf1, 6), round(vpr, 6), -float(w_gnn))
            if best is None or cand > best["key"]:
                best = {
                    "key": cand,
                    "w_rf": float(w_rf),
                    "w_xgb": float(w_xgb),
                    "w_gnn": float(w_gnn),
                    "threshold": float(th),
                    "val_f1": float(vf1),
                    "val_pr_auc": float(vpr),
                }
    assert best is not None
    return best


def compute_tabular_expanding_oof(
    x_raw: np.ndarray, y_np: np.ndarray, ts_np: np.ndarray, rf_cfg: dict, xgb_cfg: dict, seed: int = 42
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate strictly causal Expanding-Window OOF predictions on Train steps 11..30 for RF & XGB."""
    labeled = y_np != -1
    rf_oof = np.full(len(y_np), np.nan, dtype=np.float64)
    xgb_oof = np.full(len(y_np), np.nan, dtype=np.float64)
    windows = [
        (10, 11, 15),
        (15, 16, 20),
        (20, 21, 25),
        (25, 26, 30),
    ]
    for tr_end, ev_s, ev_e in windows:
        tr_m = (ts_np <= tr_end) & labeled
        ev_m = (ts_np >= ev_s) & (ts_np <= ev_e) & labeled

        # RF
        x_rf = x_raw[:, 1:] if rf_cfg["drop_ts"] else x_raw
        sc_rf = StandardScaler().fit(x_rf[tr_m])
        X_rf_tr, X_rf_ev = sc_rf.transform(x_rf[tr_m]), sc_rf.transform(x_rf[ev_m])
        rf = RandomForestClassifier(
            n_estimators=rf_cfg["n_estimators"],
            max_depth=rf_cfg["max_depth"],
            max_features=rf_cfg["max_features"],
            min_samples_leaf=rf_cfg["min_samples_leaf"],
            class_weight=rf_cfg["class_weight"],
            random_state=seed,
            n_jobs=-1,
        )
        rf.fit(X_rf_tr, y_np[tr_m])
        rf_oof[ev_m] = rf.predict_proba(X_rf_ev)[:, 1]

        # XGB
        x_xg = x_raw[:, 1:] if xgb_cfg["drop_ts"] else x_raw
        sc_xg = StandardScaler().fit(x_xg[tr_m])
        X_xg_tr, X_xg_ev = sc_xg.transform(x_xg[tr_m]), sc_xg.transform(x_xg[ev_m])
        xgb = XGBClassifier(
            n_estimators=xgb_cfg["n_estimators"],
            max_depth=xgb_cfg["max_depth"],
            learning_rate=xgb_cfg["lr"],
            scale_pos_weight=xgb_cfg["spw"],
            subsample=xgb_cfg["subsample"],
            colsample_bytree=xgb_cfg["colsample"],
            min_child_weight=xgb_cfg["min_child"],
            reg_alpha=xgb_cfg["reg_alpha"],
            reg_lambda=xgb_cfg["reg_lambda"],
            eval_metric="logloss",
            tree_method="hist",
            random_state=seed,
            n_jobs=-1,
        )
        xgb.fit(X_xg_tr, y_np[tr_m])
        xgb_oof[ev_m] = xgb.predict_proba(X_xg_ev)[:, 1]

    oof_mask = (ts_np >= 11) & (ts_np <= 30) & labeled & ~np.isnan(rf_oof) & ~np.isnan(xgb_oof)
    return oof_mask, rf_oof[oof_mask], xgb_oof[oof_mask]


def full_eval_row(
    variant: str,
    seed: int,
    y_val: np.ndarray,
    val_probs: np.ndarray,
    threshold: float,
    y_test: np.ndarray,
    test_probs: np.ndarray,
    extra_meta: str = "",
) -> dict:
    val_preds = (val_probs >= threshold).astype(np.int64)
    test_preds = (test_probs >= threshold).astype(np.int64)
    vm = evaluate_predictions(y_val, val_preds, val_probs)
    tm = evaluate_predictions(y_test, test_preds, test_probs)
    v_tn, v_fp, v_fn, v_tp = confusion_matrix(y_val, val_preds, labels=[0, 1]).ravel()
    t_tn, t_fp, t_fn, t_tp = confusion_matrix(y_test, test_preds, labels=[0, 1]).ravel()
    return {
        "Variant": variant,
        "Seed": seed,
        "Threshold_Val": float(threshold),
        "Meta": extra_meta,
        "Val_Precision": float(vm["Illicit_Precision"]),
        "Val_Recall": float(vm["Illicit_Recall"]),
        "Val_F1": float(vm["Illicit_F1"]),
        "Val_PR_AUC": float(vm["PR_AUC"]),
        "Val_TN": int(v_tn),
        "Val_FP": int(v_fp),
        "Val_FN": int(v_fn),
        "Val_TP": int(v_tp),
        "Test_Precision": float(tm["Illicit_Precision"]),
        "Test_Recall": float(tm["Illicit_Recall"]),
        "Test_F1": float(tm["Illicit_F1"]),
        "Test_PR_AUC": float(tm["PR_AUC"]),
        "Test_ROC_AUC": float(tm["ROC_AUC"]),
        "Test_TN": int(t_tn),
        "Test_FP": int(t_fp),
        "Test_FN": int(t_fn),
        "Test_TP": int(t_tp),
    }


def compute_timestep_breakdown(y_test: np.ndarray, test_probs: np.ndarray, threshold: float, ts_test: np.ndarray, label: str) -> pd.DataFrame:
    preds = (test_probs >= threshold).astype(np.int64)
    rows = []
    for t in sorted(np.unique(ts_test).tolist()):
        m = ts_test == t
        yt, yp, ypr = y_test[m], preds[m], test_probs[m]
        ev = evaluate_predictions(yt, yp, ypr if len(np.unique(yt)) > 1 else None)
        rows.append({
            "Model": label,
            "time_step": int(t),
            "Regime": "Pre-Shutdown (35-42)" if t <= 42 else "Post-Shutdown Drift (43-49)",
            "Labeled_Nodes": int(m.sum()),
            "Illicit_Nodes": int((yt == 1).sum()),
            "Precision": float(ev["Illicit_Precision"]),
            "Recall": float(ev["Illicit_Recall"]),
            "Illicit_F1": float(ev["Illicit_F1"]),
            "PR_AUC": float(ev["PR_AUC"]),
            "TP": int(ev["TP_Illicit"]),
            "FP": int(ev["FP_FalseAlarm"]),
            "FN": int(ev["FN_Missed"]),
        })
    return pd.DataFrame(rows)


def main() -> None:
    t0 = time.time()
    tab = np.load(OUT_DIR / "stage2_tabular_probs.npz")
    gnn = np.load(OUT_DIR / "stage3_gnn_probs.npz")

    y_val = tab["y_val"]
    y_test = tab["y_test"]
    ts_test = tab["ts_test"]

    # Determine which Stage-2 RF and XGB variant (uncalibrated vs calibrated) had higher Validation mean F1
    s2_sum = pd.read_csv(OUT_DIR / "stage2_5seeds_summary.csv")
    rf_cands = s2_sum[s2_sum["Variant"].str.startswith("RF_Tuned_")].sort_values(["Val_F1_Mean", "Val_PR_AUC_Mean"], ascending=False)
    xgb_cands = s2_sum[s2_sum["Variant"].str.startswith("XGB_Tuned_")].sort_values(["Val_F1_Mean", "Val_PR_AUC_Mean"], ascending=False)
    rf_key = str(rf_cands.iloc[0]["Variant"])
    xgb_key = str(xgb_cands.iloc[0]["Variant"])
    print(f"[*] Stage 4 Fusion using Validation-selected tabular components: {rf_key} & {xgb_key}")

    all_rows = []
    test_prob_cache = {}  # Store seed-42 / mean test probabilities for per-timestep analysis

    # 0. Include standalone baselines & Stage 2 / Stage 3 models in unified comparison table
    standalone_keys = [
        ("01_RF_W3_Baseline", "RF_W3_Reference", tab),
        ("02_XGB_W3_Baseline", "XGB_W3_Reference", tab),
        ("03_RF_Tuned", rf_key, tab),
        ("04_XGB_Tuned", xgb_key, tab),
        ("05_GraphSAGE_Improved", "SAGE_Improved", gnn),
        ("06_GAT_Improved", "GAT_Improved", gnn),
    ]
    for disp_name, npz_prefix, store in standalone_keys:
        for seed in SEEDS:
            vp = store[f"{npz_prefix}_seed{seed}_val"]
            tp = store[f"{npz_prefix}_seed{seed}_test"]
            th, _ = select_best_threshold(y_val, vp)
            all_rows.append(full_eval_row(disp_name, seed, y_val, vp, th, y_test, tp))
            if seed == 42:
                test_prob_cache[disp_name] = (tp, th)

    # 1. Weighted Fusion Families (per seed, alpha & threshold locked on Validation 31..34)
    pairwise_specs = [
        ("07_Fusion_RF_GAT_Improved", rf_key, tab, "GAT_Improved", gnn, 0.05),
        ("08_Fusion_RF_GraphSAGE_Improved", rf_key, tab, "SAGE_Improved", gnn, 0.05),
        ("09_Fusion_RF_XGBoost_Tuned", rf_key, tab, xgb_key, tab, 0.00),
        ("10_Fusion_XGBoost_GAT_Improved", xgb_key, tab, "GAT_Improved", gnn, 0.05),
    ]
    for disp_name, k1, s1, k2, s2, min_a in pairwise_specs:
        for seed in SEEDS:
            p1_v, p1_t = s1[f"{k1}_seed{seed}_val"], s1[f"{k1}_seed{seed}_test"]
            p2_v, p2_t = s2[f"{k2}_seed{seed}_val"], s2[f"{k2}_seed{seed}_test"]
            choice = select_pairwise_fusion_on_val(y_val, p1_v, p2_v, min_alpha=min_a)
            a, th = choice["alpha"], choice["threshold"]
            vp = (1.0 - a) * p1_v + a * p2_v
            tp = (1.0 - a) * p1_t + a * p2_t
            all_rows.append(full_eval_row(disp_name, seed, y_val, vp, th, y_test, tp, extra_meta=f"alpha={a:.2f}"))
            if seed == 42:
                test_prob_cache[disp_name] = (tp, th)

    # 2. Tri-Modal Weighted Fusion: RF + XGBoost + Improved GAT / SAGE
    for gnn_label, disp_name in [
        ("GAT_Improved", "11_TriFusion_RF_XGB_GAT"),
        ("SAGE_Improved", "12_TriFusion_RF_XGB_SAGE"),
    ]:
        for seed in SEEDS:
            prf_v, prf_t = tab[f"{rf_key}_seed{seed}_val"], tab[f"{rf_key}_seed{seed}_test"]
            pxg_v, pxg_t = tab[f"{xgb_key}_seed{seed}_val"], tab[f"{xgb_key}_seed{seed}_test"]
            pgn_v, pgn_t = gnn[f"{gnn_label}_seed{seed}_val"], gnn[f"{gnn_label}_seed{seed}_test"]
            choice = select_trimodal_fusion_on_val(y_val, prf_v, pxg_v, pgn_v)
            wr, wx, wg, th = choice["w_rf"], choice["w_xgb"], choice["w_gnn"], choice["threshold"]
            vp = wr * prf_v + wx * pxg_v + wg * pgn_v
            tp = wr * prf_t + wx * pxg_t + wg * pgn_t
            meta = f"w=({wr:.2f},{wx:.2f},{wg:.2f})"
            all_rows.append(full_eval_row(disp_name, seed, y_val, vp, th, y_test, tp, extra_meta=meta))
            if seed == 42:
                test_prob_cache[disp_name] = (tp, th)

    # 3. Leak-Free Temporal Out-Of-Fold Stacking (Trained strictly on Expanding-Window OOF steps 11..30!)
    print("[*] Fitting Leak-Free Temporal Expanding-Window OOF Stacking Meta-Learner (steps 11..30)...")
    data, _, _ = load_elliptic_data(str(ROOT / "data"), feature_mode="AF")
    x_raw = data.x.numpy().copy()
    y_np = data.y.numpy().copy()
    ts_np = data.time_steps.numpy().copy()

    # Reconstruct winning RF & XGB configs from stage2_5seeds_results.csv Drop_TimeStep + stage2_baselines
    s2_search = pd.read_csv(OUT_DIR / "stage2_validation_search.csv")
    s2_seeds = pd.read_csv(OUT_DIR / "stage2_5seeds_results.csv")
    rf_cfg_name = str(s2_seeds[s2_seeds["Variant"] == rf_key].iloc[0]["Config_Name"])
    xgb_cfg_name = str(s2_seeds[s2_seeds["Variant"] == xgb_key].iloc[0]["Config_Name"])

    # Import candidate dicts from stage2_baselines so exact params are used
    rf_drop = bool(s2_search[s2_search["Config_Name"] == rf_cfg_name].iloc[0]["Drop_TimeStep"])
    xgb_drop = bool(s2_search[s2_search["Config_Name"] == xgb_cfg_name].iloc[0]["Drop_TimeStep"])

    # Map known configs cleanly
    rf_param_lookup = {
        "RF_W3_Baseline_166": {"drop_ts": False, "n_estimators": 200, "max_depth": 16, "max_features": "sqrt", "min_samples_leaf": 1, "class_weight": "balanced_subsample"},
        "RF_NoTS_d16_balSub": {"drop_ts": True, "n_estimators": 300, "max_depth": 16, "max_features": "sqrt", "min_samples_leaf": 1, "class_weight": "balanced_subsample"},
        "RF_NoTS_dNone_unweighted": {"drop_ts": True, "n_estimators": 400, "max_depth": None, "max_features": "sqrt", "min_samples_leaf": 1, "class_weight": None},
        "RF_166_dNone_unweighted": {"drop_ts": False, "n_estimators": 400, "max_depth": None, "max_features": "sqrt", "min_samples_leaf": 1, "class_weight": None},
        "RF_NoTS_dNone_cw3": {"drop_ts": True, "n_estimators": 400, "max_depth": None, "max_features": "sqrt", "min_samples_leaf": 1, "class_weight": {0: 1.0, 1: 3.0}},
        "RF_NoTS_d26_cw3_mf025": {"drop_ts": True, "n_estimators": 400, "max_depth": 26, "max_features": 0.25, "min_samples_leaf": 1, "class_weight": {0: 1.0, 1: 3.0}},
        "RF_NoTS_d26_unweighted_mf025": {"drop_ts": True, "n_estimators": 400, "max_depth": 26, "max_features": 0.25, "min_samples_leaf": 1, "class_weight": None},
        "RF_NoTS_dNone_balSub_leaf2": {"drop_ts": True, "n_estimators": 400, "max_depth": None, "max_features": "sqrt", "min_samples_leaf": 2, "class_weight": "balanced_subsample"},
        "RF_166_d26_cw3_mf025": {"drop_ts": False, "n_estimators": 400, "max_depth": 26, "max_features": 0.25, "min_samples_leaf": 1, "class_weight": {0: 1.0, 1: 3.0}},
    }
    pos_w_def = float(data.class_weights[1].item())
    xgb_param_lookup = {
        "XGB_W3_Baseline_166": {"drop_ts": False, "n_estimators": 200, "max_depth": 6, "lr": 0.08, "spw": pos_w_def, "subsample": 1.0, "colsample": 1.0, "min_child": 1, "reg_alpha": 0.0, "reg_lambda": 1.0},
        "XGB_NoTS_w3params": {"drop_ts": True, "n_estimators": 200, "max_depth": 6, "lr": 0.08, "spw": pos_w_def, "subsample": 1.0, "colsample": 1.0, "min_child": 1, "reg_alpha": 0.0, "reg_lambda": 1.0},
        "XGB_NoTS_spw1_d6_reg": {"drop_ts": True, "n_estimators": 450, "max_depth": 6, "lr": 0.045, "spw": 1.0, "subsample": 0.85, "colsample": 0.65, "min_child": 3, "reg_alpha": 0.2, "reg_lambda": 2.5},
        "XGB_NoTS_spw2_d6_reg": {"drop_ts": True, "n_estimators": 450, "max_depth": 6, "lr": 0.045, "spw": 2.0, "subsample": 0.85, "colsample": 0.65, "min_child": 3, "reg_alpha": 0.2, "reg_lambda": 2.5},
        "XGB_NoTS_spw3_d6_reg": {"drop_ts": True, "n_estimators": 450, "max_depth": 6, "lr": 0.045, "spw": 3.0, "subsample": 0.85, "colsample": 0.65, "min_child": 4, "reg_alpha": 0.5, "reg_lambda": 3.0},
        "XGB_NoTS_spw2_d8_reg": {"drop_ts": True, "n_estimators": 450, "max_depth": 8, "lr": 0.04, "spw": 2.0, "subsample": 0.85, "colsample": 0.60, "min_child": 4, "reg_alpha": 0.5, "reg_lambda": 3.5},
        "XGB_NoTS_spw1_d8_reg": {"drop_ts": True, "n_estimators": 450, "max_depth": 8, "lr": 0.04, "spw": 1.0, "subsample": 0.85, "colsample": 0.60, "min_child": 3, "reg_alpha": 0.3, "reg_lambda": 3.0},
        "XGB_NoTS_spw4_d5_heavyReg": {"drop_ts": True, "n_estimators": 450, "max_depth": 5, "lr": 0.045, "spw": 4.0, "subsample": 0.80, "colsample": 0.55, "min_child": 6, "reg_alpha": 1.0, "reg_lambda": 5.0},
        "XGB_166_spw2_d6_reg": {"drop_ts": False, "n_estimators": 450, "max_depth": 6, "lr": 0.045, "spw": 2.0, "subsample": 0.85, "colsample": 0.65, "min_child": 3, "reg_alpha": 0.2, "reg_lambda": 2.5},
    }

    oof_mask_tab, rf_oof_p, xgb_oof_p = compute_tabular_expanding_oof(
        x_raw, y_np, ts_np, rf_param_lookup[rf_cfg_name], xgb_param_lookup[xgb_cfg_name], seed=42
    )
    oof_mask_sage = gnn["SAGE_Improved_oof_mask"]
    oof_mask_gat = gnn["GAT_Improved_oof_mask"]
    assert np.array_equal(oof_mask_tab, oof_mask_sage) and np.array_equal(oof_mask_tab, oof_mask_gat)

    sage_oof_p = gnn["SAGE_Improved_oof_probs"]
    gat_oof_p = gnn["GAT_Improved_oof_probs"]
    y_oof = y_np[oof_mask_tab]

    # Fit L2-regularized LogisticRegression on log-odds of causal OOF probabilities (4 models: RF, XGB, SAGE, GAT)
    X_meta_oof = np.column_stack([_logit(rf_oof_p), _logit(xgb_oof_p), _logit(sage_oof_p), _logit(gat_oof_p)])
    meta_clf = LogisticRegression(C=0.5, random_state=42)
    meta_clf.fit(X_meta_oof, y_oof)
    coefs = np.round(meta_clf.coef_[0], 4).tolist()
    print(f"  [+] OOF Stacking learned log-odds weights [RF, XGB, SAGE, GAT] = {coefs}")

    for seed in SEEDS:
        X_meta_val = np.column_stack([
            _logit(tab[f"{rf_key}_seed{seed}_val"]),
            _logit(tab[f"{xgb_key}_seed{seed}_val"]),
            _logit(gnn[f"SAGE_Improved_seed{seed}_val"]),
            _logit(gnn[f"GAT_Improved_seed{seed}_val"]),
        ])
        X_meta_test = np.column_stack([
            _logit(tab[f"{rf_key}_seed{seed}_test"]),
            _logit(tab[f"{xgb_key}_seed{seed}_test"]),
            _logit(gnn[f"SAGE_Improved_seed{seed}_test"]),
            _logit(gnn[f"GAT_Improved_seed{seed}_test"]),
        ])
        vp = meta_clf.predict_proba(X_meta_val)[:, 1]
        tp = meta_clf.predict_proba(X_meta_test)[:, 1]
        th, _ = select_best_threshold(y_val, vp)
        all_rows.append(
            full_eval_row(
                "13_Temporal_OOF_Stacking_4Models",
                seed, y_val, vp, th, y_test, tp,
                extra_meta=f"coef={coefs}",
            )
        )
        if seed == 42:
            test_prob_cache["13_Temporal_OOF_Stacking_4Models"] = (tp, th)

    # 4. Prior-Shift-Adjusted Validation Thresholding (using ONLY Train 1..30 and Val 31..34 class priors!)
    train_m_np = data.train_mask.numpy()
    val_m_np = data.val_mask.numpy()
    pi_train = float((y_np[train_m_np] == 1).mean())
    pi_val = float((y_np[val_m_np] == 1).mean())
    licit_odds_ratio = ((1.0 - pi_train) / pi_train) / ((1.0 - pi_val) / pi_val)
    print(
        f"[*] Train illicit prior={pi_train:.4f} vs Val illicit prior={pi_val:.4f} -> "
        f"Train-Prior Licit Weight on Val = {licit_odds_ratio:.4f}"
    )

    for seed in SEEDS:
        # 14a: RF_Tuned + Prior-Adjusted Val Threshold
        vp_rf = tab[f"{rf_key}_seed{seed}_val"]
        tp_rf = tab[f"{rf_key}_seed{seed}_test"]
        th_rf_pa, _ = select_prior_adjusted_threshold(y_val, vp_rf, licit_odds_ratio)
        all_rows.append(
            full_eval_row(
                "14_RF_Tuned_TrainPriorThresh",
                seed, y_val, vp_rf, th_rf_pa, y_test, tp_rf,
                extra_meta=f"w_licit={licit_odds_ratio:.2f}",
            )
        )
        if seed == 42:
            test_prob_cache["14_RF_Tuned_TrainPriorThresh"] = (tp_rf, th_rf_pa)

        # 15a: Tri-Modal Fusion (RF + XGB + GAT_Improved) + Prior-Adjusted Val Threshold
        prf_v, prf_t = tab[f"{rf_key}_seed{seed}_val"], tab[f"{rf_key}_seed{seed}_test"]
        pxg_v, pxg_t = tab[f"{xgb_key}_seed{seed}_val"], tab[f"{xgb_key}_seed{seed}_test"]
        pgn_v, pgn_t = gnn[f"GAT_Improved_seed{seed}_val"], gnn[f"GAT_Improved_seed{seed}_test"]
        choice_tri = select_trimodal_fusion_on_val(y_val, prf_v, pxg_v, pgn_v)
        wr, wx, wg = choice_tri["w_rf"], choice_tri["w_xgb"], choice_tri["w_gnn"]
        vp_tri = wr * prf_v + wx * pxg_v + wg * pgn_v
        tp_tri = wr * prf_t + wx * pxg_t + wg * pgn_t
        th_tri_pa, _ = select_prior_adjusted_threshold(y_val, vp_tri, licit_odds_ratio)
        all_rows.append(
            full_eval_row(
                "15_TriFusion_RF_XGB_GAT_TrainPriorThresh",
                seed, y_val, vp_tri, th_tri_pa, y_test, tp_tri,
                extra_meta=f"w=({wr:.2f},{wx:.2f},{wg:.2f}),priorAdj",
            )
        )
        if seed == 42:
            test_prob_cache["15_TriFusion_RF_XGB_GAT_TrainPriorThresh"] = (tp_tri, th_tri_pa)

        # 16a: Temporal OOF Stacking (4 Models) + Prior-Adjusted Val Threshold
        X_meta_val = np.column_stack([
            _logit(prf_v), _logit(pxg_v),
            _logit(gnn[f"SAGE_Improved_seed{seed}_val"]), _logit(pgn_v),
        ])
        X_meta_test = np.column_stack([
            _logit(prf_t), _logit(pxg_t),
            _logit(gnn[f"SAGE_Improved_seed{seed}_test"]), _logit(pgn_t),
        ])
        vp_st = meta_clf.predict_proba(X_meta_val)[:, 1]
        tp_st = meta_clf.predict_proba(X_meta_test)[:, 1]
        th_st_pa, _ = select_prior_adjusted_threshold(y_val, vp_st, licit_odds_ratio)
        all_rows.append(
            full_eval_row(
                "16_Temporal_OOF_Stacking_TrainPriorThresh",
                seed, y_val, vp_st, th_st_pa, y_test, tp_st,
                extra_meta=f"coef={coefs},priorAdj",
            )
        )
        if seed == 42:
            test_prob_cache["16_Temporal_OOF_Stacking_TrainPriorThresh"] = (tp_st, th_st_pa)

    df_all = pd.DataFrame(all_rows)
    df_all.to_csv(OUT_DIR / "stage4_5_all_seeds_evaluation.csv", index=False)

    summary = (
        df_all.groupby("Variant", sort=False)
        .agg(
            Seeds=("Seed", "count"),
            Val_Precision_Mean=("Val_Precision", "mean"),
            Val_Recall_Mean=("Val_Recall", "mean"),
            Val_F1_Mean=("Val_F1", "mean"),
            Val_F1_Std=("Val_F1", "std"),
            Val_PR_AUC_Mean=("Val_PR_AUC", "mean"),
            Val_PR_AUC_Std=("Val_PR_AUC", "std"),
            Test_Precision_Mean=("Test_Precision", "mean"),
            Test_Precision_Std=("Test_Precision", "std"),
            Test_Recall_Mean=("Test_Recall", "mean"),
            Test_Recall_Std=("Test_Recall", "std"),
            Test_F1_Mean=("Test_F1", "mean"),
            Test_F1_Std=("Test_F1", "std"),
            Test_PR_AUC_Mean=("Test_PR_AUC", "mean"),
            Test_PR_AUC_Std=("Test_PR_AUC", "std"),
            Test_TP_Mean=("Test_TP", "mean"),
            Test_FP_Mean=("Test_FP", "mean"),
            Test_FN_Mean=("Test_FN", "mean"),
            Threshold_Mean=("Threshold_Val", "mean"),
        )
        .reset_index()
    )
    summary.to_csv(OUT_DIR / "stage4_5_summary_table.csv", index=False)

    # Select Primary Recommended Model STRICTLY by Validation (Val_F1_Mean, tie-break Val_PR_AUC_Mean)
    val_winner_row = summary.sort_values(["Val_F1_Mean", "Val_PR_AUC_Mean"], ascending=False).iloc[0]
    val_winner_name = str(val_winner_row["Variant"])
    print(f"\n[+] PRIMARY MODEL SELECTED STRICTLY BY VALIDATION: {val_winner_name}")
    print(f"    -> Val F1: {val_winner_row['Val_F1_Mean']:.4f} ± {val_winner_row['Val_F1_Std']:.4f} | Val PR-AUC: {val_winner_row['Val_PR_AUC_Mean']:.4f}")
    print(f"    -> Test F1: {val_winner_row['Test_F1_Mean']:.4f} ± {val_winner_row['Test_F1_Std']:.4f} | Test PR-AUC: {val_winner_row['Test_PR_AUC_Mean']:.4f}")

    # Save Per-Time-Step (35..49) Breakdown for Reference RF, Improved GAT, OOF Stacking, and Validation-Selected Winner
    ts_frames = []
    key_models_for_ts = [
        "01_RF_W3_Baseline",
        "03_RF_Tuned",
        "04_XGB_Tuned",
        "05_GraphSAGE_Improved",
        "06_GAT_Improved",
        "07_Fusion_RF_GAT_Improved",
        "09_Fusion_RF_XGBoost_Tuned",
        "11_TriFusion_RF_XGB_GAT",
        "13_Temporal_OOF_Stacking_4Models",
        "14_RF_Tuned_TrainPriorThresh",
        "15_TriFusion_RF_XGB_GAT_TrainPriorThresh",
        "16_Temporal_OOF_Stacking_TrainPriorThresh",
    ]
    if val_winner_name not in key_models_for_ts:
        key_models_for_ts.append(val_winner_name)

    for m_label in key_models_for_ts:
        if m_label in test_prob_cache:
            tp, th = test_prob_cache[m_label]
            ts_frames.append(compute_timestep_breakdown(y_test, tp, th, ts_test, m_label))

    df_ts = pd.concat(ts_frames, ignore_index=True)
    df_ts.to_csv(OUT_DIR / "stage5_per_timestep_breakdown.csv", index=False)

    # Also compute Pre-Drift (35..42) vs Post-Drift (43..49) regime F1 summary
    regime_rows = []
    for m_label in key_models_for_ts:
        if m_label not in test_prob_cache:
            continue
        tp, th = test_prob_cache[m_label]
        preds = (tp >= th).astype(np.int64)
        for reg_name, mask_r in [
            ("Pre_Shutdown_35_42", ts_test <= 42),
            ("Post_Shutdown_43_49", ts_test >= 43),
        ]:
            ev = evaluate_predictions(y_test[mask_r], preds[mask_r], tp[mask_r])
            regime_rows.append({
                "Model": m_label,
                "Regime": reg_name,
                "Precision": float(ev["Illicit_Precision"]),
                "Recall": float(ev["Illicit_Recall"]),
                "Illicit_F1": float(ev["Illicit_F1"]),
                "PR_AUC": float(ev["PR_AUC"]),
                "TP": int(ev["TP_Illicit"]),
                "FP": int(ev["FP_FalseAlarm"]),
                "FN": int(ev["FN_Missed"]),
            })
    df_reg = pd.DataFrame(regime_rows)
    df_reg.to_csv(OUT_DIR / "stage5_regime_drift_summary.csv", index=False)

    print("\n" + "=" * 115)
    print("UNIFIED STAGE 4 & 5 SUMMARY (VALIDATION vs TEST, 5 SEEDS)")
    print("=" * 115)
    cols_show = [
        "Variant", "Val_F1_Mean", "Val_PR_AUC_Mean",
        "Test_Precision_Mean", "Test_Recall_Mean", "Test_F1_Mean", "Test_F1_Std", "Test_PR_AUC_Mean"
    ]
    print(summary[cols_show].to_string(index=False))
    print(f"\n[+] Stages 4 & 5 completed in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
