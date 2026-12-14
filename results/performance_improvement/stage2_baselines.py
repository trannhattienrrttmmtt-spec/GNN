"""Stage 2: Limited-budget RF & XGBoost improvement, calibration, and P/R tradeoff analysis.

Strict Anti-Leakage Protocol:
- Train: time_step <= 30 ONLY.
- Official Validation: time_step 31..34 ONLY.
- Temporal Forward-Horizon Validation (for tie-breaking saturated Val 31..34): strictly within time_step <= 34.
- Test (time_step >= 35) is NEVER read during hyperparameter search, feature mode choice, calibration choice, or threshold tuning.
"""
from __future__ import annotations

import json
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score, brier_score_loss, f1_score, precision_score, recall_score
from sklearn.model_selection import TimeSeriesSplit
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data_loader import load_elliptic_data
from evaluate import evaluate_per_timestep, evaluate_predictions


OUT_DIR = Path(__file__).resolve().parent
SEEDS = (42, 100, 777, 999, 2024)
THRESH_GRID = np.round(np.arange(0.10, 0.90, 0.02), 2)


def select_best_threshold(y_val: np.ndarray, val_probs: np.ndarray) -> tuple[float, float]:
    """Select threshold on Validation maximizing Illicit F1 (tie-break closest to 0.50)."""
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


def expected_calibration_error(y_true: np.ndarray, probs: np.ndarray, n_bins: int = 10) -> float:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for i in range(n_bins):
        mask = (probs >= bins[i]) & (probs < bins[i + 1] if i < n_bins - 1 else probs <= bins[i + 1])
        if mask.any():
            ece += (mask.sum() / n) * abs(float(y_true[mask].mean()) - float(probs[mask].mean()))
    return float(ece)


def prepare_features(x_raw: np.ndarray, train_mask: np.ndarray, drop_time_step: bool) -> np.ndarray:
    x_use = x_raw[:, 1:] if drop_time_step else x_raw
    scaler = StandardScaler().fit(x_use[train_mask])
    return scaler.transform(x_use).astype(np.float32)


def temporal_forward_cv_score(build_estimator_fn, x_raw: np.ndarray, y: np.ndarray, ts: np.ndarray, drop_ts: bool) -> dict:
    """Evaluate genuine forward-horizon generalization strictly inside time_step <= 34!

    Fold 1: Train 1..18 -> Threshold tune 19..22 -> Eval 23..30
    Fold 2: Train 1..22 -> Threshold tune 23..26 -> Eval 27..34
    """
    folds = [
        (18, 19, 22, 23, 30),
        (22, 23, 26, 27, 34),
    ]
    labeled = y != -1
    f1s, pr_aucs = [], []
    for tr_end, va_start, va_end, ev_start, ev_end in folds:
        tr_m = (ts <= tr_end) & labeled
        va_m = (ts >= va_start) & (ts <= va_end) & labeled
        ev_m = (ts >= ev_start) & (ts <= ev_end) & labeled

        x_prep = prepare_features(x_raw, tr_m, drop_time_step=drop_ts)
        est = build_estimator_fn(42)
        est.fit(x_prep[tr_m], y[tr_m])

        p_va = est.predict_proba(x_prep[va_m])[:, 1]
        th, _ = select_best_threshold(y[va_m], p_va)

        p_ev = est.predict_proba(x_prep[ev_m])[:, 1]
        pred_ev = (p_ev >= th).astype(np.int64)
        f1s.append(float(f1_score(y[ev_m], pred_ev, pos_label=1, zero_division=0)))
        pr_aucs.append(float(average_precision_score(y[ev_m], p_ev)))

    return {
        "FwdCV_F1_Mean": float(np.mean(f1s)),
        "FwdCV_PR_AUC_Mean": float(np.mean(pr_aucs)),
    }


def main() -> None:
    t_start = time.time()
    data, _, _ = load_elliptic_data(str(ROOT / "data"), feature_mode="AF")
    x_raw = data.x.numpy().copy()
    y = data.y.numpy().copy()
    ts = data.time_steps.numpy().copy()

    train_m = data.train_mask.numpy()
    val_m = data.val_mask.numpy()
    test_m = data.test_mask.numpy()
    pos_weight_default = float(data.class_weights[1].item())

    # Order Train chronologically for TimeSeriesSplit calibration if needed
    train_indices = np.flatnonzero(train_m)
    train_order = np.argsort(ts[train_indices], kind="stable")
    train_idx_sorted = train_indices[train_order]

    # =========================================================================
    # 1. LIMITED-BUDGET RANDOM FOREST SEARCH (Selected strictly on t <= 34)
    # =========================================================================
    rf_candidates = [
        # Reference Week-3 Baseline
        {"name": "RF_W3_Baseline_166", "drop_ts": False, "n_estimators": 200, "max_depth": 16, "max_features": "sqrt", "min_samples_leaf": 1, "class_weight": "balanced_subsample"},
        # Dropping non-stationary time_step column 0
        {"name": "RF_NoTS_d16_balSub", "drop_ts": True, "n_estimators": 300, "max_depth": 16, "max_features": "sqrt", "min_samples_leaf": 1, "class_weight": "balanced_subsample"},
        # Deeper trees + unweighted vs moderate class_weight + feature subsampling
        {"name": "RF_NoTS_dNone_unweighted", "drop_ts": True, "n_estimators": 400, "max_depth": None, "max_features": "sqrt", "min_samples_leaf": 1, "class_weight": None},
        {"name": "RF_166_dNone_unweighted", "drop_ts": False, "n_estimators": 400, "max_depth": None, "max_features": "sqrt", "min_samples_leaf": 1, "class_weight": None},
        {"name": "RF_NoTS_dNone_cw3", "drop_ts": True, "n_estimators": 400, "max_depth": None, "max_features": "sqrt", "min_samples_leaf": 1, "class_weight": {0: 1.0, 1: 3.0}},
        {"name": "RF_NoTS_d26_cw3_mf025", "drop_ts": True, "n_estimators": 400, "max_depth": 26, "max_features": 0.25, "min_samples_leaf": 1, "class_weight": {0: 1.0, 1: 3.0}},
        {"name": "RF_NoTS_d26_unweighted_mf025", "drop_ts": True, "n_estimators": 400, "max_depth": 26, "max_features": 0.25, "min_samples_leaf": 1, "class_weight": None},
        {"name": "RF_NoTS_dNone_balSub_leaf2", "drop_ts": True, "n_estimators": 400, "max_depth": None, "max_features": "sqrt", "min_samples_leaf": 2, "class_weight": "balanced_subsample"},
        {"name": "RF_166_d26_cw3_mf025", "drop_ts": False, "n_estimators": 400, "max_depth": 26, "max_features": 0.25, "min_samples_leaf": 1, "class_weight": {0: 1.0, 1: 3.0}},
    ]

    rf_search_rows = []
    print("\n[*] Running RF Hyperparameter Search (strictly on Train <=30 & Val <=34)...")
    for cfg in rf_candidates:
        def make_rf(seed: int, c=cfg):
            return RandomForestClassifier(
                n_estimators=c["n_estimators"],
                max_depth=c["max_depth"],
                max_features=c["max_features"],
                min_samples_leaf=c["min_samples_leaf"],
                class_weight=c["class_weight"],
                random_state=seed,
                n_jobs=-1,
            )

        x_prep = prepare_features(x_raw, train_m, drop_time_step=cfg["drop_ts"])
        model = make_rf(42)
        model.fit(x_prep[train_m], y[train_m])
        val_probs = model.predict_proba(x_prep[val_m])[:, 1]
        th, val_f1 = select_best_threshold(y[val_m], val_probs)
        val_preds = (val_probs >= th).astype(np.int64)
        val_pr = float(average_precision_score(y[val_m], val_probs))
        val_prec = float(precision_score(y[val_m], val_preds, pos_label=1, zero_division=0))
        val_rec = float(recall_score(y[val_m], val_preds, pos_label=1, zero_division=0))
        val_brier = float(brier_score_loss(y[val_m], val_probs))
        val_ece = expected_calibration_error(y[val_m], val_probs)

        fwd = temporal_forward_cv_score(make_rf, x_raw, y, ts, cfg["drop_ts"])
        # Composite selection score strictly from t <= 34: 50% Official Val (31-34) F1 + 50% Forward-Horizon CV F1
        composite_val = 0.50 * val_f1 + 0.50 * fwd["FwdCV_F1_Mean"]
        row = {
            "Family": "RF",
            "Config_Name": cfg["name"],
            "Drop_TimeStep": cfg["drop_ts"],
            "Val_Threshold": th,
            "Val_F1": val_f1,
            "Val_Precision": val_prec,
            "Val_Recall": val_rec,
            "Val_PR_AUC": val_pr,
            "Val_Brier": val_brier,
            "Val_ECE": val_ece,
            **fwd,
            "Selection_Composite_Val": composite_val,
        }
        rf_search_rows.append(row)
        print(
            f"  [RF] {cfg['name']:30s} | Val F1={val_f1:.4f} (PR={val_pr:.4f}, p*={th:.2f}) | "
            f"FwdCV F1={fwd['FwdCV_F1_Mean']:.4f} | Comp={composite_val:.4f}"
        )

    # =========================================================================
    # 2. LIMITED-BUDGET XGBOOST REGULARIZATION & IMBALANCE SEARCH (t <= 34)
    # =========================================================================
    xgb_candidates = [
        # Reference Week-3 Baseline
        {"name": "XGB_W3_Baseline_166", "drop_ts": False, "n_estimators": 200, "max_depth": 6, "lr": 0.08, "spw": pos_weight_default, "subsample": 1.0, "colsample": 1.0, "min_child": 1, "reg_alpha": 0.0, "reg_lambda": 1.0},
        # Dropping non-stationary time_step
        {"name": "XGB_NoTS_w3params", "drop_ts": True, "n_estimators": 200, "max_depth": 6, "lr": 0.08, "spw": pos_weight_default, "subsample": 1.0, "colsample": 1.0, "min_child": 1, "reg_alpha": 0.0, "reg_lambda": 1.0},
        # Controlled imbalance weight (spw=1.0, 2.0, 3.0, 4.5) + regularization + column/row subsampling
        {"name": "XGB_NoTS_spw1_d6_reg", "drop_ts": True, "n_estimators": 450, "max_depth": 6, "lr": 0.045, "spw": 1.0, "subsample": 0.85, "colsample": 0.65, "min_child": 3, "reg_alpha": 0.2, "reg_lambda": 2.5},
        {"name": "XGB_NoTS_spw2_d6_reg", "drop_ts": True, "n_estimators": 450, "max_depth": 6, "lr": 0.045, "spw": 2.0, "subsample": 0.85, "colsample": 0.65, "min_child": 3, "reg_alpha": 0.2, "reg_lambda": 2.5},
        {"name": "XGB_NoTS_spw3_d6_reg", "drop_ts": True, "n_estimators": 450, "max_depth": 6, "lr": 0.045, "spw": 3.0, "subsample": 0.85, "colsample": 0.65, "min_child": 4, "reg_alpha": 0.5, "reg_lambda": 3.0},
        {"name": "XGB_NoTS_spw2_d8_reg", "drop_ts": True, "n_estimators": 450, "max_depth": 8, "lr": 0.04, "spw": 2.0, "subsample": 0.85, "colsample": 0.60, "min_child": 4, "reg_alpha": 0.5, "reg_lambda": 3.5},
        {"name": "XGB_NoTS_spw1_d8_reg", "drop_ts": True, "n_estimators": 450, "max_depth": 8, "lr": 0.04, "spw": 1.0, "subsample": 0.85, "colsample": 0.60, "min_child": 3, "reg_alpha": 0.3, "reg_lambda": 3.0},
        {"name": "XGB_NoTS_spw4_d5_heavyReg", "drop_ts": True, "n_estimators": 450, "max_depth": 5, "lr": 0.045, "spw": 4.0, "subsample": 0.80, "colsample": 0.55, "min_child": 6, "reg_alpha": 1.0, "reg_lambda": 5.0},
        {"name": "XGB_166_spw2_d6_reg", "drop_ts": False, "n_estimators": 450, "max_depth": 6, "lr": 0.045, "spw": 2.0, "subsample": 0.85, "colsample": 0.65, "min_child": 3, "reg_alpha": 0.2, "reg_lambda": 2.5},
    ]

    xgb_search_rows = []
    print("\n[*] Running XGBoost Regularization & Imbalance Search (strictly on Train <=30 & Val <=34)...")
    for cfg in xgb_candidates:
        def make_xgb(seed: int, c=cfg):
            return XGBClassifier(
                n_estimators=c["n_estimators"],
                max_depth=c["max_depth"],
                learning_rate=c["lr"],
                scale_pos_weight=c["spw"],
                subsample=c["subsample"],
                colsample_bytree=c["colsample"],
                min_child_weight=c["min_child"],
                reg_alpha=c["reg_alpha"],
                reg_lambda=c["reg_lambda"],
                eval_metric="logloss",
                tree_method="hist",
                random_state=seed,
                n_jobs=-1,
            )

        x_prep = prepare_features(x_raw, train_m, drop_time_step=cfg["drop_ts"])
        model = make_xgb(42)
        model.fit(x_prep[train_m], y[train_m])
        val_probs = model.predict_proba(x_prep[val_m])[:, 1]
        th, val_f1 = select_best_threshold(y[val_m], val_probs)
        val_preds = (val_probs >= th).astype(np.int64)
        val_pr = float(average_precision_score(y[val_m], val_probs))
        val_prec = float(precision_score(y[val_m], val_preds, pos_label=1, zero_division=0))
        val_rec = float(recall_score(y[val_m], val_preds, pos_label=1, zero_division=0))
        val_brier = float(brier_score_loss(y[val_m], val_probs))
        val_ece = expected_calibration_error(y[val_m], val_probs)

        fwd = temporal_forward_cv_score(make_xgb, x_raw, y, ts, cfg["drop_ts"])
        composite_val = 0.50 * val_f1 + 0.50 * fwd["FwdCV_F1_Mean"]
        row = {
            "Family": "XGBoost",
            "Config_Name": cfg["name"],
            "Drop_TimeStep": cfg["drop_ts"],
            "Val_Threshold": th,
            "Val_F1": val_f1,
            "Val_Precision": val_prec,
            "Val_Recall": val_rec,
            "Val_PR_AUC": val_pr,
            "Val_Brier": val_brier,
            "Val_ECE": val_ece,
            **fwd,
            "Selection_Composite_Val": composite_val,
        }
        xgb_search_rows.append(row)
        print(
            f"  [XGB] {cfg['name']:30s} | Val F1={val_f1:.4f} (PR={val_pr:.4f}, p*={th:.2f}) | "
            f"FwdCV F1={fwd['FwdCV_F1_Mean']:.4f} | Comp={composite_val:.4f}"
        )

    df_search = pd.DataFrame(rf_search_rows + xgb_search_rows)
    df_search.to_csv(OUT_DIR / "stage2_validation_search.csv", index=False)

    # Select Top-1 RF and Top-1 XGBoost strictly by Selection_Composite_Val (tie-break Val_PR_AUC)
    best_rf_name = (
        pd.DataFrame(rf_search_rows)
        .sort_values(["Selection_Composite_Val", "Val_PR_AUC"], ascending=False)
        .iloc[0]["Config_Name"]
    )
    best_xgb_name = (
        pd.DataFrame(xgb_search_rows)
        .sort_values(["Selection_Composite_Val", "Val_PR_AUC"], ascending=False)
        .iloc[0]["Config_Name"]
    )
    best_rf_cfg = next(c for c in rf_candidates if c["name"] == best_rf_name)
    best_xgb_cfg = next(c for c in xgb_candidates if c["name"] == best_xgb_name)

    print(f"\n[+] Validation-Selected Winner RF : {best_rf_name}")
    print(f"[+] Validation-Selected Winner XGB: {best_xgb_name}")

    # =========================================================================
    # 3. CALIBRATION CHECK ON VALIDATION (Sigmoid vs Isotonic vs Uncalibrated)
    # =========================================================================
    print("\n[*] Testing Temporal Calibration (TimeSeriesSplit on Train 1..30, evaluated on Val 31..34)...")
    calibration_rows = []
    for fam, cfg in [("RF_Selected", best_rf_cfg), ("XGB_Selected", best_xgb_cfg)]:
        x_prep = prepare_features(x_raw, train_m, drop_time_step=cfg["drop_ts"])
        X_tr_sorted = x_prep[train_idx_sorted]
        y_tr_sorted = y[train_idx_sorted]

        def build_base():
            if fam.startswith("RF"):
                return RandomForestClassifier(
                    n_estimators=cfg["n_estimators"], max_depth=cfg["max_depth"],
                    max_features=cfg["max_features"], min_samples_leaf=cfg["min_samples_leaf"],
                    class_weight=cfg["class_weight"], random_state=42, n_jobs=-1,
                )
            return XGBClassifier(
                n_estimators=cfg["n_estimators"], max_depth=cfg["max_depth"],
                learning_rate=cfg["lr"], scale_pos_weight=cfg["spw"],
                subsample=cfg["subsample"], colsample_bytree=cfg["colsample"],
                min_child_weight=cfg["min_child"], reg_alpha=cfg["reg_alpha"],
                reg_lambda=cfg["reg_lambda"], eval_metric="logloss",
                tree_method="hist", random_state=42, n_jobs=-1,
            )

        for method in ("uncalibrated", "sigmoid", "isotonic"):
            if method == "uncalibrated":
                est = build_base()
                est.fit(X_tr_sorted, y_tr_sorted)
            else:
                tscv = TimeSeriesSplit(n_splits=4)
                est = CalibratedClassifierCV(build_base(), method=method, cv=tscv, n_jobs=-1)
                est.fit(X_tr_sorted, y_tr_sorted)

            vp = est.predict_proba(x_prep[val_m])[:, 1]
            th, vf1 = select_best_threshold(y[val_m], vp)
            vpr = float(average_precision_score(y[val_m], vp))
            vbrier = float(brier_score_loss(y[val_m], vp))
            vece = expected_calibration_error(y[val_m], vp)
            calibration_rows.append({
                "Model": fam,
                "Calibration": method,
                "Val_Threshold": th,
                "Val_F1": vf1,
                "Val_PR_AUC": vpr,
                "Val_Brier": vbrier,
                "Val_ECE": vece,
            })
            print(f"  [{fam} | {method:12s}] Val F1={vf1:.4f} | Val PR-AUC={vpr:.4f} | Brier={vbrier:.5f} | ECE={vece:.5f} | p*={th:.2f}")

    pd.DataFrame(calibration_rows).to_csv(OUT_DIR / "stage2_calibration_validation.csv", index=False)

    # Choose best calibration variant per family strictly by Val_F1 (tie-break Val_PR_AUC, then lower Val_Brier)
    cal_df = pd.DataFrame(calibration_rows)
    best_rf_cal = (
        cal_df[cal_df["Model"] == "RF_Selected"]
        .sort_values(["Val_F1", "Val_PR_AUC"], ascending=False)
        .iloc[0]["Calibration"]
    )
    best_xgb_cal = (
        cal_df[cal_df["Model"] == "XGB_Selected"]
        .sort_values(["Val_F1", "Val_PR_AUC"], ascending=False)
        .iloc[0]["Calibration"]
    )
    print(f"[+] Validation-Selected Calibration -> RF: {best_rf_cal} | XGB: {best_xgb_cal}")

    # =========================================================================
    # 4. PRECISION/RECALL TRADEOFF CURVE ON VALIDATION (for selected models)
    # =========================================================================
    pr_tradeoff_rows = []
    for fam, cfg in [("RF_Selected", best_rf_cfg), ("XGB_Selected", best_xgb_cfg)]:
        x_prep = prepare_features(x_raw, train_m, drop_time_step=cfg["drop_ts"])
        if fam.startswith("RF"):
            m = RandomForestClassifier(
                n_estimators=cfg["n_estimators"], max_depth=cfg["max_depth"],
                max_features=cfg["max_features"], min_samples_leaf=cfg["min_samples_leaf"],
                class_weight=cfg["class_weight"], random_state=42, n_jobs=-1,
            )
        else:
            m = XGBClassifier(
                n_estimators=cfg["n_estimators"], max_depth=cfg["max_depth"],
                learning_rate=cfg["lr"], scale_pos_weight=cfg["spw"],
                subsample=cfg["subsample"], colsample_bytree=cfg["colsample"],
                min_child_weight=cfg["min_child"], reg_alpha=cfg["reg_alpha"],
                reg_lambda=cfg["reg_lambda"], eval_metric="logloss",
                tree_method="hist", random_state=42, n_jobs=-1,
            )
        m.fit(x_prep[train_m], y[train_m])
        vp = m.predict_proba(x_prep[val_m])[:, 1]
        for th in np.round(np.arange(0.10, 0.91, 0.05), 2):
            vpred = (vp >= th).astype(np.int64)
            pr_tradeoff_rows.append({
                "Model": fam,
                "Threshold": float(th),
                "Val_Precision": float(precision_score(y[val_m], vpred, pos_label=1, zero_division=0)),
                "Val_Recall": float(recall_score(y[val_m], vpred, pos_label=1, zero_division=0)),
                "Val_F1": float(f1_score(y[val_m], vpred, pos_label=1, zero_division=0)),
            })
    pd.DataFrame(pr_tradeoff_rows).to_csv(OUT_DIR / "stage2_val_pr_tradeoff.csv", index=False)

    # =========================================================================
    # 5. LOCKED 5-SEED EVALUATION OF BASELINES vs SELECTED RF & SELECTED XGB
    # =========================================================================
    print("\n[*] Evaluating locked Reference Baselines vs Validation-Selected RF & XGB across 5 seeds...")
    variants_to_eval = [
        ("RF_W3_Reference", rf_candidates[0], "uncalibrated"),
        ("XGB_W3_Reference", xgb_candidates[0], "uncalibrated"),
        ("RF_Tuned_Uncalibrated", best_rf_cfg, "uncalibrated"),
        ("XGB_Tuned_Uncalibrated", best_xgb_cfg, "uncalibrated"),
    ]
    if best_rf_cal != "uncalibrated":
        variants_to_eval.append((f"RF_Tuned_{best_rf_cal}", best_rf_cfg, best_rf_cal))
    if best_xgb_cal != "uncalibrated":
        variants_to_eval.append((f"XGB_Tuned_{best_xgb_cal}", best_xgb_cfg, best_xgb_cal))

    seed_rows = []
    oof_store = {}  # Save Val & Test probabilities per seed for Stage 4 Fusion!

    for var_label, cfg, cal_mode in variants_to_eval:
        x_prep = prepare_features(x_raw, train_m, drop_time_step=cfg["drop_ts"])
        X_tr_s = x_prep[train_idx_sorted]
        y_tr_s = y[train_idx_sorted]

        oof_store[var_label] = {"val_probs": {}, "test_probs": {}, "thresholds": {}}

        for seed in SEEDS:
            if "RF" in var_label:
                base = RandomForestClassifier(
                    n_estimators=cfg["n_estimators"], max_depth=cfg["max_depth"],
                    max_features=cfg["max_features"], min_samples_leaf=cfg["min_samples_leaf"],
                    class_weight=cfg["class_weight"], random_state=seed, n_jobs=-1,
                )
            else:
                base = XGBClassifier(
                    n_estimators=cfg["n_estimators"], max_depth=cfg["max_depth"],
                    learning_rate=cfg["lr"], scale_pos_weight=cfg["spw"],
                    subsample=cfg["subsample"], colsample_bytree=cfg["colsample"],
                    min_child_weight=cfg["min_child"], reg_alpha=cfg["reg_alpha"],
                    reg_lambda=cfg["reg_lambda"], eval_metric="logloss",
                    tree_method="hist", random_state=seed, n_jobs=-1,
                )

            if cal_mode == "uncalibrated":
                est = base
                est.fit(x_prep[train_m], y[train_m])
            else:
                est = CalibratedClassifierCV(base, method=cal_mode, cv=TimeSeriesSplit(n_splits=4), n_jobs=-1)
                est.fit(X_tr_s, y_tr_s)

            val_probs = est.predict_proba(x_prep[val_m])[:, 1]
            th, val_f1 = select_best_threshold(y[val_m], val_probs)
            val_preds = (val_probs >= th).astype(np.int64)
            val_metrics = evaluate_predictions(y[val_m], val_preds, val_probs)

            test_probs = est.predict_proba(x_prep[test_m])[:, 1]
            test_preds = (test_probs >= th).astype(np.int64)
            test_metrics = evaluate_predictions(y[test_m], test_preds, test_probs)

            oof_store[var_label]["val_probs"][seed] = val_probs
            oof_store[var_label]["test_probs"][seed] = test_probs
            oof_store[var_label]["thresholds"][seed] = th

            seed_rows.append({
                "Variant": var_label,
                "Config_Name": cfg["name"],
                "Calibration": cal_mode,
                "Drop_TimeStep": cfg["drop_ts"],
                "Seed": seed,
                "Threshold_Val": th,
                "Val_Precision": float(val_metrics["Illicit_Precision"]),
                "Val_Recall": float(val_metrics["Illicit_Recall"]),
                "Val_F1": float(val_metrics["Illicit_F1"]),
                "Val_PR_AUC": float(val_metrics["PR_AUC"]),
                "Test_Precision": float(test_metrics["Illicit_Precision"]),
                "Test_Recall": float(test_metrics["Illicit_Recall"]),
                "Test_F1": float(test_metrics["Illicit_F1"]),
                "Test_PR_AUC": float(test_metrics["PR_AUC"]),
                "Test_ROC_AUC": float(test_metrics["ROC_AUC"]),
                "Test_TP": int(test_metrics["TP_Illicit"]),
                "Test_FP": int(test_metrics["FP_FalseAlarm"]),
                "Test_FN": int(test_metrics["FN_Missed"]),
            })

    df_seeds = pd.DataFrame(seed_rows)
    df_seeds.to_csv(OUT_DIR / "stage2_5seeds_results.csv", index=False)

    # Save probabilities in compressed npz for Stage 4 Fusion!
    npz_payload = {"y_val": y[val_m], "y_test": y[test_m], "ts_test": ts[test_m]}
    for var_label, d in oof_store.items():
        for seed in SEEDS:
            npz_payload[f"{var_label}_seed{seed}_val"] = d["val_probs"][seed]
            npz_payload[f"{var_label}_seed{seed}_test"] = d["test_probs"][seed]
    np.savez_compressed(OUT_DIR / "stage2_tabular_probs.npz", **npz_payload)

    summary = (
        df_seeds.groupby("Variant", sort=False)
        .agg(
            Seeds=("Seed", "count"),
            Val_F1_Mean=("Val_F1", "mean"),
            Val_F1_Std=("Val_F1", "std"),
            Val_PR_AUC_Mean=("Val_PR_AUC", "mean"),
            Test_Precision_Mean=("Test_Precision", "mean"),
            Test_Precision_Std=("Test_Precision", "std"),
            Test_Recall_Mean=("Test_Recall", "mean"),
            Test_Recall_Std=("Test_Recall", "std"),
            Test_F1_Mean=("Test_F1", "mean"),
            Test_F1_Std=("Test_F1", "std"),
            Test_PR_AUC_Mean=("Test_PR_AUC", "mean"),
            Test_PR_AUC_Std=("Test_PR_AUC", "std"),
            Threshold_Mean=("Threshold_Val", "mean"),
        )
        .reset_index()
    )
    summary.to_csv(OUT_DIR / "stage2_5seeds_summary.csv", index=False)
    print("\n" + "=" * 95)
    print("STAGE 2 SUMMARY (5 SEEDS: 42, 100, 777, 999, 2024)")
    print("=" * 95)
    print(summary.to_string(index=False))
    print(f"\n[+] Stage 2 completed in {time.time() - t_start:.1f}s")


if __name__ == "__main__":
    main()
