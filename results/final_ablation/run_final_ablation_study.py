"""Phase C: Controlled GNN & Fusion Ablation Study, Node-Level Error Analysis, Case Studies, and Plots.

Strictly adheres to `ablation_config_manifest.json`:
- Reuses verified A1 (RF), A2 (XGB), A5 (BiDir-SAGE), A6 (RF+XGB), A7 (RF+SAGE), A9 (Tri-Fusion) from `results/final_model/`.
- Trains missing controlled graph ablations across all 5 seeds (42, 100, 777, 999, 2024) under the exact same
  preprocessing, optimizer, loss, schedule, and Validation checkpointing protocol:
    * A3: EgoOnlySAGEControl (hidden=128, No Message Passing — structurally zero neighbor aggregation)
    * A3_ParamMatched: EgoOnlySAGEControl (hidden=206, ~227.5k params matching A5's 227,778 params)
    * A4: DirectionalResGNN (bidirectional=False, use_residual=False, hidden=128, Forward-only)
    * A4_ParamMatched: DirectionalResGNN (bidirectional=False, use_residual=False, hidden=174, ~227.7k params)
- Evaluates inference-time edge-removal perturbation separately (`A5_Perturb_ZeroEdges`) without conflating with retrained A3.
- Computes missing fusion A8 (XGBoost + BiDir-GraphSAGE) and Method-1 renormalized component-drop controls strictly on Validation.
- Performs node-level error correction/introduction analysis, degree/topology stratification, deterministic Validation-priority Case Studies,
  and generates 5 real-data figures under `results/final_ablation/figures/`.
"""
from __future__ import annotations

import copy
import json
from pathlib import Path
import random
import sys
import time
from typing import Any, Dict, List, Tuple

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
PERF_DIR = ROOT / "results" / "performance_improvement"
FINAL_MODEL_DIR = ROOT / "results" / "final_model"
OUT_DIR = Path(__file__).resolve().parent
CKPT_DIR = OUT_DIR / "checkpoints"
FIG_DIR = OUT_DIR / "figures"

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(PERF_DIR) not in sys.path:
    sys.path.insert(0, str(PERF_DIR))

from data_loader import load_elliptic_data
from stage3_gnn import DirectionalResGNN, build_prefix_view
from stage4_5_fusion_and_eval import (
    SEEDS,
    select_best_threshold,
    select_pairwise_fusion_on_val,
    select_trimodal_fusion_on_val,
)


def set_all_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class EgoOnlySAGEControl(nn.Module):
    """True Ego-Only (No Message Passing) Architecture Control matching `SAGE_NoTS_Clip_BiDir_NoRes_CE25`.

    Replaces each SAGEConv(h_in, h_out)'s `W_rel * mean_{j in N(i)} h_j + W_root * h_i`
    strictly with the ego root branch `W_root * h_i + b`, followed by the exact same
    `merge` Linear, `LayerNorm`, `GELU`, `Dropout(0.35)`, and 2-layer `classifier` head
    (`use_residual=False`). Structurally ignores `edge_index` during both training and inference.
    """

    def __init__(self, in_channels: int = 165, hidden_channels: int = 128, out_channels: int = 2, dropout: float = 0.35) -> None:
        super().__init__()
        self.dropout = float(dropout)
        self.input_proj = nn.Sequential(
            nn.Linear(in_channels, hidden_channels),
            nn.LayerNorm(hidden_channels),
            nn.GELU(),
            nn.Dropout(self.dropout),
        )
        self.ego_root1 = nn.Linear(hidden_channels, hidden_channels, bias=True)
        self.merge1 = nn.Linear(hidden_channels, hidden_channels)
        self.norm1 = nn.LayerNorm(hidden_channels)

        self.ego_root2 = nn.Linear(hidden_channels, hidden_channels, bias=True)
        self.merge2 = nn.Linear(hidden_channels, hidden_channels)
        self.norm2 = nn.LayerNorm(hidden_channels)

        self.classifier = nn.Sequential(
            nn.Dropout(self.dropout),
            nn.Linear(hidden_channels, hidden_channels // 2),
            nn.GELU(),
            nn.Dropout(self.dropout * 0.5),
            nn.Linear(hidden_channels // 2, out_channels),
        )

    def encode(self, x: torch.Tensor, edge_index: torch.Tensor | None = None) -> torch.Tensor:
        h0 = self.input_proj(x)
        m1 = self.merge1(self.ego_root1(h0))
        h1 = F.gelu(self.norm1(m1))
        h1 = F.dropout(h1, p=self.dropout, training=self.training)
        m2 = self.merge2(self.ego_root2(h1))
        h2 = F.gelu(self.norm2(m2))
        return h2

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor | None = None) -> torch.Tensor:
        return self.classifier(self.encode(x, edge_index))


def count_params(model: nn.Module) -> int:
    return int(sum(p.numel() for p in model.parameters() if p.requires_grad))


def eval_row_dict(
    code: str,
    name: str,
    category: str,
    provenance: str,
    seed: int,
    y_val: np.ndarray,
    vp: np.ndarray,
    th: float,
    y_test: np.ndarray,
    tp: np.ndarray,
    param_count: int | None = None,
    extra_meta: str = "",
) -> Dict[str, Any]:
    v_pred = (vp >= float(th)).astype(np.int64)
    t_pred = (tp >= float(th)).astype(np.int64)
    v_tn, v_fp, v_fn, v_tp = confusion_matrix(y_val, v_pred, labels=[0, 1]).ravel()
    t_tn, t_fp, t_fn, t_tp = confusion_matrix(y_test, t_pred, labels=[0, 1]).ravel()
    return {
        "Config_ID": code,
        "Model_Name": name,
        "Category": category,
        "Provenance": provenance,
        "Seed": int(seed),
        "Param_Count": int(param_count) if param_count is not None else -1,
        "Threshold_Val": float(th),
        "Meta": extra_meta,
        "Val_Precision": float(precision_score(y_val, v_pred, pos_label=1, zero_division=0)),
        "Val_Recall": float(recall_score(y_val, v_pred, pos_label=1, zero_division=0)),
        "Val_F1": float(f1_score(y_val, v_pred, pos_label=1, zero_division=0)),
        "Val_PR_AUC": float(average_precision_score(y_val, vp, pos_label=1)),
        "Val_ROC_AUC": float(roc_auc_score(y_val, vp)),
        "Val_TP": int(v_tp),
        "Val_FP": int(v_fp),
        "Val_TN": int(v_tn),
        "Val_FN": int(v_fn),
        "Test_Precision": float(precision_score(y_test, t_pred, pos_label=1, zero_division=0)),
        "Test_Recall": float(recall_score(y_test, t_pred, pos_label=1, zero_division=0)),
        "Test_F1": float(f1_score(y_test, t_pred, pos_label=1, zero_division=0)),
        "Test_PR_AUC": float(average_precision_score(y_test, tp, pos_label=1)),
        "Test_ROC_AUC": float(roc_auc_score(y_test, tp)),
        "Test_TP": int(t_tp),
        "Test_FP": int(t_fp),
        "Test_TN": int(t_tn),
        "Test_FN": int(t_fn),
    }


def train_controlled_sage_variant(
    variant_tag: str,
    is_ego_only: bool,
    hidden: int,
    seed: int,
    train_view: dict,
    tr_mask_local: torch.Tensor,
    val_view: dict,
    va_mask_local: torch.Tensor,
    y_val_cpu: np.ndarray,
    device: torch.device,
) -> Tuple[nn.Module, dict]:
    """Train controlled GraphSAGE ablation under identical Stage-3 protocol (`SAGE_NoTS_Clip_*_NoRes_CE25`)."""
    set_all_seeds(seed)
    if is_ego_only:
        model: nn.Module = EgoOnlySAGEControl(in_channels=165, hidden_channels=hidden, out_channels=2, dropout=0.35).to(device)
    else:
        model = DirectionalResGNN(
            in_channels=165,
            hidden_channels=hidden,
            out_channels=2,
            arch="sage",
            dropout=0.35,
            heads=4,
            bidirectional=False,
            use_residual=False,
        ).to(device)

    weights = torch.tensor([1.0, 2.5], dtype=torch.float32, device=device)
    criterion = nn.CrossEntropyLoss(weight=weights)
    epochs = 160
    lr = 0.0018
    weight_decay = 5e-4
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=lr * 0.1)

    best_val_f1 = -1.0
    best_val_pr = -1.0
    best_th = 0.50
    best_epoch = 0
    best_state = None

    for epoch in range(1, epochs + 1):
        model.train()
        optimizer.zero_grad()
        if is_ego_only:
            logits = model(train_view["x"][tr_mask_local])
            loss = criterion(logits, train_view["y"][tr_mask_local])
        else:
            logits = model(train_view["x"], train_view["edge_index"])
            loss = criterion(logits[tr_mask_local], train_view["y"][tr_mask_local])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
        optimizer.step()
        scheduler.step()

        if epoch % 5 == 0 or epoch == epochs:
            model.eval()
            with torch.no_grad():
                if is_ego_only:
                    v_logits = model(val_view["x"][va_mask_local])
                else:
                    v_logits = model(val_view["x"], val_view["edge_index"])[va_mask_local]
                v_probs = torch.softmax(v_logits, dim=1)[:, 1].detach().cpu().numpy()
            th, vf1 = select_best_threshold(y_val_cpu, v_probs)
            vpr = float(average_precision_score(y_val_cpu, v_probs))
            if vf1 > best_val_f1 + 1e-6 or (abs(vf1 - best_val_f1) <= 1e-6 and vpr > best_val_pr):
                best_val_f1 = vf1
                best_val_pr = vpr
                best_th = th
                best_epoch = epoch
                best_state = copy.deepcopy(model.state_dict())

    assert best_state is not None
    model.load_state_dict(best_state)
    model.eval()

    pcount = count_params(model)
    ckpt_payload = {
        "state_dict": best_state,
        "variant_tag": variant_tag,
        "is_ego_only": is_ego_only,
        "hidden": hidden,
        "bidirectional": False,
        "use_residual": False,
        "dropout": 0.35,
        "loss": "ce(w=2.5)",
        "seed": int(seed),
        "best_epoch": int(best_epoch),
        "val_threshold": float(best_th),
        "val_f1": float(best_val_f1),
        "param_count": pcount,
    }
    torch.save(ckpt_payload, CKPT_DIR / f"{variant_tag}_seed{seed}.pt")
    return model, ckpt_payload


def main() -> None:
    t0 = time.time()
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[*] Running Phase C Final Ablation Study on device: {device}")

    # Load data
    data_af, df_af, _ = load_elliptic_data(str(ROOT / "data"), feature_mode="AF")
    x_raw = data_af.x.numpy().copy()
    y_np = data_af.y.numpy().copy()
    ts_np = data_af.time_steps.numpy().copy()
    edge_index_cpu = data_af.edge_index.detach().cpu().clone()
    edges_np = edge_index_cpu.numpy()

    train_m = data_af.train_mask.numpy()
    val_m = data_af.val_mask.numpy()
    test_m = data_af.test_mask.numpy()
    labeled_m = y_np != -1

    val_indices = np.flatnonzero(val_m)
    test_indices = np.flatnonzero(test_m)
    y_val, y_test = y_np[val_m], y_np[test_m]
    ts_val, ts_test = ts_np[val_m], ts_np[test_m]

    # Load locked StandardScaler from frozen bundle & prepare exact NoTS + arcsinh features
    sc_bundle = joblib.load(FINAL_MODEL_DIR / "bundles" / "tri_fusion" / "seed_42" / "StandardScaler_NoTS_seed42.joblib")
    x_nots = x_raw[:, 1:].copy()
    z_tab = sc_bundle["scaler"].transform(x_nots).astype(np.float32)
    z_gnn = (5.0 * np.arcsinh(z_tab / 5.0)).astype(np.float32)

    x_gnn_t = torch.from_numpy(z_gnn)
    y_t = torch.from_numpy(y_np).long()
    ts_t = torch.from_numpy(ts_np).long()

    # =========================================================================
    # 1. LOAD REUSED FROZEN PREDICTIONS & MODELS (A1, A2, A5, A6, A7, A9)
    # =========================================================================
    print("[*] Loading reused verified predictions from frozen bundles (A1, A2, A5, A7, A9)...")
    probs_val: Dict[str, Dict[int, np.ndarray]] = {k: {} for k in (
        "A1", "A2", "A3", "A3_PM", "A4", "A4_PM", "A5", "A5_NoEdge",
        "A6", "A7", "A8", "A9",
        "A9_DropSAGE_Renorm", "A9_DropXGB_Renorm", "A9_DropRF_Renorm",
    )}
    probs_test: Dict[str, Dict[int, np.ndarray]] = {k: {} for k in probs_val}
    thresholds: Dict[str, Dict[int, float]] = {k: {} for k in probs_val}
    meta_notes: Dict[str, Dict[int, str]] = {k: {} for k in probs_val}

    a5_models = {}
    a5_param_count = 0

    for seed in SEEDS:
        tri_npz = np.load(FINAL_MODEL_DIR / "bundles" / "tri_fusion" / f"seed_{seed}" / f"predictions_seed{seed}.npz")
        tri_man = json.loads((FINAL_MODEL_DIR / "bundles" / "tri_fusion" / f"seed_{seed}" / "bundle_seed_manifest.json").read_text(encoding="utf-8"))
        rfs_npz = np.load(FINAL_MODEL_DIR / "bundles" / "rf_bidir_sage" / f"seed_{seed}" / f"predictions_seed{seed}.npz")
        rfs_man = json.loads((FINAL_MODEL_DIR / "bundles" / "rf_bidir_sage" / f"seed_{seed}" / "bundle_seed_manifest.json").read_text(encoding="utf-8"))

        # A1: RF Tuned
        probs_val["A1"][seed], probs_test["A1"][seed] = tri_npz["val_prob_rf"], tri_npz["test_prob_rf"]
        th_a1, _ = select_best_threshold(y_val, probs_val["A1"][seed])
        thresholds["A1"][seed] = th_a1
        meta_notes["A1"][seed] = "RF_NoTS_dNone_cw3"

        # A2: XGBoost Tuned
        probs_val["A2"][seed], probs_test["A2"][seed] = tri_npz["val_prob_xgb"], tri_npz["test_prob_xgb"]
        th_a2, _ = select_best_threshold(y_val, probs_val["A2"][seed])
        thresholds["A2"][seed] = th_a2
        meta_notes["A2"][seed] = "XGB_NoTS_spw2_d8_reg"

        # A5: BiDir-GraphSAGE
        probs_val["A5"][seed], probs_test["A5"][seed] = tri_npz["val_prob_sage"], tri_npz["test_prob_sage"]
        th_a5, _ = select_best_threshold(y_val, probs_val["A5"][seed])
        thresholds["A5"][seed] = th_a5
        meta_notes["A5"][seed] = "SAGE_NoTS_Clip_BiDir_NoRes_CE25(h=128)"

        # Load frozen A5 checkpoint for inference-time edge-removal perturbation check (`A5_NoEdge`)
        ck_s = torch.load(FINAL_MODEL_DIR / "bundles" / "tri_fusion" / f"seed_{seed}" / f"SAGE_Improved_seed{seed}.pt", map_location=device, weights_only=False)
        cfg_s = ck_s["config"]
        ms = DirectionalResGNN(
            in_channels=165, hidden_channels=cfg_s["hidden"], out_channels=2,
            arch="sage", dropout=cfg_s["dropout"], bidirectional=True, use_residual=False,
        ).to(device)
        ms.load_state_dict(ck_s["state_dict"])
        ms.eval()
        a5_models[seed] = ms
        a5_param_count = count_params(ms)

        # A6: RF + XGBoost (Reused exact Validation selection)
        ch6 = select_pairwise_fusion_on_val(y_val, probs_val["A1"][seed], probs_val["A2"][seed], min_alpha=0.00)
        a6_al, a6_th = ch6["alpha"], ch6["threshold"]
        probs_val["A6"][seed] = (1.0 - a6_al) * probs_val["A1"][seed] + a6_al * probs_val["A2"][seed]
        probs_test["A6"][seed] = (1.0 - a6_al) * probs_test["A1"][seed] + a6_al * probs_test["A2"][seed]
        thresholds["A6"][seed] = a6_th
        meta_notes["A6"][seed] = f"alpha_xgb={a6_al:.2f}"

        # A7: RF + BiDir-GraphSAGE (Reused frozen comparison bundle)
        probs_val["A7"][seed], probs_test["A7"][seed] = rfs_npz["val_prob_fused"], rfs_npz["test_prob_fused"]
        thresholds["A7"][seed] = float(rfs_man["classification_threshold"])
        meta_notes["A7"][seed] = f"alpha_sage={rfs_man['fusion_weights']['alpha_sage']:.2f}"

        # A8: NEW Validation-Selected Fusion XGBoost + BiDir-GraphSAGE
        ch8 = select_pairwise_fusion_on_val(y_val, probs_val["A2"][seed], probs_val["A5"][seed], min_alpha=0.05)
        ch8_free = select_pairwise_fusion_on_val(y_val, probs_val["A2"][seed], probs_val["A5"][seed], min_alpha=0.00)
        a8_al, a8_th = ch8["alpha"], ch8["threshold"]
        probs_val["A8"][seed] = (1.0 - a8_al) * probs_val["A2"][seed] + a8_al * probs_val["A5"][seed]
        probs_test["A8"][seed] = (1.0 - a8_al) * probs_test["A2"][seed] + a8_al * probs_test["A5"][seed]
        thresholds["A8"][seed] = a8_th
        meta_notes["A8"][seed] = f"alpha_sage={a8_al:.2f} (unconstrained_alpha={ch8_free['alpha']:.2f})"

        # A9: Official Tri-Fusion RF + XGB + BiDir-GraphSAGE
        probs_val["A9"][seed], probs_test["A9"][seed] = tri_npz["val_prob_fused"], tri_npz["test_prob_fused"]
        thresholds["A9"][seed] = float(tri_man["classification_threshold"])
        w9 = tri_man["fusion_weights"]
        wr, wx, ws = float(w9["w_rf"]), float(w9["w_xgb"]), float(w9["w_sage"])
        meta_notes["A9"][seed] = f"w=({wr:.2f},{wx:.2f},{ws:.2f})"

        # Section 9 Method 1: Component Removal from Frozen A9 with Pre-Defined Weight Renormalization
        # 1) Drop SAGE: renormalize (wr, wx)
        s_rx = wr + wx
        probs_val["A9_DropSAGE_Renorm"][seed] = (wr / s_rx) * probs_val["A1"][seed] + (wx / s_rx) * probs_val["A2"][seed]
        probs_test["A9_DropSAGE_Renorm"][seed] = (wr / s_rx) * probs_test["A1"][seed] + (wx / s_rx) * probs_test["A2"][seed]
        th_ds, _ = select_best_threshold(y_val, probs_val["A9_DropSAGE_Renorm"][seed])
        thresholds["A9_DropSAGE_Renorm"][seed] = th_ds
        meta_notes["A9_DropSAGE_Renorm"][seed] = f"renorm_w=({wr/s_rx:.3f},{wx/s_rx:.3f}),a9_th={thresholds['A9'][seed]:.2f}"

        # 2) Drop XGB: renormalize (wr, ws)
        s_rs = wr + ws
        probs_val["A9_DropXGB_Renorm"][seed] = (wr / s_rs) * probs_val["A1"][seed] + (ws / s_rs) * probs_val["A5"][seed]
        probs_test["A9_DropXGB_Renorm"][seed] = (wr / s_rs) * probs_test["A1"][seed] + (ws / s_rs) * probs_test["A5"][seed]
        th_dx, _ = select_best_threshold(y_val, probs_val["A9_DropXGB_Renorm"][seed])
        thresholds["A9_DropXGB_Renorm"][seed] = th_dx
        meta_notes["A9_DropXGB_Renorm"][seed] = f"renorm_w=({wr/s_rs:.3f},{ws/s_rs:.3f})"

        # 3) Drop RF: renormalize (wx, ws)
        s_xs = wx + ws
        probs_val["A9_DropRF_Renorm"][seed] = (wx / s_xs) * probs_val["A2"][seed] + (ws / s_xs) * probs_val["A5"][seed]
        probs_test["A9_DropRF_Renorm"][seed] = (wx / s_xs) * probs_test["A2"][seed] + (ws / s_xs) * probs_test["A5"][seed]
        th_dr, _ = select_best_threshold(y_val, probs_val["A9_DropRF_Renorm"][seed])
        thresholds["A9_DropRF_Renorm"][seed] = th_dr
        meta_notes["A9_DropRF_Renorm"][seed] = f"renorm_w=({wx/s_xs:.3f},{ws/s_xs:.3f})"

    # =========================================================================
    # 2. TRAIN CONTROLLED GRAPH ABLATIONS (A3, A3_PM, A4, A4_PM) ACROSS 5 SEEDS
    # =========================================================================
    print("[*] Training controlled GraphSAGE ablations (A3 Ego-Only, A3_ParamMatched, A4 Forward-Only, A4_ParamMatched)...")
    train_view = build_prefix_view(x_gnn_t, y_t, ts_t, edge_index_cpu, 30, device)
    val_view = build_prefix_view(x_gnn_t, y_t, ts_t, edge_index_cpu, 34, device)
    tr_mask_local = (train_view["ts"] <= 30) & (train_view["y"] != -1)
    va_mask_local = (val_view["ts"] >= 31) & (val_view["ts"] <= 34) & (val_view["y"] != -1)

    trained_ctrl_models: Dict[str, Dict[int, nn.Module]] = {"A3": {}, "A3_PM": {}, "A4": {}, "A4_PM": {}}
    ctrl_params: Dict[str, int] = {}

    ctrl_specs = [
        ("A3", "A3_EgoOnly_h128", True, 128),
        ("A3_PM", "A3_EgoOnly_ParamMatched_h206", True, 206),
        ("A4", "A4_ForwardOnly_h128", False, 128),
        ("A4_PM", "A4_ForwardOnly_ParamMatched_h174", False, 174),
    ]

    for short_key, tag_name, is_ego, hid in ctrl_specs:
        t_v = time.time()
        for seed in SEEDS:
            m_ctrl, ck_meta = train_controlled_sage_variant(
                variant_tag=tag_name,
                is_ego_only=is_ego,
                hidden=hid,
                seed=seed,
                train_view=train_view,
                tr_mask_local=tr_mask_local,
                val_view=val_view,
                va_mask_local=va_mask_local,
                y_val_cpu=y_val,
                device=device,
            )
            trained_ctrl_models[short_key][seed] = m_ctrl
            ctrl_params[short_key] = ck_meta["param_count"]
            thresholds[short_key][seed] = ck_meta["val_threshold"]
            meta_notes[short_key][seed] = f"{tag_name}(ep={ck_meta['best_epoch']})"
        print(f"  [+] Completed 5 seeds of {tag_name} (params={ctrl_params[short_key]:,}) in {time.time() - t_v:.1f}s")

    # Compute Validation & step-by-step Test predictions for A3, A3_PM, A4, A4_PM, and A5_Perturb_ZeroEdges
    empty_edges_gpu = torch.empty((2, 0), dtype=torch.long, device=device)
    ev_mask_global = (ts_np >= 35) & (ts_np <= 49) & labeled_m
    ev_buffers = {
        k: {s: np.full(len(y_np), np.nan, dtype=np.float64) for s in SEEDS}
        for k in ("A3", "A3_PM", "A4", "A4_PM", "A5_NoEdge")
    }

    with torch.no_grad():
        for seed in SEEDS:
            for k in ("A3", "A3_PM"):
                probs_val[k][seed] = (
                    torch.softmax(trained_ctrl_models[k][seed](val_view["x"][va_mask_local]), dim=1)[:, 1].cpu().numpy()
                )
            for k in ("A4", "A4_PM"):
                probs_val[k][seed] = (
                    torch.softmax(trained_ctrl_models[k][seed](val_view["x"], val_view["edge_index"])[va_mask_local], dim=1)[:, 1].cpu().numpy()
                )
            # Inference-time edge removal on frozen A5 checkpoint
            probs_val["A5_NoEdge"][seed] = (
                torch.softmax(a5_models[seed](val_view["x"], empty_edges_gpu)[va_mask_local], dim=1)[:, 1].cpu().numpy()
            )
            # Keep frozen A5 threshold so perturbation directly measures impact of removing edges on deployed A5!
            thresholds["A5_NoEdge"][seed] = thresholds["A5"][seed]
            meta_notes["A5_NoEdge"][seed] = f"Frozen_A5_ckpt_with_0_edges(th={thresholds['A5'][seed]:.2f})"

        del train_view, val_view

        # Ego-only Test inference (node-wise, exact equivalence)
        x_test_gpu = x_gnn_t[test_indices].to(device)
        for seed in SEEDS:
            for k in ("A3", "A3_PM"):
                probs_test[k][seed] = torch.softmax(trained_ctrl_models[k][seed](x_test_gpu), dim=1)[:, 1].cpu().numpy()
            probs_test["A5_NoEdge"][seed] = torch.softmax(a5_models[seed](x_test_gpu, empty_edges_gpu), dim=1)[:, 1].cpu().numpy()
        del x_test_gpu

        # Forward-only Test inference step-by-step prefix 35..49 (exact temporal prefix protocol)
        for step in range(35, 50):
            step_targets = np.flatnonzero(ev_mask_global & (ts_np == step))
            vw = build_prefix_view(x_gnn_t, y_t, ts_t, edge_index_cpu, step, device)
            loc = vw["remap"][torch.from_numpy(step_targets)].to(device)
            for seed in SEEDS:
                for k in ("A4", "A4_PM"):
                    ev_buffers[k][seed][step_targets] = (
                        torch.softmax(trained_ctrl_models[k][seed](vw["x"], vw["edge_index"])[loc], dim=1)[:, 1].cpu().numpy()
                    )
            del vw

    for seed in SEEDS:
        for k in ("A4", "A4_PM"):
            probs_test[k][seed] = ev_buffers[k][seed][test_indices]

    # Save all newly generated probabilities to compressed npz for deterministic unit-test verification
    new_npz = {"val_node_indices": val_indices, "test_node_indices": test_indices, "y_val": y_val, "y_test": y_test}
    for k in ("A3", "A3_PM", "A4", "A4_PM", "A5_NoEdge", "A8", "A9_DropSAGE_Renorm", "A9_DropXGB_Renorm", "A9_DropRF_Renorm"):
        for seed in SEEDS:
            new_npz[f"{k}_seed{seed}_val"] = probs_val[k][seed]
            new_npz[f"{k}_seed{seed}_test"] = probs_test[k][seed]
    np.savez_compressed(OUT_DIR / "ablation_new_probs.npz", **new_npz)

    # =========================================================================
    # 3. BUILD ALL-SEEDS & SUMMARY TABLES (`ablation_all_seeds.csv`, `ablation_summary.csv`,
    #    `graph_ablation_summary.csv`, `fusion_ablation_summary.csv`, `paired_metric_deltas.csv`)
    # =========================================================================
    model_catalog = [
        ("A1", "RF Tuned", "Tabular_Standalone", "REUSED_VERIFIED", None),
        ("A2", "XGBoost Tuned", "Tabular_Standalone", "REUSED_VERIFIED", None),
        ("A3", "GraphSAGE No-MP (Ego-Only h=128)", "Graph_Ablation_Retrained", "NEW_TRAINED", ctrl_params["A3"]),
        ("A3_PM", "GraphSAGE No-MP Param-Matched (h=206)", "Graph_Ablation_Retrained", "NEW_TRAINED", ctrl_params["A3_PM"]),
        ("A4", "GraphSAGE Forward-Only (h=128)", "Graph_Ablation_Retrained", "NEW_TRAINED", ctrl_params["A4"]),
        ("A4_PM", "GraphSAGE Forward-Only Param-Matched (h=174)", "Graph_Ablation_Retrained", "NEW_TRAINED", ctrl_params["A4_PM"]),
        ("A5", "BiDir-GraphSAGE Improved (h=128)", "Graph_Ablation_Retrained", "REUSED_VERIFIED", a5_param_count),
        ("A5_NoEdge", "BiDir-GraphSAGE Inference Edge Removal", "Graph_Perturbation_InferenceOnly", "NEW_PERTURBATION", a5_param_count),
        ("A6", "Fusion: RF + XGBoost", "Fusion_ValSelected", "REUSED_VERIFIED", None),
        ("A7", "Fusion: RF + BiDir-GraphSAGE", "Fusion_ValSelected", "REUSED_VERIFIED", None),
        ("A8", "Fusion: XGBoost + BiDir-GraphSAGE", "Fusion_ValSelected", "NEW_VAL_FUSION", None),
        ("A9", "Tri-Fusion: RF + XGB + BiDir-GraphSAGE", "Fusion_ValSelected_Official", "REUSED_VERIFIED", None),
        ("A9_DropSAGE_Renorm", "Tri-Fusion Drop SAGE (Renormalized RF+XGB)", "Fusion_ComponentDrop_Renorm", "NEW_RENORM_CONTROL", None),
        ("A9_DropXGB_Renorm", "Tri-Fusion Drop XGB (Renormalized RF+SAGE)", "Fusion_ComponentDrop_Renorm", "NEW_RENORM_CONTROL", None),
        ("A9_DropRF_Renorm", "Tri-Fusion Drop RF (Renormalized XGB+SAGE)", "Fusion_ComponentDrop_Renorm", "NEW_RENORM_CONTROL", None),
    ]

    all_seed_rows = []
    for code, mname, cat, prov, pcnt in model_catalog:
        for seed in SEEDS:
            all_seed_rows.append(
                eval_row_dict(
                    code, mname, cat, prov, seed,
                    y_val, probs_val[code][seed], thresholds[code][seed],
                    y_test, probs_test[code][seed],
                    param_count=pcnt, extra_meta=meta_notes[code][seed],
                )
            )
    df_all = pd.DataFrame(all_seed_rows)
    df_all.to_csv(OUT_DIR / "ablation_all_seeds.csv", index=False)

    df_summary = (
        df_all.groupby(["Config_ID", "Model_Name", "Category", "Provenance", "Param_Count"], sort=False)
        .agg(
            Seeds=("Seed", "count"),
            Val_F1_Mean=("Val_F1", "mean"),
            Val_F1_Std=("Val_F1", "std"),
            Val_Precision_Mean=("Val_Precision", "mean"),
            Val_Precision_Std=("Val_Precision", "std"),
            Val_Recall_Mean=("Val_Recall", "mean"),
            Val_Recall_Std=("Val_Recall", "std"),
            Val_PR_AUC_Mean=("Val_PR_AUC", "mean"),
            Val_PR_AUC_Std=("Val_PR_AUC", "std"),
            Val_FP_Mean=("Val_FP", "mean"),
            Val_FN_Mean=("Val_FN", "mean"),
            Test_F1_Mean=("Test_F1", "mean"),
            Test_F1_Std=("Test_F1", "std"),
            Test_Precision_Mean=("Test_Precision", "mean"),
            Test_Precision_Std=("Test_Precision", "std"),
            Test_Recall_Mean=("Test_Recall", "mean"),
            Test_Recall_Std=("Test_Recall", "std"),
            Test_PR_AUC_Mean=("Test_PR_AUC", "mean"),
            Test_PR_AUC_Std=("Test_PR_AUC", "std"),
            Test_TP_Mean=("Test_TP", "mean"),
            Test_FP_Mean=("Test_FP", "mean"),
            Test_TN_Mean=("Test_TN", "mean"),
            Test_FN_Mean=("Test_FN", "mean"),
            Threshold_Mean=("Threshold_Val", "mean"),
        )
        .reset_index()
    )
    df_summary.to_csv(OUT_DIR / "ablation_summary.csv", index=False)

    # Focused summaries
    df_graph_sum = df_summary[df_summary["Config_ID"].isin(["A3", "A3_PM", "A4", "A4_PM", "A5", "A5_NoEdge"])].copy()
    df_graph_sum.to_csv(OUT_DIR / "graph_ablation_summary.csv", index=False)

    df_fusion_sum = df_summary[df_summary["Config_ID"].isin([
        "A1", "A2", "A5", "A6", "A7", "A8", "A9",
        "A9_DropSAGE_Renorm", "A9_DropXGB_Renorm", "A9_DropRF_Renorm",
    ])].copy()
    df_fusion_sum.to_csv(OUT_DIR / "fusion_ablation_summary.csv", index=False)

    # Paired per-seed deltas (Section 9 & 13)
    paired_comparisons = [
        ("A3_to_A4_MessagePassing_h128", "A3", "A4", "Effect of Forward Message Passing over Retrained Ego-Only (h=128)"),
        ("A3PM_to_A4PM_MessagePassing_ParamMatched", "A3_PM", "A4_PM", "Effect of Forward Message Passing (Parameter-Matched ~227.6k)"),
        ("A4_to_A5_Bidirectional_h128", "A4", "A5", "Effect of Bidirectional Message Passing over Forward-Only (h=128)"),
        ("A4PM_to_A5_Bidirectional_ParamMatched", "A4_PM", "A5", "Effect of Bidirectional Message Passing over Param-Matched Forward-Only (~227.7k)"),
        ("A5_to_A5NoEdge_InferencePerturbation", "A5_NoEdge", "A5", "Reliance of Frozen BiDir-SAGE on Live Graph Edges at Inference"),
        ("A1_to_A7_Add_SAGE_to_RF_ValSelected", "A1", "A7", "Method 2: Adding BiDir-GraphSAGE to RF (Independent Val Selection)"),
        ("A2_to_A8_Add_SAGE_to_XGB_ValSelected", "A2", "A8", "Method 2: Adding BiDir-GraphSAGE to XGBoost (Independent Val Selection)"),
        ("A6_to_A9_Add_SAGE_to_RF_XGB_ValSelected", "A6", "A9", "Method 2: Adding BiDir-GraphSAGE to RF+XGB (Independent Val Selection)"),
        ("A9DropSAGE_to_A9_Add_SAGE_Renormalized", "A9_DropSAGE_Renorm", "A9", "Method 1: Restoring BiDir-GraphSAGE vs Renormalized Drop-SAGE from Tri-Fusion"),
        ("A9DropXGB_to_A9_Add_XGB_Renormalized", "A9_DropXGB_Renorm", "A9", "Method 1: Restoring XGBoost vs Renormalized Drop-XGB from Tri-Fusion"),
        ("A9DropRF_to_A9_Add_RF_Renormalized", "A9_DropRF_Renorm", "A9", "Method 1: Restoring RF vs Renormalized Drop-RF from Tri-Fusion"),
    ]

    delta_rows = []
    for comp_id, base_k, treat_k, desc in paired_comparisons:
        b_df = df_all[df_all["Config_ID"] == base_k].sort_values("Seed").reset_index(drop=True)
        t_df = df_all[df_all["Config_ID"] == treat_k].sort_values("Seed").reset_index(drop=True)
        for idx, seed in enumerate(SEEDS):
            delta_rows.append({
                "Comparison_ID": comp_id,
                "Description": desc,
                "Base_Config": base_k,
                "Treatment_Config": treat_k,
                "Seed": str(seed),
                "Row_Type": "PER_SEED",
                "Val_Delta_F1": float(t_df.loc[idx, "Val_F1"] - b_df.loc[idx, "Val_F1"]),
                "Val_Delta_Precision": float(t_df.loc[idx, "Val_Precision"] - b_df.loc[idx, "Val_Precision"]),
                "Val_Delta_Recall": float(t_df.loc[idx, "Val_Recall"] - b_df.loc[idx, "Val_Recall"]),
                "Val_Delta_PR_AUC": float(t_df.loc[idx, "Val_PR_AUC"] - b_df.loc[idx, "Val_PR_AUC"]),
                "Val_Delta_FP": float(t_df.loc[idx, "Val_FP"] - b_df.loc[idx, "Val_FP"]),
                "Val_Delta_FN": float(t_df.loc[idx, "Val_FN"] - b_df.loc[idx, "Val_FN"]),
                "Test_Delta_F1": float(t_df.loc[idx, "Test_F1"] - b_df.loc[idx, "Test_F1"]),
                "Test_Delta_Precision": float(t_df.loc[idx, "Test_Precision"] - b_df.loc[idx, "Test_Precision"]),
                "Test_Delta_Recall": float(t_df.loc[idx, "Test_Recall"] - b_df.loc[idx, "Test_Recall"]),
                "Test_Delta_PR_AUC": float(t_df.loc[idx, "Test_PR_AUC"] - b_df.loc[idx, "Test_PR_AUC"]),
                "Test_Delta_FP": float(t_df.loc[idx, "Test_FP"] - b_df.loc[idx, "Test_FP"]),
                "Test_Delta_FN": float(t_df.loc[idx, "Test_FN"] - b_df.loc[idx, "Test_FN"]),
            })
        sub = pd.DataFrame([r for r in delta_rows if r["Comparison_ID"] == comp_id and r["Row_Type"] == "PER_SEED"])
        for agg_type in ("MEAN", "STD_DDOF1"):
            fn_agg = np.mean if agg_type == "MEAN" else (lambda s: float(np.std(s, ddof=1)))
            delta_rows.append({
                "Comparison_ID": comp_id,
                "Description": desc,
                "Base_Config": base_k,
                "Treatment_Config": treat_k,
                "Seed": agg_type,
                "Row_Type": "SUMMARY",
                "Val_Delta_F1": float(fn_agg(sub["Val_Delta_F1"])),
                "Val_Delta_Precision": float(fn_agg(sub["Val_Delta_Precision"])),
                "Val_Delta_Recall": float(fn_agg(sub["Val_Delta_Recall"])),
                "Val_Delta_PR_AUC": float(fn_agg(sub["Val_Delta_PR_AUC"])),
                "Val_Delta_FP": float(fn_agg(sub["Val_Delta_FP"])),
                "Val_Delta_FN": float(fn_agg(sub["Val_Delta_FN"])),
                "Test_Delta_F1": float(fn_agg(sub["Test_Delta_F1"])),
                "Test_Delta_Precision": float(fn_agg(sub["Test_Delta_Precision"])),
                "Test_Delta_Recall": float(fn_agg(sub["Test_Delta_Recall"])),
                "Test_Delta_PR_AUC": float(fn_agg(sub["Test_Delta_PR_AUC"])),
                "Test_Delta_FP": float(fn_agg(sub["Test_Delta_FP"])),
                "Test_Delta_FN": float(fn_agg(sub["Test_Delta_FN"])),
            })

    df_deltas = pd.DataFrame(delta_rows)
    df_deltas.to_csv(OUT_DIR / "paired_metric_deltas.csv", index=False)

    # =========================================================================
    # 4. NODE-LEVEL ERROR CORRECTION vs NEW ERROR ANALYSIS (Section 11)
    # =========================================================================
    print("[*] Computing node-level error corrections, newly introduced errors, and topology breakdown...")
    err_pairs = [
        ("RF_vs_RF_SAGE", "A1", "A7"),
        ("RF_XGB_vs_TriFusion", "A6", "A9"),
        ("XGB_vs_XGB_SAGE", "A2", "A8"),
    ]
    error_rows = []

    for pair_label, base_k, fus_k in err_pairs:
        for split_name, y_s, p_store in [("Validation_31_34", y_val, probs_val), ("Historical_Test_35_49", y_test, probs_test)]:
            per_seed_tmp = []
            for seed in SEEDS:
                b_pred = (p_store[base_k][seed] >= thresholds[base_k][seed]).astype(np.int64)
                f_pred = (p_store[fus_k][seed] >= thresholds[fus_k][seed]).astype(np.int64)
                b_ok = b_pred == y_s
                f_ok = f_pred == y_s

                both_correct = int((b_ok & f_ok).sum())
                both_wrong = int((~b_ok & ~f_ok).sum())
                fixed_total = int((~b_ok & f_ok).sum())
                broken_total = int((b_ok & ~f_ok).sum())

                fp_fixed = int(((y_s == 0) & (b_pred == 1) & (f_pred == 0)).sum())
                fn_fixed = int(((y_s == 1) & (b_pred == 0) & (f_pred == 1)).sum())
                fp_intro = int(((y_s == 0) & (b_pred == 0) & (f_pred == 1)).sum())
                fn_intro = int(((y_s == 1) & (b_pred == 1) & (f_pred == 0)).sum())

                assert fixed_total == fp_fixed + fn_fixed
                assert broken_total == fp_intro + fn_intro

                row = {
                    "Comparison": pair_label,
                    "Base_Model": base_k,
                    "Fusion_Model": fus_k,
                    "Split": split_name,
                    "Seed": str(seed),
                    "Total_Labeled_Nodes": int(len(y_s)),
                    "Both_Correct": float(both_correct),
                    "Both_Wrong": float(both_wrong),
                    "Errors_Corrected_Total": float(fixed_total),
                    "FP_Corrected": float(fp_fixed),
                    "FN_Corrected": float(fn_fixed),
                    "New_Errors_Introduced_Total": float(broken_total),
                    "FP_Introduced": float(fp_intro),
                    "FN_Introduced": float(fn_intro),
                    "Net_Errors_Reduced": float(fixed_total - broken_total),
                    "Correction_to_Harm_Ratio": round(float(fixed_total) / max(float(broken_total), 1.0), 3),
                }
                error_rows.append(row)
                per_seed_tmp.append(row)

            tmp_df = pd.DataFrame(per_seed_tmp)
            num_cols = [
                "Both_Correct", "Both_Wrong", "Errors_Corrected_Total", "FP_Corrected", "FN_Corrected",
                "New_Errors_Introduced_Total", "FP_Introduced", "FN_Introduced", "Net_Errors_Reduced",
                "Correction_to_Harm_Ratio",
            ]
            for stat_label, fn_stat in [("MEAN", np.mean), ("STD_DDOF1", lambda s: float(np.std(s, ddof=1)))]:
                agg_row = {
                    "Comparison": pair_label,
                    "Base_Model": base_k,
                    "Fusion_Model": fus_k,
                    "Split": split_name,
                    "Seed": stat_label,
                    "Total_Labeled_Nodes": int(len(y_s)),
                }
                for c in num_cols:
                    agg_row[c] = round(float(fn_stat(tmp_df[c])), 4)
                error_rows.append(agg_row)

    df_errors = pd.DataFrame(error_rows)
    df_errors.to_csv(OUT_DIR / "error_correction_summary.csv", index=False)

    # =========================================================================
    # 5. CONTROLLED NODE DEGREE & TOPOLOGY STRATIFICATION (`node_degree_analysis.csv`)
    # =========================================================================
    src_e, dst_e = edges_np[0], edges_np[1]
    N_all = len(y_np)
    in_deg_all = np.bincount(dst_e, minlength=N_all)
    out_deg_all = np.bincount(src_e, minlength=N_all)

    # Compute exact 1-hop & 2-hop undirected neighborhood sizes and 1-hop label composition per node
    adj_undir: List[set] = [set() for _ in range(N_all)]
    for u, v in zip(src_e.tolist(), dst_e.tolist()):
        adj_undir[u].add(v)
        adj_undir[v].add(u)

    deg_1hop = np.array([len(s) for s in adj_undir], dtype=np.int64)
    # Compute 2-hop size only for Val + Test labeled nodes (19,659 nodes -> super fast < 0.5s!)
    eval_union_indices = np.concatenate([val_indices, test_indices])
    deg_2hop_map = {}
    for nid in eval_union_indices.tolist():
        n1 = adj_undir[nid]
        n2 = set(n1)
        for nb in n1:
            n2.update(adj_undir[nb])
        n2.discard(nid)
        deg_2hop_map[nid] = len(n2)

    def bucket_deg(d: int) -> str:
        if d == 0:
            return "0"
        if d == 1:
            return "1"
        if d <= 5:
            return "2-5"
        return ">5"

    def bucket_nb1(d: int) -> str:
        if d <= 1:
            return "0-1"
        if d <= 5:
            return "2-5"
        if d <= 15:
            return "6-15"
        return ">15"

    deg_analysis_rows = []
    for split_label, idxs, y_s, ts_s, p_store in [
        ("Validation_31_34", val_indices, y_val, ts_val, probs_val),
        ("Historical_Test_35_49", test_indices, y_test, ts_test, probs_test),
    ]:
        in_d = in_deg_all[idxs]
        out_d = out_deg_all[idxs]
        nb1 = deg_1hop[idxs]
        nb2 = np.array([deg_2hop_map[int(i)] for i in idxs], dtype=np.int64)

        strata_defs = [
            ("Has_Incoming_Edges", "in_degree == 0 (No Incoming Edges)", in_d == 0),
            ("Has_Incoming_Edges", "in_degree >= 1 (Has Incoming Edges)", in_d >= 1),
            ("In_Degree_Bucket", "in_deg=0", in_d == 0),
            ("In_Degree_Bucket", "in_deg=1", in_d == 1),
            ("In_Degree_Bucket", "in_deg=2..5", (in_d >= 2) & (in_d <= 5)),
            ("In_Degree_Bucket", "in_deg>5", in_d > 5),
            ("Out_Degree_Bucket", "out_deg=0", out_d == 0),
            ("Out_Degree_Bucket", "out_deg=1", out_d == 1),
            ("Out_Degree_Bucket", "out_deg=2..5", (out_d >= 2) & (out_d <= 5)),
            ("Out_Degree_Bucket", "out_deg>5", out_d > 5),
            ("Neighborhood_1Hop", "1hop=0..1", nb1 <= 1),
            ("Neighborhood_1Hop", "1hop=2..5", (nb1 >= 2) & (nb1 <= 5)),
            ("Neighborhood_1Hop", "1hop=6..15", (nb1 >= 6) & (nb1 <= 15)),
            ("Neighborhood_1Hop", "1hop>15", nb1 > 15),
            ("Neighborhood_2Hop", "2hop<=5", nb2 <= 5),
            ("Neighborhood_2Hop", "2hop=6..20", (nb2 >= 6) & (nb2 <= 20)),
            ("Neighborhood_2Hop", "2hop>20", nb2 > 20),
            ("Class_Label", "GroundTruth_Licit(0)", y_s == 0),
            ("Class_Label", "GroundTruth_Illicit(1)", y_s == 1),
        ]
        if split_label == "Historical_Test_35_49":
            strata_defs += [
                ("Temporal_Regime", "Pre_Drift_35_42", ts_s <= 42),
                ("Temporal_Regime", "Post_Drift_43_49", ts_s >= 43),
            ]
        else:
            for step_v in (31, 32, 33, 34):
                strata_defs.append(("Time_Step", f"step_{step_v}", ts_s == step_v))

        for dim_name, stratum_name, mask_s in strata_defs:
            n_sub = int(mask_s.sum())
            if n_sub == 0:
                continue
            n_ill = int((y_s[mask_s] == 1).sum())

            # Average across 5 seeds: A4 vs A5 F1, A1->A7 fixed/broken, A6->A9 fixed/broken
            a3_f1s, a4_f1s, a5_f1s, a1_f1s, a7_f1s, a6_f1s, a9_f1s = [], [], [], [], [], [], []
            rfs_fixed, rfs_broken, tri_fixed, tri_broken = [], [], [], []

            for seed in SEEDS:
                p_a3 = (p_store["A3"][seed][mask_s] >= thresholds["A3"][seed]).astype(np.int64)
                p_a4 = (p_store["A4"][seed][mask_s] >= thresholds["A4"][seed]).astype(np.int64)
                p_a5 = (p_store["A5"][seed][mask_s] >= thresholds["A5"][seed]).astype(np.int64)
                p_a1 = (p_store["A1"][seed][mask_s] >= thresholds["A1"][seed]).astype(np.int64)
                p_a7 = (p_store["A7"][seed][mask_s] >= thresholds["A7"][seed]).astype(np.int64)
                p_a6 = (p_store["A6"][seed][mask_s] >= thresholds["A6"][seed]).astype(np.int64)
                p_a9 = (p_store["A9"][seed][mask_s] >= thresholds["A9"][seed]).astype(np.int64)
                yt_sub = y_s[mask_s]

                if n_ill > 0:
                    a3_f1s.append(float(f1_score(yt_sub, p_a3, pos_label=1, zero_division=0)))
                    a4_f1s.append(float(f1_score(yt_sub, p_a4, pos_label=1, zero_division=0)))
                    a5_f1s.append(float(f1_score(yt_sub, p_a5, pos_label=1, zero_division=0)))
                    a1_f1s.append(float(f1_score(yt_sub, p_a1, pos_label=1, zero_division=0)))
                    a7_f1s.append(float(f1_score(yt_sub, p_a7, pos_label=1, zero_division=0)))
                    a6_f1s.append(float(f1_score(yt_sub, p_a6, pos_label=1, zero_division=0)))
                    a9_f1s.append(float(f1_score(yt_sub, p_a9, pos_label=1, zero_division=0)))

                rfs_fixed.append(int(((p_a1 != yt_sub) & (p_a7 == yt_sub)).sum()))
                rfs_broken.append(int(((p_a1 == yt_sub) & (p_a7 != yt_sub)).sum()))
                tri_fixed.append(int(((p_a6 != yt_sub) & (p_a9 == yt_sub)).sum()))
                tri_broken.append(int(((p_a6 == yt_sub) & (p_a9 != yt_sub)).sum()))

            deg_analysis_rows.append({
                "Split": split_label,
                "Stratification_Axis": dim_name,
                "Stratum": stratum_name,
                "Node_Count": n_sub,
                "Illicit_Count": n_ill,
                "A3_NoMP_F1_Mean": round(float(np.mean(a3_f1s)), 4) if a3_f1s else np.nan,
                "A4_Fwd_F1_Mean": round(float(np.mean(a4_f1s)), 4) if a4_f1s else np.nan,
                "A5_BiDir_F1_Mean": round(float(np.mean(a5_f1s)), 4) if a5_f1s else np.nan,
                "A1_RF_F1_Mean": round(float(np.mean(a1_f1s)), 4) if a1_f1s else np.nan,
                "A7_RF_SAGE_F1_Mean": round(float(np.mean(a7_f1s)), 4) if a7_f1s else np.nan,
                "A6_RF_XGB_F1_Mean": round(float(np.mean(a6_f1s)), 4) if a6_f1s else np.nan,
                "A9_TriFusion_F1_Mean": round(float(np.mean(a9_f1s)), 4) if a9_f1s else np.nan,
                "RF_to_RFSAGE_ErrorsFixed_Mean": round(float(np.mean(rfs_fixed)), 2),
                "RF_to_RFSAGE_ErrorsIntroduced_Mean": round(float(np.mean(rfs_broken)), 2),
                "RF_to_RFSAGE_NetGain_Mean": round(float(np.mean(rfs_fixed) - np.mean(rfs_broken)), 2),
                "RFXGB_to_TriFusion_ErrorsFixed_Mean": round(float(np.mean(tri_fixed)), 2),
                "RFXGB_to_TriFusion_ErrorsIntroduced_Mean": round(float(np.mean(tri_broken)), 2),
                "RFXGB_to_TriFusion_NetGain_Mean": round(float(np.mean(tri_fixed) - np.mean(tri_broken)), 2),
            })

    pd.DataFrame(deg_analysis_rows).to_csv(OUT_DIR / "node_degree_analysis.csv", index=False)

    # =========================================================================
    # 6. DETERMINISTIC CASE STUDIES PRIORITIZING VALIDATION (`case_studies.csv`)
    # =========================================================================
    print("[*] Extracting deterministic Case Studies (prioritizing Validation 31-34, Seed 42)...")
    seed_cs = 42
    tx_all = df_af["txId"].to_numpy(dtype=np.int64)

    def build_case_record(
        case_id: str,
        case_type: str,
        split_str: str,
        local_pos: int,
        global_nid: int,
        p_store: dict,
        fusion_key: str,
        base_key: str,
        note: str,
    ) -> Dict[str, Any]:
        n1 = adj_undir[global_nid]
        n1_labels = y_np[list(n1)] if len(n1) > 0 else np.array([], dtype=np.int64)
        p_base = float(p_store[base_key][seed_cs][local_pos])
        p_fus = float(p_store[fusion_key][seed_cs][local_pos])
        th_base = float(thresholds[base_key][seed_cs])
        th_fus = float(thresholds[fusion_key][seed_cs])
        gt = int(y_np[global_nid])
        return {
            "Case_ID": case_id,
            "Case_Category": case_type,
            "Split": split_str,
            "Seed": seed_cs,
            "Comparison": f"{base_key}_vs_{fusion_key}",
            "Transaction_ID": int(tx_all[global_nid]),
            "Node_Index": int(global_nid),
            "Time_Step": int(ts_np[global_nid]),
            "Ground_Truth_Label": "Illicit (1)" if gt == 1 else ("Licit (0)" if gt == 0 else "Unknown (-1)"),
            "Ground_Truth_Int": gt,
            "P_RF_A1": round(float(p_store["A1"][seed_cs][local_pos]), 6),
            "P_XGB_A2": round(float(p_store["A2"][seed_cs][local_pos]), 6),
            "P_SAGE_NoMP_A3": round(float(p_store["A3"][seed_cs][local_pos]), 6),
            "P_SAGE_Fwd_A4": round(float(p_store["A4"][seed_cs][local_pos]), 6),
            "P_SAGE_BiDir_A5": round(float(p_store["A5"][seed_cs][local_pos]), 6),
            "P_Base": round(p_base, 6),
            "Base_Threshold": th_base,
            "Base_Predicted_Class": int(p_base >= th_base),
            "P_Fusion": round(p_fus, 6),
            "Fusion_Threshold": th_fus,
            "Fusion_Predicted_Class": int(p_fus >= th_fus),
            "In_Degree": int(in_deg_all[global_nid]),
            "Out_Degree": int(out_deg_all[global_nid]),
            "Undirected_1Hop_Count": int(len(n1)),
            "Undirected_2Hop_Count": int(deg_2hop_map[global_nid]),
            "Neighbors_1Hop_Illicit": int((n1_labels == 1).sum()),
            "Neighbors_1Hop_Licit": int((n1_labels == 0).sum()),
            "Neighbors_1Hop_Unknown": int((n1_labels == -1).sum()),
            "Selection_Rule_Note": note,
        }

    case_rows: List[Dict[str, Any]] = []
    a1_v_pred = (probs_val["A1"][seed_cs] >= thresholds["A1"][seed_cs]).astype(np.int64)
    a7_v_pred = (probs_val["A7"][seed_cs] >= thresholds["A7"][seed_cs]).astype(np.int64)
    a6_v_pred = (probs_val["A6"][seed_cs] >= thresholds["A6"][seed_cs]).astype(np.int64)
    a9_v_pred = (probs_val["A9"][seed_cs] >= thresholds["A9"][seed_cs]).astype(np.int64)
    a4_v_pred = (probs_val["A4"][seed_cs] >= thresholds["A4"][seed_cs]).astype(np.int64)
    a5_v_pred = (probs_val["A5"][seed_cs] >= thresholds["A5"][seed_cs]).astype(np.int64)

    # Case 1 (Validation): RF wrong, Fusion (A7) right — deterministic max |P_A7 - P_A1|
    c1_cands = np.flatnonzero((a1_v_pred != y_val) & (a7_v_pred == y_val))
    if len(c1_cands) > 0:
        best_c1 = int(c1_cands[np.argmax(np.abs(probs_val["A7"][seed_cs][c1_cands] - probs_val["A1"][seed_cs][c1_cands]))])
        case_rows.append(build_case_record(
            "Case_1A_Val", "RF_Wrong_Fusion_Right", "Validation (31-34)",
            best_c1, int(val_indices[best_c1]), probs_val, "A7", "A1",
            f"Selected from {len(c1_cands)} Validation nodes where RF erred and RF+SAGE corrected (max |P_A7 - P_A1|)",
        ))
    # Also Case 1B for Official Model (RF+XGB wrong -> Tri-Fusion A9 right on Validation)
    c1b_cands = np.flatnonzero((a6_v_pred != y_val) & (a9_v_pred == y_val))
    if len(c1b_cands) > 0:
        best_c1b = int(c1b_cands[np.argmax(np.abs(probs_val["A9"][seed_cs][c1b_cands] - probs_val["A6"][seed_cs][c1b_cands]))])
        case_rows.append(build_case_record(
            "Case_1B_Val_Official", "RF_XGB_Wrong_TriFusion_Right", "Validation (31-34)",
            best_c1b, int(val_indices[best_c1b]), probs_val, "A9", "A6",
            f"Selected from {len(c1b_cands)} Validation nodes where RF+XGB erred and Official Tri-Fusion corrected",
        ))

    # Case 2 (Validation): RF right, Fusion (A7) wrong — report honestly!
    c2_cands = np.flatnonzero((a1_v_pred == y_val) & (a7_v_pred != y_val))
    if len(c2_cands) > 0:
        best_c2 = int(c2_cands[np.argmax(np.abs(probs_val["A7"][seed_cs][c2_cands] - probs_val["A1"][seed_cs][c2_cands]))])
        case_rows.append(build_case_record(
            "Case_2A_Val", "RF_Right_Fusion_Wrong", "Validation (31-34)",
            best_c2, int(val_indices[best_c2]), probs_val, "A7", "A1",
            f"Selected from {len(c2_cands)} Validation nodes where RF was right and RF+SAGE erred (honest failure mode)",
        ))
    else:
        # Check across other seeds on Validation or Historical Test without fabricating!
        a1_t_pred = (probs_test["A1"][seed_cs] >= thresholds["A1"][seed_cs]).astype(np.int64)
        a7_t_pred = (probs_test["A7"][seed_cs] >= thresholds["A7"][seed_cs]).astype(np.int64)
        c2_test = np.flatnonzero((a1_t_pred == y_test) & (a7_t_pred != y_test))
        best_c2t = int(c2_test[np.argmax(np.abs(probs_test["A7"][seed_cs][c2_test] - probs_test["A1"][seed_cs][c2_test]))])
        case_rows.append(build_case_record(
            "Case_2A_Test_Fallback", "RF_Right_Fusion_Wrong (0 on Val Seed42 -> Test Fallback)", "Historical Test (35-49)",
            best_c2t, int(test_indices[best_c2t]), probs_test, "A7", "A1",
            "0 nodes matched on Validation Seed 42; deterministically selected max |P_A7 - P_A1| on Historical Test",
        ))

    c2b_cands = np.flatnonzero((a6_v_pred == y_val) & (a9_v_pred != y_val))
    if len(c2b_cands) > 0:
        best_c2b = int(c2b_cands[np.argmax(np.abs(probs_val["A9"][seed_cs][c2b_cands] - probs_val["A6"][seed_cs][c2b_cands]))])
        case_rows.append(build_case_record(
            "Case_2B_Val_Official", "RF_XGB_Right_TriFusion_Wrong", "Validation (31-34)",
            best_c2b, int(val_indices[best_c2b]), probs_val, "A9", "A6",
            f"Selected from {len(c2b_cands)} Validation nodes where RF+XGB was right and Official Tri-Fusion erred",
        ))

    # Case 3 (Validation): RF and BiDir-GNN strong consensus on Illicit node
    c3_cands = np.flatnonzero((y_val == 1) & (a1_v_pred == 1) & (a5_v_pred == 1) & (a9_v_pred == 1))
    best_c3 = int(c3_cands[np.argmax(np.minimum(probs_val["A1"][seed_cs][c3_cands], probs_val["A5"][seed_cs][c3_cands]))])
    case_rows.append(build_case_record(
        "Case_3_Val", "RF_and_GNN_Strong_Illicit_Consensus", "Validation (31-34)",
        best_c3, int(val_indices[best_c3]), probs_val, "A9", "A1",
        "Validation Illicit node maximizing min(P_RF, P_SAGE_BiDir) where RF, SAGE, and Tri-Fusion all agree",
    ))

    # Case 4 (Validation): Maximal disagreement between RF and BiDir-GNN
    best_c4 = int(np.argmax(np.abs(probs_val["A1"][seed_cs] - probs_val["A5"][seed_cs])))
    case_rows.append(build_case_record(
        "Case_4_Val", "RF_and_GNN_Maximal_Disagreement", "Validation (31-34)",
        best_c4, int(val_indices[best_c4]), probs_val, "A7", "A1",
        "Validation node with largest absolute probability gap |P_RF - P_SAGE_BiDir|",
    ))

    # Case 5 (Validation): Node with NO incoming message edges (in_degree == 0, out_degree > 0) where BiDir fixes Forward-only
    val_in_d = in_deg_all[val_indices]
    val_out_d = out_deg_all[val_indices]
    c5_cands = np.flatnonzero((val_in_d == 0) & (val_out_d > 0) & (a4_v_pred != y_val) & (a5_v_pred == y_val))
    best_c5 = int(c5_cands[np.argmax(np.abs(probs_val["A5"][seed_cs][c5_cands] - probs_val["A4"][seed_cs][c5_cands]))])
    case_rows.append(build_case_record(
        "Case_5_Val", "Zero_Incoming_Edges_BiDir_Fixes_ForwardOnly", "Validation (31-34)",
        best_c5, int(val_indices[best_c5]), probs_val, "A9", "A1",
        f"Selected from {len(c5_cands)} Validation nodes with in_degree==0 & out_degree>0 where A5 (BiDir) corrected A4 (Forward-only)",
    ))

    pd.DataFrame(case_rows).to_csv(OUT_DIR / "case_studies.csv", index=False)

    # =========================================================================
    # 7. GENERATE 5 PUBLICATION-GRADE CHARTS FROM REAL DATA (`figures/`)
    # =========================================================================
    print("[*] Rendering 5 ablation charts under results/final_ablation/figures/...")
    plt.rcParams.update({"font.size": 10, "axes.titlesize": 12, "axes.labelsize": 10})

    # Fig 1: F1 Comparison across A1..A9 (Val vs Historical Test)
    core_ids = ["A1", "A2", "A3", "A4", "A5", "A6", "A7", "A8", "A9"]
    sub_core = df_summary.set_index("Config_ID").loc[core_ids].reset_index()
    x_pos = np.arange(len(core_ids))
    width = 0.36
    fig, ax = plt.subplots(figsize=(12, 5.5), dpi=220)
    ax.bar(x_pos - width / 2, sub_core["Val_F1_Mean"], width, yerr=sub_core["Val_F1_Std"], capsize=3, label="Validation F1 (Steps 31–34)", color="#2563EB", alpha=0.9)
    ax.bar(x_pos + width / 2, sub_core["Test_F1_Mean"], width, yerr=sub_core["Test_F1_Std"], capsize=3, label="Historical Test F1 (Steps 35–49)", color="#D97706", alpha=0.9)
    ax.set_xticks(x_pos)
    ax.set_xticklabels([f"{r.Config_ID}\n{r.Model_Name.replace('Fusion: ','').replace('Tri-Fusion: ','Tri: ')}" for _, r in sub_core.iterrows()], rotation=22, ha="right", fontsize=8.5)
    ax.set_ylim(0.40, 1.03)
    ax.set_ylabel("Illicit F1-Score (Mean ± SD, 5 Seeds)")
    ax.set_title("Elliptic-GNN Controlled Ablation Study: Validation vs Historical Test Illicit F1 (A1–A9)")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(loc="lower right")
    for i, r in sub_core.iterrows():
        ax.text(i + width / 2, r["Test_F1_Mean"] + r["Test_F1_Std"] + 0.008, f"{r['Test_F1_Mean']:.3f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig1_f1_all_configurations.png")
    plt.close(fig)

    # Fig 2: Precision vs Recall Tradeoff (Validation & Test)
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.2), dpi=220)
    palette_map = {
        "A1": "#475569", "A2": "#64748B", "A3": "#DC2626", "A4": "#EA580C", "A5": "#16A34A",
        "A6": "#7C3AED", "A7": "#0284C7", "A8": "#0D9488", "A9": "#B45309",
    }
    for ax_i, (sp_pref, sp_title) in enumerate([("Val", "Validation (Steps 31–34)"), ("Test", "Historical Test (Steps 35–49)")]):
        ax = axes[ax_i]
        for _, r in sub_core.iterrows():
            cid = r["Config_ID"]
            px_m, py_m = r[f"{sp_pref}_Recall_Mean"], r[f"{sp_pref}_Precision_Mean"]
            px_s, py_s = r[f"{sp_pref}_Recall_Std"], r[f"{sp_pref}_Precision_Std"]
            ax.errorbar(px_m, py_m, xerr=px_s, yerr=py_s, fmt="o", markersize=8, capsize=3, color=palette_map[cid], label=f"{cid}: {r['Model_Name']}")
            ax.annotate(cid, (px_m, py_m), textcoords="offset points", xytext=(5, 4), fontsize=8.5, fontweight="bold")
        ax.set_xlabel("Illicit Recall (Mean ± SD)")
        ax.set_ylabel("Illicit Precision (Mean ± SD)")
        ax.set_title(f"Precision–Recall Operating Points: {sp_title}")
        ax.grid(True, linestyle="--", alpha=0.35)
    axes[1].legend(loc="lower left", fontsize=7.5)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig2_precision_recall_comparison.png")
    plt.close(fig)

    # Fig 3: Controlled GraphSAGE Ablation (No-MP vs Forward vs BiDir + Param-Matched + Edge Perturbation)
    g_ids = ["A3", "A3_PM", "A4", "A4_PM", "A5", "A5_NoEdge"]
    sub_g = df_summary.set_index("Config_ID").loc[g_ids].reset_index()
    xg = np.arange(len(g_ids))
    fig, ax = plt.subplots(figsize=(11, 5.3), dpi=220)
    ax.bar(xg - width / 2, sub_g["Val_F1_Mean"], width, yerr=sub_g["Val_F1_Std"], capsize=3, color="#0EA5E9", label="Validation F1 (31–34)")
    ax.bar(xg + width / 2, sub_g["Test_F1_Mean"], width, yerr=sub_g["Test_F1_Std"], capsize=3, color="#10B981", label="Historical Test F1 (35–49)")
    labels_g = [
        f"A3: Ego No-MP\n(h=128, {int(sub_g.loc[0,'Param_Count'])//1000}k)",
        f"A3_PM: Ego No-MP\n(h=206, {int(sub_g.loc[1,'Param_Count'])//1000}k)",
        f"A4: Forward-Only\n(h=128, {int(sub_g.loc[2,'Param_Count'])//1000}k)",
        f"A4_PM: Fwd ParamMatch\n(h=174, {int(sub_g.loc[3,'Param_Count'])//1000}k)",
        f"A5: BiDir-SAGE\n(h=128, {int(sub_g.loc[4,'Param_Count'])//1000}k)",
        "A5_NoEdge:\nInference 0-Edges",
    ]
    ax.set_xticks(xg)
    ax.set_xticklabels(labels_g, fontsize=8.5)
    ax.set_ylim(0.0, 1.02)
    ax.set_ylabel("Illicit F1-Score (Mean ± SD, 5 Seeds)")
    ax.set_title("Controlled GraphSAGE Message-Passing & Parameter-Matched Ablation")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(loc="upper right")
    for i, r in sub_g.iterrows():
        ax.text(i - width / 2, r["Val_F1_Mean"] + r["Val_F1_Std"] + 0.012, f"{r['Val_F1_Mean']:.3f}", ha="center", fontsize=8)
        ax.text(i + width / 2, r["Test_F1_Mean"] + r["Test_F1_Std"] + 0.012, f"{r['Test_F1_Mean']:.3f}", ha="center", fontsize=8, fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig3_controlled_graph_ablation.png")
    plt.close(fig)

    # Fig 4: Fusion With GNN vs Without GNN (A1 vs A7, A2 vs A8, A6 vs A9)
    pairs_f = [("RF Only (A1)\nvs +SAGE (A7)", "A1", "A7"), ("XGB Only (A2)\nvs +SAGE (A8)", "A2", "A8"), ("RF+XGB (A6)\nvs Tri-Fusion (A9)", "A6", "A9")]
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.8), dpi=220)
    idx_Map = df_summary.set_index("Config_ID")
    xf = np.arange(len(pairs_f))
    for ax_idx, (sp_col, sp_lbl, ylims) in enumerate([
        ("Val_F1", "Validation Illicit F1 (31–34)", (0.965, 0.990)),
        ("Test_F1", "Historical Test Illicit F1 (35–49)", (0.750, 0.840)),
    ]):
        ax = axes[ax_idx]
        no_gnn_m = [idx_Map.loc[b, f"{sp_col}_Mean"] for _, b, _ in pairs_f]
        no_gnn_s = [idx_Map.loc[b, f"{sp_col}_Std"] for _, b, _ in pairs_f]
        w_gnn_m = [idx_Map.loc[t, f"{sp_col}_Mean"] for _, _, t in pairs_f]
        w_gnn_s = [idx_Map.loc[t, f"{sp_col}_Std"] for _, _, t in pairs_f]
        ax.bar(xf - width / 2, no_gnn_m, width, yerr=no_gnn_s, capsize=3, color="#64748B", label="Without GNN")
        ax.bar(xf + width / 2, w_gnn_m, width, yerr=w_gnn_s, capsize=3, color="#E11D48", label="With BiDir-GraphSAGE")
        ax.set_xticks(xf)
        ax.set_xticklabels([p[0] for p in pairs_f], fontsize=9)
        ax.set_ylim(*ylims)
        ax.set_ylabel("Illicit F1 (Mean ± SD)")
        ax.set_title(sp_lbl)
        ax.grid(axis="y", linestyle="--", alpha=0.35)
        for i in range(len(pairs_f)):
            ax.text(i - width / 2, no_gnn_m[i] + no_gnn_s[i] + 0.0008, f"{no_gnn_m[i]:.4f}", ha="center", fontsize=8)
            ax.text(i + width / 2, w_gnn_m[i] + w_gnn_s[i] + 0.0008, f"{w_gnn_m[i]:.4f}", ha="center", fontsize=8, fontweight="bold")
        ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig4_fusion_with_vs_without_gnn.png")
    plt.close(fig)

    # Fig 5: Node-Level Errors Corrected vs Newly Introduced (Mean ± SD across 5 seeds)
    err_mean = df_errors[df_errors["Seed"] == "MEAN"].copy()
    err_std = df_errors[df_errors["Seed"] == "STD_DDOF1"].copy()
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.0), dpi=220)
    for ax_idx, (sp_key, sp_title) in enumerate([
        ("Validation_31_34", "Validation (Steps 31–34, 2,989 Nodes)"),
        ("Historical_Test_35_49", "Historical Test (Steps 35–49, 16,670 Nodes)"),
    ]):
        ax = axes[ax_idx]
        m_sub = err_mean[err_mean["Split"] == sp_key].reset_index(drop=True)
        s_sub = err_std[err_std["Split"] == sp_key].reset_index(drop=True)
        xe = np.arange(len(m_sub))
        w_bar = 0.20
        ax.bar(xe - 1.5 * w_bar, m_sub["FP_Corrected"], w_bar, yerr=s_sub["FP_Corrected"], capsize=2, color="#16A34A", label="FP Corrected (Beneficial)")
        ax.bar(xe - 0.5 * w_bar, m_sub["FN_Corrected"], w_bar, yerr=s_sub["FN_Corrected"], capsize=2, color="#22C55E", alpha=0.75, label="FN Corrected (Beneficial)")
        ax.bar(xe + 0.5 * w_bar, m_sub["FP_Introduced"], w_bar, yerr=s_sub["FP_Introduced"], capsize=2, color="#DC2626", label="New FP Introduced (Harmful)")
        ax.bar(xe + 1.5 * w_bar, m_sub["FN_Introduced"], w_bar, yerr=s_sub["FN_Introduced"], capsize=2, color="#F97316", label="New FN Introduced (Harmful)")
        ax.set_xticks(xe)
        ax.set_xticklabels(m_sub["Comparison"].str.replace("_", " "), rotation=12, fontsize=8.5)
        ax.set_ylabel("Node Count (Mean ± SD across 5 Seeds)")
        ax.set_title(f"Errors Corrected vs Newly Introduced: {sp_title}")
        ax.grid(axis="y", linestyle="--", alpha=0.35)
        ax.legend(fontsize=7.5)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig5_errors_corrected_vs_introduced.png")
    plt.close(fig)

    print("\n" + "=" * 110)
    print("FINAL ABLATION SUMMARY (5 SEEDS, DDOF=1)")
    print("=" * 110)
    show_cols = ["Config_ID", "Param_Count", "Val_F1_Mean", "Val_F1_Std", "Test_Precision_Mean", "Test_Recall_Mean", "Test_F1_Mean", "Test_F1_Std", "Test_PR_AUC_Mean"]
    print(df_summary[show_cols].to_string(index=False))
    print(f"\n[+] Phase C Ablation Study completed in {time.time() - t0:.2f}s")


if __name__ == "__main__":
    main()
