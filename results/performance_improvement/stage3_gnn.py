"""Stage 3: GNN Architecture, Preprocessing, Bidirectional Message Passing, Residual, Dropout & Loss Study.

Strict Anti-Leakage & Preservation Rules:
- Never modifies `models.py`, `run_gnn.py`, or existing `checkpoints/`.
- New checkpoints (if saved) go strictly under `results/performance_improvement/gnn_artifacts/`.
- Train: time_step <= 30 prefix ONLY.
- Validation: time_step <= 34 prefix (evaluated on val_mask 31..34) ONLY.
- Test: evaluated per-time-step temporal prefix (cutoff = 35, ..., 49) ONLY AFTER architecture,
  preprocessing, loss, epoch, and threshold are 100% locked on Validation (t <= 34).
"""
from __future__ import annotations

import copy
import json
from pathlib import Path
import random
import sys
import time

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, f1_score
from sklearn.preprocessing import StandardScaler
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATConv, SAGEConv

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data_loader import load_elliptic_data
from evaluate import evaluate_predictions
from models import FocalLoss, GNNModel


OUT_DIR = Path(__file__).resolve().parent
ART_DIR = OUT_DIR / "gnn_artifacts"
ART_DIR.mkdir(parents=True, exist_ok=True)

SEEDS = (42, 100, 777, 999, 2024)
THRESH_GRID = np.round(np.arange(0.10, 0.90, 0.02), 2)


def set_all_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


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


class DirectionalResGNN(nn.Module):
    """Enhanced Temporal-Resilient GNN with Dual-Direction Message Passing, LayerNorm & Gated Skip-Connection.

    Addresses three empirical bottlenecks identified in Stage 1 Audit:
    1. 31.24% of Elliptic nodes have in_degree == 0 under forward-only directed edges, yet 0.0% are
       isolated undirected and edge homophily is 94.72%. Separate forward (in-flow) and reverse (out-flow)
       convolutions let 100% of connected nodes receive neighborhood signals while preserving flow direction.
    2. LayerNorm + Residual projections avoid unit-sphere L2-squashing of classifier logits while remaining
       100% node-local (no batch statistics leakage across time steps).
    3. Learnable gated skip connection allows down-weighting noisy message passing in favor of ego features.
    """

    def __init__(
        self,
        in_channels: int,
        hidden_channels: int = 128,
        out_channels: int = 2,
        arch: str = "sage",
        dropout: float = 0.35,
        heads: int = 4,
        bidirectional: bool = True,
        use_residual: bool = True,
    ) -> None:
        super().__init__()
        self.arch = arch.lower()
        self.dropout = float(dropout)
        self.bidirectional = bool(bidirectional)
        self.use_residual = bool(use_residual)

        self.input_proj = nn.Sequential(
            nn.Linear(in_channels, hidden_channels),
            nn.LayerNorm(hidden_channels),
            nn.GELU(),
            nn.Dropout(self.dropout),
        )

        # Layer 1 convolutions
        self.conv1_fwd = self._make_conv(hidden_channels, hidden_channels, heads)
        self.conv1_rev = self._make_conv(hidden_channels, hidden_channels, heads) if self.bidirectional else None
        merge_dim = hidden_channels * 2 if self.bidirectional else hidden_channels
        self.merge1 = nn.Linear(merge_dim, hidden_channels)
        self.norm1 = nn.LayerNorm(hidden_channels)

        # Layer 2 convolutions
        self.conv2_fwd = self._make_conv(hidden_channels, hidden_channels, heads)
        self.conv2_rev = self._make_conv(hidden_channels, hidden_channels, heads) if self.bidirectional else None
        self.merge2 = nn.Linear(merge_dim, hidden_channels)
        self.norm2 = nn.LayerNorm(hidden_channels)

        # Gated ego-feature skip connection (critical when graph topology shifts across time)
        if self.use_residual:
            self.ego_skip = nn.Sequential(
                nn.Linear(in_channels, hidden_channels),
                nn.LayerNorm(hidden_channels),
                nn.GELU(),
            )
            self.gate = nn.Linear(hidden_channels * 2, hidden_channels)

        self.classifier = nn.Sequential(
            nn.Dropout(self.dropout),
            nn.Linear(hidden_channels, hidden_channels // 2),
            nn.GELU(),
            nn.Dropout(self.dropout * 0.5),
            nn.Linear(hidden_channels // 2, out_channels),
        )

    def _make_conv(self, in_c: int, out_c: int, heads: int):
        if self.arch == "sage":
            return SAGEConv(in_c, out_c)
        if self.arch == "gat":
            return GATConv(in_c, out_c // heads, heads=heads, dropout=self.dropout * 0.5, add_self_loops=True)
        raise ValueError(f"Unsupported arch: {self.arch}")

    def encode(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        rev_edge_index = edge_index.flip(0) if self.bidirectional else None
        h0 = self.input_proj(x)

        # Hop 1
        m1_f = self.conv1_fwd(h0, edge_index)
        if self.bidirectional and self.conv1_rev is not None and rev_edge_index is not None:
            m1_r = self.conv1_rev(h0, rev_edge_index)
            m1 = self.merge1(torch.cat([m1_f, m1_r], dim=-1))
        else:
            m1 = self.merge1(m1_f)
        h1 = F.gelu(self.norm1(m1 + (h0 if self.use_residual else 0.0)))
        h1 = F.dropout(h1, p=self.dropout, training=self.training)

        # Hop 2
        m2_f = self.conv2_fwd(h1, edge_index)
        if self.bidirectional and self.conv2_rev is not None and rev_edge_index is not None:
            m2_r = self.conv2_rev(h1, rev_edge_index)
            m2 = self.merge2(torch.cat([m2_f, m2_r], dim=-1))
        else:
            m2 = self.merge2(m2_f)
        h2 = F.gelu(self.norm2(m2 + (h1 if self.use_residual else 0.0)))

        if self.use_residual:
            ego = self.ego_skip(x)
            alpha_gate = torch.sigmoid(self.gate(torch.cat([ego, h2], dim=-1)))
            h_out = alpha_gate * ego + (1.0 - alpha_gate) * h2
        else:
            h_out = h2
        return h_out

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.encode(x, edge_index))


def preprocess_gnn_features(
    x_raw: np.ndarray,
    fit_mask: np.ndarray,
    drop_time_step: bool = True,
    smooth_clip: bool = True,
) -> np.ndarray:
    """Fit StandardScaler strictly on fit_mask (Train <= 30) and optionally damp extreme >8-sigma spikes."""
    x_use = x_raw[:, 1:].copy() if drop_time_step else x_raw.copy()
    scaler = StandardScaler().fit(x_use[fit_mask])
    z = scaler.transform(x_use).astype(np.float32)
    if smooth_clip:
        # Smooth arcsinh compression beyond |z| > 5 prevents 200-694 sigma test spikes from exploding GNN layers
        # while preserving exact monotonicity and near-identity behavior for normal values |z| <= 3!
        scale = 5.0
        z = (scale * np.arcsinh(z / scale)).astype(np.float32)
    return z


def build_prefix_view(
    x_tensor: torch.Tensor,
    y_tensor: torch.Tensor,
    time_steps: torch.Tensor,
    edge_index: torch.Tensor,
    cutoff_max: int,
    device: torch.device,
) -> dict:
    node_mask = time_steps <= int(cutoff_max)
    global_nodes = torch.nonzero(node_mask, as_tuple=False).view(-1)
    remap = torch.full((x_tensor.size(0),), -1, dtype=torch.long)
    remap[global_nodes] = torch.arange(global_nodes.numel(), dtype=torch.long)

    e_mask = node_mask[edge_index[0]] & node_mask[edge_index[1]]
    sub_edges = remap[edge_index[:, e_mask]]

    return {
        "global_nodes": global_nodes,
        "remap": remap,
        "x": x_tensor[global_nodes].to(device),
        "y": y_tensor[global_nodes].to(device),
        "ts": time_steps[global_nodes].to(device),
        "edge_index": sub_edges.to(device),
    }


def make_criterion(loss_name: str, pos_weight: float, device: torch.device) -> nn.Module:
    weights = torch.tensor([1.0, float(pos_weight)], dtype=torch.float32, device=device)
    if loss_name == "ce":
        return nn.CrossEntropyLoss(weight=weights)
    if loss_name == "focal":
        return FocalLoss(alpha=weights, gamma=1.5).to(device)
    raise ValueError(f"Unknown loss_name: {loss_name}")


def train_and_eval_gnn_split(
    cfg: dict,
    x_raw: np.ndarray,
    y_np: np.ndarray,
    ts_np: np.ndarray,
    edge_index_cpu: torch.Tensor,
    train_end: int,
    val_start: int,
    val_end: int,
    seed: int,
    device: torch.device,
    eval_Range: tuple[int, int] | None = None,
) -> dict:
    """Train GNN on (ts <= train_end), select epoch & threshold on (val_start..val_end), optionally score eval_Range."""
    set_all_seeds(seed)
    labeled_np = y_np != -1
    fit_mask = (ts_np <= train_end) & labeled_np

    x_proc = preprocess_gnn_features(
        x_raw,
        fit_mask=fit_mask,
        drop_time_step=cfg["drop_ts"],
        smooth_clip=cfg["smooth_clip"],
    )
    x_tensor = torch.from_numpy(x_proc)
    y_tensor = torch.from_numpy(y_np).long()
    ts_tensor = torch.from_numpy(ts_np).long()

    in_dim = x_proc.shape[1]
    if cfg.get("legacy_v2", False):
        model = GNNModel(
            in_channels=in_dim,
            hidden_channels=cfg["hidden"],
            out_channels=2,
            model_type=cfg["arch"],
            dropout=cfg["dropout"],
            heads=cfg.get("heads", 4),
        ).to(device)
    else:
        model = DirectionalResGNN(
            in_channels=in_dim,
            hidden_channels=cfg["hidden"],
            out_channels=2,
            arch=cfg["arch"],
            dropout=cfg["dropout"],
            heads=cfg.get("heads", 4),
            bidirectional=cfg["bidirectional"],
            use_residual=cfg["use_residual"],
        ).to(device)

    train_view = build_prefix_view(x_tensor, y_tensor, ts_tensor, edge_index_cpu, train_end, device)
    val_view = build_prefix_view(x_tensor, y_tensor, ts_tensor, edge_index_cpu, val_end, device)

    tr_mask_local = (train_view["ts"] <= train_end) & (train_view["y"] != -1)
    va_mask_local = (val_view["ts"] >= val_start) & (val_view["ts"] <= val_end) & (val_view["y"] != -1)

    criterion = make_criterion(cfg["loss"], cfg["pos_weight"], device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    epochs = int(cfg["epochs"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=cfg["lr"] * 0.1)

    best_val_pr = -1.0
    best_val_f1 = -1.0
    best_th = 0.50
    best_state = None
    best_epoch = 0

    y_val_cpu = val_view["y"][va_mask_local].detach().cpu().numpy()

    for epoch in range(1, epochs + 1):
        model.train()
        optimizer.zero_grad()
        logits = model(train_view["x"], train_view["edge_index"])
        loss = criterion(logits[tr_mask_local], train_view["y"][tr_mask_local])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
        optimizer.step()
        scheduler.step()

        if epoch % 5 == 0 or epoch == epochs:
            model.eval()
            with torch.no_grad():
                v_logits = model(val_view["x"], val_view["edge_index"])
                v_probs = torch.softmax(v_logits[va_mask_local], dim=1)[:, 1].detach().cpu().numpy()
            th, vf1 = select_best_threshold(y_val_cpu, v_probs)
            vpr = float(average_precision_score(y_val_cpu, v_probs))
            # Select checkpoint maximizing Validation F1 (tie-break Validation PR-AUC)
            if vf1 > best_val_f1 + 1e-6 or (abs(vf1 - best_val_f1) <= 1e-6 and vpr > best_val_pr):
                best_val_f1 = vf1
                best_val_pr = vpr
                best_th = th
                best_epoch = epoch
                best_state = copy.deepcopy(model.state_dict())

    assert best_state is not None
    model.load_state_dict(best_state)
    model.eval()

    with torch.no_grad():
        v_logits = model(val_view["x"], val_view["edge_index"])
        val_probs_final = torch.softmax(v_logits[va_mask_local], dim=1)[:, 1].detach().cpu().numpy()
    val_preds_final = (val_probs_final >= best_th).astype(np.int64)
    val_metrics = evaluate_predictions(y_val_cpu, val_preds_final, val_probs_final)

    out = {
        "model": model,
        "best_epoch": best_epoch,
        "threshold": best_th,
        "val_probs": val_probs_final,
        "val_metrics": val_metrics,
        "x_tensor": x_tensor,
        "y_tensor": y_tensor,
        "ts_tensor": ts_tensor,
    }

    if eval_Range is not None:
        ev_start, ev_end = eval_Range
        ev_mask_global = (ts_np >= ev_start) & (ts_np <= ev_end) & labeled_np
        ev_indices = np.flatnonzero(ev_mask_global)
        ev_probs_all = np.full(len(y_np), np.nan, dtype=np.float64)
        with torch.no_grad():
            for step in range(ev_start, ev_end + 1):
                step_targets = np.flatnonzero(ev_mask_global & (ts_np == step))
                if len(step_targets) == 0:
                    continue
                view = build_prefix_view(x_tensor, y_tensor, ts_tensor, edge_index_cpu, step, device)
                local_idx = view["remap"][torch.from_numpy(step_targets)].to(device)
                s_logits = model(view["x"], view["edge_index"])
                s_probs = torch.softmax(s_logits[local_idx], dim=1)[:, 1].detach().cpu().numpy()
                ev_probs_all[step_targets] = s_probs

        ev_probs = ev_probs_all[ev_indices]
        ev_preds = (ev_probs >= best_th).astype(np.int64)
        out["eval_probs"] = ev_probs
        out["eval_metrics"] = evaluate_predictions(y_np[ev_indices], ev_preds, ev_probs)

    return out


def generate_temporal_oof_gnn_probs(
    cfg: dict,
    x_raw: np.ndarray,
    y_np: np.ndarray,
    ts_np: np.ndarray,
    edge_index_cpu: torch.Tensor,
    device: torch.device,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate strictly causal Expanding-Window Out-Of-Fold GNN predictions within Train (steps 11..30)
    for leak-free Temporal Stacking in Stage 4!
    """
    labeled_np = y_np != -1
    oof_probs = np.full(len(y_np), np.nan, dtype=np.float64)
    # 4 expanding causal windows covering steps 11..30 (steps 1..10 serve as initial seed history)
    windows = [
        (8, 9, 10, 11, 15),
        (13, 14, 15, 16, 20),
        (18, 19, 20, 21, 25),
        (23, 24, 25, 26, 30),
    ]
    fast_cfg = dict(cfg)
    fast_cfg["epochs"] = min(int(cfg["epochs"]), 120)
    for tr_e, va_s, va_e, ev_s, ev_e in windows:
        res = train_and_eval_gnn_split(
            fast_cfg, x_raw, y_np, ts_np, edge_index_cpu,
            train_end=tr_e, val_start=va_s, val_end=va_e,
            seed=seed, device=device, eval_Range=(ev_s, ev_e),
        )
        ev_mask = (ts_np >= ev_s) & (ts_np <= ev_e) & labeled_np
        oof_probs[ev_mask] = res["eval_probs"]

    valid_oof_mask = (ts_np >= 11) & (ts_np <= 30) & labeled_np & ~np.isnan(oof_probs)
    return valid_oof_mask, oof_probs[valid_oof_mask]


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[*] Stage 3 GNN Experiments running on device: {device}")

    data, _, _ = load_elliptic_data(str(ROOT / "data"), feature_mode="AF")
    x_raw = data.x.numpy().copy()
    y_np = data.y.numpy().copy()
    ts_np = data.time_steps.numpy().copy()
    edge_index_cpu = data.edge_index.detach().cpu().clone()
    pos_w_full = float(data.class_weights[1].item())  # 8.11

    # =========================================================================
    # 1. CONTROLLED GNN ABLATION GRID ON SEED 42 (STRICTLY t <= 34, ZERO TEST!)
    # =========================================================================
    ablation_configs = [
        # Reference v2 equivalents
        {"name": "GAT_RefV2_Focal_Dir_166", "arch": "gat", "legacy_v2": True, "drop_ts": False, "smooth_clip": False, "bidirectional": False, "use_residual": True, "hidden": 96, "heads": 4, "dropout": 0.25, "loss": "focal", "pos_weight": pos_w_full, "lr": 0.002, "weight_decay": 1e-4, "epochs": 150},
        {"name": "SAGE_RefV2_Focal_Dir_166", "arch": "sage", "legacy_v2": True, "drop_ts": False, "smooth_clip": False, "bidirectional": False, "use_residual": True, "hidden": 96, "heads": 4, "dropout": 0.25, "loss": "focal", "pos_weight": pos_w_full, "lr": 0.002, "weight_decay": 1e-4, "epochs": 150},

        # Step-by-step controlled improvements for GraphSAGE
        {"name": "SAGE_NoTS_Clip_Dir_CE25", "arch": "sage", "legacy_v2": False, "drop_ts": True, "smooth_clip": True, "bidirectional": False, "use_residual": True, "hidden": 128, "heads": 4, "dropout": 0.35, "loss": "ce", "pos_weight": 2.5, "lr": 0.0018, "weight_decay": 5e-4, "epochs": 160},
        {"name": "SAGE_NoTS_Clip_BiDir_NoRes_CE25", "arch": "sage", "legacy_v2": False, "drop_ts": True, "smooth_clip": True, "bidirectional": True, "use_residual": False, "hidden": 128, "heads": 4, "dropout": 0.35, "loss": "ce", "pos_weight": 2.5, "lr": 0.0018, "weight_decay": 5e-4, "epochs": 160},
        {"name": "SAGE_NoTS_Clip_BiDir_Res_CE25_do35", "arch": "sage", "legacy_v2": False, "drop_ts": True, "smooth_clip": True, "bidirectional": True, "use_residual": True, "hidden": 128, "heads": 4, "dropout": 0.35, "loss": "ce", "pos_weight": 2.5, "lr": 0.0018, "weight_decay": 5e-4, "epochs": 160},
        {"name": "SAGE_NoTS_Clip_BiDir_Res_Focal25_do35", "arch": "sage", "legacy_v2": False, "drop_ts": True, "smooth_clip": True, "bidirectional": True, "use_residual": True, "hidden": 128, "heads": 4, "dropout": 0.35, "loss": "focal", "pos_weight": 2.5, "lr": 0.0018, "weight_decay": 5e-4, "epochs": 160},
        {"name": "SAGE_NoTS_Clip_BiDir_Res_CE15_do45", "arch": "sage", "legacy_v2": False, "drop_ts": True, "smooth_clip": True, "bidirectional": True, "use_residual": True, "hidden": 128, "heads": 4, "dropout": 0.45, "loss": "ce", "pos_weight": 1.5, "lr": 0.0018, "weight_decay": 8e-4, "epochs": 160},
        {"name": "SAGE_NoTS_Clip_BiDir_Res_CE81_do35", "arch": "sage", "legacy_v2": False, "drop_ts": True, "smooth_clip": True, "bidirectional": True, "use_residual": True, "hidden": 128, "heads": 4, "dropout": 0.35, "loss": "ce", "pos_weight": pos_w_full, "lr": 0.0018, "weight_decay": 5e-4, "epochs": 160},

        # Step-by-step controlled improvements for GAT
        {"name": "GAT_NoTS_Clip_Dir_CE25", "arch": "gat", "legacy_v2": False, "drop_ts": True, "smooth_clip": True, "bidirectional": False, "use_residual": True, "hidden": 128, "heads": 4, "dropout": 0.35, "loss": "ce", "pos_weight": 2.5, "lr": 0.0018, "weight_decay": 5e-4, "epochs": 160},
        {"name": "GAT_NoTS_Clip_BiDir_Res_CE25_do35", "arch": "gat", "legacy_v2": False, "drop_ts": True, "smooth_clip": True, "bidirectional": True, "use_residual": True, "hidden": 128, "heads": 4, "dropout": 0.35, "loss": "ce", "pos_weight": 2.5, "lr": 0.0018, "weight_decay": 5e-4, "epochs": 160},
        {"name": "GAT_NoTS_Clip_BiDir_Res_Focal25_do35", "arch": "gat", "legacy_v2": False, "drop_ts": True, "smooth_clip": True, "bidirectional": True, "use_residual": True, "hidden": 128, "heads": 4, "dropout": 0.35, "loss": "focal", "pos_weight": 2.5, "lr": 0.0018, "weight_decay": 5e-4, "epochs": 160},
        {"name": "GAT_NoTS_Clip_BiDir_Res_CE15_do45", "arch": "gat", "legacy_v2": False, "drop_ts": True, "smooth_clip": True, "bidirectional": True, "use_residual": True, "hidden": 128, "heads": 4, "dropout": 0.45, "loss": "ce", "pos_weight": 1.5, "lr": 0.0018, "weight_decay": 8e-4, "epochs": 160},
    ]

    ablation_rows = []
    print("\n[*] Running GNN Architecture / Loss / Message-Passing Search (strictly t <= 34, Seed 42)...")
    for cfg in ablation_configs:
        t_c = time.time()
        # 1) Temporal Forward-Horizon Validation strictly inside t <= 34:
        #    Train 1..20 -> Tune 21..25 -> Forward Eval 26..34 (9 future steps, zero Test >= 35!)
        fwd_res = train_and_eval_gnn_split(
            cfg, x_raw, y_np, ts_np, edge_index_cpu,
            train_end=20, val_start=21, val_end=25,
            seed=42, device=device, eval_Range=(26, 34),
        )
        fwd_f1 = float(fwd_res["eval_metrics"]["Illicit_F1"])
        fwd_pr = float(fwd_res["eval_metrics"]["PR_AUC"])

        # 2) Official Train (1..30) -> Official Validation (31..34)
        off_res = train_and_eval_gnn_split(
            cfg, x_raw, y_np, ts_np, edge_index_cpu,
            train_end=30, val_start=31, val_end=34,
            seed=42, device=device, eval_Range=None,
        )
        val_f1 = float(off_res["val_metrics"]["Illicit_F1"])
        val_pr = float(off_res["val_metrics"]["PR_AUC"])
        val_prec = float(off_res["val_metrics"]["Illicit_Precision"])
        val_rec = float(off_res["val_metrics"]["Illicit_Recall"])

        comp = 0.50 * val_f1 + 0.50 * fwd_f1
        elapsed = time.time() - t_c
        ablation_rows.append({
            "Config_Name": cfg["name"],
            "Arch": cfg["arch"].upper(),
            "Legacy_V2": cfg.get("legacy_v2", False),
            "Drop_TimeStep": cfg["drop_ts"],
            "Smooth_Clip": cfg["smooth_clip"],
            "Bidirectional": cfg["bidirectional"],
            "Residual_Gate": cfg["use_residual"],
            "Dropout": cfg["dropout"],
            "Loss": f"{cfg['loss']}(w={cfg['pos_weight']:.2f})",
            "Best_Epoch_Val": off_res["best_epoch"],
            "Val_Threshold": off_res["threshold"],
            "Val_Precision": val_prec,
            "Val_Recall": val_rec,
            "Val_F1": val_f1,
            "Val_PR_AUC": val_pr,
            "FwdHorizon_26_34_F1": fwd_f1,
            "FwdHorizon_26_34_PR_AUC": fwd_pr,
            "Selection_Composite_Val": comp,
            "Time_s": round(elapsed, 2),
        })
        print(
            f"  [{cfg['arch'].upper():4s}] {cfg['name']:38s} | Val F1={val_f1:.4f} (PR={val_pr:.4f}) | "
            f"Fwd(26-34) F1={fwd_f1:.4f} | Comp={comp:.4f} ({elapsed:.1f}s)"
        )

    df_abl = pd.DataFrame(ablation_rows)
    df_abl.to_csv(OUT_DIR / "stage3_gnn_validation_ablation.csv", index=False)

    # Select best improved GAT and best improved SAGE strictly by Selection_Composite_Val (excluding legacy_v2)
    cand_df = df_abl[~df_abl["Legacy_V2"]]
    best_sage_name = (
        cand_df[cand_df["Arch"] == "SAGE"]
        .sort_values(["Selection_Composite_Val", "Val_PR_AUC"], ascending=False)
        .iloc[0]["Config_Name"]
    )
    best_gat_name = (
        cand_df[cand_df["Arch"] == "GAT"]
        .sort_values(["Selection_Composite_Val", "Val_PR_AUC"], ascending=False)
        .iloc[0]["Config_Name"]
    )
    best_sage_cfg = next(c for c in ablation_configs if c["name"] == best_sage_name)
    best_gat_cfg = next(c for c in ablation_configs if c["name"] == best_gat_name)

    print(f"\n[+] Validation-Selected Improved GraphSAGE: {best_sage_name}")
    print(f"[+] Validation-Selected Improved GAT      : {best_gat_name}")

    # =========================================================================
    # 2. LOCKED 5-SEED EVALUATION OF SELECTED IMPROVED GAT & GRAPHSAGE ON TEST
    # =========================================================================
    print("\n[*] Running 5-Seed Evaluation for Validation-Selected Improved GraphSAGE & GAT...")
    seed_rows = []
    gnn_prob_payload = {}

    for label, cfg in [("SAGE_Improved", best_sage_cfg), ("GAT_Improved", best_gat_cfg)]:
        for seed in SEEDS:
            res = train_and_eval_gnn_split(
                cfg, x_raw, y_np, ts_np, edge_index_cpu,
                train_end=30, val_start=31, val_end=34,
                seed=seed, device=device, eval_Range=(35, 49),
            )
            vm = res["val_metrics"]
            tm = res["eval_metrics"]

            # Save isolated checkpoint under results/performance_improvement/gnn_artifacts/
            torch.save(
                {
                    "state_dict": res["model"].state_dict(),
                    "config": cfg,
                    "seed": seed,
                    "best_epoch": res["best_epoch"],
                    "val_threshold": res["threshold"],
                    "val_f1": float(vm["Illicit_F1"]),
                },
                ART_DIR / f"{label}_seed{seed}.pt",
            )

            gnn_prob_payload[f"{label}_seed{seed}_val"] = res["val_probs"]
            gnn_prob_payload[f"{label}_seed{seed}_test"] = res["eval_probs"]

            seed_rows.append({
                "Variant": label,
                "Config_Name": cfg["name"],
                "Seed": seed,
                "Best_Epoch": res["best_epoch"],
                "Threshold_Val": res["threshold"],
                "Val_Precision": float(vm["Illicit_Precision"]),
                "Val_Recall": float(vm["Illicit_Recall"]),
                "Val_F1": float(vm["Illicit_F1"]),
                "Val_PR_AUC": float(vm["PR_AUC"]),
                "Test_Precision": float(tm["Illicit_Precision"]),
                "Test_Recall": float(tm["Illicit_Recall"]),
                "Test_F1": float(tm["Illicit_F1"]),
                "Test_PR_AUC": float(tm["PR_AUC"]),
                "Test_ROC_AUC": float(tm["ROC_AUC"]),
                "Test_TP": int(tm["TP_Illicit"]),
                "Test_FP": int(tm["FP_FalseAlarm"]),
                "Test_FN": int(tm["FN_Missed"]),
            })
            print(
                f"  [{label:14s} | Seed {seed:4d}] Val F1={vm['Illicit_F1']:.4f} (p*={res['threshold']:.2f}) | "
                f"Test F1={tm['Illicit_F1']:.4f} | Prec={tm['Illicit_Precision']:.4f} | "
                f"Rec={tm['Illicit_Recall']:.4f} | PR-AUC={tm['PR_AUC']:.4f}"
            )

    # Also compute leak-free Expanding-Window OOF GNN probabilities (steps 11..30) for Seed 42 Stacking
    print("\n[*] Computing leak-free Expanding-Window OOF GNN predictions (steps 11..30) for Stage 4 Stacking...")
    for label, cfg in [("SAGE_Improved", best_sage_cfg), ("GAT_Improved", best_gat_cfg)]:
        oof_mask, oof_p = generate_temporal_oof_gnn_probs(cfg, x_raw, y_np, ts_np, edge_index_cpu, device, seed=42)
        gnn_prob_payload[f"{label}_oof_mask"] = oof_mask
        gnn_prob_payload[f"{label}_oof_probs"] = oof_p

    np.savez_compressed(OUT_DIR / "stage3_gnn_probs.npz", **gnn_prob_payload)

    df_seeds = pd.DataFrame(seed_rows)
    df_seeds.to_csv(OUT_DIR / "stage3_gnn_5seeds_results.csv", index=False)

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
    summary.to_csv(OUT_DIR / "stage3_gnn_5seeds_summary.csv", index=False)
    print("\n" + "=" * 95)
    print("STAGE 3 GNN SUMMARY (5 SEEDS)")
    print("=" * 95)
    print(summary.to_string(index=False))
    print(f"\n[+] Stage 3 completed in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
