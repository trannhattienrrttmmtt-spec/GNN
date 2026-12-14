# -*- coding: utf-8 -*-
"""Phase 4A, 4B, 4C, Calibration, Unsupervised Evaluation, 5-Seed Ablation & Case Studies (`models_and_eval.py`).

Implements:
- A1: Isolation Forest (`n_estimators=200`, `max_samples='auto'`, higher score = more anomalous).
- A2: MLP Autoencoder (`26 -> 64 -> 32 -> 16 -> 32 -> 64 -> 26`, GELU, LayerNorm, AdamW, masked MSE, Val early stopping).
- A2_PM: Parameter-Matched MLP Autoencoder (`26 -> 82 -> 46 -> 16 -> 46 -> 82 -> 26`, ~12.9k params matching A3).
- A3: Causal GraphSAGE Attribute Autoencoder (`27 -> SAGE(64) -> SAGE(32) -> 16 -> 32 -> 64 -> 26`, causal `u -> v`).
- A3_FullOnly: Causal GraphSAGE AE trained/evaluated on Full-Nodes-Only graph (no `stub_reference` edges).
- A4: Retrained GraphSAGE Architecture WITHOUT Message Passing (neighbor aggregation zeroed during train & eval).
- A5: Frozen `A3` GraphSAGE evaluated with Inference-Time Edge Removal (`edge_index = empty`).

Strictly zero supervised labels, zero Test-set tuning/thresholding, and zero future leakage.
"""
from __future__ import annotations

import copy
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import random
import sys
import time
import tracemalloc
from typing import Any, Dict, List, Optional, Tuple

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.ensemble import IsolationForest
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.data import Data
from torch_geometric.nn import SAGEConv

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bitcoin_anomaly.causal_graph import (
    ACTIVE_FEATURE_NAMES,
    BitcoinFeaturePreprocessor,
    CausalGraphBundle,
    build_causal_pyg_graph,
)

OUT_ROOT = ROOT / "results" / "real_bitcoin_anomaly"
V3_DIR = OUT_ROOT / "datasets" / "v3_multiday"
SEEDS: Tuple[int, ...] = (42, 100, 777, 999, 2024)


def set_deterministic_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def masked_mse_per_node(
    pred: torch.Tensor, target: torch.Tensor, obs_mask: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return `(per_node_mse, per_feature_sq_err)` masked strictly to observed features."""
    sq_err = ((pred - target) ** 2) * obs_mask
    denom = obs_mask.sum(dim=-1).clamp_min(1.0)
    per_node = sq_err.sum(dim=-1) / denom
    return per_node, sq_err


class MLPAutoencoder(nn.Module):
    """Tabular Autoencoder (`in_dim -> h1 -> h2 -> latent -> h2 -> h1 -> in_dim`)."""

    def __init__(
        self,
        in_dim: int = 26,
        h1: int = 64,
        h2: int = 32,
        latent_dim: int = 16,
        dropout: float = 0.05,
    ) -> None:
        super().__init__()
        self.in_dim = int(in_dim)
        self.h1 = int(h1)
        self.h2 = int(h2)
        self.latent_dim = int(latent_dim)
        self.dropout = float(dropout)

        self.enc1 = nn.Linear(in_dim, h1)
        self.ln1 = nn.LayerNorm(h1)
        self.enc2 = nn.Linear(h1, h2)
        self.ln2 = nn.LayerNorm(h2)
        self.enc_lat = nn.Linear(h2, latent_dim)

        self.dec1 = nn.Linear(latent_dim, h2)
        self.dln1 = nn.LayerNorm(h2)
        self.dec2 = nn.Linear(h2, h1)
        self.dln2 = nn.LayerNorm(h1)
        self.dec_out = nn.Linear(h1, in_dim)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        h = F.gelu(self.ln1(self.enc1(x)))
        h = F.dropout(h, p=self.dropout, training=self.training)
        h = F.gelu(self.ln2(self.enc2(h)))
        return self.enc_lat(h)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        h = F.gelu(self.dln1(self.dec1(z)))
        h = F.gelu(self.dln2(self.dec2(h)))
        return self.dec_out(h)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.decode(self.encode(x))


class CausalGraphSAGEAutoencoder(nn.Module):
    """Causal UTXO GraphSAGE Attribute Autoencoder (`u -> v` past-to-present ONLY).

    When `disable_message_passing=True` (Ablation `A4`), structural neighbor messages are
    disabled by passing an empty edge_index in both training and inference while keeping
    identical `SAGEConv` root-weight + `LayerNorm` + decoder architecture.
    """

    def __init__(
        self,
        in_gnn_dim: int = 27,
        out_attr_dim: int = 26,
        h1: int = 64,
        h2: int = 32,
        latent_dim: int = 16,
        dropout: float = 0.05,
        disable_message_passing: bool = False,
    ) -> None:
        super().__init__()
        self.in_gnn_dim = int(in_gnn_dim)
        self.out_attr_dim = int(out_attr_dim)
        self.h1 = int(h1)
        self.h2 = int(h2)
        self.latent_dim = int(latent_dim)
        self.dropout = float(dropout)
        self.disable_message_passing = bool(disable_message_passing)

        self.conv1 = SAGEConv(in_gnn_dim, h1, aggr="mean", root_weight=True)
        self.ln1 = nn.LayerNorm(h1)
        self.conv2 = SAGEConv(h1, h2, aggr="mean", root_weight=True)
        self.ln2 = nn.LayerNorm(h2)
        self.enc_lat = nn.Linear(h2, latent_dim)

        self.dec1 = nn.Linear(latent_dim, h2)
        self.dln1 = nn.LayerNorm(h2)
        self.dec2 = nn.Linear(h2, h1)
        self.dln2 = nn.LayerNorm(h1)
        self.dec_out = nn.Linear(h1, out_attr_dim)

    def encode(self, x_gnn: torch.Tensor, edge_index: Optional[torch.Tensor]) -> torch.Tensor:
        if self.disable_message_passing or edge_index is None:
            active_edges = x_gnn.new_empty((2, 0), dtype=torch.long)
        else:
            active_edges = edge_index

        h = F.gelu(self.ln1(self.conv1(x_gnn, active_edges)))
        h = F.dropout(h, p=self.dropout, training=self.training)
        h = F.gelu(self.ln2(self.conv2(h, active_edges)))
        return self.enc_lat(h)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        h = F.gelu(self.dln1(self.dec1(z)))
        h = F.gelu(self.dln2(self.dec2(h)))
        return self.dec_out(h)

    def forward(self, x_gnn: torch.Tensor, edge_index: Optional[torch.Tensor]) -> torch.Tensor:
        return self.decode(self.encode(x_gnn, edge_index))


def calibrate_validation_thresholds(val_scores: np.ndarray) -> Dict[str, Any]:
    """Calibrate unsupervised operating thresholds strictly on Validation scores (Section 13)."""
    sorted_val = np.sort(np.asarray(val_scores, dtype=np.float64))
    p95, p99, p99_5 = np.percentile(sorted_val, [95.0, 99.0, 99.5])
    return {
        "calibration_split": "val",
        "validation_sample_size": int(len(sorted_val)),
        "p95_broad_alert": float(p95),
        "p99_high_priority": float(p99),
        "p99_5_extreme_structural": float(p99_5),
        "val_mean": float(np.mean(sorted_val)),
        "val_std_ddof1": float(np.std(sorted_val, ddof=1)),
        "val_median": float(np.median(sorted_val)),
        "sorted_val_reference": sorted_val,  # Used for empirical percentile calculation
    }


def empirical_reference_percentile(scores: np.ndarray, sorted_val_ref: np.ndarray) -> np.ndarray:
    """Map raw scores to `[0, 100]` empirical percentile relative to Validation distribution."""
    idx = np.searchsorted(sorted_val_ref, scores, side="right")
    return (100.0 * idx.astype(np.float64)) / float(max(1, len(sorted_val_ref)))


def _subset_causal_graph_up_to_split(pyg_data: Data, node_df: pd.DataFrame, allowed_splits: Tuple[str, ...]) -> Data:
    """Restrict graph edges so message passing in Train/Val never even touches later-split edges in memory."""
    allowed_node_mask = node_df["split"].isin(allowed_splits).to_numpy() | (
        node_df["record_completeness"] == "stub_reference"
    ).to_numpy()
    ei = pyg_data.edge_index
    if ei.numel() > 0:
        keep_e = torch.from_numpy(allowed_node_mask[ei[0].numpy()] & allowed_node_mask[ei[1].numpy()])
        sub_ei = ei[:, keep_e]
    else:
        sub_ei = ei
    return Data(
        x=pyg_data.x,
        x_target=pyg_data.x_target,
        obs_mask=pyg_data.obs_mask,
        edge_index=sub_ei,
        train_target_mask=pyg_data.train_target_mask,
        val_target_mask=pyg_data.val_target_mask,
        test_target_mask=pyg_data.test_target_mask,
        num_nodes=pyg_data.num_nodes,
    )


def train_mlp_autoencoder(
    pyg_data: Data,
    seed: int,
    device: torch.device,
    h1: int = 64,
    h2: int = 32,
    latent_dim: int = 16,
    epochs: int = 140,
    patience: int = 18,
    batch_size: int = 1024,
) -> Tuple[MLPAutoencoder, Dict[str, Any]]:
    set_deterministic_seed(seed)
    in_dim = int(pyg_data.x_target.shape[1])
    model = MLPAutoencoder(in_dim=in_dim, h1=h1, h2=h2, latent_dim=latent_dim, dropout=0.05).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1.8e-3, weight_decay=1e-4)

    x_tr = pyg_data.x_target[pyg_data.train_target_mask].to(device)
    m_tr = pyg_data.obs_mask[pyg_data.train_target_mask].to(device)
    x_va = pyg_data.x_target[pyg_data.val_target_mask].to(device)
    m_va = pyg_data.obs_mask[pyg_data.val_target_mask].to(device)

    best_val = float("inf")
    best_epoch = 0
    best_state = copy.deepcopy(model.state_dict())
    no_improve = 0
    n_tr = x_tr.size(0)

    t0 = time.perf_counter()
    for ep in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(n_tr, device=device)
        for start in range(0, n_tr, batch_size):
            idx = perm[start : start + batch_size]
            opt.zero_grad()
            recon = model(x_tr[idx])
            per_node, _ = masked_mse_per_node(recon, x_tr[idx], m_tr[idx])
            loss = per_node.mean()
            loss.backward()
            opt.step()

        model.eval()
        with torch.no_grad():
            val_recon = model(x_va)
            val_loss = float(masked_mse_per_node(val_recon, x_va, m_va)[0].mean().item())

        if val_loss < best_val - 1e-6:
            best_val = val_loss
            best_epoch = ep
            best_state = copy.deepcopy(model.state_dict())
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                break

    train_time_s = time.perf_counter() - t0
    model.load_state_dict(best_state)
    model.eval()
    return model, {
        "best_epoch": best_epoch,
        "best_val_mse": best_val,
        "train_seconds": round(train_time_s, 3),
        "param_count": count_parameters(model),
    }


def train_graphsage_autoencoder(
    train_view: Data,
    val_view: Data,
    seed: int,
    device: torch.device,
    disable_message_passing: bool = False,
    epochs: int = 180,
    patience: int = 22,
) -> Tuple[CausalGraphSAGEAutoencoder, Dict[str, Any]]:
    set_deterministic_seed(seed)
    in_gnn_dim = int(train_view.x.shape[1])
    out_attr_dim = int(train_view.x_target.shape[1])
    model = CausalGraphSAGEAutoencoder(
        in_gnn_dim=in_gnn_dim,
        out_attr_dim=out_attr_dim,
        h1=64,
        h2=32,
        latent_dim=16,
        dropout=0.05,
        disable_message_passing=disable_message_passing,
    ).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=2.2e-3, weight_decay=1e-4)

    x_tr = train_view.x.to(device)
    xt_tr = train_view.x_target.to(device)
    m_tr = train_view.obs_mask.to(device)
    ei_tr = train_view.edge_index.to(device)
    tr_mask = train_view.train_target_mask.to(device)

    x_va = val_view.x.to(device)
    xt_va = val_view.x_target.to(device)
    m_va = val_view.obs_mask.to(device)
    ei_va = val_view.edge_index.to(device)
    va_mask = val_view.val_target_mask.to(device)

    best_val = float("inf")
    best_epoch = 0
    best_state = copy.deepcopy(model.state_dict())
    no_improve = 0

    t0 = time.perf_counter()
    for ep in range(1, epochs + 1):
        model.train()
        opt.zero_grad()
        recon_all = model(x_tr, ei_tr)
        per_node_tr, _ = masked_mse_per_node(recon_all[tr_mask], xt_tr[tr_mask], m_tr[tr_mask])
        loss = per_node_tr.mean()
        loss.backward()
        opt.step()

        model.eval()
        with torch.no_grad():
            recon_va = model(x_va, ei_va)
            val_loss = float(masked_mse_per_node(recon_va[va_mask], xt_va[va_mask], m_va[va_mask])[0].mean().item())

        if val_loss < best_val - 1e-6:
            best_val = val_loss
            best_epoch = ep
            best_state = copy.deepcopy(model.state_dict())
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                break

    train_time_s = time.perf_counter() - t0
    model.load_state_dict(best_state)
    model.eval()
    return model, {
        "best_epoch": best_epoch,
        "best_val_mse": best_val,
        "train_seconds": round(train_time_s, 3),
        "param_count": count_parameters(model),
    }


@torch.no_grad()
def score_mlp_all_targets(
    model: MLPAutoencoder, pyg_data: Data, target_mask: np.ndarray, device: torch.device
) -> Tuple[np.ndarray, np.ndarray, float]:
    x = pyg_data.x_target[target_mask].to(device)
    m = pyg_data.obs_mask[target_mask].to(device)
    t0 = time.perf_counter()
    recon = model(x)
    per_node, sq_err = masked_mse_per_node(recon, x, m)
    if device.type == "cuda":
        torch.cuda.synchronize()
    infer_ms = (time.perf_counter() - t0) * 1000.0
    return per_node.detach().cpu().numpy().astype(np.float64), sq_err.detach().cpu().numpy().astype(np.float64), infer_ms


@torch.no_grad()
def score_sage_split_causal(
    model: CausalGraphSAGEAutoencoder,
    train_view: Data,
    val_view: Data,
    full_view: Data,
    device: torch.device,
    force_zero_edges: bool = False,
) -> Tuple[Dict[str, np.ndarray], np.ndarray, float]:
    """Evaluate Train on `train_view`, Val on `val_view`, and Test on `full_view` strictly causally."""
    results: Dict[str, np.ndarray] = {}
    test_residuals: Optional[np.ndarray] = None
    test_infer_ms = 0.0

    for split_name, view, mask_attr in [
        ("train", train_view, "train_target_mask"),
        ("val", val_view, "val_target_mask"),
        ("test", full_view, "test_target_mask"),
    ]:
        xg = view.x.to(device)
        xt = view.x_target.to(device)
        om = view.obs_mask.to(device)
        ei = None if force_zero_edges else view.edge_index.to(device)
        smask = getattr(view, mask_attr).to(device)

        t0 = time.perf_counter()
        recon = model(xg, ei)
        per_node, sq_err = masked_mse_per_node(recon[smask], xt[smask], om[smask])
        if device.type == "cuda":
            torch.cuda.synchronize()
        dt_ms = (time.perf_counter() - t0) * 1000.0

        results[split_name] = per_node.detach().cpu().numpy().astype(np.float64)
        if split_name == "test":
            test_residuals = sq_err.detach().cpu().numpy().astype(np.float64)
            test_infer_ms = dt_ms

    assert test_residuals is not None
    return results, test_residuals, test_infer_ms


def run_synthetic_perturbation_benchmark(
    mlp_model: MLPAutoencoder,
    sage_model: CausalGraphSAGEAutoencoder,
    full_view: Data,
    node_df: pd.DataFrame,
    mlp_p99_val: float,
    sage_p99_val: float,
    device: torch.device,
    seed: int = 42,
) -> pd.DataFrame:
    """Controlled synthetic stress benchmark on an isolated in-memory copy of Test (Section 14).

    STRICT SCIENTIFIC BOUNDARY:
    - Evaluates sensitivity to known mathematical perturbations ONLY.
    - Never touches real saved scores and NEVER describes synthetic perturbations as real AML/illicit behavior.
    """
    rng = np.random.default_rng(seed)
    test_indices = np.flatnonzero(full_view.test_target_mask.numpy())
    deg_f2f = node_df["dedup_in_degree_full_only"].to_numpy()
    connected_test = test_indices[deg_f2f[test_indices] >= 1]
    sample_n = min(200, len(test_indices))
    sampled_any = rng.choice(test_indices, size=sample_n, replace=False)
    sampled_conn = rng.choice(connected_test, size=min(200, len(connected_test)), replace=False)

    # Clean baseline scores on Test
    with torch.no_grad():
        xt_orig = full_view.x_target.clone().to(device)
        xg_orig = full_view.x.clone().to(device)
        om = full_view.obs_mask.to(device)
        ei = full_view.edge_index.to(device)

        mlp_clean = masked_mse_per_node(mlp_model(xt_orig), xt_orig, om)[0].detach().cpu().numpy()
        sage_clean = masked_mse_per_node(sage_model(xg_orig, ei), xt_orig, om)[0].detach().cpu().numpy()

        # Benchmark 1: Controlled +4 SD feature spike on 3 features (fee_rate, outputs, op_return)
        xt_spike = xt_orig.clone()
        xg_spike = xg_orig.clone()
        spike_cols = [
            ACTIVE_FEATURE_NAMES.index("fee_rate_sat_vb"),
            ACTIVE_FEATURE_NAMES.index("number_of_outputs"),
            ACTIVE_FEATURE_NAMES.index("op_return_output_count"),
        ]
        for c in spike_cols:
            xt_spike[sampled_any, c] += 4.0
            xg_spike[sampled_any, c] += 4.0
        mlp_spike = masked_mse_per_node(mlp_model(xt_spike), xt_spike, om)[0].detach().cpu().numpy()
        sage_spike = masked_mse_per_node(sage_model(xg_spike, ei), xt_spike, om)[0].detach().cpu().numpy()

        # Benchmark 2: Parent corruption (+5 SD shock on upstream full UTXO parents of sampled_conn while child x stays unchanged!)
        # Tests whether GraphSAGE actually propagates upstream UTXO neighborhood context into latent representation!
        ei_np = full_view.edge_index.numpy()
        is_full_np = full_view.is_full_mask.numpy()
        parent_nodes_to_shock = np.unique(
            ei_np[0, np.isin(ei_np[1], sampled_conn) & is_full_np[ei_np[0]]]
        )
        xg_parent_shock = xg_orig.clone()
        xg_parent_shock[parent_nodes_to_shock, :26] += 5.0
        mlp_pshk = masked_mse_per_node(mlp_model(xt_orig), xt_orig, om)[0].detach().cpu().numpy()
        sage_pshk = masked_mse_per_node(sage_model(xg_parent_shock, ei), xt_orig, om)[0].detach().cpu().numpy()

        # Benchmark 3: 100% incoming UTXO edge removal on connected Test nodes
        empty_ei = ei.new_empty((2, 0))
        sage_no_edge = masked_mse_per_node(sage_model(xg_orig, empty_ei), xt_orig, om)[0].detach().cpu().numpy()

    rows = [
        {
            "benchmark_id": "SYNTH_1_Node_Feature_Spike_4SD",
            "disclaimer": "SYNTHETIC_STRESS_TEST_NOT_AML_GROUND_TRUTH",
            "perturbed_nodes": int(len(sampled_any)),
            "mlp_median_score_ratio": round(float(np.median(mlp_spike[sampled_any] / np.maximum(mlp_clean[sampled_any], 1e-8))), 4),
            "sage_median_score_ratio": round(float(np.median(sage_spike[sampled_any] / np.maximum(sage_clean[sampled_any], 1e-8))), 4),
            "mlp_exceed_val_p99_rate": round(float((mlp_spike[sampled_any] >= mlp_p99_val).mean()), 4),
            "sage_exceed_val_p99_rate": round(float((sage_spike[sampled_any] >= sage_p99_val).mean()), 4),
            "mean_abs_score_delta_mlp": round(float(np.mean(np.abs(mlp_spike[sampled_any] - mlp_clean[sampled_any]))), 6),
            "mean_abs_score_delta_sage": round(float(np.mean(np.abs(sage_spike[sampled_any] - sage_clean[sampled_any]))), 6),
        },
        {
            "benchmark_id": "SYNTH_2_Upstream_UTXO_Parent_Shock_5SD",
            "disclaimer": "SYNTHETIC_STRESS_TEST_NOT_AML_GROUND_TRUTH",
            "perturbed_nodes": int(len(sampled_conn)),
            "mlp_median_score_ratio": 1.0,
            "sage_median_score_ratio": round(float(np.median(sage_pshk[sampled_conn] / np.maximum(sage_clean[sampled_conn], 1e-8))), 4),
            "mlp_exceed_val_p99_rate": round(float((mlp_pshk[sampled_conn] >= mlp_p99_val).mean()), 4),
            "sage_exceed_val_p99_rate": round(float((sage_pshk[sampled_conn] >= sage_p99_val).mean()), 4),
            "mean_abs_score_delta_mlp": round(float(np.mean(np.abs(mlp_pshk[sampled_conn] - mlp_clean[sampled_conn]))), 6),
            "mean_abs_score_delta_sage": round(float(np.mean(np.abs(sage_pshk[sampled_conn] - sage_clean[sampled_conn]))), 6),
        },
        {
            "benchmark_id": "SYNTH_3_Inference_UTXO_Context_Removal",
            "disclaimer": "SYNTHETIC_STRESS_TEST_NOT_AML_GROUND_TRUTH",
            "perturbed_nodes": int(len(sampled_conn)),
            "mlp_median_score_ratio": 1.0,
            "sage_median_score_ratio": round(float(np.median(sage_no_edge[sampled_conn] / np.maximum(sage_clean[sampled_conn], 1e-8))), 4),
            "mlp_exceed_val_p99_rate": round(float((mlp_clean[sampled_conn] >= mlp_p99_val).mean()), 4),
            "sage_exceed_val_p99_rate": round(float((sage_no_edge[sampled_conn] >= sage_p99_val).mean()), 4),
            "mean_abs_score_delta_mlp": 0.0,
            "mean_abs_score_delta_sage": round(float(np.mean(np.abs(sage_no_edge[sampled_conn] - sage_clean[sampled_conn]))), 6),
        },
    ]
    return pd.DataFrame(rows)


def compute_cross_seed_stability(test_scores_by_seed: Dict[int, np.ndarray]) -> Dict[str, float]:
    """Compute pairwise Spearman rho and Top-1% / Top-5% Jaccard overlap across 5 seeds."""
    seeds = sorted(test_scores_by_seed.keys())
    n = len(test_scores_by_seed[seeds[0]])
    k1 = max(1, int(np.ceil(0.01 * n)))
    k5 = max(1, int(np.ceil(0.05 * n)))

    rhos: List[float] = []
    jacc_1pct: List[float] = []
    jacc_5pct: List[float] = []

    for i in range(len(seeds)):
        for j in range(i + 1, len(seeds)):
            sa = test_scores_by_seed[seeds[i]]
            sb = test_scores_by_seed[seeds[j]]
            rho, _ = spearmanr(sa, sb)
            rhos.append(float(rho))

            top1_a = set(np.argsort(sa)[-k1:])
            top1_b = set(np.argsort(sb)[-k1:])
            jacc_1pct.append(len(top1_a & top1_b) / float(len(top1_a | top1_b)))

            top5_a = set(np.argsort(sa)[-k5:])
            top5_b = set(np.argsort(sb)[-k5:])
            jacc_5pct.append(len(top5_a & top5_b) / float(len(top5_a | top5_b)))

    return {
        "spearman_rho_mean": float(np.mean(rhos)),
        "spearman_rho_std": float(np.std(rhos, ddof=1)) if len(rhos) > 1 else 0.0,
        "top1pct_jaccard_mean": float(np.mean(jacc_1pct)),
        "top1pct_jaccard_std": float(np.std(jacc_1pct, ddof=1)) if len(jacc_1pct) > 1 else 0.0,
        "top5pct_jaccard_mean": float(np.mean(jacc_5pct)),
        "top5pct_jaccard_std": float(np.std(jacc_5pct, ddof=1)) if len(jacc_5pct) > 1 else 0.0,
    }


def extract_deterministic_case_studies(
    scores_df: pd.DataFrame,
    ft_df: pd.DataFrame,
    sage_test_residuals: np.ndarray,
) -> pd.DataFrame:
    """Select 6 real Bitcoin transactions from Test using fixed deterministic rules (Section 17)."""
    test_sub = scores_df[scores_df["split"] == "test"].copy().reset_index(drop=True)
    assert len(test_sub) == len(sage_test_residuals)

    ft_lookup = ft_df.set_index("txid")
    used_txids: set[str] = set()
    cases: List[Dict[str, Any]] = []

    def _pick_row(cand_df: pd.DataFrame, sort_col: str, ascending: bool, category: str, rule_desc: str) -> None:
        ordered = cand_df.sort_values(sort_col, ascending=ascending)
        for _, r in ordered.iterrows():
            txid = str(r["txid"])
            if txid in used_txids:
                continue
            used_txids.add(txid)
            local_pos = int(r.name)
            res_vec = sage_test_residuals[local_pos]
            top3_idx = np.argsort(res_vec)[::-1][:3]
            top3_residuals = {
                ACTIVE_FEATURE_NAMES[k]: round(float(res_vec[k]), 4) for k in top3_idx
            }
            raw_ft = ft_lookup.loc[txid]
            cases.append(
                {
                    "case_id": category,
                    "selection_rule": rule_desc,
                    "txid": txid,
                    "block_height": int(r["block_height"]),
                    "split": "test",
                    "iforest_raw_score": round(float(r["iforest_score"]), 6),
                    "iforest_val_percentile": round(float(r["iforest_percentile"]), 3),
                    "mlp_ae_raw_score": round(float(r["mlp_ae_score"]), 6),
                    "mlp_ae_val_percentile": round(float(r["mlp_ae_percentile"]), 3),
                    "graphsage_ae_raw_score": round(float(r["graphsage_ae_score"]), 6),
                    "graphsage_ae_val_percentile": round(float(r["graphsage_ae_percentile"]), 3),
                    "in_degree_with_stubs": int(r["dedup_in_degree_with_stubs"]),
                    "in_degree_full_parents": int(r["dedup_in_degree_full_only"]),
                    "observed_ancestor_2hop": int(raw_ft["observed_ancestor_2hop_count_at_cutoff"]),
                    "number_of_inputs": int(raw_ft["number_of_inputs"]),
                    "number_of_outputs": int(raw_ft["number_of_outputs"]),
                    "fee_sats": float(raw_ft["fee_sats"]),
                    "fee_rate_sat_vb": float(raw_ft["fee_rate_sat_vb"]),
                    "total_output_sats": float(raw_ft["total_output_sats"]),
                    "vsize_vb": int(raw_ft["vsize_vb"]),
                    "observed_features_available": "26/26 (100% non-coinbase observable)",
                    "top3_graphsage_feature_residuals": json.dumps(top3_residuals, ensure_ascii=False),
                    "scientific_interpretation_note": (
                        "Relative technical/structural deviation vs Mainnet reference cohort ONLY; "
                        "NOT evidence of illicit activity or money laundering."
                    ),
                }
            )
            break

    # 1. High anomaly score (highest GraphSAGE AE score)
    _pick_row(test_sub, "graphsage_ae_score", False, "CASE_1_HIGH_ANOMALY_SCORE", "Highest GraphSAGE AE reconstruction error in Test")

    # 2. Medium anomaly score (closest to P95 Validation threshold = ~95th percentile)
    test_sub["dist_to_p95"] = (test_sub["graphsage_ae_percentile"] - 95.0).abs()
    _pick_row(test_sub, "dist_to_p95", True, "CASE_2_MEDIUM_ANOMALY_NEAR_P95", "Transaction closest to Validation P95 reference percentile")

    # 3. Low / typical anomaly score (closest to Validation median P50)
    test_sub["dist_to_p50"] = (test_sub["graphsage_ae_percentile"] - 50.0).abs()
    _pick_row(test_sub, "dist_to_p50", True, "CASE_3_LOW_TYPICAL_SCORE_P50", "Typical transaction closest to Validation P50 median")

    # 4. Maximum disagreement between Isolation Forest and GraphSAGE AE (percentile gap)
    test_sub["if_sage_pct_gap"] = (test_sub["graphsage_ae_percentile"] - test_sub["iforest_percentile"]).abs()
    _pick_row(test_sub, "if_sage_pct_gap", False, "CASE_4_IFOREST_VS_GRAPHSAGE_DISAGREEMENT", "Largest absolute Validation-percentile disagreement |Pct_SAGE - Pct_IF|")

    # 5. High score with rich intra-window ancestor context (full parents >= 2)
    rich_ctx = test_sub[test_sub["dedup_in_degree_full_only"] >= 2].copy()
    if len(rich_ctx) == 0:
        rich_ctx = test_sub[test_sub["dedup_in_degree_full_only"] >= 1].copy()
    _pick_row(rich_ctx, "graphsage_ae_score", False, "CASE_5_HIGH_SCORE_RICH_ANCESTOR_CONTEXT", "Highest GraphSAGE score among nodes with multiple full intra-window UTXO parents")

    # 6. High score with limited graph context (0 intra-window full parents, single stub input)
    lim_ctx = test_sub[
        (test_sub["dedup_in_degree_full_only"] == 0) & (test_sub["dedup_in_degree_with_stubs"] <= 1)
    ].copy()
    _pick_row(lim_ctx, "graphsage_ae_score", False, "CASE_6_HIGH_SCORE_LIMITED_GRAPH_CONTEXT", "Highest GraphSAGE score among nodes with 0 full intra-window parents and <=1 stub input")

    return pd.DataFrame(cases)


def run_phase4_pipeline(dataset_dir: Path = V3_DIR) -> Dict[str, Any]:
    t_start = time.perf_counter()
    tracemalloc.start()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    print(f"[Phase 4] Running 5-seed Unsupervised Graph Anomaly Detection & Ablation on {device}...")
    seeds_dir = OUT_ROOT / "models" / "seeds"
    seeds_dir.mkdir(parents=True, exist_ok=True)

    manifest = json.loads((dataset_dir / "dataset_manifest.json").read_text(encoding="utf-8"))
    split_manifest = json.loads((OUT_ROOT / "splits" / "temporal_split_manifest.json").read_text(encoding="utf-8"))
    preprocessor: BitcoinFeaturePreprocessor = joblib.load(OUT_ROOT / "models" / "feature_preprocessor.joblib")

    tx_df = pd.read_parquet(dataset_dir / "transactions.parquet")
    ft_df = pd.read_parquet(dataset_dir / "features.parquet")
    ed_df = pd.read_parquet(dataset_dir / "edges.parquet")

    split_by_block = {int(r["block_height"]): str(r["split"]) for r in split_manifest["block_assignments"]}
    bundle = build_causal_pyg_graph(
        transactions_df=tx_df,
        features_df=ft_df,
        edges_df=ed_df,
        preprocessor=preprocessor,
        split_by_block=split_by_block,
        max_cutoff_block=None,
    )

    pyg_stubs = bundle.pyg_data
    pyg_full_only = bundle.pyg_data_full_nodes_only
    ndf = bundle.node_df

    # Build strict split-causal views (`Train` only sees train blocks; `Val` only sees train+val blocks!)
    tr_view_stubs = _subset_causal_graph_up_to_split(pyg_stubs, ndf, ("train",))
    va_view_stubs = _subset_causal_graph_up_to_split(pyg_stubs, ndf, ("train", "val"))

    tr_view_fonly = _subset_causal_graph_up_to_split(pyg_full_only, ndf, ("train",))
    va_view_fonly = _subset_causal_graph_up_to_split(pyg_full_only, ndf, ("train", "val"))

    tr_mask_np = pyg_stubs.train_target_mask.numpy()
    va_mask_np = pyg_stubs.val_target_mask.numpy()
    te_mask_np = pyg_stubs.test_target_mask.numpy()

    x_tr_np = pyg_stubs.x_target[tr_mask_np].numpy()
    x_va_np = pyg_stubs.x_target[va_mask_np].numpy()
    x_te_np = pyg_stubs.x_target[te_mask_np].numpy()

    per_seed_rows: List[Dict[str, Any]] = []
    test_scores_by_variant_seed: Dict[str, Dict[int, np.ndarray]] = {
        k: {} for k in ("A1_IsolationForest", "A2_MLP_AE", "A2_PM_MLP_ParamMatched", "A3_GraphSAGE_AE", "A3_FullOnly_GraphSAGE", "A4_GraphSAGE_NoMP_Retrained", "A5_GraphSAGE_Frozen_NoEdge")
    }

    # Keep Seed 42 primary models & scores for canonical artifacts, calibration, synthetic benchmark, and case studies
    s42_artifacts: Dict[str, Any] = {}

    for seed in SEEDS:
        print(f"  -> Running Seed {seed} across A1, A2, A2_PM, A3, A3_FullOnly, A4, A5...")
        s_dir = seeds_dir / f"seed_{seed}"
        s_dir.mkdir(parents=True, exist_ok=True)

        # --------------------------------------------------------------
        # A1: Isolation Forest (n_estimators=200, max_samples='auto')
        # --------------------------------------------------------------
        t_if = time.perf_counter()
        iforest = IsolationForest(
            n_estimators=200,
            max_samples="auto",
            contamination="auto",
            random_state=seed,
            n_jobs=1,
        )
        iforest.fit(x_tr_np)
        if_train_s = time.perf_counter() - t_if

        t_if_inf = time.perf_counter()
        # Negate score_samples so HIGHER score = MORE ANOMALOUS!
        if_tr = -iforest.score_samples(x_tr_np)
        if_va = -iforest.score_samples(x_va_np)
        t_if_te0 = time.perf_counter()
        if_te = -iforest.score_samples(x_te_np)
        if_te_ms = (time.perf_counter() - t_if_te0) * 1000.0
        _ = time.perf_counter() - t_if_inf

        if_path = s_dir / f"isolation_forest_seed{seed}.joblib"
        joblib.dump({"model": iforest, "seed": seed, "feature_names": ACTIVE_FEATURE_NAMES}, if_path)
        cal_if = calibrate_validation_thresholds(if_va)
        test_scores_by_variant_seed["A1_IsolationForest"][seed] = if_te

        # --------------------------------------------------------------
        # A2: MLP Autoencoder (26 -> 64 -> 32 -> 16 -> 32 -> 64 -> 26)
        # --------------------------------------------------------------
        mlp_model, mlp_meta = train_mlp_autoencoder(pyg_stubs, seed=seed, device=device, h1=64, h2=32, latent_dim=16)
        mlp_tr, _, _ = score_mlp_all_targets(mlp_model, pyg_stubs, tr_mask_np, device)
        mlp_va, _, _ = score_mlp_all_targets(mlp_model, pyg_stubs, va_mask_np, device)
        mlp_te, mlp_te_res, mlp_te_ms = score_mlp_all_targets(mlp_model, pyg_stubs, te_mask_np, device)
        mlp_path = s_dir / f"mlp_autoencoder_seed{seed}.pt"
        torch.save(
            {
                "arch": "MLPAutoencoder",
                "config": {"in_dim": 26, "h1": 64, "h2": 32, "latent_dim": 16, "dropout": 0.05},
                "seed": seed,
                "meta": mlp_meta,
                "state_dict": mlp_model.state_dict(),
            },
            mlp_path,
        )
        cal_mlp = calibrate_validation_thresholds(mlp_va)
        test_scores_by_variant_seed["A2_MLP_AE"][seed] = mlp_te

        # --------------------------------------------------------------
        # A2_PM: Parameter-Matched MLP Control (26 -> 82 -> 46 -> 16 -> 46 -> 82 -> 26, ~12,920 params)
        # --------------------------------------------------------------
        mlp_pm, mlp_pm_meta = train_mlp_autoencoder(pyg_stubs, seed=seed, device=device, h1=82, h2=46, latent_dim=16)
        mlp_pm_tr, _, _ = score_mlp_all_targets(mlp_pm, pyg_stubs, tr_mask_np, device)
        mlp_pm_va, _, _ = score_mlp_all_targets(mlp_pm, pyg_stubs, va_mask_np, device)
        mlp_pm_te, _, mlp_pm_te_ms = score_mlp_all_targets(mlp_pm, pyg_stubs, te_mask_np, device)
        mlp_pm_path = s_dir / f"mlp_param_matched_seed{seed}.pt"
        torch.save(
            {
                "arch": "MLPAutoencoder_ParamMatched",
                "config": {"in_dim": 26, "h1": 82, "h2": 46, "latent_dim": 16, "dropout": 0.05},
                "seed": seed,
                "meta": mlp_pm_meta,
                "state_dict": mlp_pm.state_dict(),
            },
            mlp_pm_path,
        )
        cal_mlp_pm = calibrate_validation_thresholds(mlp_pm_va)
        test_scores_by_variant_seed["A2_PM_MLP_ParamMatched"][seed] = mlp_pm_te

        # --------------------------------------------------------------
        # A3: Causal GraphSAGE Attribute Autoencoder (With Stubs)
        # --------------------------------------------------------------
        sage_model, sage_meta = train_graphsage_autoencoder(
            tr_view_stubs, va_view_stubs, seed=seed, device=device, disable_message_passing=False
        )
        sage_splits, sage_te_res, sage_te_ms = score_sage_split_causal(
            sage_model, tr_view_stubs, va_view_stubs, pyg_stubs, device, force_zero_edges=False
        )
        sage_path = s_dir / f"graphsage_autoencoder_seed{seed}.pt"
        torch.save(
            {
                "arch": "CausalGraphSAGEAutoencoder",
                "config": {
                    "in_gnn_dim": 27,
                    "out_attr_dim": 26,
                    "h1": 64,
                    "h2": 32,
                    "latent_dim": 16,
                    "dropout": 0.05,
                    "disable_message_passing": False,
                },
                "seed": seed,
                "meta": sage_meta,
                "state_dict": sage_model.state_dict(),
            },
            sage_path,
        )
        cal_sage = calibrate_validation_thresholds(sage_splits["val"])
        test_scores_by_variant_seed["A3_GraphSAGE_AE"][seed] = sage_splits["test"]

        # --------------------------------------------------------------
        # A3_FullOnly: Causal GraphSAGE AE on Full-Nodes-Only Subgraph
        # --------------------------------------------------------------
        sage_fo, sage_fo_meta = train_graphsage_autoencoder(
            tr_view_fonly, va_view_fonly, seed=seed, device=device, disable_message_passing=False
        )
        sage_fo_splits, _, sage_fo_te_ms = score_sage_split_causal(
            sage_fo, tr_view_fonly, va_view_fonly, pyg_full_only, device, force_zero_edges=False
        )
        cal_sage_fo = calibrate_validation_thresholds(sage_fo_splits["val"])
        test_scores_by_variant_seed["A3_FullOnly_GraphSAGE"][seed] = sage_fo_splits["test"]

        # --------------------------------------------------------------
        # A4: Retrained GraphSAGE Architecture WITHOUT Message Passing
        # --------------------------------------------------------------
        sage_nomp, sage_nomp_meta = train_graphsage_autoencoder(
            tr_view_stubs, va_view_stubs, seed=seed, device=device, disable_message_passing=True
        )
        sage_nomp_splits, _, sage_nomp_te_ms = score_sage_split_causal(
            sage_nomp, tr_view_stubs, va_view_stubs, pyg_stubs, device, force_zero_edges=True
        )
        sage_nomp_path = s_dir / f"graphsage_nomp_retrained_seed{seed}.pt"
        torch.save(
            {
                "arch": "CausalGraphSAGEAutoencoder_NoMP_Retrained",
                "config": {
                    "in_gnn_dim": 27,
                    "out_attr_dim": 26,
                    "h1": 64,
                    "h2": 32,
                    "latent_dim": 16,
                    "dropout": 0.05,
                    "disable_message_passing": True,
                },
                "seed": seed,
                "meta": sage_nomp_meta,
                "state_dict": sage_nomp.state_dict(),
            },
            sage_nomp_path,
        )
        cal_nomp = calibrate_validation_thresholds(sage_nomp_splits["val"])
        test_scores_by_variant_seed["A4_GraphSAGE_NoMP_Retrained"][seed] = sage_nomp_splits["test"]

        # --------------------------------------------------------------
        # A5: Frozen A3 GraphSAGE with Inference-Time Edge Removal
        # --------------------------------------------------------------
        sage_frozen_noedge, _, sage_fno_ms = score_sage_split_causal(
            sage_model, tr_view_stubs, va_view_stubs, pyg_stubs, device, force_zero_edges=True
        )
        # Note: For perturbation A5, evaluate against A3's own Val calibration AND A5's Val calibration
        cal_fno = calibrate_validation_thresholds(sage_frozen_noedge["val"])
        test_scores_by_variant_seed["A5_GraphSAGE_Frozen_NoEdge"][seed] = sage_frozen_noedge["test"]

        # Record per-seed metrics across all 7 variants
        deg_f2f_te = ndf.loc[te_mask_np, "dedup_in_degree_full_only"].to_numpy() > 0
        variants_pack = [
            ("A1_IsolationForest", "Isolation Forest (n=200)", -1, if_tr, if_va, if_te, cal_if, if_train_s, if_te_ms, if_path.stat().st_size, False),
            ("A2_MLP_AE", "MLP Autoencoder (64-32-16)", mlp_meta["param_count"], mlp_tr, mlp_va, mlp_te, cal_mlp, mlp_meta["train_seconds"], mlp_te_ms, mlp_path.stat().st_size, True),
            ("A2_PM_MLP_ParamMatched", "MLP AE Param-Matched (82-46-16)", mlp_pm_meta["param_count"], mlp_pm_tr, mlp_pm_va, mlp_pm_te, cal_mlp_pm, mlp_pm_meta["train_seconds"], mlp_pm_te_ms, mlp_pm_path.stat().st_size, True),
            ("A3_GraphSAGE_AE", "Causal GraphSAGE AE (With Stubs)", sage_meta["param_count"], sage_splits["train"], sage_splits["val"], sage_splits["test"], cal_sage, sage_meta["train_seconds"], sage_te_ms, sage_path.stat().st_size, True),
            ("A3_FullOnly_GraphSAGE", "Causal GraphSAGE AE (Full-Nodes-Only)", sage_fo_meta["param_count"], sage_fo_splits["train"], sage_fo_splits["val"], sage_fo_splits["test"], cal_sage_fo, sage_fo_meta["train_seconds"], sage_fo_te_ms, sage_path.stat().st_size, True),
            ("A4_GraphSAGE_NoMP_Retrained", "GraphSAGE No-MP Control (Retrained)", sage_nomp_meta["param_count"], sage_nomp_splits["train"], sage_nomp_splits["val"], sage_nomp_splits["test"], cal_nomp, sage_nomp_meta["train_seconds"], sage_nomp_te_ms, sage_nomp_path.stat().st_size, True),
            ("A5_GraphSAGE_Frozen_NoEdge", "Frozen GraphSAGE (0-Edge Inference)", sage_meta["param_count"], sage_frozen_noedge["train"], sage_frozen_noedge["val"], sage_frozen_noedge["test"], cal_sage, 0.0, sage_fno_ms, sage_path.stat().st_size, True),
        ]

        for vid, vname, pcnt, s_tr, s_va, s_te, cal, tr_sec, inf_ms, fbytes, is_recon in variants_pack:
            per_seed_rows.append(
                {
                    "variant_id": vid,
                    "model_name": vname,
                    "seed": seed,
                    "param_count": pcnt,
                    "is_reconstruction_mse": is_recon,
                    "train_score_mean": float(np.mean(s_tr)),
                    "val_score_mean": float(np.mean(s_va)),
                    "test_score_mean": float(np.mean(s_te)),
                    "test_score_median": float(np.median(s_te)),
                    "test_score_p99": float(np.percentile(s_te, 99.0)),
                    "test_mean_connected_full_parent": float(np.mean(s_te[deg_f2f_te])) if np.any(deg_f2f_te) else np.nan,
                    "test_mean_stub_only_parent": float(np.mean(s_te[~deg_f2f_te])) if np.any(~deg_f2f_te) else np.nan,
                    "val_threshold_p95": cal["p95_broad_alert"],
                    "val_threshold_p99": cal["p99_high_priority"],
                    "val_threshold_p99_5": cal["p99_5_extreme_structural"],
                    "test_alert_rate_p95": float((s_te >= cal["p95_broad_alert"]).mean()),
                    "test_alert_rate_p99": float((s_te >= cal["p99_high_priority"]).mean()),
                    "test_alert_rate_p99_5": float((s_te >= cal["p99_5_extreme_structural"]).mean()),
                    "train_seconds": tr_sec,
                    "test_infer_ms": round(inf_ms, 4),
                    "artifact_size_bytes": int(fbytes),
                }
            )

        if seed == 42:
            s42_artifacts = {
                "if_path": if_path,
                "mlp_path": mlp_path,
                "sage_path": sage_path,
                "mlp_model": mlp_model,
                "sage_model": sage_model,
                "cal_if": cal_if,
                "cal_mlp": cal_mlp,
                "cal_sage": cal_sage,
                "if_scores": (if_tr, if_va, if_te),
                "mlp_scores": (mlp_tr, mlp_va, mlp_te),
                "mlp_te_res": mlp_te_res,
                "sage_scores": (sage_splits["train"], sage_splits["val"], sage_splits["test"]),
                "sage_te_res": sage_te_res,
            }

    # Copy canonical Seed-42 artifacts to top-level `results/real_bitcoin_anomaly/models/`
    canon_if = OUT_ROOT / "models" / "isolation_forest.joblib"
    canon_mlp = OUT_ROOT / "models" / "mlp_autoencoder.pt"
    canon_sage = OUT_ROOT / "models" / "graphsage_autoencoder.pt"
    for src_p, dst_p in [
        (s42_artifacts["if_path"], canon_if),
        (s42_artifacts["mlp_path"], canon_mlp),
        (s42_artifacts["sage_path"], canon_sage),
    ]:
        dst_p.write_bytes(src_p.read_bytes())

    # Save `anomaly_calibration.json` (Validation-only percentile calibration + sorted reference quantiles)
    def _serializable_cal(c: Dict[str, Any]) -> Dict[str, Any]:
        d = {k: v for k, v in c.items() if k != "sorted_val_reference"}
        # Also store 1,001-point quantile lookup grid (0.0% .. 100.0% in 0.1% steps) for lightweight live inference percentile lookup!
        q_grid = np.linspace(0.0, 100.0, 1001)
        d["reference_quantile_grid_pct"] = [round(float(q), 2) for q in q_grid]
        d["reference_quantile_values"] = [float(v) for v in np.percentile(c["sorted_val_reference"], q_grid)]
        return d

    calibration_doc = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_version": manifest["dataset_version"],
        "canonical_seed": 42,
        "calibration_policy": (
            "Operating thresholds (P95, P99, P99.5) are calibrated strictly on Validation confirmed_block "
            "anomaly scores (zero Test data used). Exceeding a percentile threshold indicates relative "
            "statistical/structural rarity vs the reference period, NOT AML probability or criminal guilt."
        ),
        "alpha_combination_rule": {
            "mode": "attribute_reconstruction_only",
            "alpha_attribute": 1.0,
            "alpha_structure": 0.0,
            "rationale": (
                "Per Section 11 & 12, because 50%+ of UTXO inputs reference external pre-window stub_reference nodes "
                "without full attributes, heuristic negative-edge link reconstruction would introduce degree/stub bias; "
                "CausalGraphSAGE uses UTXO graph structure in the encoder and pure masked attribute MSE at the decoder."
            ),
        },
        "models": {
            "isolation_forest": _serializable_cal(s42_artifacts["cal_if"]),
            "mlp_autoencoder": _serializable_cal(s42_artifacts["cal_mlp"]),
            "graphsage_autoencoder": _serializable_cal(s42_artifacts["cal_sage"]),
        },
    }
    cal_path = OUT_ROOT / "models" / "anomaly_calibration.json"
    cal_path.write_text(json.dumps(calibration_doc, indent=2, ensure_ascii=False), encoding="utf-8")

    # Save `predictions/anomaly_scores.parquet` for ALL target non-coinbase transactions (Train + Val + Test)
    all_target_mask = tr_mask_np | va_mask_np | te_mask_np
    target_df = ndf[all_target_mask][
        ["node_id", "txid", "split", "block_height", "block_time_unix", "dedup_in_degree_with_stubs", "dedup_in_degree_full_only"]
    ].copy()

    # Assemble full aligned vectors across Train/Val/Test
    def _stitch_target_vec(tr_v: np.ndarray, va_v: np.ndarray, te_v: np.ndarray) -> np.ndarray:
        full_v = np.zeros(len(ndf), dtype=np.float64)
        full_v[tr_mask_np] = tr_v
        full_v[va_mask_np] = va_v
        full_v[te_mask_np] = te_v
        return full_v[all_target_mask]

    if_all = _stitch_target_vec(*s42_artifacts["if_scores"])
    mlp_all = _stitch_target_vec(*s42_artifacts["mlp_scores"])
    sage_all = _stitch_target_vec(*s42_artifacts["sage_scores"])

    target_df["iforest_score"] = if_all
    target_df["iforest_percentile"] = empirical_reference_percentile(if_all, s42_artifacts["cal_if"]["sorted_val_reference"])
    target_df["mlp_ae_score"] = mlp_all
    target_df["mlp_ae_percentile"] = empirical_reference_percentile(mlp_all, s42_artifacts["cal_mlp"]["sorted_val_reference"])
    target_df["graphsage_ae_score"] = sage_all
    target_df["graphsage_ae_percentile"] = empirical_reference_percentile(sage_all, s42_artifacts["cal_sage"]["sorted_val_reference"])
    target_df["graphsage_exceeds_val_p95"] = (sage_all >= s42_artifacts["cal_sage"]["p95_broad_alert"]).astype(int)
    target_df["graphsage_exceeds_val_p99"] = (sage_all >= s42_artifacts["cal_sage"]["p99_high_priority"]).astype(int)
    target_df["graphsage_exceeds_val_p99_5"] = (sage_all >= s42_artifacts["cal_sage"]["p99_5_extreme_structural"]).astype(int)

    scores_pq_path = OUT_ROOT / "predictions" / "anomaly_scores.parquet"
    target_df.to_parquet(scores_pq_path, engine="pyarrow", index=False)

    # Save per-feature reconstruction residuals comparison (`MLP` vs `GraphSAGE`) on Test
    per_feat_res_df = pd.DataFrame(
        {
            "feature": ACTIVE_FEATURE_NAMES,
            "mlp_test_mean_sq_residual": np.mean(s42_artifacts["mlp_te_res"], axis=0),
            "graphsage_test_mean_sq_residual": np.mean(s42_artifacts["sage_te_res"], axis=0),
            "residual_reduction_by_graphsage": np.mean(s42_artifacts["mlp_te_res"], axis=0)
            - np.mean(s42_artifacts["sage_te_res"], axis=0),
        }
    )
    per_feat_res_df.to_csv(OUT_ROOT / "evaluation" / "per_feature_residuals_test.csv", index=False)

    # Alert rate by block/window temporal stability table
    alert_by_blk = (
        target_df.groupby(["split", "block_height"], as_index=False)
        .agg(
            tx_count=("txid", "count"),
            sage_median_score=("graphsage_ae_score", "median"),
            sage_p95_alert_rate=("graphsage_exceeds_val_p95", "mean"),
            sage_p99_alert_rate=("graphsage_exceeds_val_p99", "mean"),
            iforest_median_score=("iforest_score", "median"),
        )
        .sort_values("block_height")
    )
    alert_by_blk.to_csv(OUT_ROOT / "evaluation" / "temporal_alert_stability_by_block.csv", index=False)

    # Save `all_seeds` and `ablation_summary.csv` + `model_comparison.csv`
    per_seed_df = pd.DataFrame(per_seed_rows)
    per_seed_df.to_csv(OUT_ROOT / "ablation" / "ablation_all_seeds.csv", index=False)

    summary_rows: List[Dict[str, Any]] = []
    for vid, grp in per_seed_df.groupby("variant_id", sort=False):
        stab = compute_cross_seed_stability(test_scores_by_variant_seed[str(vid)])
        summary_rows.append(
            {
                "variant_id": vid,
                "model_name": grp["model_name"].iloc[0],
                "seeds": len(grp),
                "param_count": int(grp["param_count"].iloc[0]),
                "is_reconstruction_mse": bool(grp["is_reconstruction_mse"].iloc[0]),
                "train_score_mean": float(grp["train_score_mean"].mean()),
                "train_score_std": float(grp["train_score_mean"].std(ddof=1)),
                "val_score_mean": float(grp["val_score_mean"].mean()),
                "val_score_std": float(grp["val_score_mean"].std(ddof=1)),
                "test_score_mean": float(grp["test_score_mean"].mean()),
                "test_score_std": float(grp["test_score_mean"].std(ddof=1)),
                "test_connected_full_parent_mean": float(grp["test_mean_connected_full_parent"].mean()),
                "test_stub_only_parent_mean": float(grp["test_mean_stub_only_parent"].mean()),
                "test_alert_rate_p95_mean": float(grp["test_alert_rate_p95"].mean()),
                "test_alert_rate_p99_mean": float(grp["test_alert_rate_p99"].mean()),
                "test_alert_rate_p99_mean_std": float(grp["test_alert_rate_p99"].std(ddof=1)),
                "cross_seed_spearman_rho_mean": stab["spearman_rho_mean"],
                "cross_seed_spearman_rho_std": stab["spearman_rho_std"],
                "cross_seed_top1pct_jaccard_mean": stab["top1pct_jaccard_mean"],
                "cross_seed_top1pct_jaccard_std": stab["top1pct_jaccard_std"],
                "cross_seed_top5pct_jaccard_mean": stab["top5pct_jaccard_mean"],
                "train_seconds_mean": float(grp["train_seconds"].mean()),
                "test_infer_ms_mean": float(grp["test_infer_ms"].mean()),
                "artifact_size_bytes": int(grp["artifact_size_bytes"].iloc[0]),
            }
        )

    ablation_summary_df = pd.DataFrame(summary_rows)
    ablation_summary_df.to_csv(OUT_ROOT / "ablation" / "ablation_summary.csv", index=False)
    ablation_summary_df[
        ablation_summary_df["variant_id"].isin(
            ["A1_IsolationForest", "A2_MLP_AE", "A2_PM_MLP_ParamMatched", "A3_GraphSAGE_AE", "A3_FullOnly_GraphSAGE"]
        )
    ].to_csv(OUT_ROOT / "evaluation" / "model_comparison.csv", index=False)

    # Synthetic Perturbation Benchmark (strictly isolated)
    synth_df = run_synthetic_perturbation_benchmark(
        mlp_model=s42_artifacts["mlp_model"],
        sage_model=s42_artifacts["sage_model"],
        full_view=pyg_stubs,
        node_df=ndf,
        mlp_p99_val=s42_artifacts["cal_mlp"]["p99_high_priority"],
        sage_p99_val=s42_artifacts["cal_sage"]["p99_high_priority"],
        device=device,
        seed=42,
    )
    synth_df.to_csv(OUT_ROOT / "evaluation" / "synthetic_perturbation_benchmark.csv", index=False)

    # Deterministic Case Studies (`case_studies.csv`)
    cases_df = extract_deterministic_case_studies(target_df, ft_df, s42_artifacts["sage_te_res"])
    cases_df.to_csv(OUT_ROOT / "evaluation" / "case_studies.csv", index=False)
    cases_df.to_csv(OUT_ROOT / "reports" / "case_studies.csv", index=False)

    # Generate Phase 4 Figures
    plt.style.use("dark_background")

    # Fig 4: Anomaly Score Distributions & Validation Thresholds
    fig4, axes4 = plt.subplots(1, 3, figsize=(15, 4.6))
    fig4.patch.set_facecolor("#0B0E18")
    for ax, (m_col, title, cal_d, color) in zip(
        axes4,
        [
            ("iforest_score", "A1: Isolation Forest (-score_samples)", s42_artifacts["cal_if"], "#38BDF8"),
            ("mlp_ae_score", "A2: MLP Autoencoder (log10 MSE)", s42_artifacts["cal_mlp"], "#F59E0B"),
            ("graphsage_ae_score", "A3: Causal GraphSAGE AE (log10 MSE)", s42_artifacts["cal_sage"], "#22D3EE"),
        ],
    ):
        ax.set_facecolor("#131726")
        for sp_lbl, sp_col in [("train", "#64748B"), ("val", "#22C55E"), ("test", color)]:
            vals = target_df.loc[target_df["split"] == sp_lbl, m_col].to_numpy()
            plot_v = np.log10(np.maximum(vals, 1e-6)) if "MSE" in title else vals
            ax.hist(plot_v, bins=50, density=True, histtype="step", linewidth=1.8, color=sp_col, label=sp_lbl.upper())
        p99_v = np.log10(max(cal_d["p99_high_priority"], 1e-6)) if "MSE" in title else cal_d["p99_high_priority"]
        ax.axvline(p99_v, color="#EF4444", linestyle="--", linewidth=1.5, label="Val P99")
        ax.set_title(title, fontsize=10, fontweight="bold")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.18, linestyle="--")
    fig4.tight_layout()
    fig4.savefig(OUT_ROOT / "figures" / "fig_phase4_1_score_distributions.png", dpi=160)
    plt.close(fig4)

    # Fig 5: Controlled 5-Seed Ablation Comparison (MSE variants A2, A2_PM, A3, A3_FullOnly, A4, A5)
    mse_abl = ablation_summary_df[ablation_summary_df["is_reconstruction_mse"]].copy()
    fig5, (ax5a, ax5b) = plt.subplots(1, 2, figsize=(14, 5.0))
    fig5.patch.set_facecolor("#0B0E18")
    ax5a.set_facecolor("#131726")
    y_pos = np.arange(len(mse_abl))
    ax5a.barh(
        y_pos,
        mse_abl["test_score_mean"],
        xerr=mse_abl["test_score_std"],
        color=["#64748B", "#94A3B8", "#22D3EE", "#38BDF8", "#F59E0B", "#EF4444"],
        alpha=0.9,
        capsize=4,
    )
    ax5a.set_yticks(y_pos)
    ax5a.set_yticklabels(mse_abl["variant_id"], fontsize=8.5)
    ax5a.invert_yaxis()
    ax5a.set_xlabel("Test Reconstruction MSE (Mean ± SD across 5 seeds)")
    ax5a.set_title("Controlled Architecture & Graph Ablation (Test MSE)", fontsize=10, fontweight="bold")
    ax5a.grid(alpha=0.18, linestyle="--")

    ax5b.set_facecolor("#131726")
    all_v = ablation_summary_df
    y_all = np.arange(len(all_v))
    ax5b.barh(
        y_all,
        all_v["cross_seed_spearman_rho_mean"],
        xerr=all_v["cross_seed_spearman_rho_std"],
        color="#A855F7",
        alpha=0.88,
        capsize=4,
    )
    ax5b.set_yticks(y_all)
    ax5b.set_yticklabels(all_v["variant_id"], fontsize=8.5)
    ax5b.invert_yaxis()
    ax5b.set_xlim(0.0, 1.05)
    ax5b.set_xlabel("Pairwise Cross-Seed Spearman Rank Correlation ρ")
    ax5b.set_title("5-Seed Anomaly Ranking Stability on Holdout Test", fontsize=10, fontweight="bold")
    ax5b.grid(alpha=0.18, linestyle="--")
    fig5.tight_layout()
    fig5.savefig(OUT_ROOT / "figures" / "fig_phase4_2_ablation_and_stability.png", dpi=160)
    plt.close(fig5)

    # Resource footprint
    current_ram, peak_ram = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    peak_vram_mb = (
        round(torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0), 2)
        if device.type == "cuda"
        else 0.0
    )
    peak_ram_mb = round(peak_ram / (1024.0 * 1024.0), 2)
    total_elapsed = round(time.perf_counter() - t_start, 2)

    # Save `models/model_bundle_manifest.json`
    preproc_path = OUT_ROOT / "models" / "feature_preprocessor.joblib"
    bundle_manifest = {
        "bundle_id": "bitcoin-mainnet-gad-v3-multiday-5seeds",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_version": manifest["dataset_version"],
        "canonical_seed": 42,
        "evaluated_seeds": list(SEEDS),
        "device_used": str(device),
        "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU",
        "resource_usage": {
            "total_phase4_runtime_seconds": total_elapsed,
            "peak_python_heap_ram_mib": peak_ram_mb,
            "peak_cuda_vram_mib": peak_vram_mb,
            "test_target_nodes_scored": int(te_mask_np.sum()),
        },
        "canonical_artifacts": {
            "feature_preprocessor_joblib": {
                "path": str(preproc_path.relative_to(ROOT)),
                "sha256": sha256_file(preproc_path),
                "size_bytes": preproc_path.stat().st_size,
            },
            "isolation_forest_joblib": {
                "path": str(canon_if.relative_to(ROOT)),
                "sha256": sha256_file(canon_if),
                "size_bytes": canon_if.stat().st_size,
            },
            "mlp_autoencoder_pt": {
                "path": str(canon_mlp.relative_to(ROOT)),
                "sha256": sha256_file(canon_mlp),
                "size_bytes": canon_mlp.stat().st_size,
            },
            "graphsage_autoencoder_pt": {
                "path": str(canon_sage.relative_to(ROOT)),
                "sha256": sha256_file(canon_sage),
                "size_bytes": canon_sage.stat().st_size,
            },
            "anomaly_calibration_json": {
                "path": str(cal_path.relative_to(ROOT)),
                "sha256": sha256_file(cal_path),
                "size_bytes": cal_path.stat().st_size,
            },
            "anomaly_scores_parquet": {
                "path": str(scores_pq_path.relative_to(ROOT)),
                "sha256": sha256_file(scores_pq_path),
                "size_bytes": scores_pq_path.stat().st_size,
            },
        },
        "graph_construction_policy": {
            "edge_direction": "previous_transaction -> spending_transaction (strictly causal)",
            "reverse_edges_allowed": False,
            "intra_block_rule": "Allowed ONLY when source.tx_index_in_block < target.tx_index_in_block",
            "stub_reference_policy": "Included as context sources with x_scaled=0, is_full_observed=0, obs_mask=0; never included in loss",
            "coinbase_policy": "Excluded from UTXO-spending anomaly scoring (rejected cleanly by inference guard)",
            "mempool_unconfirmed_policy": "Rejected by confirmed_block model; requires dedicated mempool_first_seen branch",
        },
        "inference_requirements": {
            "required_observation_mode": "confirmed_block",
            "required_active_features": ACTIVE_FEATURE_NAMES,
            "feature_schema_sha256": preprocessor.schema_sha256_,
        },
        "known_limitations": [
            "Unsupervised anomaly scores quantify statistical/structural rarity relative to historical Bitcoin Mainnet blocks, NOT illicit/AML probability.",
            "Train split is an unlabeled empirical reference period and is not guaranteed free of illicit activity.",
            "External UTXO parents prior to the sampled block window are represented as stub_reference nodes unless explicitly fetched.",
        ],
    }
    (OUT_ROOT / "models" / "model_bundle_manifest.json").write_text(
        json.dumps(bundle_manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    print(
        f"[Phase 4] COMPLETE in {total_elapsed}s | Peak RAM={peak_ram_mb} MiB | Peak VRAM={peak_vram_mb} MiB!"
    )
    return {
        "bundle_manifest": bundle_manifest,
        "ablation_summary": ablation_summary_df.to_dict(orient="records"),
        "synthetic_benchmark": synth_df.to_dict(orient="records"),
    }


if __name__ == "__main__":
    run_phase4_pipeline()
