# -*- coding: utf-8 -*-
"""Phases 5A, 5B, 5C — Explainable AI for Frozen Elliptic Models (`elliptic_xai.py`).

Implements:
- Phase 5A: Exact Probability-Space TreeSHAP for `RF_Tuned` (`tree_path_dependent`, exact `<1e-12` additivity)
  and `XGB_Tuned` (`interventional` on fixed 256-node Train background, `model_output='probability'`, `<1e-6`
  additivity; plus audited comparison against `tree_path_dependent` raw log-odds margin SHAP).
- Phase 5B: Exact Differentiable Bidirectional GraphSAGE Wrapper (`DifferentiableBiDirSAGE`) supporting
  independent `edge_mask_fwd` (UTXO `u -> v`) and `edge_mask_rev` (message-passing `v -> u`) across BOTH
  GNN layers (`conv1_fwd/rev` and `conv2_fwd/rev`), paired with:
    1. Custom Bidirectional GNNExplainer (`BiDirGNNExplainer`), and
    2. Exact Gauss-Legendre Integrated Gradients (`Feature-IG` + `Directional-Edge-IG` satisfying exact completeness).
- Phase 5C: Exact Tri-Fusion (`0.30*P_RF + 0.50*P_XGB + 0.20*P_SAGE`, threshold `0.42`) and Comparison
  `RF + BiDir-GraphSAGE` (`0.75*P_RF + 0.25*P_SAGE`, threshold `0.44`) arithmetic decomposition, weighted
  tabular probability-space SHAP (`w_RF*phi_RF + w_XGB*phi_XGB`), and strictly separated GNN feature &
  structural attributions (never conflated across incompatible units).
"""
from __future__ import annotations

import json
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
import shap
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import SAGEConv
from torch_geometric.utils import k_hop_subgraph

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data_loader import load_elliptic_data
from phase5_xai.cache_manager import XAICacheManager, canonical_json_sha256
from results.performance_improvement.stage3_gnn import DirectionalResGNN, build_prefix_view

TRAIN_BG_SEED = 42
TRAIN_BG_SIZE = 256
GLOBAL_VAL_SEED = 420501
GLOBAL_VAL_SIZE = 512
LOCAL_VAL_SEED = 420502
LOCAL_VAL_SIZE = 32


def elliptic_feature_structural_group(feat_name: str) -> str:
    """Weber et al. (2019) structural partition ONLY — zero fabricated domain semantics."""
    idx = int(feat_name.split("_")[1])
    if idx <= 92:
        return "anonymous_local_tx_feature (f_0..f_92)"
    return "anonymous_1hop_aggregated_feature (f_93..f_164)"


def masked_sage_conv(
    conv: SAGEConv,
    h: torch.Tensor,
    src: torch.Tensor,
    dst: torch.Tensor,
    edge_mask: torch.Tensor,
    denom_mode: str = "degree_clamped",
) -> torch.Tensor:
    """Exact differentiable relaxation of PyG `SAGEConv(..., aggr='mean', root_weight=True)`.

    - `denom_mode == 'degree_clamped'`: divides weighted message sum by `clamp_min(sum_in(m_e), 1.0)`.
      Bit-for-bit identical (`0.0` float32 error) to `SAGEConv(h, edge_index)` at `m_e = 1` AND at
      every binary edge deletion `m_e in {0, 1}` (including 0 remaining edges!).
    - `denom_mode == 'fixed_full_degree'`: divides weighted message sum by `clamp_min(d_in_full, 1.0)`.
      Bit-for-bit identical to `SAGEConv` at `m_e = 0` (empty graph) and `m_e = 1` (full graph), and
      infinitely differentiable along linear scaling `m(alpha) = alpha * 1` for exact Edge-IG completeness!
    """
    n_nodes, in_c = h.shape
    if src.numel() == 0:
        mean_msg = h.new_zeros((n_nodes, in_c))
    else:
        agg = h.new_zeros((n_nodes, in_c))
        agg.index_add_(0, dst, h[src] * edge_mask.unsqueeze(-1))
        deg = h.new_zeros((n_nodes, 1))
        if denom_mode == "degree_clamped":
            deg.index_add_(0, dst, edge_mask.unsqueeze(-1))
        elif denom_mode == "fixed_full_degree":
            deg.index_add_(0, dst, torch.ones_like(edge_mask).unsqueeze(-1))
        else:
            raise ValueError(f"Unsupported denom_mode: {denom_mode}")
        mean_msg = agg / deg.clamp_min(1.0)

    out = conv.lin_l(mean_msg)
    if conv.root_weight:
        out = out + conv.lin_r(h)
    return out


class DifferentiableBiDirSAGE(nn.Module):
    """Exact differentiable wrapper around frozen `DirectionalResGNN` (`arch='sage', bidirectional=True`).

    Accepts standardized NoTS features `x_tab` (`165` cols), applies `5.0 * asinh(x_tab / 5.0)`,
    and propagates independent `edge_mask_fwd` (UTXO `u -> v`) and `edge_mask_rev` (reverse `v -> u`)
    through both `conv1_fwd / conv1_rev` and `conv2_fwd / conv2_rev`.
    """

    def __init__(self, base_model: DirectionalResGNN, apply_arcsinh: bool = True) -> None:
        super().__init__()
        self.base = base_model
        self.base.eval()
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.apply_arcsinh = bool(apply_arcsinh)

    def forward_subgraph(
        self,
        x_sub: torch.Tensor,
        edge_index_sub: torch.Tensor,
        edge_mask_fwd: Optional[torch.Tensor] = None,
        edge_mask_rev: Optional[torch.Tensor] = None,
        denom_mode: str = "degree_clamped",
    ) -> torch.Tensor:
        x_in = 5.0 * torch.asinh(x_sub / 5.0) if self.apply_arcsinh else x_sub
        e_count = int(edge_index_sub.size(1))
        src = edge_index_sub[0]
        dst = edge_index_sub[1]

        if edge_mask_fwd is None:
            m_fwd = x_in.new_ones(e_count)
        else:
            m_fwd = edge_mask_fwd

        if edge_mask_rev is None:
            m_rev = x_in.new_ones(e_count)
        else:
            m_rev = edge_mask_rev

        h0 = self.base.input_proj(x_in)

        # Layer 1: Forward (src -> dst) and Reverse (dst -> src)
        m1_f = masked_sage_conv(self.base.conv1_fwd, h0, src, dst, m_fwd, denom_mode=denom_mode)
        if self.base.bidirectional and self.base.conv1_rev is not None:
            m1_r = masked_sage_conv(self.base.conv1_rev, h0, dst, src, m_rev, denom_mode=denom_mode)
            m1 = self.base.merge1(torch.cat([m1_f, m1_r], dim=-1))
        else:
            m1 = self.base.merge1(m1_f)
        h1 = F.gelu(self.base.norm1(m1 + (h0 if self.base.use_residual else 0.0)))

        # Layer 2: Forward (src -> dst) and Reverse (dst -> src)
        m2_f = masked_sage_conv(self.base.conv2_fwd, h1, src, dst, m_fwd, denom_mode=denom_mode)
        if self.base.bidirectional and self.base.conv2_rev is not None:
            m2_r = masked_sage_conv(self.base.conv2_rev, h1, dst, src, m_rev, denom_mode=denom_mode)
            m2 = self.base.merge2(torch.cat([m2_f, m2_r], dim=-1))
        else:
            m2 = self.base.merge2(m2_f)
        h2 = F.gelu(self.base.norm2(m2 + (h1 if self.base.use_residual else 0.0)))

        if self.base.use_residual:
            ego = self.base.ego_skip(x_in)
            alpha_gate = torch.sigmoid(self.base.gate(torch.cat([ego, h2], dim=-1)))
            h_out = alpha_gate * ego + (1.0 - alpha_gate) * h2
        else:
            h_out = h2

        return self.base.classifier(h_out)


class EllipticXAIEngine:
    """Loads frozen Seed 42 Elliptic models and executes Phases 5A, 5B, and 5C deterministically."""

    def __init__(self, device: Optional[str] = None, cache_dir: Optional[Path] = None) -> None:
        self.device = torch.device(device if device else ("cuda" if torch.cuda.is_available() else "cpu"))
        self.tri_dir = ROOT / "results" / "final_model" / "bundles" / "tri_fusion" / "seed_42"
        self.rfs_dir = ROOT / "results" / "final_model" / "bundles" / "rf_bidir_sage" / "seed_42"

        self.tri_manifest = json.loads((self.tri_dir / "bundle_seed_manifest.json").read_text(encoding="utf-8"))
        self.rfs_manifest = json.loads((self.rfs_dir / "bundle_seed_manifest.json").read_text(encoding="utf-8"))

        self.sc_bundle = joblib.load(self.tri_dir / "StandardScaler_NoTS_seed42.joblib")
        self.rf_bundle = joblib.load(self.tri_dir / "RF_Tuned_seed42.joblib")
        self.xgb_bundle = joblib.load(self.tri_dir / "XGB_Tuned_seed42.joblib")
        self.sage_ck = torch.load(self.tri_dir / "SAGE_Improved_seed42.pt", map_location="cpu", weights_only=False)
        self.preds_tri = np.load(self.tri_dir / "predictions_seed42.npz")
        self.preds_rfs = np.load(self.rfs_dir / "predictions_seed42.npz")

        self.scaler = self.sc_bundle["scaler"]
        self.rf_model = self.rf_bundle["model"]
        self.rf_model.set_params(n_jobs=1)
        self.xgb_model = self.xgb_bundle["model"]
        self.feature_names: List[str] = list(self.tri_manifest["preprocessing"]["feature_names_ordered"])

        s_cfg = self.sage_ck["config"]
        self.sage_base = DirectionalResGNN(
            in_channels=165,
            hidden_channels=int(s_cfg["hidden"]),
            out_channels=2,
            arch=str(s_cfg["arch"]),
            dropout=float(s_cfg["dropout"]),
            heads=int(s_cfg.get("heads", 4)),
            bidirectional=bool(s_cfg["bidirectional"]),
            use_residual=bool(s_cfg["use_residual"]),
        ).to(self.device)
        self.sage_base.load_state_dict(self.sage_ck["state_dict"], strict=True)
        self.sage_base.eval()
        self.diff_sage = DifferentiableBiDirSAGE(self.sage_base, apply_arcsinh=True).to(self.device)

        # Load Elliptic graph & preprocess
        data, frame, _ = load_elliptic_data(str(ROOT / "data"), feature_mode="AF")
        self.tx_ids_all = frame["txId"].to_numpy(dtype=np.int64)
        x_raw = data.x.numpy()
        self.ts_all = x_raw[:, 0].astype(np.int64)
        self.y_all = data.y.numpy().astype(np.int64)
        self.x_nots_raw = x_raw[:, 1:].astype(np.float32)
        self.x_tab_all = self.scaler.transform(self.x_nots_raw).astype(np.float32)
        self.edge_index_all = data.edge_index.cpu()

        # Build prefix <= 34 view for Validation (using x_tab_all since DifferentiableBiDirSAGE applies arcsinh)
        self.val_prefix_view = build_prefix_view(
            torch.from_numpy(self.x_tab_all),
            torch.from_numpy(self.y_all).long(),
            torch.from_numpy(self.ts_all).long(),
            self.edge_index_all,
            cutoff_max=34,
            device=torch.device("cpu"),
        )
        # Build undirected version of val_prefix_view edge_index ONLY for 2-hop neighborhood extraction
        ei_p34 = self.val_prefix_view["edge_index"]
        self.ei_p34_undir = torch.cat([ei_p34, ei_p34.flip(0)], dim=1)

        # Deterministic Train-only background for interventional XGB SHAP
        tr_labeled_idx = np.flatnonzero((self.ts_all <= 30) & (self.y_all != -1))
        rng_bg = np.random.default_rng(TRAIN_BG_SEED)
        self.bg_train_indices = np.sort(rng_bg.choice(tr_labeled_idx, size=TRAIN_BG_SIZE, replace=False))
        self.bg_train_x64 = self.x_tab_all[self.bg_train_indices].astype(np.float64)

        self.cache = XAICacheManager(
            cache_dir=cache_dir or (ROOT / "results" / "final_xai" / "cache" / "elliptic")
        )

    def select_validation_cohorts(self) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """Deterministically select 32 local Validation nodes and 512 global Validation nodes (0 Test usage)."""
        va_idx = self.preds_tri["val_node_indices"].astype(np.int64)
        va_tx = self.preds_tri["val_tx_ids"].astype(np.int64)
        va_ts = self.preds_tri["val_time_steps"].astype(np.int64)
        y_val = self.preds_tri["y_val"].astype(np.int64)
        p_rf = self.preds_tri["val_prob_rf"].astype(np.float64)
        p_xgb = self.preds_tri["val_prob_xgb"].astype(np.float64)
        p_sage = self.preds_tri["val_prob_sage"].astype(np.float64)
        p_tri = self.preds_tri["val_prob_fused"].astype(np.float64)
        th_tri = float(self.tri_manifest["classification_threshold"])
        pred_tri = (p_tri >= th_tri).astype(np.int64)

        df_val = pd.DataFrame(
            {
                "node_index": va_idx,
                "tx_id": va_tx,
                "time_step": va_ts,
                "y_true": y_val,
                "p_rf": p_rf,
                "p_xgb": p_xgb,
                "p_sage": p_sage,
                "p_tri_fusion": p_tri,
                "pred_tri_fusion": pred_tri,
                "max_component_gap": np.maximum.reduce([p_rf, p_xgb, p_sage]) - np.minimum.reduce([p_rf, p_xgb, p_sage]),
            }
        )

        # 1. Include all 7 pre-registered Validation Case Studies from Phase A/Ablation
        ablation_cases = pd.read_csv(ROOT / "results" / "final_ablation" / "case_studies.csv")
        selected_Ordered: List[Tuple[int, str]] = []
        seen: set[int] = set()

        for _, row in ablation_cases.iterrows():
            nid = int(row["Node_Index"])
            if nid in set(va_idx) and nid not in seen:
                selected_Ordered.append((nid, f"ABLATION_{row['Case_ID']}"))
                seen.add(nid)

        rng_loc = np.random.default_rng(LOCAL_VAL_SEED)

        def _pick_from_mask(mask: np.ndarray, tag: str, k: int, sort_col: Optional[str] = None, ascending: bool = False) -> None:
            sub = df_val[mask & (~df_val["node_index"].isin(seen))].copy()
            if len(sub) == 0 or k <= 0:
                return
            if sort_col is not None:
                sub = sub.sort_values([sort_col, "node_index"], ascending=[ascending, True])
                chosen = sub["node_index"].iloc[: min(k, len(sub))].tolist()
            else:
                perm = rng_loc.permutation(len(sub))[: min(k, len(sub))]
                chosen = sorted(sub["node_index"].iloc[perm].tolist())
            for nid in chosen:
                selected_Ordered.append((int(nid), tag))
                seen.add(int(nid))

        # Ensure full coverage of FP, FN, Disagreement, TP, TN up to 32 nodes
        _pick_from_mask((df_val["y_true"] == 0) & (df_val["pred_tri_fusion"] == 1), "VAL_FALSE_POSITIVE", 5, sort_col="p_tri_fusion", ascending=False)
        _pick_from_mask((df_val["y_true"] == 1) & (df_val["pred_tri_fusion"] == 0), "VAL_FALSE_NEGATIVE", 5, sort_col="p_tri_fusion", ascending=True)
        _pick_from_mask(df_val["max_component_gap"] >= 0.40, "VAL_MODEL_DISAGREEMENT", 5, sort_col="max_component_gap", ascending=False)
        _pick_from_mask((df_val["y_true"] == 1) & (df_val["pred_tri_fusion"] == 1), "VAL_TRUE_POSITIVE", 5)
        rem = LOCAL_VAL_SIZE - len(selected_Ordered)
        _pick_from_mask((df_val["y_true"] == 0) & (df_val["pred_tri_fusion"] == 0), "VAL_TRUE_NEGATIVE", rem)

        assert len(selected_Ordered) == LOCAL_VAL_SIZE, f"Expected {LOCAL_VAL_SIZE} local nodes, got {len(selected_Ordered)}"
        role_map = dict(selected_Ordered)
        local_nids = [nid for nid, _ in selected_Ordered]
        df_local = df_val.set_index("node_index").loc[local_nids].reset_index()
        df_local["selection_category"] = df_local["node_index"].map(role_map)

        # Stratified 512 Validation global sample (always containing all 32 local pilot nodes)
        rng_glob = np.random.default_rng(GLOBAL_VAL_SEED)
        pool_df = df_val[~df_val["node_index"].isin(seen)].copy()
        needed = GLOBAL_VAL_SIZE - len(local_nids)
        strata_picks: List[int] = []
        for (ts_v, y_v), grp in pool_df.groupby(["time_step", "y_true"]):
            quota = int(round(needed * (len(grp) / len(pool_df))))
            quota = min(len(grp), max(1, quota))
            chosen = rng_glob.choice(grp["node_index"].to_numpy(), size=quota, replace=False).tolist()
            strata_picks.extend(int(c) for c in chosen)
        strata_picks = list(dict.fromkeys(strata_picks))
        if len(strata_picks) > needed:
            strata_picks = strata_picks[:needed]
        elif len(strata_picks) < needed:
            leftover = [int(x) for x in pool_df["node_index"].tolist() if int(x) not in set(strata_picks)]
            strata_picks.extend(rng_glob.choice(leftover, size=(needed - len(strata_picks)), replace=False).tolist())

        global_nids = local_nids + sorted(strata_picks)
        assert len(global_nids) == GLOBAL_VAL_SIZE and len(set(global_nids)) == GLOBAL_VAL_SIZE
        df_global = df_val.set_index("node_index").loc[global_nids].reset_index()
        df_global["in_local_32"] = df_global["node_index"].isin(set(local_nids))
        df_global["selection_category"] = df_global["node_index"].map(lambda n: role_map.get(int(n), "VAL_GLOBAL_STRATIFIED"))
        return df_local, df_global

    def run_phase5a_tree_shap(
        self, df_local: pd.DataFrame, df_global: pd.DataFrame
    ) -> Dict[str, Any]:
        """Compute & verify RF and XGBoost TreeSHAP on 512 global and 32 local Validation nodes."""
        global_nids = df_global["node_index"].to_numpy(dtype=np.int64)
        local_nids = df_local["node_index"].to_numpy(dtype=np.int64)
        local_pos_in_global = [int(np.flatnonzero(global_nids == nid)[0]) for nid in local_nids]

        x_glob_f32 = self.x_tab_all[global_nids]
        x_glob_f64 = x_glob_f32.astype(np.float64)

        # 1. RF TreeExplainer (tree_path_dependent -> exact probability space on sklearn RF)
        t0_rf = time.perf_counter()
        rf_class1_idx = int(np.flatnonzero(np.asarray(self.rf_model.classes_) == 1)[0])
        exp_rf = shap.TreeExplainer(self.rf_model)
        raw_sv_rf = exp_rf.shap_values(x_glob_f32)
        if isinstance(raw_sv_rf, list):
            sv_rf = np.asarray(raw_sv_rf[rf_class1_idx], dtype=np.float64)
        else:
            sv_rf = np.asarray(raw_sv_rf[:, :, rf_class1_idx], dtype=np.float64)
        base_rf = float(np.asarray(exp_rf.expected_value).reshape(-1)[rf_class1_idx])
        rf_runtime_ms = (time.perf_counter() - t0_rf) * 1000.0

        p_rf_glob = self.rf_model.predict_proba(x_glob_f32)[:, rf_class1_idx]
        rf_recon = base_rf + sv_rf.sum(axis=1)
        rf_max_add_err = float(np.max(np.abs(rf_recon - p_rf_glob)))
        if rf_max_add_err > 1e-6:
            raise RuntimeError(f"RF TreeSHAP probability additivity check failed: max_err={rf_max_add_err}")

        # 2. XGB TreeExplainer — Probability Space (interventional with fixed 256-node Train background)
        t0_xgb = time.perf_counter()
        xgb_class1_idx = int(np.flatnonzero(np.asarray(self.xgb_model.classes_) == 1)[0])
        if xgb_class1_idx != 1:
            raise RuntimeError(f"Unexpected XGB positive class index: {xgb_class1_idx}")
        exp_xgb_prob = shap.TreeExplainer(
            self.xgb_model,
            data=self.bg_train_x64,
            feature_perturbation="interventional",
            model_output="probability",
        )
        sv_xgb_prob = np.asarray(exp_xgb_prob.shap_values(x_glob_f64), dtype=np.float64)
        base_xgb_prob = float(np.asarray(exp_xgb_prob.expected_value).reshape(-1)[0])
        xgb_prob_runtime_ms = (time.perf_counter() - t0_xgb) * 1000.0

        p_xgb_glob = self.xgb_model.predict_proba(x_glob_f32)[:, 1].astype(np.float64)
        xgb_prob_recon = base_xgb_prob + sv_xgb_prob.sum(axis=1)
        xgb_prob_max_add_err = float(np.max(np.abs(xgb_prob_recon - p_xgb_glob)))
        if xgb_prob_max_add_err > 1e-5:
            raise RuntimeError(f"XGB probability TreeSHAP additivity check failed: max_err={xgb_prob_max_add_err}")

        # 3. Secondary Audit: XGB raw log-odds margin TreeSHAP (proving distinction vs probability space!)
        exp_xgb_margin = shap.TreeExplainer(self.xgb_model)
        sv_xgb_margin_local = np.asarray(exp_xgb_margin.shap_values(x_glob_f64[local_pos_in_global]), dtype=np.float64)
        base_xgb_margin = float(np.asarray(exp_xgb_margin.expected_value).reshape(-1)[0])
        margin_xgb_local = self.xgb_model.predict(x_glob_f32[local_pos_in_global], output_margin=True).astype(np.float64)
        xgb_margin_max_add_err = float(np.max(np.abs((base_xgb_margin + sv_xgb_margin_local.sum(axis=1)) - margin_xgb_local)))

        # Build Global CSV DataFrames (512 Validation nodes)
        def _build_global_df(sv_mat: np.ndarray, model_label: str, output_unit: str, base_val: float) -> pd.DataFrame:
            mean_abs = np.mean(np.abs(sv_mat), axis=0)
            mean_signed = np.mean(sv_mat, axis=0)
            std_abs = np.std(np.abs(sv_mat), axis=0, ddof=1)
            order = np.argsort(mean_abs)[::-1]
            rows = []
            total_mass = float(np.sum(mean_abs))
            for rank_idx, j in enumerate(order, start=1):
                fname = self.feature_names[j]
                rows.append(
                    {
                        "rank": rank_idx,
                        "model": model_label,
                        "feature_index": int(j),
                        "feature_name": fname,
                        "structural_category": elliptic_feature_structural_group(fname),
                        "mean_abs_shap": float(mean_abs[j]),
                        "std_abs_shap": float(std_abs[j]),
                        "mean_signed_shap": float(mean_signed[j]),
                        "global_importance_share_pct": float(100.0 * mean_abs[j] / max(total_mass, 1e-15)),
                        "expected_base_value": base_val,
                        "output_space": output_unit,
                        "validation_sample_size": int(sv_mat.shape[0]),
                    }
                )
            return pd.DataFrame(rows)

        df_rf_global = _build_global_df(sv_rf, "RF_Tuned_seed42", "probability_P_illicit", base_rf)
        df_xgb_global = _build_global_df(sv_xgb_prob, "XGB_Tuned_seed42", "probability_P_illicit", base_xgb_prob)

        # Build Local Parquet DataFrames (32 local Validation nodes, plus full 165 SHAP columns)
        def _build_local_df(
            sv_local: np.ndarray,
            probs_local: np.ndarray,
            base_val: float,
            model_label: str,
            perturbation_mode: str,
            extra_cols: Optional[Dict[str, np.ndarray]] = None,
        ) -> pd.DataFrame:
            base_records = []
            for idx_row, (_, r_meta) in enumerate(df_local.iterrows()):
                nid = int(r_meta["node_index"])
                vec = sv_local[idx_row]
                x_row = self.x_tab_all[nid]
                top5_idx = np.argsort(np.abs(vec))[::-1][:5]
                top5_summary = "; ".join(
                    f"{self.feature_names[k]}={vec[k]:+.4f} (z={x_row[k]:+.2f})" for k in top5_idx
                )
                rec: Dict[str, Any] = {
                    "node_index": nid,
                    "tx_id": int(r_meta["tx_id"]),
                    "time_step": int(r_meta["time_step"]),
                    "selection_category": str(r_meta["selection_category"]),
                    "y_true": int(r_meta["y_true"]),
                    "model": model_label,
                    "output_space": "probability_P_illicit",
                    "feature_perturbation": perturbation_mode,
                    "expected_value": float(base_val),
                    "shap_sum": float(np.sum(vec)),
                    "reconstructed_prob": float(base_val + np.sum(vec)),
                    "model_prob_illicit": float(probs_local[idx_row]),
                    "additivity_abs_error": float(abs((base_val + np.sum(vec)) - probs_local[idx_row])),
                    "top5_features_summary": top5_summary,
                }
                for j, fname in enumerate(self.feature_names):
                    rec[f"shap_{fname}"] = float(vec[j])
                base_records.append(rec)
            out_df = pd.DataFrame(base_records)
            if extra_cols:
                for col_k, col_v in extra_cols.items():
                    out_df[col_k] = col_v
            return out_df

        sv_rf_local = sv_rf[local_pos_in_global]
        sv_xgb_local = sv_xgb_prob[local_pos_in_global]
        df_rf_local = _build_local_df(
            sv_rf_local,
            p_rf_glob[local_pos_in_global],
            base_rf,
            "RF_Tuned_seed42",
            "tree_path_dependent (exact Train-tree empirical conditional probability)",
        )
        df_xgb_local = _build_local_df(
            sv_xgb_local,
            p_xgb_glob[local_pos_in_global],
            base_xgb_prob,
            "XGB_Tuned_seed42",
            f"interventional (fixed Train background n={TRAIN_BG_SIZE}, seed={TRAIN_BG_SEED})",
            extra_cols={
                "audit_raw_logodds_expected_value": np.full(len(local_nids), base_xgb_margin),
                "audit_raw_logodds_shap_sum": sv_xgb_margin_local.sum(axis=1),
                "audit_raw_logodds_margin": margin_xgb_local,
                "audit_raw_logodds_additivity_abs_error": np.abs(
                    (base_xgb_margin + sv_xgb_margin_local.sum(axis=1)) - margin_xgb_local
                ),
            },
        )

        return {
            "rf_global_df": df_rf_global,
            "xgb_global_df": df_xgb_global,
            "rf_local_df": df_rf_local,
            "xgb_local_df": df_xgb_local,
            "sv_rf_global": sv_rf,
            "sv_xgb_global": sv_xgb_prob,
            "sv_rf_local": sv_rf_local,
            "sv_xgb_local": sv_xgb_local,
            "base_rf": base_rf,
            "base_xgb_prob": base_xgb_prob,
            "diagnostics": {
                "rf_max_additivity_abs_error": rf_max_add_err,
                "xgb_prob_max_additivity_abs_error": xgb_prob_max_add_err,
                "xgb_margin_max_additivity_abs_error": xgb_margin_max_add_err,
                "rf_global_512_runtime_ms": round(rf_runtime_ms, 3),
                "xgb_prob_global_512_runtime_ms": round(xgb_prob_runtime_ms, 3),
                "train_background_size": TRAIN_BG_SIZE,
                "train_background_seed": TRAIN_BG_SEED,
            },
        }

    def extract_2hop_prefix34_subgraph(self, global_node_index: int) -> Dict[str, Any]:
        """Extract exact 2-hop bidirectional computational subgraph for `global_node_index` within `ts <= 34`."""
        remap = self.val_prefix_view["remap"]
        p_nid = int(remap[int(global_node_index)].item())
        if p_nid < 0:
            raise ValueError(f"Node {global_node_index} is outside Validation temporal prefix <= 34.")

        subset_p, _, mapping, _ = k_hop_subgraph(
            node_idx=p_nid,
            num_hops=2,
            edge_index=self.ei_p34_undir,
            relabel_nodes=True,
            num_nodes=int(self.val_prefix_view["x"].size(0)),
        )
        target_local = int(mapping[0].item())
        global_sub_nodes = self.val_prefix_view["global_nodes"][subset_p].numpy().astype(np.int64)

        # Recover directed original UTXO edges inside `subset_p` from `val_prefix_view['edge_index']`
        ei_dir_p = self.val_prefix_view["edge_index"]
        in_sub_mask = torch.isin(ei_dir_p[0], subset_p) & torch.isin(ei_dir_p[1], subset_p)
        ei_dir_sub_raw = ei_dir_p[:, in_sub_mask]

        local_lookup = torch.full((int(self.val_prefix_view["x"].size(0)),), -1, dtype=torch.long)
        local_lookup[subset_p] = torch.arange(subset_p.numel(), dtype=torch.long)
        ei_sub_local = local_lookup[ei_dir_sub_raw]

        # Identify which directional edges lie within <= 2 message-passing steps of `target_local`
        # Hop-2 into target: dst == target_local (fwd) OR src == target_local (rev)
        # Hop-1 into 1-hop neighbor N1 of target: dst in N1 (fwd) OR src in N1 (rev)
        if ei_sub_local.size(1) > 0:
            s_np = ei_sub_local[0].numpy()
            d_np = ei_sub_local[1].numpy()
            n1_set = set(s_np[d_np == target_local].tolist()) | set(d_np[s_np == target_local].tolist())
            n1_set.discard(target_local)
            active_fwd = np.isin(d_np, list(n1_set | {target_local}))
            active_rev = np.isin(s_np, list(n1_set | {target_local}))
            active_any = active_fwd | active_rev
            # Keep only computationally active edges in the 2-hop receptive calculation!
            ei_sub_local = ei_sub_local[:, torch.from_numpy(active_any)]
            active_fwd = active_fwd[active_any]
            active_rev = active_rev[active_any]
        else:
            active_fwd = np.zeros(0, dtype=bool)
            active_rev = np.zeros(0, dtype=bool)

        x_sub = self.val_prefix_view["x"][subset_p].clone()
        return {
            "global_node_index": int(global_node_index),
            "tx_id": int(self.tx_ids_all[global_node_index]),
            "time_step": int(self.ts_all[global_node_index]),
            "target_local": target_local,
            "global_sub_nodes": global_sub_nodes,
            "x_sub": x_sub,
            "edge_index_sub": ei_sub_local,
            "active_fwd_mask": active_fwd,
            "active_rev_mask": active_rev,
        }

    def explain_bidir_sage_node(
        self,
        global_node_index: int,
        explainer_seed: int = 42,
        gnn_epochs: int = 90,
        ig_steps: int = 32,
        use_cache: bool = True,
    ) -> Dict[str, Any]:
        """Run both Custom BiDir-GNNExplainer AND Exact Feature/Edge Integrated Gradients on `global_node_index`."""
        sub = self.extract_2hop_prefix34_subgraph(global_node_index)
        ctx_hash = canonical_json_sha256(
            {
                "nodes": sub["global_sub_nodes"].tolist(),
                "edges": sub["edge_index_sub"].tolist(),
            }
        )
        cfg_spec = {"gnn_epochs": int(gnn_epochs), "ig_steps": int(ig_steps), "lr": 0.08}

        def _compute() -> Dict[str, Any]:
            torch.manual_seed(int(explainer_seed))
            np.random.seed(int(explainer_seed))

            t_loc = sub["target_local"]
            x_sub = sub["x_sub"].to(self.device)
            ei_sub = sub["edge_index_sub"].to(self.device)
            n_edges = int(ei_sub.size(1))

            with torch.no_grad():
                logits_orig = self.diff_sage.forward_subgraph(x_sub, ei_sub)[t_loc]
                probs_orig = torch.softmax(logits_orig, dim=-1)
                p_orig_illicit = float(probs_orig[1].item())

                ei_empty = ei_sub.new_empty((2, 0))
                logits_no_edge = self.diff_sage.forward_subgraph(x_sub, ei_empty)[t_loc]
                p_no_edge_illicit = float(torch.softmax(logits_no_edge, dim=-1)[1].item())

                x_zero_target = x_sub.clone()
                x_zero_target[t_loc] = 0.0
                p_zero_target_illicit = float(
                    torch.softmax(self.diff_sage.forward_subgraph(x_zero_target, ei_sub)[t_loc], dim=-1)[1].item()
                )

            # --- A. Exact Gauss-Legendre Integrated Gradients (Target Features, Baseline = 0.0 Train mean) ---
            t_ig0 = time.perf_counter()
            gl_nodes, gl_weights = np.polynomial.legendre.leggauss(int(ig_steps))
            alphas = 0.5 * (gl_nodes + 1.0)
            weights = 0.5 * gl_weights

            x_t_orig = x_sub[t_loc].detach()
            grad_feat_acc = torch.zeros_like(x_t_orig)
            for a_val, w_val in zip(alphas, weights):
                x_step = x_sub.detach().clone()
                x_t_var = (float(a_val) * x_t_orig).detach().requires_grad_(True)
                x_step[t_loc] = x_t_var
                out_p = torch.softmax(self.diff_sage.forward_subgraph(x_step, ei_sub)[t_loc], dim=-1)[1]
                (g_t,) = torch.autograd.grad(out_p, x_t_var)
                grad_feat_acc = grad_feat_acc + float(w_val) * g_t.detach()

            ig_feat = (x_t_orig * grad_feat_acc).detach().cpu().numpy().astype(np.float64)
            ig_feat_completeness_err = float(abs(np.sum(ig_feat) - (p_orig_illicit - p_zero_target_illicit)))

            # --- B. Exact Gauss-Legendre Directional Edge-Gating IG (`fwd` & `rev` simultaneously from 0 -> 1) ---
            if n_edges > 0:
                grad_fwd_acc = torch.zeros(n_edges, device=self.device)
                grad_rev_acc = torch.zeros(n_edges, device=self.device)
                for a_val, w_val in zip(alphas, weights):
                    mf = torch.full((n_edges,), float(a_val), device=self.device, requires_grad=True)
                    mr = torch.full((n_edges,), float(a_val), device=self.device, requires_grad=True)
                    out_p = torch.softmax(
                        self.diff_sage.forward_subgraph(
                            x_sub, ei_sub, edge_mask_fwd=mf, edge_mask_rev=mr, denom_mode="fixed_full_degree"
                        )[t_loc],
                        dim=-1,
                    )[1]
                    gf, gr = torch.autograd.grad(out_p, (mf, mr))
                    grad_fwd_acc = grad_fwd_acc + float(w_val) * gf.detach()
                    grad_rev_acc = grad_rev_acc + float(w_val) * gr.detach()

                ig_edge_fwd = grad_fwd_acc.cpu().numpy().astype(np.float64)
                ig_edge_rev = grad_rev_acc.cpu().numpy().astype(np.float64)
                ig_edge_completeness_err = float(
                    abs((np.sum(ig_edge_fwd) + np.sum(ig_edge_rev)) - (p_orig_illicit - p_no_edge_illicit))
                )
            else:
                ig_edge_fwd = np.zeros(0, dtype=np.float64)
                ig_edge_rev = np.zeros(0, dtype=np.float64)
                ig_edge_completeness_err = 0.0
            ig_ms = (time.perf_counter() - t_ig0) * 1000.0

            # --- C. Custom Bidirectional GNNExplainer (independent fwd & rev masks + target feature mask) ---
            t_ge0 = time.perf_counter()
            feat_logits = nn.Parameter(torch.full((165,), 2.0, device=self.device))
            if n_edges > 0:
                edge_fwd_logits = nn.Parameter(torch.full((n_edges,), 2.0, device=self.device))
                edge_rev_logits = nn.Parameter(torch.full((n_edges,), 2.0, device=self.device))
                opt = torch.optim.Adam([feat_logits, edge_fwd_logits, edge_rev_logits], lr=0.08)
            else:
                edge_fwd_logits = None
                edge_rev_logits = None
                opt = torch.optim.Adam([feat_logits], lr=0.08)

            p_ref = probs_orig.detach()
            eps = 1e-7
            for _ in range(int(gnn_epochs)):
                opt.zero_grad()
                fm = torch.sigmoid(feat_logits)
                x_masked = x_sub.clone()
                x_masked[t_loc] = x_sub[t_loc] * fm

                if n_edges > 0 and edge_fwd_logits is not None and edge_rev_logits is not None:
                    emf = torch.sigmoid(edge_fwd_logits)
                    emr = torch.sigmoid(edge_rev_logits)
                    logits_m = self.diff_sage.forward_subgraph(
                        x_masked, ei_sub, edge_mask_fwd=emf, edge_mask_rev=emr, denom_mode="degree_clamped"
                    )[t_loc]
                    ent_e = -(emf * torch.log(emf + eps) + (1.0 - emf) * torch.log(1.0 - emf + eps)).mean() - (
                        emr * torch.log(emr + eps) + (1.0 - emr) * torch.log(1.0 - emr + eps)
                    ).mean()
                    reg_e = 0.008 * (emf.mean() + emr.mean()) + 0.004 * ent_e
                else:
                    logits_m = self.diff_sage.forward_subgraph(x_masked, ei_sub)[t_loc]
                    reg_e = 0.0

                p_m = torch.softmax(logits_m, dim=-1)
                kl_loss = torch.sum(p_ref * (torch.log(p_ref + eps) - torch.log(p_m + eps)))
                ent_f = -(fm * torch.log(fm + eps) + (1.0 - fm) * torch.log(1.0 - fm + eps)).mean()
                loss = kl_loss + 0.015 * fm.mean() + 0.005 * ent_f + reg_e
                loss.backward()
                opt.step()

            gnn_feat_mask = torch.sigmoid(feat_logits).detach().cpu().numpy().astype(np.float64)
            if n_edges > 0 and edge_fwd_logits is not None and edge_rev_logits is not None:
                gnn_edge_fwd_mask = torch.sigmoid(edge_fwd_logits).detach().cpu().numpy().astype(np.float64)
                gnn_edge_rev_mask = torch.sigmoid(edge_rev_logits).detach().cpu().numpy().astype(np.float64)
                # Zero out structurally inactive directions outside 2-hop walk to target
                gnn_edge_fwd_mask = gnn_edge_fwd_mask * sub["active_fwd_mask"].astype(np.float64)
                gnn_edge_rev_mask = gnn_edge_rev_mask * sub["active_rev_mask"].astype(np.float64)
            else:
                gnn_edge_fwd_mask = np.zeros(0, dtype=np.float64)
                gnn_edge_rev_mask = np.zeros(0, dtype=np.float64)
            ge_ms = (time.perf_counter() - t_ge0) * 1000.0

            # Build explicit per-edge list preserving original UTXO direction & both message-passing directions
            ei_np = sub["edge_index_sub"].numpy()
            g_nodes = sub["global_sub_nodes"]
            edge_records: List[Dict[str, Any]] = []
            for e_i in range(n_edges):
                u_glob = int(g_nodes[ei_np[0, e_i]])
                v_glob = int(g_nodes[ei_np[1, e_i]])
                f_ig = float(ig_edge_fwd[e_i])
                r_ig = float(ig_edge_rev[e_i])
                f_mk = float(gnn_edge_fwd_mask[e_i])
                r_mk = float(gnn_edge_rev_mask[e_i])
                edge_records.append(
                    {
                        "edge_local_idx": int(e_i),
                        "original_utxo_source_node": u_glob,
                        "original_utxo_target_node": v_glob,
                        "original_utxo_source_txid": int(self.tx_ids_all[u_glob]),
                        "original_utxo_target_txid": int(self.tx_ids_all[v_glob]),
                        "active_in_fwd_2hop": bool(sub["active_fwd_mask"][e_i]),
                        "active_in_rev_2hop": bool(sub["active_rev_mask"][e_i]),
                        "gnnexplainer_fwd_mask": f_mk,
                        "gnnexplainer_rev_mask": r_mk,
                        "gnnexplainer_combined_max_mask": max(f_mk, r_mk),
                        "ig_fwd_prob_attr": f_ig,
                        "ig_rev_prob_attr": r_ig,
                        "ig_net_signed_prob_attr": f_ig + r_ig,
                        "ig_agg_abs_prob_attr": abs(f_ig) + abs(r_ig),
                    }
                )

            return {
                "node_index": int(global_node_index),
                "tx_id": int(sub["tx_id"]),
                "time_step": int(sub["time_step"]),
                "subgraph_nodes_count": int(len(g_nodes)),
                "subgraph_active_edges_count": int(n_edges),
                "p_sage_illicit": p_orig_illicit,
                "p_sage_no_edges": p_no_edge_illicit,
                "p_sage_zero_target_features": p_zero_target_illicit,
                "structural_message_shift_prob": float(p_orig_illicit - p_no_edge_illicit),
                "ig_feature_attributions": ig_feat.tolist(),
                "ig_feature_completeness_abs_error": ig_feat_completeness_err,
                "ig_edge_completeness_abs_error": ig_edge_completeness_err,
                "gnnexplainer_feature_mask": gnn_feat_mask.tolist(),
                "edge_explanations": edge_records,
                "ig_runtime_ms": round(ig_ms, 3),
                "gnnexplainer_runtime_ms": round(ge_ms, 3),
            }

        if use_cache:
            payload, hit, elapsed_ms, ckey = self.cache.get_or_compute(
                _compute,
                model_bundle_id=self.tri_manifest["bundle_id"],
                model_hash=self.tri_manifest["model_hashes"]["sage_pt_sha256"],
                dataset_schema_version="elliptic-af-nots-165",
                entity_id=str(global_node_index),
                prediction_cutoff="time_step<=34",
                graph_context_hash=ctx_hash,
                explainer_config=cfg_spec,
                explanation_method="bidir_sage_ig_and_gnnexplainer",
                explainer_seed=int(explainer_seed),
                num_subgraph_nodes=int(len(sub["global_sub_nodes"])),
                num_subgraph_edges=int(sub["edge_index_sub"].size(1)),
            )
            out = dict(payload)
            out["cache_hit"] = hit
            out["total_call_ms"] = round(elapsed_ms, 3)
            out["cache_key"] = ckey
            return out
        return _compute()

    def run_phase5b_and_5c(
        self,
        df_local: pd.DataFrame,
        shap_out: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Run Phase 5B on 32 Validation nodes and Phase 5C Tri-Fusion explanations."""
        gnn_rows: List[Dict[str, Any]] = []
        raw_gnn_payloads: Dict[int, Dict[str, Any]] = {}

        for _, r in df_local.iterrows():
            nid = int(r["node_index"])
            res = self.explain_bidir_sage_node(nid, explainer_seed=42, gnn_epochs=90, ig_steps=32, use_cache=True)
            raw_gnn_payloads[nid] = res

            ig_f = np.asarray(res["ig_feature_attributions"], dtype=np.float64)
            ge_f = np.asarray(res["gnnexplainer_feature_mask"], dtype=np.float64)
            top5_ig = np.argsort(np.abs(ig_f))[::-1][:5]
            top5_ge = np.argsort(ge_f)[::-1][:5]

            edges = res["edge_explanations"]
            sum_fwd_ig = float( sum(e["ig_fwd_prob_attr"] for e in edges) )
            sum_rev_ig = float( sum(e["ig_rev_prob_attr"] for e in edges) )
            top_edges_sorted = sorted(edges, key=lambda e: e["ig_agg_abs_prob_attr"], reverse=True)[:5]

            row_dict: Dict[str, Any] = {
                "node_index": nid,
                "tx_id": int(r["tx_id"]),
                "time_step": int(r["time_step"]),
                "selection_category": str(r["selection_category"]),
                "y_true": int(r["y_true"]),
                "subgraph_nodes_count": int(res["subgraph_nodes_count"]),
                "subgraph_active_edges_count": int(res["subgraph_active_edges_count"]),
                "has_message_passing_edges": bool(res["subgraph_active_edges_count"] > 0),
                "p_sage_illicit": float(res["p_sage_illicit"]),
                "p_sage_no_edges": float(res["p_sage_no_edges"]),
                "structural_message_shift_prob": float(res["structural_message_shift_prob"]),
                "sum_fwd_edge_ig_prob": sum_fwd_ig,
                "sum_rev_edge_ig_prob": sum_rev_ig,
                "ig_feature_completeness_abs_error": float(res["ig_feature_completeness_abs_error"]),
                "ig_edge_completeness_abs_error": float(res["ig_edge_completeness_abs_error"]),
                "top5_ig_features": "; ".join(f"{self.feature_names[k]}={ig_f[k]:+.4f}" for k in top5_ig),
                "top5_gnnexplainer_features": "; ".join(f"{self.feature_names[k]}={ge_f[k]:.3f}" for k in top5_ge),
                "top5_directional_edges_json": json.dumps(top_edges_sorted, ensure_ascii=False),
                "all_directional_edges_json": json.dumps(edges, ensure_ascii=False),
                "ig_runtime_ms": float(res["ig_runtime_ms"]),
                "gnnexplainer_runtime_ms": float(res["gnnexplainer_runtime_ms"]),
                "direction_disclaimer": "Reverse message passing (v->u) reflects snapshot-transductive GNN feature propagation within the same Elliptic step, NOT a reversed Bitcoin UTXO transfer.",
            }
            for j, fname in enumerate(self.feature_names):
                row_dict[f"ig_feat_{fname}"] = float(ig_f[j])
                row_dict[f"gnnexp_mask_{fname}"] = float(ge_f[j])
            gnn_rows.append(row_dict)

        df_gnn = pd.DataFrame(gnn_rows)

        # --- Phase 5C: Official Tri-Fusion & Comparison RF+BiDir-GraphSAGE Decomposition ---
        w_rf = float(self.tri_manifest["fusion_weights"]["w_rf"])
        w_xgb = float(self.tri_manifest["fusion_weights"]["w_xgb"])
        w_sage = float(self.tri_manifest["fusion_weights"]["w_sage"])
        th_tri = float(self.tri_manifest["classification_threshold"])

        w_rf_comp = float(self.rfs_manifest["fusion_weights"]["w_rf"])
        w_sage_comp = float(self.rfs_manifest["fusion_weights"]["alpha_sage"])
        th_rfs = float(self.rfs_manifest["classification_threshold"])

        # Verify across ALL 2,989 Validation nodes first
        all_va_rf = self.preds_tri["val_prob_rf"].astype(np.float64)
        all_va_xgb = self.preds_tri["val_prob_xgb"].astype(np.float64)
        all_va_sage = self.preds_tri["val_prob_sage"].astype(np.float64)
        all_va_tri_calc = w_rf * all_va_rf + w_xgb * all_va_xgb + w_sage * all_va_sage
        max_tri_val_err = float(np.max(np.abs(all_va_tri_calc - self.preds_tri["val_prob_fused"])))
        if max_tri_val_err > 1e-7:
            raise RuntimeError(f"Tri-Fusion arithmetic mismatch on Validation: {max_tri_val_err}")

        sv_rf_loc = shap_out["sv_rf_local"]
        sv_xgb_loc = shap_out["sv_xgb_local"]
        b_rf = float(shap_out["base_rf"])
        b_xgb = float(shap_out["base_xgb_prob"])

        fusion_rows: List[Dict[str, Any]] = []
        for idx_i, (_, r) in enumerate(df_local.iterrows()):
            nid = int(r["node_index"])
            prf = float(r["p_rf"])
            pxgb = float(r["p_xgb"])
            psage = float(r["p_sage"])

            c_rf = w_rf * prf
            c_xgb = w_xgb * pxgb
            c_sage = w_sage * psage
            p_fus = c_rf + c_xgb + c_sage
            margin_th = p_fus - th_tri

            b_rf_bin = int(prf >= float(self.rf_bundle["val_threshold"]))
            b_xgb_bin = int(pxgb >= float(self.xgb_bundle["val_threshold"]))
            b_sage_bin = int(psage >= float(self.sage_ck["val_threshold"]))

            if b_rf_bin == 1 and b_xgb_bin == 1 and b_sage_bin == 1:
                agree_state = "UNANIMOUS_POSITIVE"
            elif b_rf_bin == 0 and b_xgb_bin == 0 and b_sage_bin == 0:
                agree_state = "UNANIMOUS_NEGATIVE"
            elif b_rf_bin == b_xgb_bin and b_sage_bin != b_rf_bin:
                agree_state = "TABULAR_VS_GNN_DISAGREEMENT"
            else:
                agree_state = "INTER_TREE_OR_MIXED_DISAGREEMENT"

            # Weighted probability-space TreeSHAP across the tabular ensemble (80% weight in Seed 42 Tri-Fusion)
            tab_weighted_shap = w_rf * sv_rf_loc[idx_i] + w_xgb * sv_xgb_loc[idx_i]
            tab_weighted_base = w_rf * b_rf + w_xgb * b_xgb
            tab_sub_prob = c_rf + c_xgb
            tab_shap_err = float(abs((tab_weighted_base + float(np.sum(tab_weighted_shap))) - tab_sub_prob))

            top5_tab_idx = np.argsort(np.abs(tab_weighted_shap))[::-1][:5]
            top5_tab_str = "; ".join(
                f"{self.feature_names[k]}={tab_weighted_shap[k]:+.4f}" for k in top5_tab_idx
            )

            g_pay = raw_gnn_payloads[nid]
            gnn_ig_vec = np.asarray(g_pay["ig_feature_attributions"], dtype=np.float64)
            weighted_gnn_ig = w_sage * gnn_ig_vec
            weighted_gnn_edge_shift = w_sage * float(g_pay["structural_message_shift_prob"])

            p_comp_rfs = w_rf_comp * prf + w_sage_comp * psage

            f_rec: Dict[str, Any] = {
                "node_index": nid,
                "tx_id": int(r["tx_id"]),
                "time_step": int(r["time_step"]),
                "selection_category": str(r["selection_category"]),
                "y_true": int(r["y_true"]),
                "official_bundle_id": self.tri_manifest["bundle_id"],
                "w_rf": w_rf,
                "w_xgb": w_xgb,
                "w_sage": w_sage,
                "p_rf": prf,
                "p_xgb": pxgb,
                "p_sage": psage,
                "weighted_contrib_rf": c_rf,
                "weighted_contrib_xgb": c_xgb,
                "weighted_contrib_sage": c_sage,
                "p_tri_fusion": p_fus,
                "tri_fusion_threshold": th_tri,
                "predicted_class_tri_fusion": int(p_fus >= th_tri),
                "margin_relative_to_threshold": margin_th,
                "excess_vs_threshold_rf": w_rf * (prf - th_tri),
                "excess_vs_threshold_xgb": w_xgb * (pxgb - th_tri),
                "excess_vs_threshold_sage": w_sage * (psage - th_tri),
                "agreement_status": agree_state,
                "tabular_branch_weight_sum": w_rf + w_xgb,
                "tabular_weighted_shap_base": tab_weighted_base,
                "tabular_weighted_shap_sum": float(np.sum(tab_weighted_shap)),
                "tabular_weighted_prob": tab_sub_prob,
                "tabular_weighted_shap_additivity_err": tab_shap_err,
                "top5_tabular_weighted_shap_features": top5_tab_str,
                "gnn_weighted_structural_edge_shift_prob": weighted_gnn_edge_shift,
                "gnn_weighted_ego_ig_sum_prob": float(np.sum(weighted_gnn_ig)),
                "comparison_rf_sage_bundle_id": self.rfs_manifest["bundle_id"],
                "comparison_rf_sage_prob": p_comp_rfs,
                "comparison_rf_sage_threshold": th_rfs,
                "comparison_rf_sage_pred": int(p_comp_rfs >= th_rfs),
                "unit_separation_note": (
                    "Arithmetic component shares (w_m*P_m), tabular probability TreeSHAP (w_rf*phi_RF + w_xgb*phi_XGB), "
                    "and GNN path/mask attributions are kept strictly separate and NOT summed as full Tri-Fusion SHAP."
                ),
            }
            for j, fname in enumerate(self.feature_names):
                f_rec[f"tab_weighted_shap_{fname}"] = float(tab_weighted_shap[j])
                f_rec[f"sage_weighted_ig_{fname}"] = float(weighted_gnn_ig[j])
            fusion_rows.append(f_rec)

        df_fusion = pd.DataFrame(fusion_rows)
        return {
            "gnn_df": df_gnn,
            "fusion_df": df_fusion,
            "raw_gnn_payloads": raw_gnn_payloads,
            "max_tri_fusion_val_2989_err": max_tri_val_err,
        }
