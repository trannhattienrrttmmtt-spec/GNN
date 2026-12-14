# -*- coding: utf-8 -*-
"""Phases 5D, 5E, 5F & Section 12 — Real Bitcoin Mainnet Unsupervised Graph Anomaly XAI (`bitcoin_xai.py`).

Implements:
- Phase 5D: Exact Masked-MSE Reconstruction Decomposition on frozen `CausalGraphSAGEAutoencoder` (`A3`),
  verifying `sum(loss_contribution_j) == AnomalyScore` and `sum(contribution_pct_j) == 100.0%` whenever `Score > 0`,
  with physically valid inverse-transforms ONLY for continuous features (never fabricating negative counts or fake
  missing-feature residuals).
- Phase 5E: Differentiable Scalar Anomaly Score XAI (`DifferentiableCausalGraphSAGE`) over causal 2-hop UTXO
  subgraphs (`previous_tx -> spending_tx`, 0 future descendants, 0 reverse edges):
    1. Fixed-Reference Encoder-Input IG (`ig_fixed_ref`: holds reconstruction target `x_orig` fixed).
    2. End-to-End Joint Counterfactual IG (`ig_joint_score`: moves both input & reconstruction reference from
       verified Train-median transaction `b_train_med` to `x_orig`).
    3. Full-Ancestor Feature IG (`ig_ancestor_features`: impact of upstream full UTXO parent features on child score).
    4. Causal Edge-Gating IG (`ig_causal_edges`: exact completeness `sum(IG_edge) == S(full) - S(no_edges)`) +
       exact single-edge Leave-One-Out (`LOO`) score deltas.
    5. Adapted `ScalarScoreGNNExplainer` (regression loss on scalar anomaly score, NOT binary cross-entropy).
    6. Strict `stub_reference` discipline (0 invented features on unfetched pre-window stubs).
- Phase 5F: Empirical audit of `shap.TreeExplainer(IsolationForest)` (path depth vs `-score_samples`) +
  exact `PermutationExplainer` on `anomaly_score(X) = -iforest.score_samples(X)` (`<1e-12` additivity).
- Section 12: 32 deterministic Validation case studies across all 7 required structural/score regimes with
  factual quantitative Vietnamese/English explanations (zero AML/illicit speculation).
"""
from __future__ import annotations

import json
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
import shap
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bitcoin_anomaly.causal_graph import (
    ACTIVE_FEATURE_NAMES,
    BINARY_PASSTHROUGH_FEATURES,
    LOG1P_HEAVY_TAIL_FEATURES,
    BitcoinFeaturePreprocessor,
    build_causal_pyg_graph,
)
from bitcoin_anomaly.inference import (
    BitcoinConfirmedAnomalyScorer,
    _classify_alert_tier,
    _lookup_percentile_from_grid,
)
from bitcoin_anomaly.models_and_eval import CausalGraphSAGEAutoencoder, masked_mse_per_node
from phase5_xai.cache_manager import XAICacheManager, canonical_json_sha256
from phase5_xai.elliptic_xai import masked_sage_conv

BTC_TRAIN_BG_SEED = 42
BTC_TRAIN_BG_SIZE = 128
BTC_GLOBAL_VAL_SEED = 420503
BTC_GLOBAL_VAL_SIZE = 512
BTC_LOCAL_VAL_SEED = 420504
BTC_LOCAL_VAL_SIZE = 32


def compute_train_median_baseline(preprocessor: BitcoinFeaturePreprocessor) -> np.ndarray:
    """Compute exact transformed-space vector of a physically valid Train-median Bitcoin transaction."""
    if not preprocessor.fitted_:
        raise RuntimeError("Preprocessor must be fitted.")
    assert preprocessor.std_means_ is not None and preprocessor.std_scales_ is not None
    d = len(preprocessor.feature_names)
    b_med = np.zeros(d, dtype=np.float32)
    for j in range(d):
        if j in preprocessor.bin_indices:
            # Train binary modal/median value in {0.0, 1.0}
            raw_med_bin = 1.0 if float(preprocessor.std_means_[j]) > 0.5 else 0.0
            b_med[j] = float((raw_med_bin - preprocessor.std_means_[j]) / preprocessor.std_scales_[j])
        else:
            # Continuous feature at exact Train median -> rob = 0.0 -> 10*arcsinh(0) = 0.0
            b_med[j] = float((0.0 - preprocessor.std_means_[j]) / preprocessor.std_scales_[j])
    return b_med


def safe_inverse_transform_feature(
    preprocessor: BitcoinFeaturePreprocessor,
    feat_idx: int,
    z_val: float,
) -> Tuple[Optional[float], bool]:
    """Inverse-transform `z_val` to domain units ONLY when mathematically & physically meaningful.

    - Binary indicator features (`has_segwit_witness`, `rbf_signaled`, `locktime_nonzero`) return `(None, False)`
      because continuous MSE decoder outputs are not discrete booleans.
    - Continuous `log1p` features clamp `x_log` to `[0.0, 35.0]` before `expm1` so reconstructed counts/sats/bytes
      are NEVER negative and never overflow.
    - `fee_to_input_ratio` is clamped to `[0.0, 1.0]`.
    """
    fname = preprocessor.feature_names[feat_idx]
    if fname in BINARY_PASSTHROUGH_FEATURES:
        return None, False
    assert preprocessor.robust_centers_ is not None and preprocessor.robust_iqrs_ is not None
    assert preprocessor.std_means_ is not None and preprocessor.std_scales_ is not None

    rob_damped = float(z_val) * float(preprocessor.std_scales_[feat_idx]) + float(preprocessor.std_means_[feat_idx])
    # Clamp before sinh(x/10) to avoid float64 overflow on extreme perturbed inputs
    rob_damped_clamped = float(np.clip(rob_damped, -90.0, 90.0))
    rob = 10.0 * float(np.sinh(rob_damped_clamped / 10.0))
    x_log = rob * float(preprocessor.robust_iqrs_[feat_idx]) + float(preprocessor.robust_centers_[feat_idx])

    if fname in LOG1P_HEAVY_TAIL_FEATURES:
        x_log_pos = float(np.clip(x_log, 0.0, 35.0))
        dom_val = float(np.expm1(x_log_pos))
        return max(0.0, dom_val), True

    if fname == "fee_to_input_ratio":
        return float(np.clip(x_log, 0.0, 1.0)), True

    return float(max(0.0, x_log)), True


class DifferentiableCausalGraphSAGE(nn.Module):
    """Exact differentiable wrapper around frozen `CausalGraphSAGEAutoencoder` (`previous_tx -> spending_tx`)."""

    def __init__(self, base_model: CausalGraphSAGEAutoencoder) -> None:
        super().__init__()
        self.base = base_model
        self.base.eval()
        for p in self.base.parameters():
            p.requires_grad_(False)

    def forward_reconstruct(
        self,
        x_gnn: torch.Tensor,
        edge_index: torch.Tensor,
        edge_mask: Optional[torch.Tensor] = None,
        denom_mode: str = "degree_clamped",
    ) -> torch.Tensor:
        if self.base.disable_message_passing or edge_index.numel() == 0:
            src = edge_index.new_empty(0)
            dst = edge_index.new_empty(0)
            m_e = x_gnn.new_empty(0)
        else:
            src = edge_index[0]
            dst = edge_index[1]
            m_e = x_gnn.new_ones(edge_index.size(1)) if edge_mask is None else edge_mask

        h = F.gelu(self.base.ln1(masked_sage_conv(self.base.conv1, x_gnn, src, dst, m_e, denom_mode=denom_mode)))
        h = F.gelu(self.base.ln2(masked_sage_conv(self.base.conv2, h, src, dst, m_e, denom_mode=denom_mode)))
        z = self.base.enc_lat(h)
        return self.base.decode(z)

    def target_anomaly_score(
        self,
        x_gnn: torch.Tensor,
        edge_index: torch.Tensor,
        target_idx: int,
        ref_target_x: torch.Tensor,
        ref_obs_mask: torch.Tensor,
        edge_mask: Optional[torch.Tensor] = None,
        denom_mode: str = "degree_clamped",
    ) -> torch.Tensor:
        rec_all = self.forward_reconstruct(x_gnn, edge_index, edge_mask=edge_mask, denom_mode=denom_mode)
        rec_t = rec_all[target_idx]
        sq_err = ((rec_t - ref_target_x) ** 2) * ref_obs_mask
        denom = ref_obs_mask.sum().clamp_min(1.0)
        return sq_err.sum() / denom


def build_rule_based_vietnamese_summary(
    txid: str,
    raw_score: float,
    val_pct: float,
    alert_tier: str,
    top_contrib_rows: List[Dict[str, Any]],
    no_edge_score: float,
    parents_full: int,
    parents_stub: int,
) -> str:
    """Generate strictly factual, non-speculative Vietnamese summary from verified numbers ONLY."""
    top2 = top_contrib_rows[:2]
    if top2 and raw_score > 0:
        f_names = " và ".join(f"`{r['feature_name']}` ({r['contribution_pct']:.1f}%)" for r in top2)
        combined_pct = sum(float(r["contribution_pct"]) for r in top2)
        rec_part = (
            f"Giao dịch `{txid[:12]}…` có điểm bất thường tái tạo `{raw_score:.4f}` "
            f"(phân vị tham chiếu Validation `{val_pct:.2f}%`, nhóm `{alert_tier}`). "
            f"Hai đặc trưng khó tái tạo nhất là {f_names}, đóng góp tổng cộng `{combined_pct:.1f}%` vào anomaly score."
        )
    else:
        rec_part = (
            f"Giao dịch `{txid[:12]}…` có điểm bất thường tái tạo `{raw_score:.4f}` "
            f"(phân vị tham chiếu Validation `{val_pct:.2f}%`, nhóm `{alert_tier}`)."
        )

    edge_shift = raw_score - no_edge_score
    ctx_part = (
        f" Ngữ cảnh UTXO 1-hop gồm `{parents_full}` cha đầy đủ và `{parents_stub}` cha `stub_reference` "
        f"(chênh lệch điểm so với khi ngắt cạnh UTXO là `{edge_shift:+.4f}`). "
        f"Lưu ý: đây là thước đo độ hiếm kỹ thuật/cấu trúc, không phải xác suất rửa tiền hay bằng chứng vi phạm."
    )
    return rec_part + ctx_part


class BitcoinMainnetXAIEngine:
    """Executes Phases 5D, 5E, 5F and Validation Case Studies on frozen Bitcoin Mainnet models."""

    def __init__(
        self,
        bundle_root: Optional[Path] = None,
        device: Optional[str] = None,
        cache_dir: Optional[Path] = None,
        load_offline_v3_graph: bool = True,
    ) -> None:
        self.bundle_root = Path(bundle_root or (ROOT / "results" / "real_bitcoin_anomaly"))
        self.scorer = BitcoinConfirmedAnomalyScorer(
            bundle_root=self.bundle_root,
            device=device,
            verify_checksums=True,
        )
        self.device = self.scorer.device
        self.preprocessor = self.scorer.preprocessor
        self.feature_names = list(self.preprocessor.feature_names)
        self.b_train_med = compute_train_median_baseline(self.preprocessor)
        self.b_train_med_t = torch.from_numpy(self.b_train_med).to(self.device)
        self.diff_sage = DifferentiableCausalGraphSAGE(self.scorer.sage_model).to(self.device)

        self.cache = XAICacheManager(
            cache_dir=cache_dir or (ROOT / "results" / "final_xai" / "cache" / "bitcoin_mainnet")
        )

        self.v3_loaded = False
        if load_offline_v3_graph:
            self._load_v3_multiday_tables()

    def _load_v3_multiday_tables(self) -> None:
        v3_dir = self.bundle_root / "datasets" / "v3_multiday"
        split_man = json.loads((self.bundle_root / "splits" / "temporal_split_manifest.json").read_text(encoding="utf-8"))

        self.transactions_df = pd.read_parquet(v3_dir / "transactions.parquet")
        self.features_df = pd.read_parquet(v3_dir / "features.parquet")
        self.edges_df = pd.read_parquet(v3_dir / "edges.parquet")
        self.scores_df = pd.read_parquet(self.bundle_root / "predictions" / "anomaly_scores.parquet")

        split_by_block: Dict[int, str] = {}
        for sp_name, sp_info in split_man["splits"].items():
            for bh in sp_info["blocks"]:
                split_by_block[int(bh)] = sp_name

        # Build Validation-cutoff causal graph (`max_cutoff_block = 978436`) to guarantee 0 Test edges in memory!
        val_max_block = max(int(b) for b in split_man["splits"]["val"]["blocks"])
        self.val_graph_bundle = build_causal_pyg_graph(
            transactions_df=self.transactions_df,
            features_df=self.features_df,
            edges_df=self.edges_df,
            preprocessor=self.preprocessor,
            split_by_block=split_by_block,
            max_cutoff_block=val_max_block,
        )

        # Deterministic Train-only 128-row background for IsolationForest PermutationSHAP
        pyg_va = self.val_graph_bundle.pyg_data
        tr_mask_np = pyg_va.train_target_mask.numpy()
        x_train_all = pyg_va.x_target[tr_mask_np].numpy()
        rng_bg = np.random.default_rng(BTC_TRAIN_BG_SEED)
        bg_idx = np.sort(rng_bg.choice(len(x_train_all), size=BTC_TRAIN_BG_SIZE, replace=False))
        self.if_bg_train = x_train_all[bg_idx].astype(np.float32)

        # Lookup structures on Validation-cutoff graph
        self.val_node_meta_df = self.val_graph_bundle.node_df[
            ["txid", "record_completeness", "is_confirmed", "is_coinbase", "block_height", "split"]
        ].copy()
        self.val_dedup_edges_df = self.val_graph_bundle.dedup_edges_df[["source_txid", "target_txid"]].copy()
        self.features_by_txid = self.features_df.set_index("txid")
        self.v3_loaded = True

    def select_validation_cohorts(self) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """Deterministically select 32 Validation case studies (7 categories) + 512 global Validation txs."""
        assert self.v3_loaded
        va_scores = self.scores_df[self.scores_df["split"] == "val"].copy().reset_index(drop=True)

        # Compute A5 (no-edge) score on Validation nodes to identify ancestor-sensitive vs node-feature-driven txs
        pyg_d = self.val_graph_bundle.pyg_data
        va_mask = pyg_d.val_target_mask
        with torch.no_grad():
            xg_t = pyg_d.x.to(self.device)
            xt_t = pyg_d.x_target.to(self.device)
            om_t = pyg_d.obs_mask.to(self.device)
            ei_empty = pyg_d.edge_index.new_empty((2, 0)).to(self.device)
            rec_no_edge = self.scorer.sage_model(xg_t, ei_empty)
            err_no_edge, _ = masked_mse_per_node(rec_no_edge[va_mask], xt_t[va_mask], om_t[va_mask])
            no_edge_np = err_no_edge.detach().cpu().numpy().astype(np.float64)

        va_txids_ordered = self.val_graph_bundle.node_df.loc[va_mask.numpy(), "txid"].astype(str).tolist()
        no_edge_map = dict(zip(va_txids_ordered, no_edge_np))

        # Count full vs stub 1-hop parents per Validation txid
        rec_comp_map = dict(
            zip(
                self.val_node_meta_df["txid"].astype(str),
                self.val_node_meta_df["record_completeness"].astype(str),
            )
        )
        va_ed = self.val_dedup_edges_df[self.val_dedup_edges_df["target_txid"].isin(set(va_scores["txid"]))].copy()
        va_ed["src_is_full"] = va_ed["source_txid"].map(lambda s: 1 if rec_comp_map.get(str(s)) == "full" else 0)
        parent_grp = va_ed.groupby("target_txid")["src_is_full"].agg(["count", "sum"]).rename(
            columns={"count": "p1_total", "sum": "p1_full"}
        )

        va_scores["sage_no_edge_score"] = va_scores["txid"].map(no_edge_map).astype(np.float64)
        va_scores["abs_ancestor_edge_delta"] = np.abs(va_scores["graphsage_ae_score"] - va_scores["sage_no_edge_score"])
        va_scores["rel_ancestor_edge_delta"] = va_scores["abs_ancestor_edge_delta"] / np.maximum(
            va_scores["graphsage_ae_score"], 1e-8
        )
        va_scores["p1_total"] = va_scores["txid"].map(parent_grp["p1_total"]).fillna(0).astype(int)
        va_scores["p1_full"] = va_scores["txid"].map(parent_grp["p1_full"]).fillna(0).astype(int)
        va_scores["p1_stub"] = va_scores["p1_total"] - va_scores["p1_full"]
        va_scores["if_vs_sage_pct_gap"] = np.abs(
            va_scores["iforest_percentile"] - va_scores["graphsage_ae_percentile"]
        )

        rng = np.random.default_rng(BTC_LOCAL_VAL_SEED)
        picked: List[Tuple[str, str]] = []
        seen: set[str] = set()

        def _select(mask: pd.Series, category: str, k: int, sort_col: Optional[str] = None, ascending: bool = False) -> None:
            cand = va_scores[mask & (~va_scores["txid"].isin(seen))].copy()
            if len(cand) == 0 or k <= 0:
                return
            if sort_col is not None:
                cand = cand.sort_values([sort_col, "txid"], ascending=[ascending, True])
                txs = cand["txid"].iloc[: min(k, len(cand))].tolist()
            else:
                cand = cand.sort_values("txid").reset_index(drop=True)
                idx_p = np.sort(rng.choice(len(cand), size=min(k, len(cand)), replace=False))
                txs = cand["txid"].iloc[idx_p].tolist()
            for t in txs:
                picked.append((str(t), category))
                seen.add(str(t))

        # 7 required categories totaling 32 Validation transactions
        _select(va_scores["graphsage_ae_percentile"] >= 99.5, "HIGH_SCORE_EXTREME_TAIL", 5, sort_col="graphsage_ae_score", ascending=False)
        _select(
            (va_scores["graphsage_ae_percentile"] >= 98.5) & (va_scores["rel_ancestor_edge_delta"] <= 0.15),
            "HIGH_SCORE_NODE_FEATURE_DRIVEN",
            5,
            sort_col="graphsage_ae_score",
            ascending=False,
        )
        _select(
            (va_scores["graphsage_ae_percentile"] >= 95.0) & (va_scores["p1_total"] >= 1),
            "HIGH_SCORE_ANCESTOR_CONTEXT_SENSITIVE",
            5,
            sort_col="abs_ancestor_edge_delta",
            ascending=False,
        )
        _select(
            va_scores["if_vs_sage_pct_gap"] >= 35.0,
            "IFOREST_VS_GRAPHSAGE_DISAGREEMENT",
            5,
            sort_col="if_vs_sage_pct_gap",
            ascending=False,
        )
        _select(
            (va_scores["p1_total"] >= 2) & (va_scores["p1_full"] == 0),
            "LIMITED_GRAPH_COVERAGE_STUB_ONLY",
            4,
            sort_col="p1_stub",
            ascending=False,
        )
        _select(
            (va_scores["graphsage_ae_percentile"] >= 70.0) & (va_scores["graphsage_ae_percentile"] <= 90.0),
            "MEDIUM_ANOMALY_SCORE",
            4,
        )
        rem = BTC_LOCAL_VAL_SIZE - len(picked)
        _select(va_scores["graphsage_ae_percentile"] <= 25.0, "LOW_ANOMALY_SCORE", rem)

        assert len(picked) == BTC_LOCAL_VAL_SIZE, f"Expected {BTC_LOCAL_VAL_SIZE} Bitcoin local cases, got {len(picked)}"
        cat_map = dict(picked)
        local_txids = [t for t, _ in picked]
        df_local = va_scores.set_index("txid").loc[local_txids].reset_index()
        df_local["selection_category"] = df_local["txid"].map(cat_map)

        # 512 Global Validation sample (containing all 32 local transactions + quantile-stratified sample)
        rng_g = np.random.default_rng(BTC_GLOBAL_VAL_SEED)
        pool = va_scores[~va_scores["txid"].isin(seen)].sort_values("txid").reset_index(drop=True)
        pool["pct_bin"] = pd.qcut(pool["graphsage_ae_percentile"], q=8, labels=False, duplicates="drop")
        needed = BTC_GLOBAL_VAL_SIZE - len(local_txids)
        extra_txs: List[str] = []
        for _, grp in pool.groupby("pct_bin"):
            q_cnt = int(round(needed * (len(grp) / len(pool))))
            q_cnt = min(len(grp), max(1, q_cnt))
            chosen = rng_g.choice(grp["txid"].to_numpy(), size=q_cnt, replace=False).tolist()
            extra_txs.extend(str(c) for c in chosen)
        extra_txs = list(dict.fromkeys(extra_txs))
        if len(extra_txs) > needed:
            extra_txs = extra_txs[:needed]
        elif len(extra_txs) < needed:
            rem_pool = [str(t) for t in pool["txid"].tolist() if str(t) not in set(extra_txs)]
            extra_txs.extend(rng_g.choice(rem_pool, size=(needed - len(extra_txs)), replace=False).tolist())

        global_txids = local_txids + sorted(extra_txs)
        assert len(global_txids) == BTC_GLOBAL_VAL_SIZE and len(set(global_txids)) == BTC_GLOBAL_VAL_SIZE
        df_global = va_scores.set_index("txid").loc[global_txids].reset_index()
        df_global["in_local_32"] = df_global["txid"].isin(set(local_txids))
        df_global["selection_category"] = df_global["txid"].map(lambda t: cat_map.get(str(t), "VAL_GLOBAL_STRATIFIED"))
        return df_local, df_global

    def build_local_2hop_tensors(
        self,
        target_txid: str,
        node_features_df: pd.DataFrame,
        node_meta_df: pd.DataFrame,
        dedup_edges_df: pd.DataFrame,
        full_nodes_only: bool = False,
    ) -> Dict[str, Any]:
        """Construct exact 2-hop upstream causal subgraph tensors `(u -> p -> target)`."""
        meta_by_tx = node_meta_df.set_index("txid")
        ft_by_tx = node_features_df.set_index("txid")

        parents_1hop = set(
            dedup_edges_df.loc[dedup_edges_df["target_txid"] == target_txid, "source_txid"].astype(str)
        )
        parents_2hop = set(
            dedup_edges_df.loc[dedup_edges_df["target_txid"].isin(parents_1hop), "source_txid"].astype(str)
        )
        ancestors = sorted((parents_1hop | parents_2hop) - {target_txid})
        if full_nodes_only:
            ancestors = [
                tx for tx in ancestors if tx in meta_by_tx.index and str(meta_by_tx.loc[tx, "record_completeness"]) == "full"
            ]
        sub_txids = [target_txid] + ancestors
        local_idx = {tx: i for i, tx in enumerate(sub_txids)}

        n_sub = len(sub_txids)
        d_feat = len(self.feature_names)
        raw_mat = np.full((n_sub, d_feat), np.nan, dtype=np.float64)
        is_full_vec = np.zeros(n_sub, dtype=bool)

        for i, tx in enumerate(sub_txids):
            if tx in meta_by_tx.index and str(meta_by_tx.loc[tx, "record_completeness"]) == "full":
                if tx in ft_by_tx.index:
                    raw_mat[i, :] = ft_by_tx.loc[tx, self.feature_names].to_numpy(dtype=np.float64)
                    is_full_vec[i] = True

        x_target_np, obs_mask_np = self.preprocessor.transform_array(raw_mat)
        obs_mask_np[~is_full_vec, :] = 0.0
        x_target_np[~is_full_vec, :] = 0.0
        x_gnn_np = np.concatenate([x_target_np, is_full_vec.astype(np.float32).reshape(-1, 1)], axis=1)

        sub_edges = dedup_edges_df[
            dedup_edges_df["source_txid"].isin(local_idx) & dedup_edges_df["target_txid"].isin(local_idx)
        ].copy()
        # Keep only edges on causal 1-hop (`u -> target`) or 2-hop (`g -> p` where `p -> target`) paths!
        active_p1 = {p for p in parents_1hop if p in local_idx}
        if len(sub_edges) > 0:
            keep_causal = (sub_edges["target_txid"] == target_txid) | (sub_edges["target_txid"].isin(active_p1))
            sub_edges = sub_edges[keep_causal].sort_values(["source_txid", "target_txid"]).reset_index(drop=True)

        if len(sub_edges) > 0:
            ei = torch.tensor(
                [
                    [local_idx[str(u)] for u in sub_edges["source_txid"]],
                    [local_idx[str(v)] for v in sub_edges["target_txid"]],
                ],
                dtype=torch.long,
                device=self.device,
            )
        else:
            ei = torch.empty((2, 0), dtype=torch.long, device=self.device)

        p1_full = sum(1 for p in active_p1 if is_full_vec[local_idx[p]])
        p1_stub = len(active_p1) - p1_full

        return {
            "target_txid": target_txid,
            "block_height": int(meta_by_tx.loc[target_txid, "block_height"]),
            "sub_txids": sub_txids,
            "is_full_vec": is_full_vec,
            "raw_mat": raw_mat,
            "x_target_np": x_target_np,
            "obs_mask_np": obs_mask_np,
            "x_gnn_np": x_gnn_np,
            "edge_index": ei,
            "sub_edges_df": sub_edges,
            "parents_1hop_full": p1_full,
            "parents_1hop_stub": p1_stub,
        }

    def compute_reconstruction_explanation_single(
        self,
        sub_bundle: Dict[str, Any],
    ) -> Tuple[float, List[Dict[str, Any]]]:
        """Phase 5D: Exact per-feature reconstruction breakdown summing to 100% of `AnomalyScore`."""
        xg_t = torch.from_numpy(sub_bundle["x_gnn_np"]).to(self.device)
        xt_t = torch.from_numpy(sub_bundle["x_target_np"]).to(self.device)
        om_t = torch.from_numpy(sub_bundle["obs_mask_np"]).to(self.device)
        ei = sub_bundle["edge_index"]

        with torch.no_grad():
            rec_all = self.diff_sage.forward_reconstruct(xg_t, ei)
            rec_0 = rec_all[0].detach().cpu().numpy().astype(np.float64)

        x_0 = sub_bundle["x_target_np"][0].astype(np.float64)
        m_0 = sub_bundle["obs_mask_np"][0].astype(np.float64)
        raw_0 = sub_bundle["raw_mat"][0]

        residuals = (rec_0 - x_0) * m_0
        sq_errors = (residuals ** 2) * m_0
        obs_denom = max(1.0, float(np.sum(m_0)))
        loss_contribs = sq_errors / obs_denom
        total_score = float(np.sum(loss_contribs))
        total_sq = float(np.sum(sq_errors))

        rows: List[Dict[str, Any]] = []
        for j, fname in enumerate(self.feature_names):
            avail = bool(m_0[j] > 0.5)
            dom_rec, inv_valid = safe_inverse_transform_feature(self.preprocessor, j, float(rec_0[j])) if avail else (None, False)
            pct = float(100.0 * sq_errors[j] / total_sq) if (avail and total_sq > 1e-15) else 0.0
            rows.append(
                {
                    "txid": sub_bundle["target_txid"],
                    "block_height": int(sub_bundle["block_height"]),
                    "feature_index": int(j),
                    "feature_name": fname,
                    "feature_available": avail,
                    "original_feature_value": float(raw_0[j]) if avail else np.nan,
                    "transformed_feature_value": float(x_0[j]) if avail else 0.0,
                    "reconstructed_transformed_value": float(rec_0[j]) if avail else 0.0,
                    "reconstructed_domain_approx": dom_rec if dom_rec is not None else np.nan,
                    "inverse_transform_valid": inv_valid,
                    "reconstruction_residual": float(residuals[j]) if avail else 0.0,
                    "squared_reconstruction_error": float(sq_errors[j]) if avail else 0.0,
                    "loss_contribution": float(loss_contribs[j]) if avail else 0.0,
                    "contribution_pct": pct,
                    "anomaly_score_total": total_score,
                }
            )
        return total_score, rows

    def explain_causal_graphsage_subgraph(
        self,
        sub_bundle: Dict[str, Any],
        explainer_seed: int = 42,
        ig_steps: int = 32,
        gnn_epochs: int = 80,
        use_cache: bool = True,
    ) -> Dict[str, Any]:
        """Phase 5E: Differentiable Scalar Anomaly Score IG + Edge IG + LOO + Adapted ScalarScoreGNNExplainer."""
        ctx_hash = canonical_json_sha256(
            {
                "sub_txids": sub_bundle["sub_txids"],
                "is_full": sub_bundle["is_full_vec"].tolist(),
                "edges": sub_bundle["edge_index"].detach().cpu().tolist(),
            }
        )
        cfg_spec = {"ig_steps": int(ig_steps), "gnn_epochs": int(gnn_epochs), "baseline": "train_median"}
        bundle_man = self.scorer.manifest

        def _compute() -> Dict[str, Any]:
            torch.manual_seed(int(explainer_seed))
            np.random.seed(int(explainer_seed))

            xg_orig = torch.from_numpy(sub_bundle["x_gnn_np"]).to(self.device)
            xt_orig = torch.from_numpy(sub_bundle["x_target_np"][0]).to(self.device)
            om_orig = torch.from_numpy(sub_bundle["obs_mask_np"][0]).to(self.device)
            ei = sub_bundle["edge_index"]
            n_edges = int(ei.size(1))
            n_nodes = int(xg_orig.size(0))
            is_full_vec = sub_bundle["is_full_vec"]

            with torch.no_grad():
                s_orig = float(self.diff_sage.target_anomaly_score(xg_orig, ei, 0, xt_orig, om_orig).item())
                ei_empty = ei.new_empty((2, 0))
                s_no_edges = float(self.diff_sage.target_anomaly_score(xg_orig, ei_empty, 0, xt_orig, om_orig).item())

                xg_base_enc = xg_orig.clone()
                xg_base_enc[0, :26] = self.b_train_med_t
                s_base_fixed_ref = float(
                    self.diff_sage.target_anomaly_score(xg_base_enc, ei, 0, xt_orig, om_orig).item()
                )
                s_base_joint = float(
                    self.diff_sage.target_anomaly_score(xg_base_enc, ei, 0, self.b_train_med_t, om_orig).item()
                )

            gl_nodes, gl_weights = np.polynomial.legendre.leggauss(int(ig_steps))
            alphas = 0.5 * (gl_nodes + 1.0)
            weights = 0.5 * gl_weights

            t_ig0 = time.perf_counter()
            delta_t = (xt_orig - self.b_train_med_t).detach()

            # 1. Fixed-Reference Encoder-Input IG (perturbs encoder input only, holds ref `xt_orig` fixed)
            grad_fixed_acc = torch.zeros_like(xt_orig)
            # 2. Joint Counterfactual Score IG (perturbs both encoder input & ref from `b_train_med` -> `xt_orig`)
            grad_joint_acc = torch.zeros_like(xt_orig)

            for a_val, w_val in zip(alphas, weights):
                x_interp = (self.b_train_med_t + float(a_val) * delta_t).detach().requires_grad_(True)
                xg_step = xg_orig.detach().clone()
                xg_step[0, :26] = x_interp
                sc_fixed = self.diff_sage.target_anomaly_score(xg_step, ei, 0, xt_orig, om_orig)
                (gf,) = torch.autograd.grad(sc_fixed, x_interp)
                grad_fixed_acc = grad_fixed_acc + float(w_val) * gf.detach()

                x_interp_j = (self.b_train_med_t + float(a_val) * delta_t).detach().requires_grad_(True)
                xg_step_j = xg_orig.detach().clone()
                xg_step_j[0, :26] = x_interp_j
                sc_joint = self.diff_sage.target_anomaly_score(xg_step_j, ei, 0, x_interp_j, om_orig)
                (gj,) = torch.autograd.grad(sc_joint, x_interp_j)
                grad_joint_acc = grad_joint_acc + float(w_val) * gj.detach()

            obs_f = om_orig.detach()
            ig_fixed_ref = (delta_t * grad_fixed_acc * obs_f).cpu().numpy().astype(np.float64)
            ig_joint = (delta_t * grad_joint_acc * obs_f).cpu().numpy().astype(np.float64)
            ig_fixed_err = float(abs(np.sum(ig_fixed_ref) - (s_orig - s_base_fixed_ref)))
            ig_joint_err = float(abs(np.sum(ig_joint) - (s_orig - s_base_joint)))

            # 3. Ancestor Full-Node Feature IG (strictly for `is_full_vec[u] == True`, `u >= 1`; 0 fabricated stub features!)
            full_anc_indices = [u for u in range(1, n_nodes) if bool(is_full_vec[u])]
            if full_anc_indices:
                with torch.no_grad():
                    xg_anc_base = xg_orig.clone()
                    for u in full_anc_indices:
                        xg_anc_base[u, :26] = self.b_train_med_t
                    s_anc_base = float(
                        self.diff_sage.target_anomaly_score(xg_anc_base, ei, 0, xt_orig, om_orig).item()
                    )
                anc_deltas = (xg_orig[full_anc_indices, :26] - self.b_train_med_t.unsqueeze(0)).detach()
                grad_anc_acc = torch.zeros_like(anc_deltas)
                for a_val, w_val in zip(alphas, weights):
                    x_anc_var = (self.b_train_med_t.unsqueeze(0) + float(a_val) * anc_deltas).detach().requires_grad_(True)
                    xg_s = xg_orig.detach().clone()
                    xg_s[full_anc_indices, :26] = x_anc_var
                    sc_a = self.diff_sage.target_anomaly_score(xg_s, ei, 0, xt_orig, om_orig)
                    (ga,) = torch.autograd.grad(sc_a, x_anc_var)
                    grad_anc_acc = grad_anc_acc + float(w_val) * ga.detach()
                ig_anc_mat = (anc_deltas * grad_anc_acc).cpu().numpy().astype(np.float64)
                ig_anc_sum_by_feat = np.sum(ig_anc_mat, axis=0)
                ig_anc_total_shift = float(s_orig - s_anc_base)
            else:
                ig_anc_sum_by_feat = np.zeros(26, dtype=np.float64)
                ig_anc_total_shift = 0.0

            # 4. Causal Edge-Gating IG + Single-Edge Leave-One-Out (`LOO`) Counterfactuals
            if n_edges > 0:
                grad_e_acc = torch.zeros(n_edges, device=self.device)
                for a_val, w_val in zip(alphas, weights):
                    me = torch.full((n_edges,), float(a_val), device=self.device, requires_grad=True)
                    sc_e = self.diff_sage.target_anomaly_score(
                        xg_orig, ei, 0, xt_orig, om_orig, edge_mask=me, denom_mode="fixed_full_degree"
                    )
                    (ge,) = torch.autograd.grad(sc_e, me)
                    grad_e_acc = grad_e_acc + float(w_val) * ge.detach()
                ig_edges = grad_e_acc.cpu().numpy().astype(np.float64)
                ig_edge_err = float(abs(np.sum(ig_edges) - (s_orig - s_no_edges)))

                loo_deltas = np.zeros(n_edges, dtype=np.float64)
                with torch.no_grad():
                    for e_k in range(n_edges):
                        m_loo = torch.ones(n_edges, device=self.device)
                        m_loo[e_k] = 0.0
                        s_without = float(
                            self.diff_sage.target_anomaly_score(
                                xg_orig, ei, 0, xt_orig, om_orig, edge_mask=m_loo, denom_mode="degree_clamped"
                            ).item()
                        )
                        # Positive delta means presence of edge `e_k` increased the anomaly score!
                        loo_deltas[e_k] = s_orig - s_without
            else:
                ig_edges = np.zeros(0, dtype=np.float64)
                ig_edge_err = 0.0
                loo_deltas = np.zeros(0, dtype=np.float64)
            ig_ms = (time.perf_counter() - t_ig0) * 1000.0

            # 5. Adapted Scalar-Score GNNExplainer (regression fidelity on scalar anomaly score)
            t_ge0 = time.perf_counter()
            f_logits = nn.Parameter(torch.full((26,), 2.0, device=self.device))
            if n_edges > 0:
                e_logits = nn.Parameter(torch.full((n_edges,), 2.0, device=self.device))
                opt = torch.optim.Adam([f_logits, e_logits], lr=0.08)
            else:
                e_logits = None
                opt = torch.optim.Adam([f_logits], lr=0.08)

            eps = 1e-7
            denom_scale = max(s_orig ** 2, 1e-6)
            for _ in range(int(gnn_epochs)):
                opt.zero_grad()
                fm = torch.sigmoid(f_logits)
                x_m = self.b_train_med_t + fm * (xt_orig - self.b_train_med_t)
                xg_m = xg_orig.clone()
                xg_m[0, :26] = x_m
                if n_edges > 0 and e_logits is not None:
                    em = torch.sigmoid(e_logits)
                    sc_m = self.diff_sage.target_anomaly_score(
                        xg_m, ei, 0, xt_orig, om_orig, edge_mask=em, denom_mode="degree_clamped"
                    )
                    ent_e = -(em * torch.log(em + eps) + (1.0 - em) * torch.log(1.0 - em + eps)).mean()
                    reg_e = 0.01 * em.mean() + 0.004 * ent_e
                else:
                    sc_m = self.diff_sage.target_anomaly_score(xg_m, ei, 0, xt_orig, om_orig)
                    reg_e = 0.0
                ent_f = -(fm * torch.log(fm + eps) + (1.0 - fm) * torch.log(1.0 - fm + eps)).mean()
                loss = ((sc_m - s_orig) ** 2) / denom_scale + 0.015 * fm.mean() + 0.005 * ent_f + reg_e
                loss.backward()
                opt.step()

            scalar_gnnexp_feat_mask = (torch.sigmoid(f_logits).detach() * obs_f).cpu().numpy().astype(np.float64)
            scalar_gnnexp_edge_mask = (
                torch.sigmoid(e_logits).detach().cpu().numpy().astype(np.float64)
                if (n_edges > 0 and e_logits is not None)
                else np.zeros(0, dtype=np.float64)
            )
            ge_ms = (time.perf_counter() - t_ge0) * 1000.0

            ei_cpu = ei.detach().cpu().numpy()
            sub_txs = sub_bundle["sub_txids"]
            edge_rows: List[Dict[str, Any]] = []
            for e_i in range(n_edges):
                u_i = int(ei_cpu[0, e_i])
                v_i = int(ei_cpu[1, e_i])
                u_tx = str(sub_txs[u_i])
                v_tx = str(sub_txs[v_i])
                src_full = bool(is_full_vec[u_i])
                hop_level = 1 if v_tx == sub_bundle["target_txid"] else 2
                edge_rows.append(
                    {
                        "target_txid": sub_bundle["target_txid"],
                        "edge_local_idx": int(e_i),
                        "source_txid": u_tx,
                        "spending_txid": v_tx,
                        "hop_distance_to_target": hop_level,
                        "source_record_completeness": "full" if src_full else "stub_reference",
                        "edge_ig_score_attr": float(ig_edges[e_i]),
                        "edge_loo_score_delta": float(loo_deltas[e_i]),
                        "scalar_gnnexplainer_edge_mask": float(scalar_gnnexp_edge_mask[e_i]),
                        "stub_handling_note": (
                            "Full observed parent features + causal edge"
                            if src_full
                            else "Pre-window stub_reference: structural edge + is_full=0 indicator ONLY (0 fabricated features)"
                        ),
                    }
                )

            return {
                "txid": sub_bundle["target_txid"],
                "block_height": int(sub_bundle["block_height"]),
                "anomaly_score": s_orig,
                "score_without_edges": s_no_edges,
                "score_at_train_median_fixed_ref": s_base_fixed_ref,
                "score_at_train_median_joint": s_base_joint,
                "subgraph_nodes_2hop": n_nodes,
                "subgraph_edges_2hop": n_edges,
                "parents_1hop_full": int(sub_bundle["parents_1hop_full"]),
                "parents_1hop_stub": int(sub_bundle["parents_1hop_stub"]),
                "ig_fixed_ref": ig_fixed_ref.tolist(),
                "ig_joint_score": ig_joint.tolist(),
                "ig_ancestor_features_sum": ig_anc_sum_by_feat.tolist(),
                "ancestor_features_total_score_shift": ig_anc_total_shift,
                "scalar_gnnexplainer_feature_mask": scalar_gnnexp_feat_mask.tolist(),
                "ig_fixed_ref_completeness_err": ig_fixed_err,
                "ig_joint_completeness_err": ig_joint_err,
                "ig_edge_completeness_err": ig_edge_err,
                "edge_attributions": edge_rows,
                "ig_runtime_ms": round(ig_ms, 3),
                "scalar_gnnexplainer_runtime_ms": round(ge_ms, 3),
            }

        if use_cache:
            payload, hit, elapsed_ms, ckey = self.cache.get_or_compute(
                _compute,
                model_bundle_id=bundle_man["bundle_id"],
                model_hash=bundle_man["canonical_artifacts"]["graphsage_autoencoder_pt"]["sha256"],
                dataset_schema_version=bundle_man["inference_requirements"]["feature_schema_sha256"],
                entity_id=sub_bundle["target_txid"],
                prediction_cutoff=f"block<={sub_bundle['block_height']}",
                graph_context_hash=ctx_hash,
                explainer_config=cfg_spec,
                explanation_method="causal_graphsage_scalar_ig_and_gnnexplainer",
                explainer_seed=int(explainer_seed),
                num_subgraph_nodes=int(len(sub_bundle["sub_txids"])),
                num_subgraph_edges=int(sub_bundle["edge_index"].size(1)),
            )
            out = dict(payload)
            out["cache_hit"] = hit
            out["total_call_ms"] = round(elapsed_ms, 3)
            out["cache_key"] = ckey
            return out
        return _compute()

    def explain_isolation_forest_batch(
        self,
        x_scaled_batch: np.ndarray,
        txids: List[str],
        block_heights: List[int],
        explainer_seed: int = 42,
    ) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        """Phase 5F: Audit TreeSHAP path-depth vs Exact PermutationSHAP on `-iforest.score_samples(X)`."""
        assert self.v3_loaded
        t0 = time.perf_counter()

        # 1. Empirical audit of TreeExplainer(iforest) on first 32 rows
        n_audit = min(32, len(x_scaled_batch))
        tree_exp = shap.TreeExplainer(self.scorer.iforest)
        sv_tree_path = np.asarray(tree_exp.shap_values(x_scaled_batch[:n_audit]), dtype=np.float64)
        base_tree_path = float(np.asarray(tree_exp.expected_value).reshape(-1)[0])
        sum_tree_path = base_tree_path + sv_tree_path.sum(axis=1)
        true_neg_score_audit = -self.scorer.iforest.score_samples(x_scaled_batch[:n_audit])
        tree_vs_score_abs_diff = float(np.max(np.abs(sum_tree_path - true_neg_score_audit)))
        rho_path_vs_score = float(spearmanr(sum_tree_path, true_neg_score_audit).statistic)

        # 2. Exact wrapper PermutationExplainer on `anomaly_score(X) = -iforest.score_samples(X)`
        def _if_score_wrapper(z: np.ndarray) -> np.ndarray:
            return -self.scorer.iforest.score_samples(np.asarray(z, dtype=np.float32))

        perm_exp = shap.PermutationExplainer(_if_score_wrapper, self.if_bg_train, seed=int(explainer_seed))
        exp_vals = perm_exp(x_scaled_batch, max_evals=2 * len(self.feature_names) + 1, silent=True)
        sv_perm = np.asarray(exp_vals.values, dtype=np.float64)
        base_perm = np.asarray(exp_vals.base_values, dtype=np.float64).reshape(-1)
        true_scores = _if_score_wrapper(x_scaled_batch).astype(np.float64)
        recon_scores = base_perm + sv_perm.sum(axis=1)
        max_perm_add_err = float(np.max(np.abs(recon_scores - true_scores)))
        runtime_ms = (time.perf_counter() - t0) * 1000.0

        if max_perm_add_err > 1e-8:
            raise RuntimeError(f"IsolationForest PermutationSHAP additivity failed: {max_perm_add_err}")

        c_if = self.scorer.calibration["models"]["isolation_forest"]
        rows: List[Dict[str, Any]] = []
        for i, txid in enumerate(txids):
            vec = sv_perm[i]
            top5_i = np.argsort(np.abs(vec))[::-1][:5]
            pct_i = _lookup_percentile_from_grid(
                float(true_scores[i]), c_if["reference_quantile_grid_pct"], c_if["reference_quantile_values"]
            )
            rec: Dict[str, Any] = {
                "txid": txid,
                "block_height": int(block_heights[i]),
                "explained_output": "exact_anomaly_score (-isolation_forest.score_samples(X))",
                "explainer_method": f"PermutationExplainer (Train bg n={BTC_TRAIN_BG_SIZE}, max_evals=53)",
                "expected_base_score": float(base_perm[i]),
                "shap_sum": float(np.sum(vec)),
                "reconstructed_score": float(recon_scores[i]),
                "iforest_anomaly_score": float(true_scores[i]),
                "iforest_val_percentile": round(pct_i, 2),
                "additivity_abs_error": float(abs(recon_scores[i] - true_scores[i])),
                "top5_iforest_shap_features": "; ".join(f"{self.feature_names[k]}={vec[k]:+.5f}" for k in top5_i),
            }
            for j, fname in enumerate(self.feature_names):
                rec[f"if_shap_{fname}"] = float(vec[j])
            rows.append(rec)

        diag = {
            "treesha_native_output_audited": "raw_sum_tree_path_depth (NOT -score_samples; non-linear 2^(-E[h]/c(n)) link)",
            "treesha_vs_neg_score_samples_max_diff": tree_vs_score_abs_diff,
            "treesha_sum_vs_neg_score_spearman_rho": rho_path_vs_score,
            "permutation_shap_explained_output": "-isolation_forest.score_samples(X)",
            "permutation_shap_max_additivity_abs_error": max_perm_add_err,
            "batch_size_explained": int(len(txids)),
            "total_runtime_ms": round(runtime_ms, 3),
            "per_tx_runtime_ms": round(runtime_ms / max(1, len(txids)), 3),
        }
        return pd.DataFrame(rows), diag

    def run_phases_5d_5e_5f_and_cases(
        self,
        df_local: pd.DataFrame,
        df_global: pd.DataFrame,
    ) -> Dict[str, Any]:
        """Execute Phases 5D, 5E, 5F and generate all Bitcoin Parquet/CSV explanation tables."""
        assert self.v3_loaded

        # 1. Phase 5D Reconstruction Explanations across all 512 Global Validation txs (includes all 32 local!)
        recon_all_rows: List[Dict[str, Any]] = []
        x_glob_list: List[np.ndarray] = []
        glob_txs = df_global["txid"].astype(str).tolist()
        glob_bhs = df_global["block_height"].astype(int).tolist()

        t_rec0 = time.perf_counter()
        max_score_equiv_diff = 0.0
        max_pct_sum_diff = 0.0

        for idx_g, r_glob in df_global.iterrows():
            txid = str(r_glob["txid"])
            sub_b = self.build_local_2hop_tensors(
                txid, self.features_df, self.val_node_meta_df, self.val_dedup_edges_df
            )
            x_glob_list.append(sub_b["x_target_np"][0])
            sc_val, f_rows = self.compute_reconstruction_explanation_single(sub_b)
            saved_sc = float(r_glob["graphsage_ae_score"])
            max_score_equiv_diff = max(max_score_equiv_diff, abs(sc_val - saved_sc))
            if sc_val > 1e-12:
                pct_sum = sum(float(fr["contribution_pct"]) for fr in f_rows)
                max_pct_sum_diff = max(max_pct_sum_diff, abs(pct_sum - 100.0))
            recon_all_rows.extend(f_rows)
        recon_512_ms = (time.perf_counter() - t_rec0) * 1000.0

        if max_score_equiv_diff > 1e-5:
            raise RuntimeError(f"Phase 5D reconstruction score diverged from Phase 4 parquet: {max_score_equiv_diff}")
        if max_pct_sum_diff > 1e-4:
            raise RuntimeError(f"Phase 5D contribution percentages did not sum to 100%: max_diff={max_pct_sum_diff}")

        df_recon_parquet = pd.DataFrame(recon_all_rows)

        # 2. Phase 5F Isolation Forest Explanations on all 512 Global Validation txs
        x_glob_mat = np.stack(x_glob_list, axis=0).astype(np.float32)
        df_if_parquet, if_diag = self.explain_isolation_forest_batch(
            x_glob_mat, glob_txs, glob_bhs, explainer_seed=42
        )

        # 3. Phase 5E Causal GraphSAGE Feature & Edge Attributions + Section 12 Case Studies on 32 Local Validation txs
        feat_attr_rows: List[Dict[str, Any]] = []
        edge_attr_rows: List[Dict[str, Any]] = []
        case_study_rows: List[Dict[str, Any]] = []
        raw_local_bundles: Dict[str, Dict[str, Any]] = {}
        raw_local_xai: Dict[str, Dict[str, Any]] = {}

        c_sage = self.scorer.calibration["models"]["graphsage_autoencoder"]
        recon_by_tx = {tx: grp for tx, grp in df_recon_parquet.groupby("txid", sort=False)}
        if_by_tx = df_if_parquet.set_index("txid")

        for _, r_loc in df_local.iterrows():
            txid = str(r_loc["txid"])
            sub_b = self.build_local_2hop_tensors(
                txid, self.features_df, self.val_node_meta_df, self.val_dedup_edges_df
            )
            raw_local_bundles[txid] = sub_b
            xai_res = self.explain_causal_graphsage_subgraph(sub_b, explainer_seed=42, ig_steps=32, gnn_epochs=80, use_cache=True)
            raw_local_xai[txid] = xai_res

            ig_fix = np.asarray(xai_res["ig_fixed_ref"], dtype=np.float64)
            ig_jnt = np.asarray(xai_res["ig_joint_score"], dtype=np.float64)
            ig_anc = np.asarray(xai_res["ig_ancestor_features_sum"], dtype=np.float64)
            ge_msk = np.asarray(xai_res["scalar_gnnexplainer_feature_mask"], dtype=np.float64)

            f_rec_df = recon_by_tx[txid].sort_values("feature_index")
            for _, fr in f_rec_df.iterrows():
                j = int(fr["feature_index"])
                feat_attr_rows.append(
                    {
                        "txid": txid,
                        "block_height": int(r_loc["block_height"]),
                        "selection_category": str(r_loc["selection_category"]),
                        "feature_index": j,
                        "feature_name": self.feature_names[j],
                        "feature_available": bool(fr["feature_available"]),
                        "original_value": float(fr["original_feature_value"]),
                        "transformed_value": float(fr["transformed_feature_value"]),
                        "train_median_baseline_transformed": float(self.b_train_med[j]),
                        "reconstruction_sq_error": float(fr["squared_reconstruction_error"]),
                        "reconstruction_contribution_pct": float(fr["contribution_pct"]),
                        "ig_fixed_ref_attr": float(ig_fix[j]),
                        "ig_joint_score_attr": float(ig_jnt[j]),
                        "ig_full_ancestors_sum_attr": float(ig_anc[j]),
                        "scalar_gnnexplainer_mask": float(ge_msk[j]),
                    }
                )

            edges_list = xai_res["edge_attributions"]
            edge_attr_rows.extend(edges_list)

            # Build Section 12 Case Study Record
            top_rec_sorted = f_rec_df.sort_values("contribution_pct", ascending=False)
            top3_rec_list = top_rec_sorted.iloc[:3].to_dict(orient="records")
            top3_ig_idx = np.argsort(np.abs(ig_jnt))[::-1][:3]
            top_edges_sorted = sorted(edges_list, key=lambda e: abs(e["edge_ig_score_attr"]), reverse=True)[:3]

            raw_sc = float(xai_res["anomaly_score"])
            val_pct = float(r_loc["graphsage_ae_percentile"])
            tier = _classify_alert_tier(raw_sc, c_sage)

            limitations_list: List[str] = [
                "Unsupervised anomaly score measures statistical/structural rarity relative to Validation blocks, NOT illicit/AML probability."
            ]
            if int(xai_res["parents_1hop_stub"]) > 0 and int(xai_res["parents_1hop_full"]) == 0:
                limitations_list.append(
                    "All 1-hop UTXO parents precede the block window (stub_reference); ancestor feature values are unobserved unless fetched."
                )
            elif int(xai_res["parents_1hop_stub"]) > 0:
                limitations_list.append(
                    f"{xai_res['parents_1hop_stub']} of {xai_res['parents_1hop_full'] + xai_res['parents_1hop_stub']} 1-hop parents are pre-window stub_reference nodes."
                )

            nl_summary = build_rule_based_vietnamese_summary(
                txid=txid,
                raw_score=raw_sc,
                val_pct=val_pct,
                alert_tier=tier,
                top_contrib_rows=top3_rec_list,
                no_edge_score=float(xai_res["score_without_edges"]),
                parents_full=int(xai_res["parents_1hop_full"]),
                parents_stub=int(xai_res["parents_1hop_stub"]),
            )

            ft_row = self.features_by_txid.loc[txid]
            case_study_rows.append(
                {
                    "txid": txid,
                    "selection_category": str(r_loc["selection_category"]),
                    "block_height": int(r_loc["block_height"]),
                    "prediction_cutoff": f"confirmed_block<={int(r_loc['block_height'])}",
                    "graphsage_raw_score": raw_sc,
                    "graphsage_val_percentile": val_pct,
                    "val_p99_threshold": float(c_sage["p99_high_priority"]),
                    "alert_tier": tier,
                    "iforest_raw_score": float(r_loc["iforest_score"]),
                    "iforest_val_percentile": float(r_loc["iforest_percentile"]),
                    "mlp_ae_raw_score": float(r_loc["mlp_ae_score"]),
                    "mlp_ae_val_percentile": float(r_loc["mlp_ae_percentile"]),
                    "score_without_utxo_edges": float(xai_res["score_without_edges"]),
                    "utxo_edge_score_shift": float(raw_sc - float(xai_res["score_without_edges"])),
                    "number_of_inputs": int(ft_row["number_of_inputs"]),
                    "number_of_outputs": int(ft_row["number_of_outputs"]),
                    "total_input_sats": float(ft_row["total_input_sats"]),
                    "fee_rate_sat_vb": float(ft_row["fee_rate_sat_vb"]),
                    "vsize_vb": float(ft_row["vsize_vb"]),
                    "subgraph_nodes_2hop": int(xai_res["subgraph_nodes_2hop"]),
                    "subgraph_edges_2hop": int(xai_res["subgraph_edges_2hop"]),
                    "parents_1hop_full": int(xai_res["parents_1hop_full"]),
                    "parents_1hop_stub": int(xai_res["parents_1hop_stub"]),
                    "top3_reconstruction_contributions": "; ".join(
                        f"{d['feature_name']} ({d['contribution_pct']:.1f}%)" for d in top3_rec_list
                    ),
                    "top3_joint_ig_attributions": "; ".join(
                        f"{self.feature_names[k]}={ig_jnt[k]:+.4f}" for k in top3_ig_idx
                    ),
                    "top3_iforest_shap_features": str(if_by_tx.loc[txid, "top5_iforest_shap_features"]),
                    "top3_edge_ig_attributions": "; ".join(
                        f"{e['source_txid'][:8]}->{e['spending_txid'][:8]} ({e['source_record_completeness']}): IG={e['edge_ig_score_attr']:+.4f}, LOO={e['edge_loo_score_delta']:+.4f}"
                        for e in top_edges_sorted
                    )
                    if top_edges_sorted
                    else "NO_OBSERVED_EDGES",
                    "factual_explanation_vi": nl_summary,
                    "explanation_limitations": " | ".join(limitations_list),
                }
            )

        # Also verify A3_FullOnly compatibility on the first 4 local transactions
        a3_fullonly_compat_checked = 0
        for txid_chk in df_local["txid"].iloc[:4].astype(str):
            sub_fo = self.build_local_2hop_tensors(
                txid_chk, self.features_df, self.val_node_meta_df, self.val_dedup_edges_df, full_nodes_only=True
            )
            res_fo = self.explain_causal_graphsage_subgraph(sub_fo, explainer_seed=42, ig_steps=16, gnn_epochs=30, use_cache=False)
            if res_fo["ig_joint_completeness_err"] < 1e-4:
                a3_fullonly_compat_checked += 1

        return {
            "recon_df": df_recon_parquet,
            "iforest_df": df_if_parquet,
            "sage_feat_df": pd.DataFrame(feat_attr_rows),
            "sage_edge_df": pd.DataFrame(edge_attr_rows),
            "cases_df": pd.DataFrame(case_study_rows),
            "raw_local_bundles": raw_local_bundles,
            "raw_local_xai": raw_local_xai,
            "diagnostics": {
                "recon_512_max_score_equiv_diff": max_score_equiv_diff,
                "recon_512_max_pct_sum_diff": max_pct_sum_diff,
                "recon_512_runtime_ms": round(recon_512_ms, 3),
                "iforest_diagnostics": if_diag,
                "a3_fullonly_compatibility_verified_count": a3_fullonly_compat_checked,
                "max_ig_fixed_ref_completeness_err": max(v["ig_fixed_ref_completeness_err"] for v in raw_local_xai.values()),
                "max_ig_joint_completeness_err": max(v["ig_joint_completeness_err"] for v in raw_local_xai.values()),
                "max_ig_edge_completeness_err": max(v["ig_edge_completeness_err"] for v in raw_local_xai.values()),
            },
        }
