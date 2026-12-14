# -*- coding: utf-8 -*-
"""Phase 3E & 3F — Skew-Aware Train-Only Preprocessor & Causal UTXO PyG Graph (`causal_graph.py`).

Enforces strict anti-leakage & Bitcoin UTXO causality rules (Sections 7 & 8):
1. Preprocessor (`BitcoinFeaturePreprocessor`) fits `log1p` + `RobustScaler` + `StandardScaler`
   STRICTLY on `Train` non-coinbase target transactions (never on Validation/Test/Coinbase/Stubs).
2. Missing values are NEVER zero-imputed in raw space; missingness masks (`feature_mask`) are
   preserved explicitly so reconstruction losses only score observed features.
3. Causal UTXO Graph (`build_causal_pyg_graph`):
   - Edges point strictly `previous_tx -> spending_tx` (`u -> v`).
   - Zero reverse/bidirectional message passing (prevents future spender -> past parent leakage).
   - Verifies `100%` of edges satisfy `u` is a pre-window `stub_reference`, `h(u) < h(v)`,
     or (`h(u) == h(v)` and `tx_index(u) < tx_index(v)`).
   - Distinguishes:
     (a) Directed UTXO Multigraph (outpoint-level),
     (b) Deduplicated Causal PyG Message-Passing Graph (with `stub_reference` context nodes + `is_full_observed` flag),
     (c) Full-Node-Only Causal PyG Graph (excluding `stub_reference` nodes for controlled comparison).
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.preprocessing import RobustScaler, StandardScaler
import torch
from torch_geometric.data import Data

from bitcoin_data.feature_pipeline import FEATURE_NAMES_ORDERED

# Active modeling features for non-coinbase transactions (26 features; `is_coinbase` is identically 0 on non-coinbase cohort)
EXCLUDED_COHORT_CONSTANT_FEATURES: Tuple[str, ...] = ("is_coinbase",)

ACTIVE_FEATURE_NAMES: List[str] = [
    f for f in FEATURE_NAMES_ORDERED if f not in EXCLUDED_COHORT_CONSTANT_FEATURES
]

LOG1P_HEAVY_TAIL_FEATURES: Tuple[str, ...] = (
    "number_of_inputs",
    "number_of_outputs",
    "fee_sats",
    "fee_rate_sat_vb",
    "total_input_sats",
    "total_output_sats",
    "transaction_size_bytes",
    "transaction_weight_wu",
    "vsize_vb",
    "distinct_prev_tx_count",
    "avg_input_sats",
    "std_input_sats",
    "max_input_sats",
    "min_input_sats",
    "avg_output_sats",
    "std_output_sats",
    "max_output_sats",
    "min_output_sats",
    "input_to_output_count_ratio",
    "op_return_output_count",
    "observed_utxo_in_degree_at_cutoff",
    "observed_ancestor_2hop_count_at_cutoff",
)

BINARY_PASSTHROUGH_FEATURES: Tuple[str, ...] = (
    "has_segwit_witness",
    "rbf_signaled",
    "locktime_nonzero",
)


class BitcoinFeaturePreprocessor:
    """Train-only skew-aware preprocessor with explicit missingness mask support."""

    def __init__(self, feature_names: Optional[List[str]] = None) -> None:
        self.feature_names: List[str] = list(feature_names or ACTIVE_FEATURE_NAMES)
        self.log1p_mask: np.ndarray = np.array(
            [f in LOG1P_HEAVY_TAIL_FEATURES for f in self.feature_names], dtype=bool
        )
        self.binary_mask: np.ndarray = np.array(
            [f in BINARY_PASSTHROUGH_FEATURES for f in self.feature_names], dtype=bool
        )
        self.cont_indices: np.ndarray = np.flatnonzero(~self.binary_mask)
        self.bin_indices: np.ndarray = np.flatnonzero(self.binary_mask)

        self.train_medians_after_log: Optional[np.ndarray] = None
        self.robust_centers_: Optional[np.ndarray] = None
        self.robust_iqrs_: Optional[np.ndarray] = None
        self.std_means_: Optional[np.ndarray] = None
        self.std_scales_: Optional[np.ndarray] = None
        self.fitted_: bool = False
        self.fit_row_count_: int = 0
        self.schema_sha256_: str = hashlib.sha256(
            json.dumps(self.feature_names, ensure_ascii=False).encode("utf-8")
        ).hexdigest()

    def _apply_log1p(self, x_raw: np.ndarray) -> np.ndarray:
        out = x_raw.astype(np.float64, copy=True)
        for j in np.flatnonzero(self.log1p_mask):
            col = out[:, j]
            valid = ~np.isnan(col)
            # Guard non-negativity before log1p
            out[valid, j] = np.log1p(np.maximum(col[valid], 0.0))
        return out

    def fit(self, df_train_non_coinbase: pd.DataFrame) -> "BitcoinFeaturePreprocessor":
        """Fit statistics strictly on `Train` non-coinbase target transactions."""
        if len(df_train_non_coinbase) == 0:
            raise ValueError("Cannot fit preprocessor on empty Train DataFrame.")
        if "is_coinbase" in df_train_non_coinbase.columns:
            if (df_train_non_coinbase["is_coinbase"].fillna(0) != 0).any():
                raise ValueError("Coinbase transactions must be excluded before fitting standard preprocessor.")

        x_raw = df_train_non_coinbase[self.feature_names].to_numpy(dtype=np.float64)
        if np.isinf(x_raw).any():
            raise ValueError("Infinity values detected in Train features.")

        x_log = self._apply_log1p(x_raw)
        n_rows, n_cols = x_log.shape
        self.fit_row_count_ = int(n_rows)

        medians = np.zeros(n_cols, dtype=np.float64)
        centers = np.zeros(n_cols, dtype=np.float64)
        iqrs = np.ones(n_cols, dtype=np.float64)
        means = np.zeros(n_cols, dtype=np.float64)
        scales = np.ones(n_cols, dtype=np.float64)

        for j in range(n_cols):
            col = x_log[:, j]
            valid = col[~np.isnan(col)]
            if len(valid) == 0:
                raise ValueError(f"Feature '{self.feature_names[j]}' is 100% missing in Train.")
            med = float(np.median(valid))
            medians[j] = med

            if j in self.bin_indices:
                # Keep binary indicators centered by Train mean and unit-scaled if non-constant
                centers[j] = 0.0
                iqrs[j] = 1.0
                mu = float(np.mean(valid))
                sd = float(np.std(valid, ddof=0))
                means[j] = mu
                scales[j] = sd if sd > 1e-8 else 1.0
            else:
                q25, q75 = np.percentile(valid, [25.0, 75.0])
                iqr = float(q75 - q25)
                centers[j] = med
                iqrs[j] = iqr if iqr > 1e-6 else 1.0
                rob = (valid - centers[j]) / iqrs[j]
                # Smooth damping of extreme >12-IQR financial spikes before unit-variance standardization
                rob_damped = 10.0 * np.arcsinh(rob / 10.0)
                mu = float(np.mean(rob_damped))
                sd = float(np.std(rob_damped, ddof=0))
                means[j] = mu
                scales[j] = sd if sd > 1e-8 else 1.0

        self.train_medians_after_log = medians
        self.robust_centers_ = centers
        self.robust_iqrs_ = iqrs
        self.std_means_ = means
        self.std_scales_ = scales
        self.fitted_ = True
        return self

    def transform_array(self, x_raw: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Transform raw `(N, D)` array into `(x_scaled, observed_mask)` of float32.

        Unobserved (`NaN`) entries receive `observed_mask = 0.0` and neutral Train-reference `0.0`
        in `x_scaled` so neural forward passes never propagate `NaN`, while masked losses
        multiply residuals by `observed_mask` so unobserved values NEVER contribute to error!
        """
        if not self.fitted_:
            raise RuntimeError("Preprocessor must be fit on Train before transform.")
        if x_raw.ndim != 2 or x_raw.shape[1] != len(self.feature_names):
            raise ValueError(f"Expected (N, {len(self.feature_names)}), got {x_raw.shape}")

        obs_mask = (~np.isnan(x_raw)).astype(np.float32)
        x_log = self._apply_log1p(x_raw)

        n_rows, n_cols = x_log.shape
        x_out = np.zeros((n_rows, n_cols), dtype=np.float32)

        assert self.robust_centers_ is not None and self.robust_iqrs_ is not None
        assert self.std_means_ is not None and self.std_scales_ is not None

        for j in range(n_cols):
            col = x_log[:, j]
            valid = ~np.isnan(col)
            if not np.any(valid):
                continue
            if j in self.bin_indices:
                z = (col[valid] - self.std_means_[j]) / self.std_scales_[j]
            else:
                rob = (col[valid] - self.robust_centers_[j]) / self.robust_iqrs_[j]
                rob_damped = 10.0 * np.arcsinh(rob / 10.0)
                z = (rob_damped - self.std_means_[j]) / self.std_scales_[j]
            x_out[valid, j] = z.astype(np.float32)

        return x_out, obs_mask

    def transform_df(self, df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
        missing_cols = [c for c in self.feature_names if c not in df.columns]
        if missing_cols:
            raise ValueError(f"Input DataFrame missing required feature columns: {missing_cols}")
        x_raw = df[self.feature_names].to_numpy(dtype=np.float64)
        return self.transform_array(x_raw)

    def to_manifest_dict(self) -> Dict[str, Any]:
        if not self.fitted_:
            raise RuntimeError("Preprocessor not fitted.")
        return {
            "feature_count": len(self.feature_names),
            "feature_names_ordered": self.feature_names,
            "excluded_cohort_constant_features": list(EXCLUDED_COHORT_CONSTANT_FEATURES),
            "log1p_features": [f for f in self.feature_names if f in LOG1P_HEAVY_TAIL_FEATURES],
            "binary_features": [f for f in self.feature_names if f in BINARY_PASSTHROUGH_FEATURES],
            "continuous_pipeline": "log1p(non_neg) -> RobustCenter/IQR -> 10*arcsinh(z/10) -> StandardScaler (Train-only)",
            "missing_value_policy": (
                "Raw missing values remain NaN; preprocessor emits explicit float32 observed_mask (1=observed, 0=missing) "
                "and places neutral 0.0 (Train standardized reference) in x_scaled for forward pass only; "
                "all reconstruction losses and residuals multiply strictly by observed_mask."
            ),
            "coinbase_policy": "Excluded from standard UTXO-spending target model cohort (is_coinbase==1 tracked in separate cohort mask).",
            "fit_split": "Train non-coinbase target transactions ONLY",
            "fit_row_count": self.fit_row_count_,
            "feature_schema_sha256": self.schema_sha256_,
            "train_unlabeled_disclaimer": (
                "Train split represents an unlabeled empirical Bitcoin Mainnet reference period, "
                "NOT a verified illicit-free or guaranteed-normal transaction set."
            ),
            "robust_centers": [float(v) for v in self.robust_centers_],
            "robust_iqrs": [float(v) for v in self.robust_iqrs_],
            "std_means": [float(v) for v in self.std_means_],
            "std_scales": [float(v) for v in self.std_scales_],
        }


@dataclass
class CausalGraphBundle:
    """Container holding PyG causal graph tensors, split masks, and multigraph statistics."""

    pyg_data: Data
    pyg_data_full_nodes_only: Data
    node_df: pd.DataFrame
    dedup_edges_df: pd.DataFrame
    graph_stats: Dict[str, Any]


def build_causal_pyg_graph(
    transactions_df: pd.DataFrame,
    features_df: pd.DataFrame,
    edges_df: pd.DataFrame,
    preprocessor: BitcoinFeaturePreprocessor,
    split_by_block: Dict[int, str],
    max_cutoff_block: Optional[int] = None,
) -> CausalGraphBundle:
    """Build strictly causal PyG graph `(previous_tx -> spending_tx)` up to `max_cutoff_block`.

    Node Tensor Layout:
    - `data.x_target`: `(N, 26)` preprocessed features (reconstructed target attributes).
    - `data.obs_mask`: `(N, 26)` float32 mask (`1.0` observed on full nodes, `0.0` on `stub_reference` or missing).
    - `data.x_gnn`: `(N, 27)` = `[x_target (26d), is_full_observed_flag (1d)]` for GraphSAGE message passing.
    - `data.edge_index`: `(2, E_dedup)` strictly causal `source_node_id -> target_node_id` (ZERO reverse edges!).
    """
    tx_work = transactions_df.copy()
    ed_work = edges_df.copy()

    if max_cutoff_block is not None:
        # Filter full transactions to block_height <= max_cutoff_block, plus only stub ancestors referenced by <= max_cutoff_block edges
        ed_work = ed_work[ed_work["target_block_height"] <= int(max_cutoff_block)].copy()
        valid_full = tx_work[
            (tx_work["record_completeness"] == "full") & (tx_work["block_height"] <= int(max_cutoff_block))
        ]
        ref_stubs = set(ed_work["source_txid"]) - set(valid_full["txid"])
        valid_stubs = tx_work[
            (tx_work["record_completeness"] == "stub_reference") & (tx_work["txid"].isin(ref_stubs))
        ]
        tx_work = pd.concat([valid_full, valid_stubs], ignore_index=True)
        tx_work["node_id"] = np.arange(len(tx_work), dtype=np.int64)
        nid_map = dict(zip(tx_work["txid"].astype(str), tx_work["node_id"].astype(int)))
        ed_work = ed_work[
            ed_work["source_txid"].isin(nid_map) & ed_work["target_txid"].isin(nid_map)
        ].copy()
        ed_work["source_node_id"] = ed_work["source_txid"].map(nid_map).astype(np.int64)
        ed_work["target_node_id"] = ed_work["target_txid"].map(nid_map).astype(np.int64)
    else:
        tx_work = tx_work.sort_values("node_id").reset_index(drop=True)
        assert np.array_equal(tx_work["node_id"].to_numpy(), np.arange(len(tx_work)))

    n_nodes = len(tx_work)
    d_feat = len(preprocessor.feature_names)

    # Align features_df onto tx_work rows via txid
    ft_indexed = features_df.set_index("txid")
    raw_feat_mat = np.full((n_nodes, d_feat), np.nan, dtype=np.float64)

    has_ft_mask = tx_work["txid"].isin(ft_indexed.index).to_numpy()
    matched_txids = tx_work.loc[has_ft_mask, "txid"].tolist()
    if matched_txids:
        raw_feat_mat[has_ft_mask, :] = ft_indexed.loc[matched_txids, preprocessor.feature_names].to_numpy(dtype=np.float64)

    x_target_np, obs_mask_np = preprocessor.transform_array(raw_feat_mat)

    is_full_np = (tx_work["record_completeness"] == "full").to_numpy()
    # Stub reference nodes MUST have obs_mask == 0 across all 26 features
    obs_mask_np[~is_full_np, :] = 0.0
    x_target_np[~is_full_np, :] = 0.0

    is_full_col = is_full_np.astype(np.float32).reshape(-1, 1)
    x_gnn_np = np.concatenate([x_target_np, is_full_col], axis=1)

    # Verify strict causal ordering on EVERY multigraph edge before deduplicating
    rec_comp_arr = tx_work["record_completeness"].to_numpy()
    bh_arr = tx_work["block_height"].fillna(-1).to_numpy(dtype=np.int64)
    txidx_arr = tx_work["tx_index_in_block"].fillna(-1).to_numpy(dtype=np.int64)

    src_ids = ed_work["source_node_id"].to_numpy(dtype=np.int64)
    dst_ids = ed_work["target_node_id"].to_numpy(dtype=np.int64)

    src_is_stub = rec_comp_arr[src_ids] == "stub_reference"
    dst_is_stub = rec_comp_arr[dst_ids] == "stub_reference"
    if np.any(dst_is_stub):
        raise RuntimeError("Causal violation: a stub_reference node cannot be a spending target.")

    full_to_full = ~src_is_stub
    inter_blk_ok = bh_arr[src_ids[full_to_full]] < bh_arr[dst_ids[full_to_full]]
    same_blk = bh_arr[src_ids[full_to_full]] == bh_arr[dst_ids[full_to_full]]
    intra_blk_ok = same_blk & (txidx_arr[src_ids[full_to_full]] < txidx_arr[dst_ids[full_to_full]])
    causal_violations = int(np.sum(~(inter_blk_ok | intra_blk_ok)))
    if causal_violations > 0:
        raise RuntimeError(f"Detected {causal_violations} causal UTXO ordering violations!")

    # Deduplicate parallel UTXO outpoints for PyG message passing while recording aggregated edge stats
    if len(ed_work) > 0:
        dedup_edges_df = (
            ed_work.groupby(["source_node_id", "target_node_id", "source_txid", "target_txid"], as_index=False)
            .agg(
                utxo_outpoint_count=("source_vout_index", "count"),
                total_edge_sats=("value_sats", "sum"),
                target_block_height=("target_block_height", "first"),
            )
            .sort_values(["target_node_id", "source_node_id"])
            .reset_index(drop=True)
        )
        edge_index = torch.tensor(
            np.vstack(
                [
                    dedup_edges_df["source_node_id"].to_numpy(dtype=np.int64),
                    dedup_edges_df["target_node_id"].to_numpy(dtype=np.int64),
                ]
            ),
            dtype=torch.long,
        )
        # Full-node-only edges (dropping stub -> full edges for controlled comparison)
        f2f_mask = is_full_np[dedup_edges_df["source_node_id"].to_numpy()] & is_full_np[
            dedup_edges_df["target_node_id"].to_numpy()
        ]
        f2f_sub = dedup_edges_df[f2f_mask]
        edge_index_full_only = torch.tensor(
            np.vstack(
                [
                    f2f_sub["source_node_id"].to_numpy(dtype=np.int64),
                    f2f_sub["target_node_id"].to_numpy(dtype=np.int64),
                ]
            ),
            dtype=torch.long,
        ) if len(f2f_sub) > 0 else torch.empty((2, 0), dtype=torch.long)
    else:
        dedup_edges_df = pd.DataFrame(
            columns=["source_node_id", "target_node_id", "source_txid", "target_txid", "utxo_outpoint_count", "total_edge_sats", "target_block_height"]
        )
        edge_index = torch.empty((2, 0), dtype=torch.long)
        edge_index_full_only = torch.empty((2, 0), dtype=torch.long)

    # Build cohort & temporal split masks
    split_series = tx_work["block_height"].map(lambda h: split_by_block.get(int(h), "context") if pd.notna(h) else "stub")
    tx_work["split"] = split_series

    is_target = (tx_work["cohort_role"] == "target").to_numpy() & is_full_np
    is_coinbase = (tx_work["is_coinbase"].fillna(0) == 1).to_numpy()
    is_target_non_cb = is_target & (~is_coinbase)

    train_target_mask = is_target_non_cb & (tx_work["split"] == "train").to_numpy()
    val_target_mask = is_target_non_cb & (tx_work["split"] == "val").to_numpy()
    test_target_mask = is_target_non_cb & (tx_work["split"] == "test").to_numpy()
    stub_mask = ~is_full_np
    coinbase_mask = is_coinbase

    pyg_with_stubs = Data(
        x=torch.from_numpy(x_gnn_np),
        x_target=torch.from_numpy(x_target_np),
        obs_mask=torch.from_numpy(obs_mask_np),
        edge_index=edge_index,
        train_target_mask=torch.from_numpy(train_target_mask),
        val_target_mask=torch.from_numpy(val_target_mask),
        test_target_mask=torch.from_numpy(test_target_mask),
        stub_mask=torch.from_numpy(stub_mask),
        coinbase_mask=torch.from_numpy(coinbase_mask),
        is_full_mask=torch.from_numpy(is_full_np),
        num_nodes=n_nodes,
    )

    # Full-nodes-only comparison graph: zero out stub neighbor flag & drop all stub->full edges
    pyg_full_only = Data(
        x=torch.from_numpy(x_gnn_np.copy()),
        x_target=torch.from_numpy(x_target_np.copy()),
        obs_mask=torch.from_numpy(obs_mask_np.copy()),
        edge_index=edge_index_full_only,
        train_target_mask=torch.from_numpy(train_target_mask),
        val_target_mask=torch.from_numpy(val_target_mask),
        test_target_mask=torch.from_numpy(test_target_mask),
        stub_mask=torch.from_numpy(stub_mask),
        coinbase_mask=torch.from_numpy(coinbase_mask),
        is_full_mask=torch.from_numpy(is_full_np),
        num_nodes=n_nodes,
    )

    # Compute in-degree coverage groups on target nodes
    deg_all = np.bincount(edge_index[1].numpy(), minlength=n_nodes) if edge_index.numel() > 0 else np.zeros(n_nodes, dtype=np.int64)
    deg_f2f = np.bincount(edge_index_full_only[1].numpy(), minlength=n_nodes) if edge_index_full_only.numel() > 0 else np.zeros(n_nodes, dtype=np.int64)
    tx_work["dedup_in_degree_with_stubs"] = deg_all
    tx_work["dedup_in_degree_full_only"] = deg_f2f

    graph_stats = {
        "max_cutoff_block": max_cutoff_block,
        "total_nodes": int(n_nodes),
        "full_nodes": int(is_full_np.sum()),
        "stub_reference_nodes": int(stub_mask.sum()),
        "target_non_coinbase_nodes": int(is_target_non_cb.sum()),
        "coinbase_nodes_excluded": int(coinbase_mask.sum()),
        "train_target_nodes": int(train_target_mask.sum()),
        "val_target_nodes": int(val_target_mask.sum()),
        "test_target_nodes": int(test_target_mask.sum()),
        "multigraph_utxo_edges": int(len(ed_work)),
        "pyg_deduplicated_causal_edges_with_stubs": int(edge_index.shape[1]),
        "pyg_deduplicated_causal_edges_full_only": int(edge_index_full_only.shape[1]),
        "causal_violations": causal_violations,
        "reverse_edges_added": 0,
        "target_nodes_with_full_parent_edge": int((deg_f2f[is_target_non_cb] > 0).sum()),
        "target_nodes_with_any_utxo_edge": int((deg_all[is_target_non_cb] > 0).sum()),
    }

    return CausalGraphBundle(
        pyg_data=pyg_with_stubs,
        pyg_data_full_nodes_only=pyg_full_only,
        node_df=tx_work,
        dedup_edges_df=dedup_edges_df,
        graph_stats=graph_stats,
    )
