# -*- coding: utf-8 -*-
"""Phase 6 — Frozen Elliptic Tri-Fusion, RF+BiDir-GraphSAGE & Phase 5 XAI Service (`elliptic_phase6_service.py`).

Loads official frozen Seed 42 artifacts strictly from `results/final_model/bundles/tri_fusion/seed_42/`
and `results/final_model/bundles/rf_bidir_sage/seed_42/` (zero hardcoded fusion weights or thresholds),
verifies SHA256 hashes, supports on-demand inference on any Elliptic Transaction ID under strict
snapshot-transductive temporal prefix `<= t`, and serves Phase 5 XAI (`RF/XGB TreeSHAP`, `Tri-Fusion`,
`BiDir-GraphSAGE Feature IG`, and official `Directional Edge IG`) with on-demand generation & caching.
"""
from __future__ import annotations

import json
from pathlib import Path
import threading
import time
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
import streamlit as st

from phase5_xai.audit_gate import sha256_file
from web.data_service import get_cached_elliptic_dataset, increment_load_counter

ROOT = Path(__file__).resolve().parents[1]
FINAL_MODEL_DIR = ROOT / "results" / "final_model"
FINAL_ABLATION_DIR = ROOT / "results" / "final_ablation"
FINAL_XAI_DIR = ROOT / "results" / "final_xai"

DEFAULT_ELLIPTIC_BUNDLE_VERSION = "final-tri_fusion-5seeds-8c6b4a519c6a"
DEFAULT_ELLIPTIC_SEED = 42
_ELLIPTIC_INFERENCE_LOCK = threading.Lock()

ELLIPTIC_MODEL_CHOICES = [
    "Tri-Fusion (Official: RF + XGB + BiDir-GraphSAGE)",
    "RF + BiDir-GraphSAGE (Comparison: Highest Hist. Test F1)",
    "RF Tuned (Seed 42)",
    "XGBoost Tuned (Seed 42)",
    "BiDir-GraphSAGE (Seed 42)",
]

# Verified Weber et al. (2019) Table 1 reported Illicit F1 (Steps 1-34 Train -> 35-49 Test)
# Explicitly annotated for protocol differences vs our Train 1-30 / Val 31-34 / Test 35-49 split.
WEBER_2019_REFERENCE_TABLE: List[Dict[str, Any]] = [
    {
        "Source": "Weber et al. (2019) · Table 1 (AF)",
        "Model": "Random Forest (AF)",
        "Train_Split": "Steps 1–34 (no separate Val)",
        "Reported_Test_Precision": 0.956,
        "Reported_Test_Recall": 0.670,
        "Reported_Test_F1": 0.788,
        "Protocol_Note": "Trained directly on 1–34 (4 extra steps vs our 1–30); single run reported.",
    },
    {
        "Source": "Weber et al. (2019) · Table 1 (AF)",
        "Model": "GCN (AF)",
        "Train_Split": "Steps 1–34 (no separate Val)",
        "Reported_Test_Precision": 0.812,
        "Reported_Test_Recall": 0.512,
        "Reported_Test_F1": 0.628,
        "Protocol_Note": "Trained directly on 1–34; single run reported.",
    },
    {
        "Source": "Weber et al. (2019) · Table 1 (AF)",
        "Model": "Skip-GCN (AF)",
        "Train_Split": "Steps 1–34 (no separate Val)",
        "Reported_Test_Precision": 0.812,
        "Reported_Test_Recall": 0.623,
        "Reported_Test_F1": 0.705,
        "Protocol_Note": "Trained directly on 1–34; single run reported.",
    },
    {
        "Source": "Weber et al. (2019) · Table 1 (AF)",
        "Model": "EvolveGCN (AF)",
        "Train_Split": "Steps 1–34 (no separate Val)",
        "Reported_Test_Precision": 0.850,
        "Reported_Test_Recall": 0.624,
        "Reported_Test_F1": 0.720,
        "Protocol_Note": "Trained directly on 1–34; single run reported.",
    },
    {
        "Source": "This Study · Official (5 seeds, NoTS)",
        "Model": "Tri-Fusion RF + XGB + BiDir-GraphSAGE",
        "Train_Split": "Steps 1–30 Train, 31–34 Val",
        "Reported_Test_Precision": 0.9290,
        "Reported_Test_Recall": 0.7261,
        "Reported_Test_F1": 0.8149,
        "Protocol_Note": "Official Validation-selected #1/16 (Val F1 0.9848 ± 0.0006; Test 35–49 historical reuse).",
    },
    {
        "Source": "This Study · Comparison (5 seeds, NoTS)",
        "Model": "RF + BiDir-GraphSAGE Improved",
        "Train_Split": "Steps 1–30 Train, 31–34 Val",
        "Reported_Test_Precision": 0.9721,
        "Reported_Test_Recall": 0.7145,
        "Reported_Test_F1": 0.8235,
        "Protocol_Note": "Highest observed Historical Test F1 (Val Rank #6/16, Val F1 0.9807 ± 0.0006).",
    },
]


@st.cache_data(ttl=300, show_spinner=False)
def get_elliptic_frozen_integrity_summary(seed: int = DEFAULT_ELLIPTIC_SEED) -> Dict[str, Any]:
    """Lightweight SHA256 integrity check on disk WITHOUT loading 203k dataset or PyTorch weights."""
    tri_dir = FINAL_MODEL_DIR / "bundles" / "tri_fusion" / f"seed_{int(seed)}"
    tri_manifest = json.loads((tri_dir / "bundle_seed_manifest.json").read_text(encoding="utf-8"))
    expected_hashes = tri_manifest["model_hashes"]
    file_map = {
        "scaler_joblib_sha256": tri_dir / f"StandardScaler_NoTS_seed{int(seed)}.joblib",
        "rf_joblib_sha256": tri_dir / f"RF_Tuned_seed{int(seed)}.joblib",
        "xgb_joblib_sha256": tri_dir / f"XGB_Tuned_seed{int(seed)}.joblib",
        "sage_pt_sha256": tri_dir / f"SAGE_Improved_seed{int(seed)}.pt",
    }
    hash_status: Dict[str, bool] = {}
    for key, fpath in file_map.items():
        hash_status[key] = bool(fpath.is_file() and sha256_file(fpath) == expected_hashes[key])
    return {
        "bundle_id": tri_manifest["bundle_id"],
        "seed": int(seed),
        "all_verified": all(hash_status.values()),
        "hash_status": hash_status,
    }


def _resolve_device_key(device_str: Optional[str] = None) -> str:
    if device_str:
        return str(device_str).lower()
    import torch
    return "cuda" if torch.cuda.is_available() else "cpu"


@st.cache_resource(show_spinner=False)
def _load_elliptic_phase6_runtime_cached(
    device_key: str,
    bundle_version: str = DEFAULT_ELLIPTIC_BUNDLE_VERSION,
    seed: int = DEFAULT_ELLIPTIC_SEED,
) -> Dict[str, Any]:
    """Load frozen Elliptic models, verify SHA256 hashes, reuse shared dataset cache, and cache in memory."""
    import joblib
    import torch
    from phase5_xai.cache_manager import XAICacheManager
    from phase5_xai.elliptic_xai import DifferentiableBiDirSAGE, TRAIN_BG_SEED, TRAIN_BG_SIZE
    from results.performance_improvement.stage3_gnn import DirectionalResGNN

    increment_load_counter("elliptic_runtime")
    dev = torch.device(device_key)
    tri_dir = FINAL_MODEL_DIR / "bundles" / "tri_fusion" / f"seed_{int(seed)}"
    rfs_dir = FINAL_MODEL_DIR / "bundles" / "rf_bidir_sage" / f"seed_{int(seed)}"

    tri_manifest = json.loads((tri_dir / "bundle_seed_manifest.json").read_text(encoding="utf-8"))
    rfs_manifest = json.loads((rfs_dir / "bundle_seed_manifest.json").read_text(encoding="utf-8"))
    tri_family = json.loads((FINAL_MODEL_DIR / "manifests" / "tri_fusion_bundle_manifest.json").read_text(encoding="utf-8"))
    rfs_family = json.loads((FINAL_MODEL_DIR / "manifests" / "rf_bidir_sage_bundle_manifest.json").read_text(encoding="utf-8"))

    # Verify artifact hashes before loading
    expected_hashes = tri_manifest["model_hashes"]
    file_map = {
        "scaler_joblib_sha256": tri_dir / f"StandardScaler_NoTS_seed{int(seed)}.joblib",
        "rf_joblib_sha256": tri_dir / f"RF_Tuned_seed{int(seed)}.joblib",
        "xgb_joblib_sha256": tri_dir / f"XGB_Tuned_seed{int(seed)}.joblib",
        "sage_pt_sha256": tri_dir / f"SAGE_Improved_seed{int(seed)}.pt",
    }
    hash_status: Dict[str, bool] = {}
    for key, fpath in file_map.items():
        ok = fpath.is_file() and sha256_file(fpath) == expected_hashes[key]
        hash_status[key] = ok
        if not ok:
            raise RuntimeError(f"Frozen Elliptic Seed {seed} SHA256 verification failed for {fpath.name}")

    sc_bundle = joblib.load(file_map["scaler_joblib_sha256"])
    rf_bundle = joblib.load(file_map["rf_joblib_sha256"])
    xgb_bundle = joblib.load(file_map["xgb_joblib_sha256"])
    sage_ck = torch.load(file_map["sage_pt_sha256"], map_location="cpu", weights_only=False)
    preds_tri = np.load(tri_dir / f"predictions_seed{int(seed)}.npz")

    scaler = sc_bundle["scaler"]
    rf_model = rf_bundle["model"]
    rf_model.set_params(n_jobs=1)
    xgb_model = xgb_bundle["model"]
    feature_names: List[str] = list(tri_manifest["preprocessing"]["feature_names_ordered"])

    s_cfg = sage_ck["config"]
    sage_base = DirectionalResGNN(
        in_channels=165,
        hidden_channels=int(s_cfg["hidden"]),
        out_channels=2,
        arch=str(s_cfg["arch"]),
        dropout=float(s_cfg["dropout"]),
        heads=int(s_cfg.get("heads", 4)),
        bidirectional=bool(s_cfg["bidirectional"]),
        use_residual=bool(s_cfg["use_residual"]),
    ).to(dev)
    sage_base.load_state_dict(sage_ck["state_dict"], strict=True)
    sage_base.eval()
    diff_sage = DifferentiableBiDirSAGE(sage_base, apply_arcsinh=True).to(dev)

    # Reuse the single shared cached Elliptic dataset (eliminates duplicate 203k CSV load)
    data, frame, edges_df, tx_to_node = get_cached_elliptic_dataset(str(ROOT / "data"), feature_mode="AF")
    tx_ids_all = frame["txId"].to_numpy(dtype=np.int64)
    x_raw = data.x.numpy()
    ts_all = x_raw[:, 0].astype(np.int64)
    y_all = data.y.numpy().astype(np.int64)
    x_tab_all = scaler.transform(x_raw[:, 1:]).astype(np.float32)
    edge_index_cpu = data.edge_index.cpu()

    # Train background for on-demand XGB interventional probability SHAP
    tr_labeled = np.flatnonzero((ts_all <= 30) & (y_all != -1))
    bg_idx = np.sort(np.random.default_rng(TRAIN_BG_SEED).choice(tr_labeled, size=TRAIN_BG_SIZE, replace=False))
    bg_train_x64 = x_tab_all[bg_idx].astype(np.float64)

    # Saved prediction lookup for Validation & Test nodes
    saved_lookup: Dict[int, Dict[str, Any]] = {}
    for split_lbl, k_idx, k_rf, k_xgb, k_sage, k_fus in [
        ("Validation (31–34)", "val_node_indices", "val_prob_rf", "val_prob_xgb", "val_prob_sage", "val_prob_fused"),
        ("Historical Test (35–49)", "test_node_indices", "test_prob_rf", "test_prob_xgb", "test_prob_sage", "test_prob_fused"),
    ]:
        nids = preds_tri[k_idx]
        for i_row, nid in enumerate(nids):
            saved_lookup[int(nid)] = {
                "split": split_lbl,
                "p_rf": float(preds_tri[k_rf][i_row]),
                "p_xgb": float(preds_tri[k_xgb][i_row]),
                "p_sage": float(preds_tri[k_sage][i_row]),
                "p_tri_fusion": float(preds_tri[k_fus][i_row]),
            }

    return {
        "device": dev,
        "device_key": device_key,
        "bundle_version": bundle_version,
        "seed": int(seed),
        "tri_manifest": tri_manifest,
        "rfs_manifest": rfs_manifest,
        "tri_family": tri_family,
        "rfs_family": rfs_family,
        "hash_status": hash_status,
        "scaler": scaler,
        "rf_model": rf_model,
        "xgb_model": xgb_model,
        "rf_threshold": float(rf_bundle["val_threshold"]),
        "xgb_threshold": float(xgb_bundle["val_threshold"]),
        "sage_threshold": float(sage_ck["val_threshold"]),
        "sage_base": sage_base,
        "diff_sage": diff_sage,
        "feature_names": feature_names,
        "data": data,
        "transactions": frame,
        "edges": edges_df,
        "tx_ids_all": tx_ids_all,
        "tx_to_node": tx_to_node,
        "ts_all": ts_all,
        "y_all": y_all,
        "x_tab_all": x_tab_all,
        "edge_index_cpu": edge_index_cpu,
        "bg_train_x64": bg_train_x64,
        "saved_lookup": saved_lookup,
        "cache": XAICacheManager(FINAL_XAI_DIR / "cache" / "elliptic"),
    }


def load_elliptic_phase6_runtime(
    device_str: Optional[str] = None,
    *,
    bundle_version: str = DEFAULT_ELLIPTIC_BUNDLE_VERSION,
    seed: int = DEFAULT_ELLIPTIC_SEED,
) -> Dict[str, Any]:
    """Public cached entrypoint distinguishing bundle_version, seed, and resolved device."""
    device_key = _resolve_device_key(device_str)
    return _load_elliptic_phase6_runtime_cached(device_key=device_key, bundle_version=bundle_version, seed=int(seed))


@st.cache_resource(show_spinner=False)
def get_cached_elliptic_shap_explainers(
    device_key: str,
    bundle_version: str = DEFAULT_ELLIPTIC_BUNDLE_VERSION,
    seed: int = DEFAULT_ELLIPTIC_SEED,
) -> Dict[str, Any]:
    """Lazily construct and cache RF + XGB TreeExplainers once per (bundle, seed, device)."""
    import shap

    increment_load_counter("elliptic_shap_explainers")
    rt = _load_elliptic_phase6_runtime_cached(device_key=device_key, bundle_version=bundle_version, seed=int(seed))
    e_rf = shap.TreeExplainer(rt["rf_model"])
    e_xgb = shap.TreeExplainer(
        rt["xgb_model"],
        data=rt["bg_train_x64"],
        feature_perturbation="interventional",
        model_output="probability",
    )
    return {"e_rf": e_rf, "e_xgb": e_xgb}


def _extract_2hop_subgraph_at_step(rt: Dict[str, Any], node_index: int) -> Dict[str, Any]:
    """Extract exact 2-hop bidirectional computational subgraph within temporal prefix `ts <= t`."""
    import torch
    from torch_geometric.utils import k_hop_subgraph

    t_step = int(rt["ts_all"][node_index])
    # Zero cross-timestep edges in Elliptic; restrict strictly to same-or-earlier step `<= t_step`
    step_mask = rt["ts_all"] == t_step
    step_nodes = np.flatnonzero(step_mask)
    remap_step = np.full(len(rt["ts_all"]), -1, dtype=np.int64)
    remap_step[step_nodes] = np.arange(len(step_nodes), dtype=np.int64)

    ei = rt["edge_index_cpu"]
    e_mask = (rt["ts_all"][ei[0].numpy()] == t_step) & (rt["ts_all"][ei[1].numpy()] == t_step)
    ei_step = torch.from_numpy(remap_step[ei[:, torch.from_numpy(e_mask)].numpy()]).long()
    ei_undir = torch.cat([ei_step, ei_step.flip(0)], dim=1) if ei_step.size(1) > 0 else ei_step

    local_in_step = int(remap_step[node_index])
    subset_s, _, mapping, _ = k_hop_subgraph(
        node_idx=local_in_step,
        num_hops=2,
        edge_index=ei_undir,
        relabel_nodes=True,
        num_nodes=len(step_nodes),
    )
    t_loc = int(mapping[0].item())
    global_sub_nodes = step_nodes[subset_s.numpy()].astype(np.int64)

    in_sub = torch.isin(ei_step[0], subset_s) & torch.isin(ei_step[1], subset_s)
    ei_dir_raw = ei_step[:, in_sub]
    loc_map = torch.full((len(step_nodes),), -1, dtype=torch.long)
    loc_map[subset_s] = torch.arange(subset_s.numel(), dtype=torch.long)
    ei_sub = loc_map[ei_dir_raw]

    if ei_sub.size(1) > 0:
        s_np = ei_sub[0].numpy()
        d_np = ei_sub[1].numpy()
        n1 = set(s_np[d_np == t_loc].tolist()) | set(d_np[s_np == t_loc].tolist())
        n1.discard(t_loc)
        act_f = np.isin(d_np, list(n1 | {t_loc}))
        act_r = np.isin(s_np, list(n1 | {t_loc}))
        act_any = act_f | act_r
        ei_sub = ei_sub[:, torch.from_numpy(act_any)]
        act_f = act_f[act_any]
        act_r = act_r[act_any]
    else:
        act_f = np.zeros(0, dtype=bool)
        act_r = np.zeros(0, dtype=bool)

    x_sub = torch.from_numpy(rt["x_tab_all"][global_sub_nodes]).float()
    return {
        "node_index": int(node_index),
        "tx_id": int(rt["tx_ids_all"][node_index]),
        "time_step": t_step,
        "target_local": t_loc,
        "global_sub_nodes": global_sub_nodes,
        "x_sub": x_sub,
        "edge_index_sub": ei_sub,
        "active_fwd_mask": act_f,
        "active_rev_mask": act_r,
    }


def run_elliptic_live_inference(
    rt: Dict[str, Any],
    tx_id: int,
    model_choice: str = ELLIPTIC_MODEL_CHOICES[0],
) -> Dict[str, Any]:
    """Run live frozen-model inference on any Elliptic `txId` under strict temporal prefix `<= t`."""
    if int(tx_id) not in rt["tx_to_node"]:
        raise KeyError(f"Elliptic Transaction ID {tx_id} not found in dataset.")

    t0 = time.perf_counter()
    nid = int(rt["tx_to_node"][int(tx_id)])
    t_step = int(rt["ts_all"][nid])
    y_val = int(rt["y_all"][nid])
    gt_label = "Illicit" if y_val == 1 else ("Licit" if y_val == 0 else "Unknown")
    split_name = "Train (1–30)" if t_step <= 30 else ("Validation (31–34)" if t_step <= 34 else "Historical Test (35–49)")

    import torch

    x_row = rt["x_tab_all"][[nid]]
    sub = _extract_2hop_subgraph_at_step(rt, nid)
    dev = rt["device"]
    with _ELLIPTIC_INFERENCE_LOCK:
        p_rf = float(rt["rf_model"].predict_proba(x_row)[0, 1])
        p_xgb = float(rt["xgb_model"].predict_proba(x_row)[0, 1])
        with torch.no_grad():
            logits = rt["diff_sage"].forward_subgraph(sub["x_sub"].to(dev), sub["edge_index_sub"].to(dev))[sub["target_local"]]
            p_sage = float(torch.softmax(logits, dim=-1)[1].item())

    tri_w = rt["tri_manifest"]["fusion_weights"]
    w_rf, w_xgb, w_sage = float(tri_w["w_rf"]), float(tri_w["w_xgb"]), float(tri_w["w_sage"])
    th_tri = float(rt["tri_manifest"]["classification_threshold"])
    p_tri = w_rf * p_rf + w_xgb * p_xgb + w_sage * p_sage

    rfs_w = rt["rfs_manifest"]["fusion_weights"]
    w_rf2, w_sage2 = float(rfs_w["w_rf"]), float(rfs_w["alpha_sage"])
    th_rfs = float(rt["rfs_manifest"]["classification_threshold"])
    p_rfs = w_rf2 * p_rf + w_sage2 * p_sage

    if model_choice == ELLIPTIC_MODEL_CHOICES[0]:
        active_prob, active_th, active_bundle = p_tri, th_tri, rt["tri_manifest"]["bundle_id"]
    elif model_choice == ELLIPTIC_MODEL_CHOICES[1]:
        active_prob, active_th, active_bundle = p_rfs, th_rfs, rt["rfs_manifest"]["bundle_id"]
    elif model_choice == ELLIPTIC_MODEL_CHOICES[2]:
        active_prob, active_th, active_bundle = p_rf, rt["rf_threshold"], rt["tri_manifest"]["bundle_id"]
    elif model_choice == ELLIPTIC_MODEL_CHOICES[3]:
        active_prob, active_th, active_bundle = p_xgb, rt["xgb_threshold"], rt["tri_manifest"]["bundle_id"]
    else:
        active_prob, active_th, active_bundle = p_sage, rt["sage_threshold"], rt["tri_manifest"]["bundle_id"]

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    saved = rt["saved_lookup"].get(nid)

    return {
        "tx_id": int(tx_id),
        "node_index": nid,
        "time_step": t_step,
        "split": split_name,
        "ground_truth_status": gt_label,
        "is_unknown_ground_truth": bool(y_val == -1),
        "selected_model": model_choice,
        "active_bundle_id": active_bundle,
        "active_probability": active_prob,
        "active_threshold": active_th,
        "predicted_class": "Illicit" if active_prob >= active_th else "Licit",
        "components": {
            "p_rf": p_rf,
            "p_xgb": p_xgb,
            "p_sage": p_sage,
            "p_tri_fusion": p_tri,
            "p_rf_bidir_sage": p_rfs,
            "tri_weights": {"w_rf": w_rf, "w_xgb": w_xgb, "w_sage": w_sage},
            "tri_threshold": th_tri,
            "rfs_weights": {"w_rf": w_rf2, "w_sage": w_sage2},
            "rfs_threshold": th_rfs,
        },
        "saved_artifact_available": saved is not None,
        "saved_tri_fusion_prob": saved["p_tri_fusion"] if saved is not None else None,
        "live_vs_saved_abs_diff": abs(p_tri - saved["p_tri_fusion"]) if saved is not None else None,
        "subgraph_nodes_2hop": int(len(sub["global_sub_nodes"])),
        "subgraph_active_edges": int(sub["edge_index_sub"].size(1)),
        "inference_latency_ms": round(elapsed_ms, 3),
    }


@st.cache_data(show_spinner=False)
def load_phase5_elliptic_fidelity_csvs() -> Dict[str, pd.DataFrame]:
    """Load ONLY the lightweight Phase 5 XAI evaluation CSVs (avoids reading multi-MB parquets)."""
    return {
        "feature_fidelity": pd.read_csv(FINAL_XAI_DIR / "evaluation" / "feature_fidelity_results.csv"),
        "edge_fidelity": pd.read_csv(FINAL_XAI_DIR / "evaluation" / "edge_fidelity_results.csv"),
    }


@st.cache_data(show_spinner=False)
def load_phase5_elliptic_xai_tables() -> Dict[str, Any]:
    """Load precomputed Phase 5 Elliptic XAI artifacts (read-only)."""
    ell_dir = FINAL_XAI_DIR / "elliptic"
    fid = load_phase5_elliptic_fidelity_csvs()
    return {
        "rf_global": pd.read_csv(ell_dir / "elliptic_rf_shap_global.csv"),
        "xgb_global": pd.read_csv(ell_dir / "elliptic_xgb_shap_global.csv"),
        "rf_local": pd.read_parquet(ell_dir / "elliptic_rf_shap_local.parquet"),
        "xgb_local": pd.read_parquet(ell_dir / "elliptic_xgb_shap_local.parquet"),
        "gnn_local": pd.read_parquet(ell_dir / "elliptic_gnn_explanations.parquet"),
        "fusion_local": pd.read_parquet(ell_dir / "elliptic_fusion_explanations.parquet"),
        "feature_fidelity": fid["feature_fidelity"],
        "edge_fidelity": fid["edge_fidelity"],
    }


def generate_on_demand_elliptic_xai(rt: Dict[str, Any], tx_id: int, ig_steps: int = 32) -> Dict[str, Any]:
    """Compute & cache Phase 5 XAI (RF/XGB TreeSHAP + BiDir-SAGE Feature IG & Directional Edge IG) for any `txId`."""
    import torch
    from phase5_xai.cache_manager import canonical_json_sha256

    nid = int(rt["tx_to_node"][int(tx_id)])
    sub = _extract_2hop_subgraph_at_step(rt, nid)
    ctx_hash = canonical_json_sha256(
        {"nodes": sub["global_sub_nodes"].tolist(), "edges": sub["edge_index_sub"].tolist()}
    )

    def _compute() -> Dict[str, Any]:
        x_row_f32 = rt["x_tab_all"][[nid]]
        x_row_f64 = x_row_f32.astype(np.float64)

        explainers = get_cached_elliptic_shap_explainers(
            device_key=str(rt.get("device_key", "cpu")),
            bundle_version=str(rt.get("bundle_version", DEFAULT_ELLIPTIC_BUNDLE_VERSION)),
            seed=int(rt.get("seed", DEFAULT_ELLIPTIC_SEED)),
        )
        e_rf = explainers["e_rf"]
        e_xgb = explainers["e_xgb"]

        with _ELLIPTIC_INFERENCE_LOCK:
            # 1. RF probability TreeSHAP (cached explainer)
            raw_rf = e_rf.shap_values(x_row_f32)
            sv_rf = (raw_rf[1][0] if isinstance(raw_rf, list) else raw_rf[0, :, 1]).astype(np.float64)
            base_rf = float(np.asarray(e_rf.expected_value).reshape(-1)[1])
            p_rf = float(rt["rf_model"].predict_proba(x_row_f32)[0, 1])

            # 2. XGB interventional probability TreeSHAP (cached explainer)
            sv_xgb = np.asarray(e_xgb.shap_values(x_row_f64)[0], dtype=np.float64)
            base_xgb = float(np.asarray(e_xgb.expected_value).reshape(-1)[0])
            p_xgb = float(rt["xgb_model"].predict_proba(x_row_f32)[0, 1])

            # 3. BiDir-GraphSAGE Feature IG + Official Directional Edge IG
            dev = rt["device"]
            xs = sub["x_sub"].to(dev)
            ei = sub["edge_index_sub"].to(dev)
            t_loc = sub["target_local"]
            n_edges = int(ei.size(1))

            with torch.no_grad():
                p_sage = float(torch.softmax(rt["diff_sage"].forward_subgraph(xs, ei)[t_loc], dim=-1)[1].item())
                p_no_e = float(
                    torch.softmax(rt["diff_sage"].forward_subgraph(xs, ei.new_empty((2, 0)))[t_loc], dim=-1)[1].item()
                )

            gl_n, gl_w = np.polynomial.legendre.leggauss(int(ig_steps))
            alphas = 0.5 * (gl_n + 1.0)
            weights = 0.5 * gl_w

            xt_orig = xs[t_loc].detach()
            gf_acc = torch.zeros_like(xt_orig)
            for a, w in zip(alphas, weights):
                x_s = xs.detach().clone()
                xv = (float(a) * xt_orig).detach().requires_grad_(True)
                x_s[t_loc] = xv
                out_p = torch.softmax(rt["diff_sage"].forward_subgraph(x_s, ei)[t_loc], dim=-1)[1]
                (g,) = torch.autograd.grad(out_p, xv)
                gf_acc = gf_acc + float(w) * g.detach()
            ig_feat = (xt_orig * gf_acc).cpu().numpy().astype(np.float64)

            edge_rows: List[Dict[str, Any]] = []
            if n_edges > 0:
                g_fwd_acc = torch.zeros(n_edges, device=dev)
                g_rev_acc = torch.zeros(n_edges, device=dev)
                for a, w in zip(alphas, weights):
                    mf = torch.full((n_edges,), float(a), device=dev, requires_grad=True)
                    mr = torch.full((n_edges,), float(a), device=dev, requires_grad=True)
                    out_p = torch.softmax(
                        rt["diff_sage"].forward_subgraph(xs, ei, edge_mask_fwd=mf, edge_mask_rev=mr, denom_mode="fixed_full_degree")[t_loc],
                        dim=-1,
                    )[1]
                    gf, gr = torch.autograd.grad(out_p, (mf, mr))
                    g_fwd_acc = g_fwd_acc + float(w) * gf.detach()
                    g_rev_acc = g_rev_acc + float(w) * gr.detach()
                ig_ef = g_fwd_acc.cpu().numpy().astype(np.float64)
                ig_er = g_rev_acc.cpu().numpy().astype(np.float64)
                ei_np = sub["edge_index_sub"].numpy()
                gnodes = sub["global_sub_nodes"]
                for i_e in range(n_edges):
                    u_g, v_g = int(gnodes[ei_np[0, i_e]]), int(gnodes[ei_np[1, i_e]])
                    edge_rows.append(
                        {
                            "original_utxo_source_node": u_g,
                            "original_utxo_target_node": v_g,
                            "original_utxo_source_txid": int(rt["tx_ids_all"][u_g]),
                            "original_utxo_target_txid": int(rt["tx_ids_all"][v_g]),
                            "ig_fwd_prob_attr": float(ig_ef[i_e]),
                            "ig_rev_prob_attr": float(ig_er[i_e]),
                            "ig_net_signed_prob_attr": float(ig_ef[i_e] + ig_er[i_e]),
                            "ig_agg_abs_prob_attr": float(abs(ig_ef[i_e]) + abs(ig_er[i_e])),
                        }
                    )

        tri_w = rt["tri_manifest"]["fusion_weights"]
        w_rf, w_xgb, w_sage = float(tri_w["w_rf"]), float(tri_w["w_xgb"]), float(tri_w["w_sage"])
        th = float(rt["tri_manifest"]["classification_threshold"])
        p_fus = w_rf * p_rf + w_xgb * p_xgb + w_sage * p_sage

        return {
            "tx_id": int(tx_id),
            "node_index": nid,
            "time_step": int(sub["time_step"]),
            "p_rf": p_rf,
            "p_xgb": p_xgb,
            "p_sage": p_sage,
            "p_sage_no_edges": p_no_e,
            "p_tri_fusion": p_fus,
            "threshold": th,
            "w_rf": w_rf,
            "w_xgb": w_xgb,
            "w_sage": w_sage,
            "base_rf": base_rf,
            "base_xgb": base_xgb,
            "sv_rf": sv_rf.tolist(),
            "sv_xgb": sv_xgb.tolist(),
            "tab_weighted_shap": (w_rf * sv_rf + w_xgb * sv_xgb).tolist(),
            "ig_feat_sage": ig_feat.tolist(),
            "directional_edges": edge_rows,
            "rf_additivity_err": float(abs((base_rf + np.sum(sv_rf)) - p_rf)),
            "xgb_additivity_err": float(abs((base_xgb + np.sum(sv_xgb)) - p_xgb)),
        }

    payload, hit, elapsed_ms, ckey = rt["cache"].get_or_compute(
        _compute,
        model_bundle_id=rt["tri_manifest"]["bundle_id"],
        model_hash=rt["tri_manifest"]["model_hashes"]["sage_pt_sha256"],
        dataset_schema_version="elliptic-af-nots-165",
        entity_id=str(nid),
        prediction_cutoff=f"time_step<={sub['time_step']}",
        graph_context_hash=ctx_hash,
        explainer_config={"ig_steps": int(ig_steps), "method": "on_demand_phase6"},
        explanation_method="elliptic_trifusion_shap_and_directional_edge_ig",
        explainer_seed=42,
        num_subgraph_nodes=int(len(sub["global_sub_nodes"])),
        num_subgraph_edges=int(sub["edge_index_sub"].size(1)),
    )
    out = dict(payload)
    out["cache_hit"] = hit
    out["elapsed_ms"] = round(elapsed_ms, 3)
    out["cache_key"] = ckey
    return out


@st.cache_data(show_spinner=False)
def load_elliptic_analytics_tables() -> Dict[str, Any]:
    """Load real Elliptic ablation, error correction, and regime drift CSV tables."""
    tables: Dict[str, Any] = {}
    for key, p in [
        ("ablation_summary", FINAL_ABLATION_DIR / "ablation_summary.csv"),
        ("graph_ablation", FINAL_ABLATION_DIR / "graph_ablation_summary.csv"),
        ("error_correction", FINAL_ABLATION_DIR / "error_correction_summary.csv"),
        ("regime_drift", ROOT / "results" / "performance_improvement" / "stage5_regime_drift_summary.csv"),
        ("stage4_summary", ROOT / "results" / "performance_improvement" / "stage4_5_summary_table.csv"),
    ]:
        tables[key] = pd.read_csv(p) if p.is_file() else pd.DataFrame()
    tables["weber_comparison"] = pd.DataFrame(WEBER_2019_REFERENCE_TABLE)
    return tables
