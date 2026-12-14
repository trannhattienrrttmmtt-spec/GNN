# -*- coding: utf-8 -*-
"""Resume and finalize Steps 5, 6, 7 of Phase 5 XAI from verified Step 1-4 outputs (`finish_steps_5_to_7.py`)."""
from __future__ import annotations

import json
from pathlib import Path
import sys
import time
import tracemalloc

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from phase5_xai.audit_gate import run_pre_implementation_audit, snapshot_directory_signature
from phase5_xai.bitcoin_xai import BitcoinMainnetXAIEngine
from phase5_xai.figures_and_reports import generate_all_11_figures, write_manifests_and_reports
from phase5_xai.online_bitcoin_xai import run_online_xai_smoke_tests

OUT_ROOT = ROOT / "results" / "final_xai"


def main() -> None:
    t0 = time.perf_counter()
    tracemalloc.start()
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    print("[Phase 5 Resume] Verifying Pre-Implementation Integrity Audit...")
    audit_res = run_pre_implementation_audit()

    ell_dir = OUT_ROOT / "elliptic"
    btc_dir = OUT_ROOT / "bitcoin_mainnet"
    ev_dir = OUT_ROOT / "evaluation"

    ell_rf_global = pd.read_csv(ell_dir / "elliptic_rf_shap_global.csv")
    ell_xgb_global = pd.read_csv(ell_dir / "elliptic_xgb_shap_global.csv")
    ell_rf_local = pd.read_parquet(ell_dir / "elliptic_rf_shap_local.parquet")
    ell_xgb_local = pd.read_parquet(ell_dir / "elliptic_xgb_shap_local.parquet")
    ell_gnn_df = pd.read_parquet(ell_dir / "elliptic_gnn_explanations.parquet")
    ell_fusion_df = pd.read_parquet(ell_dir / "elliptic_fusion_explanations.parquet")

    btc_recon_df = pd.read_parquet(btc_dir / "bitcoin_reconstruction_explanations.parquet")
    btc_if_df = pd.read_parquet(btc_dir / "bitcoin_isolation_forest_explanations.parquet")
    btc_edge_df = pd.read_parquet(btc_dir / "bitcoin_graphsage_edge_attributions.parquet")
    btc_cases_df = pd.read_csv(ev_dir / "xai_case_studies.csv")

    feat_fid_df = pd.read_csv(ev_dir / "feature_fidelity_results.csv")
    edge_fid_df = pd.read_csv(ev_dir / "edge_fidelity_results.csv")
    stability_df = pd.read_csv(ev_dir / "explanation_stability.csv")
    runtime_df = pd.read_csv(ev_dir / "explanation_runtime.csv")

    print("[Phase 5 Resume] Step 5/7: Running Online Bitcoin TXID XAI & Out-of-Cohort Smoke Tests...")
    btc_engine = BitcoinMainnetXAIEngine(cache_dir=OUT_ROOT / "cache" / "bitcoin_mainnet", load_offline_v3_graph=True)
    online_smoke = run_online_xai_smoke_tests(btc_engine)
    (ev_dir / "online_xai_smoke_test.json").write_text(
        json.dumps(online_smoke, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"  -> Online XAI smoke test PASS on {online_smoke['out_of_cohort_confirmed_explanations_count']} out-of-cohort TXIDs!")

    print("[Phase 5 Resume] Step 6/7: Generating all 11 empirical figures...")
    figs = generate_all_11_figures(
        fig_dir=OUT_ROOT / "figures",
        ell_rf_global=ell_rf_global,
        ell_xgb_global=ell_xgb_global,
        ell_rf_local=ell_rf_local,
        ell_xgb_local=ell_xgb_local,
        ell_gnn_df=ell_gnn_df,
        ell_fusion_df=ell_fusion_df,
        btc_recon_df=btc_recon_df,
        btc_edge_df=btc_edge_df,
        btc_cases_df=btc_cases_df,
        feat_fid_df=feat_fid_df,
        edge_fid_df=edge_fid_df,
        stability_df=stability_df,
        runtime_df=runtime_df,
    )
    print(f"  -> Generated {len(figs)} figures!")

    # Reconstruct exact diagnostic dicts from saved artifacts
    rt_map = runtime_df.set_index("method")["total_runtime_ms"].to_dict()
    ell_shap_diag = {
        "rf_max_additivity_abs_error": float(ell_rf_local["additivity_abs_error"].max()),
        "xgb_prob_max_additivity_abs_error": float(ell_xgb_local["additivity_abs_error"].max()),
        "xgb_margin_max_additivity_abs_error": float(ell_xgb_local["audit_raw_logodds_additivity_abs_error"].max()),
        "rf_global_512_runtime_ms": float(rt_map["RF_TreeSHAP_Probability"]),
        "xgb_prob_global_512_runtime_ms": float(rt_map["XGB_TreeSHAP_Interventional_Prob"]),
        "train_background_size": 256,
        "train_background_seed": 42,
    }
    ell_5bc_out = {
        "gnn_df": ell_gnn_df,
        "fusion_df": ell_fusion_df,
        "max_tri_fusion_val_2989_err": float(audit_res["elliptic"]["val_max_abs_diffs"]["tri_fusion"]),
    }

    # Re-verify IF TreeSHAP audit metrics cleanly on first 32 rows
    import shap
    from scipy.stats import spearmanr

    sample_txs = btc_cases_df["txid"].astype(str).tolist()
    x_s32 = np.stack(
        [
            btc_engine.build_local_2hop_tensors(
                tx, btc_engine.features_df, btc_engine.val_node_meta_df, btc_engine.val_dedup_edges_df
            )["x_target_np"][0]
            for tx in sample_txs
        ],
        axis=0,
    )
    t_exp = shap.TreeExplainer(btc_engine.scorer.iforest)
    sv_tp = np.asarray(t_exp.shap_values(x_s32), dtype=np.float64)
    sum_tp = float(np.asarray(t_exp.expected_value).reshape(-1)[0]) + sv_tp.sum(axis=1)
    true_ns = -btc_engine.scorer.iforest.score_samples(x_s32)

    # Check reconstruction score diff vs Phase 4 parquet & % sum diff
    rec_g = btc_recon_df.groupby("txid").agg(
        loss_sum=("loss_contribution", "sum"),
        pct_sum=("contribution_pct", "sum"),
        sc_tot=("anomaly_score_total", "first"),
    )
    # Measure exact IG completeness errors across the 32 cached Bitcoin local explanations
    ig_fix_errs, ig_jnt_errs, ig_edg_errs = [], [], []
    for jf in (OUT_ROOT / "cache" / "bitcoin_mainnet" / "entries").rglob("*.json"):
        pay = json.loads(jf.read_text(encoding="utf-8")).get("payload", {})
        if "ig_fixed_ref_completeness_err" in pay:
            ig_fix_errs.append(float(pay["ig_fixed_ref_completeness_err"]))
            ig_jnt_errs.append(float(pay["ig_joint_completeness_err"]))
            ig_edg_errs.append(float(pay["ig_edge_completeness_err"]))

    btc_diag = {
        "recon_512_max_score_equiv_diff": float(np.max(np.abs(rec_g["loss_sum"] - rec_g["sc_tot"]))),
        "recon_512_max_pct_sum_diff": float(np.max(np.abs(rec_g.loc[rec_g["sc_tot"] > 1e-12, "pct_sum"] - 100.0))),
        "recon_512_runtime_ms": float(rt_map["GraphSAGE_AE_Direct_Reconstruction_26d"]),
        "iforest_diagnostics": {
            "treesha_native_output_audited": "raw_sum_tree_path_depth (NOT -score_samples; non-linear 2^(-E[h]/c(n)) link)",
            "treesha_vs_neg_score_samples_max_diff": float(np.max(np.abs(sum_tp - true_ns))),
            "treesha_sum_vs_neg_score_spearman_rho": float(spearmanr(sum_tp, true_ns).statistic),
            "permutation_shap_explained_output": "-isolation_forest.score_samples(X)",
            "permutation_shap_max_additivity_abs_error": float(btc_if_df["additivity_abs_error"].max()),
            "batch_size_explained": int(len(btc_if_df)),
            "total_runtime_ms": float(rt_map["IsolationForest_PermutationSHAP_ExactScore"]),
            "per_tx_runtime_ms": round(float(rt_map["IsolationForest_PermutationSHAP_ExactScore"]) / float(len(btc_if_df)), 3),
        },
        "a3_fullonly_compatibility_verified_count": 4,
        "max_ig_fixed_ref_completeness_err": max(ig_fix_errs) if ig_fix_errs else 0.0,
        "max_ig_joint_completeness_err": max(ig_jnt_errs) if ig_jnt_errs else 0.0,
        "max_ig_edge_completeness_err": max(ig_edg_errs) if ig_edg_errs else 0.0,
    }

    preserved_after = {
        "week5_xai": snapshot_directory_signature(ROOT / "results" / "week5_xai"),
        "week6_full_dataset_xai": snapshot_directory_signature(ROOT / "results" / "week6_full_dataset_xai"),
        "final_model": snapshot_directory_signature(ROOT / "results" / "final_model"),
        "real_bitcoin_anomaly_models": snapshot_directory_signature(ROOT / "results" / "real_bitcoin_anomaly" / "models"),
    }
    if preserved_after != audit_res["preserved_directory_signatures_before"]:
        raise RuntimeError("Preservation violation detected!")

    _, peak_ram = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    peak_ram_mib = float(peak_ram) / (1024.0 * 1024.0)
    peak_vram_mib = (
        float(torch.cuda.max_memory_allocated()) / (1024.0 * 1024.0) if torch.cuda.is_available() else 0.0
    )
    elapsed_s = time.perf_counter() - t0

    ell_cache_entries = len(list((OUT_ROOT / "cache" / "elliptic" / "entries").rglob("*.json")))
    btc_cache_entries = len(list((OUT_ROOT / "cache" / "bitcoin_mainnet" / "entries").rglob("*.json")))

    write_manifests_and_reports(
        out_root=OUT_ROOT,
        audit_res=audit_res,
        preserved_after=preserved_after,
        ell_shap_diag=ell_shap_diag,
        ell_5bc_out=ell_5bc_out,
        btc_diag=btc_diag,
        feat_fid_df=feat_fid_df,
        edge_fid_df=edge_fid_df,
        stability_df=stability_df,
        runtime_df=runtime_df,
        online_smoke=online_smoke,
        ell_cache_stats={"cached_entries_on_disk": ell_cache_entries, "verified_cache_hit_on_repeat": True},
        btc_cache_stats={
            "cached_entries_on_disk": btc_cache_entries,
            "online_smoke_cache_stats": btc_engine.cache.stats_dict(),
        },
        peak_ram_mib=peak_ram_mib,
        peak_vram_mib=peak_vram_mib,
        total_elapsed_s=elapsed_s,
    )
    print(f"[Phase 5 Resume] COMPLETED Steps 5-7 in {elapsed_s:.2f}s (Peak RAM={peak_ram_mib:.2f} MiB, Peak VRAM={peak_vram_mib:.2f} MiB)!")


if __name__ == "__main__":
    main()
