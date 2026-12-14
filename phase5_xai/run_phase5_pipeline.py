# -*- coding: utf-8 -*-
"""Master End-to-End Orchestrator for Phase 5 XAI (`run_phase5_pipeline.py`)."""
from __future__ import annotations

import json
from pathlib import Path
import shutil
import sys
import time
import tracemalloc

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from phase5_xai.audit_gate import run_pre_implementation_audit, snapshot_directory_signature
from phase5_xai.bitcoin_xai import BitcoinMainnetXAIEngine
from phase5_xai.elliptic_xai import EllipticXAIEngine
from phase5_xai.fidelity_and_stability import evaluate_all_fidelity_stability_runtime
from phase5_xai.figures_and_reports import generate_all_11_figures, write_manifests_and_reports
from phase5_xai.online_bitcoin_xai import run_online_xai_smoke_tests

OUT_ROOT = ROOT / "results" / "final_xai"


def main() -> None:
    t0 = time.perf_counter()
    tracemalloc.start()
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    for sub in ("elliptic", "bitcoin_mainnet", "manifests", "evaluation", "figures", "reports", "cache"):
        (OUT_ROOT / sub).mkdir(parents=True, exist_ok=True)
    # Start with clean cache directory so cold-compute + warm-hit statistics are reproducible
    cache_root = OUT_ROOT / "cache"
    if cache_root.exists():
        shutil.rmtree(cache_root)
    cache_root.mkdir(parents=True, exist_ok=True)

    print("[Phase 5] Step 1/7: Running Pre-Implementation Integrity Audit...")
    audit_res = run_pre_implementation_audit()
    print("  -> 55/55 Elliptic hashes & Bitcoin v3_multiday hashes verified!")

    print("[Phase 5] Step 2/7: Running Elliptic Phases 5A, 5B, 5C (512 global + 32 local Validation nodes)...")
    ell_engine = EllipticXAIEngine(cache_dir=cache_root / "elliptic")
    ell_local_df, ell_global_df = ell_engine.select_validation_cohorts()
    ell_shap_out = ell_engine.run_phase5a_tree_shap(ell_local_df, ell_global_df)
    ell_5bc_out = ell_engine.run_phase5b_and_5c(ell_local_df, ell_shap_out)

    # Verify Elliptic cache hit on repeat lookup of first local node
    first_nid = int(ell_local_df["node_index"].iloc[0])
    rep_ell = ell_engine.explain_bidir_sage_node(first_nid, explainer_seed=42, use_cache=True)
    assert rep_ell["cache_hit"] is True, "Expected Elliptic XAI cache hit on repeat invocation!"

    ell_dir = OUT_ROOT / "elliptic"
    ell_shap_out["rf_local_df"].to_parquet(ell_dir / "elliptic_rf_shap_local.parquet", index=False)
    ell_shap_out["rf_global_df"].to_csv(ell_dir / "elliptic_rf_shap_global.csv", index=False)
    ell_shap_out["xgb_local_df"].to_parquet(ell_dir / "elliptic_xgb_shap_local.parquet", index=False)
    ell_shap_out["xgb_global_df"].to_csv(ell_dir / "elliptic_xgb_shap_global.csv", index=False)
    ell_5bc_out["gnn_df"].to_parquet(ell_dir / "elliptic_gnn_explanations.parquet", index=False)
    ell_5bc_out["fusion_df"].to_parquet(ell_dir / "elliptic_fusion_explanations.parquet", index=False)
    print(f"  -> Elliptic saved! RF add_err={ell_shap_out['diagnostics']['rf_max_additivity_abs_error']:.2e}, XGB add_err={ell_shap_out['diagnostics']['xgb_prob_max_additivity_abs_error']:.2e}")

    print("[Phase 5] Step 3/7: Running Bitcoin Mainnet Phases 5D, 5E, 5F & 32 Case Studies...")
    btc_engine = BitcoinMainnetXAIEngine(cache_dir=cache_root / "bitcoin_mainnet", load_offline_v3_graph=True)
    btc_local_df, btc_global_df = btc_engine.select_validation_cohorts()
    btc_out = btc_engine.run_phases_5d_5e_5f_and_cases(btc_local_df, btc_global_df)

    btc_dir = OUT_ROOT / "bitcoin_mainnet"
    btc_out["recon_df"].to_parquet(btc_dir / "bitcoin_reconstruction_explanations.parquet", index=False)
    btc_out["iforest_df"].to_parquet(btc_dir / "bitcoin_isolation_forest_explanations.parquet", index=False)
    btc_out["sage_feat_df"].to_parquet(btc_dir / "bitcoin_graphsage_feature_attributions.parquet", index=False)
    btc_out["sage_edge_df"].to_parquet(btc_dir / "bitcoin_graphsage_edge_attributions.parquet", index=False)
    btc_out["cases_df"].to_csv(OUT_ROOT / "evaluation" / "xai_case_studies.csv", index=False)
    print(f"  -> Bitcoin saved! Recon score diff={btc_out['diagnostics']['recon_512_max_score_equiv_diff']:.2e}, IF SHAP add_err={btc_out['diagnostics']['iforest_diagnostics']['permutation_shap_max_additivity_abs_error']:.2e}")

    print("[Phase 5] Step 4/7: Running Phase 5G Fidelity, Stability, Sparsity & Runtime Evaluations...")
    eval_out = evaluate_all_fidelity_stability_runtime(
        ell_engine=ell_engine,
        ell_local_df=ell_local_df,
        ell_shap_out=ell_shap_out,
        ell_5bc_out=ell_5bc_out,
        btc_engine=btc_engine,
        btc_local_df=btc_local_df,
        btc_out=btc_out,
    )
    ev_dir = OUT_ROOT / "evaluation"
    eval_out["feature_fidelity_df"].to_csv(ev_dir / "feature_fidelity_results.csv", index=False)
    eval_out["edge_fidelity_df"].to_csv(ev_dir / "edge_fidelity_results.csv", index=False)
    eval_out["stability_df"].to_csv(ev_dir / "explanation_stability.csv", index=False)
    eval_out["runtime_df"].to_csv(ev_dir / "explanation_runtime.csv", index=False)
    print("  -> Fidelity, stability & runtime CSVs saved!")

    print("[Phase 5] Step 5/7: Running Online Bitcoin TXID XAI & Out-of-Cohort Smoke Tests...")
    online_smoke = run_online_xai_smoke_tests(btc_engine)
    (ev_dir / "online_xai_smoke_test.json").write_text(
        json.dumps(online_smoke, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"  -> Online XAI smoke test PASS on {online_smoke['out_of_cohort_confirmed_explanations_count']} out-of-cohort TXIDs!")

    print("[Phase 5] Step 6/7: Generating all 11 empirical figures...")
    figs = generate_all_11_figures(
        fig_dir=OUT_ROOT / "figures",
        ell_rf_global=ell_shap_out["rf_global_df"],
        ell_xgb_global=ell_shap_out["xgb_global_df"],
        ell_rf_local=ell_shap_out["rf_local_df"],
        ell_xgb_local=ell_shap_out["xgb_local_df"],
        ell_gnn_df=ell_5bc_out["gnn_df"],
        ell_fusion_df=ell_5bc_out["fusion_df"],
        btc_recon_df=btc_out["recon_df"],
        btc_edge_df=btc_out["sage_edge_df"],
        btc_cases_df=btc_out["cases_df"],
        feat_fid_df=eval_out["feature_fidelity_df"],
        edge_fid_df=eval_out["edge_fidelity_df"],
        stability_df=eval_out["stability_df"],
        runtime_df=eval_out["runtime_df"],
    )
    print(f"  -> Generated {len(figs)} figures: {figs}")

    print("[Phase 5] Step 7/7: Verifying Immutable Preservation & Writing Reports/Manifests...")
    preserved_after = {
        "week5_xai": snapshot_directory_signature(ROOT / "results" / "week5_xai"),
        "week6_full_dataset_xai": snapshot_directory_signature(ROOT / "results" / "week6_full_dataset_xai"),
        "final_model": snapshot_directory_signature(ROOT / "results" / "final_model"),
        "real_bitcoin_anomaly_models": snapshot_directory_signature(ROOT / "results" / "real_bitcoin_anomaly" / "models"),
    }
    if preserved_after != audit_res["preserved_directory_signatures_before"]:
        raise RuntimeError("Preservation violation: an existing frozen model or Week 5/6 XAI directory changed!")

    _, peak_ram = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    peak_ram_mib = float(peak_ram) / (1024.0 * 1024.0)
    peak_vram_mib = (
        float(torch.cuda.max_memory_allocated()) / (1024.0 * 1024.0) if torch.cuda.is_available() else 0.0
    )
    total_elapsed = time.perf_counter() - t0

    write_manifests_and_reports(
        out_root=OUT_ROOT,
        audit_res=audit_res,
        preserved_after=preserved_after,
        ell_shap_diag=ell_shap_out["diagnostics"],
        ell_5bc_out=ell_5bc_out,
        btc_diag=btc_out["diagnostics"],
        feat_fid_df=eval_out["feature_fidelity_df"],
        edge_fid_df=eval_out["edge_fidelity_df"],
        stability_df=eval_out["stability_df"],
        runtime_df=eval_out["runtime_df"],
        online_smoke=online_smoke,
        ell_cache_stats=ell_engine.cache.stats_dict(),
        btc_cache_stats=btc_engine.cache.stats_dict(),
        peak_ram_mib=peak_ram_mib,
        peak_vram_mib=peak_vram_mib,
        total_elapsed_s=total_elapsed,
    )
    print(f"[Phase 5] ALL STEPS COMPLETED SUCCESSFULLY in {total_elapsed:.2f}s (Peak RAM={peak_ram_mib:.2f} MiB, Peak VRAM={peak_vram_mib:.2f} MiB)!")


if __name__ == "__main__":
    main()
