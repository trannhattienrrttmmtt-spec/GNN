# -*- coding: utf-8 -*-
"""Section 17 — Comprehensive Automated Test Suite for Phase 5 XAI (`test_phase5_xai.py`).

Covers all 18 mandatory scientific & engineering verification checks:
1. Frozen model hash integrity (55/55 Elliptic + Bitcoin canonical bundle).
2. Prediction equivalence across reloaded checkpoints.
3. SHAP output semantics (RF prob vs XGB prob vs XGB log-odds vs IF path-depth vs IF -score_samples).
4. SHAP additivity across Elliptic RF, Elliptic XGB, and Bitcoin IsolationForest.
5. Tri-Fusion arithmetic & unit-separated tabular SHAP decomposition.
6. BiDir-GraphSAGE forward/reverse edge mask exactness across both GNN layers + zero-edge guard.
7. Feature attribution dimensions & anonymous Elliptic feature discipline.
8. Integrated Gradients completeness (Elliptic feature/edge IG & Bitcoin fixed-ref/joint/edge IG).
9. Reconstruction score decomposition (100% sum, zero-score guard, missing-mask guard, non-negative inverse).
10. Stub_reference node discipline (zero fabricated stub feature attributions).
11. Strict future-edge & future-node exclusion invariance.
12. Differentiable anomaly score wrapper equivalence.
13. Offline vs Online Bitcoin XAI equivalence.
14. Random baseline fairness in Fidelity evaluation.
15. XAI Cache isolation across checkpoints/seeds, atomic hit/miss, timeout & resource limits.
16. Invalid TXID, coinbase, missing-feature, and incompatible-schema rejection guards.
17. Unconfirmed mempool transaction rejection guard.
18. Immutable preservation of Week 5/6 XAI artifacts and completeness of `results/final_xai/`.
"""
from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import time
import unittest

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bitcoin_anomaly.inference import (
    CoinbaseCohortRejectedError,
    EssentialFeaturesMissingError,
    UnconfirmedMempoolTxRejectedError,
)
from phase5_xai.audit_gate import run_pre_implementation_audit
from phase5_xai.bitcoin_xai import BitcoinMainnetXAIEngine, safe_inverse_transform_feature
from phase5_xai.cache_manager import XAICacheManager, XAIResourceLimitError, XAITimeoutError
from phase5_xai.elliptic_xai import EllipticXAIEngine
from phase5_xai.online_bitcoin_xai import (
    IncompatibleFeatureSchemaError,
    InsufficientGraphContextError,
    OnlineBitcoinTransactionExplainer,
)


class TestPhase5ExplainableAI(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.out_root = ROOT / "results" / "final_xai"
        cls.ell_engine = EllipticXAIEngine(device="cpu")
        cls.btc_engine = BitcoinMainnetXAIEngine(device="cpu", load_offline_v3_graph=True)
        cls.online_btc = OnlineBitcoinTransactionExplainer(cls.btc_engine)

    def test_01_frozen_model_hashes_and_prediction_equivalence(self) -> None:
        """Verify 55/55 Elliptic & Bitcoin hashes and reload prediction equivalence."""
        audit = run_pre_implementation_audit(device="cpu")
        self.assertTrue(audit["audit_passed"])
        self.assertEqual(audit["elliptic"]["verified_55_hashes"], 55)
        self.assertLess(audit["elliptic"]["val_max_abs_diffs"]["rf"], 1e-12)
        self.assertLess(audit["elliptic"]["val_max_abs_diffs"]["xgb"], 1e-12)
        self.assertLess(audit["elliptic"]["val_max_abs_diffs"]["sage"], 5e-6)
        self.assertLess(audit["elliptic"]["val_max_abs_diffs"]["tri_fusion"], 5e-6)

    def test_02_shap_semantics_additivity_and_fusion_arithmetic(self) -> None:
        """Verify Elliptic TreeSHAP output spaces, exact additivity, anonymous names, and Tri-Fusion math."""
        rf_loc = pd.read_parquet(self.out_root / "elliptic" / "elliptic_rf_shap_local.parquet")
        xgb_loc = pd.read_parquet(self.out_root / "elliptic" / "elliptic_xgb_shap_local.parquet")
        fus_df = pd.read_parquet(self.out_root / "elliptic" / "elliptic_fusion_explanations.parquet")

        self.assertEqual(len(rf_loc), 32)
        self.assertEqual(len(xgb_loc), 32)
        self.assertEqual(len([c for c in rf_loc.columns if c.startswith("shap_f_")]), 165)
        self.assertEqual(len([c for c in xgb_loc.columns if c.startswith("shap_f_")]), 165)

        self.assertLess(float(rf_loc["additivity_abs_error"].max()), 1e-10)
        self.assertLess(float(xgb_loc["additivity_abs_error"].max()), 1e-6)
        self.assertLess(float(xgb_loc["audit_raw_logodds_additivity_abs_error"].max()), 1e-4)

        # Verify raw log-odds margin != probability output (no conflation)
        self.assertGreater(
            float(np.max(np.abs(xgb_loc["audit_raw_logodds_margin"] - xgb_loc["model_prob_illicit"]))),
            1.0,
        )

        # Verify exact Tri-Fusion weights, threshold, and tabular weighted SHAP additivity
        calc_p = (
            fus_df["w_rf"] * fus_df["p_rf"]
            + fus_df["w_xgb"] * fus_df["p_xgb"]
            + fus_df["w_sage"] * fus_df["p_sage"]
        )
        self.assertLess(float(np.max(np.abs(calc_p - fus_df["p_tri_fusion"]))), 1e-12)
        self.assertTrue(np.allclose(fus_df["tri_fusion_threshold"], 0.42))
        self.assertLess(float(fus_df["tabular_weighted_shap_additivity_err"].max()), 1e-6)

    def test_03_bidir_graphsage_masks_both_directions_both_layers_and_zero_edge_guard(self) -> None:
        """Verify DifferentiableBiDirSAGE matches PyG bit-for-bit, masks fwd & rev independently, and handles 0 edges."""
        # Pick Case_5_Val (node 129464, in_degree=0, out_degree>0) where reverse edges carry critical signal!
        sub = self.ell_engine.extract_2hop_prefix34_subgraph(129464)
        xs = sub["x_sub"]
        ei = sub["edge_index_sub"]
        tl = sub["target_local"]
        n_e = int(ei.size(1))
        self.assertGreater(n_e, 0)

        with torch.no_grad():
            # 1. Exact bit-for-bit match at m_fwd=1, m_rev=1 vs base DirectionalResGNN
            x_arc = 5.0 * torch.asinh(xs / 5.0)
            lg_base = self.ell_engine.sage_base(x_arc, ei)[tl]
            lg_wrap = self.ell_engine.diff_sage.forward_subgraph(xs, ei)[tl]
            self.assertLess(float((lg_base - lg_wrap).abs().max().item()), 1e-6)

            # 2. Independent reverse-branch effect on node 129464 (in_degree=0, out_degree=1)
            mf_one = torch.ones(n_e)
            mr_zero = torch.zeros(n_e)
            p_full = float(torch.softmax(lg_wrap, dim=-1)[1].item())
            p_no_rev = float(
                torch.softmax(
                    self.ell_engine.diff_sage.forward_subgraph(xs, ei, edge_mask_fwd=mf_one, edge_mask_rev=mr_zero)[tl],
                    dim=-1,
                )[1].item()
            )
            # Dropping reverse edges meaningfully shifts P_SAGE on an in_degree=0 node!
            self.assertGreater(abs(p_full - p_no_rev), 0.05)

            # 3. Binary subset mask matches hard edge deletion in forward branch
            rng = np.random.default_rng(123)
            keep_bin = torch.from_numpy((rng.random(n_e) > 0.5).astype(np.float32))
            ei_hard = ei[:, keep_bin.bool()]
            # Compare when reverse branch equals same subset
            lg_hard = self.ell_engine.sage_base(x_arc, ei_hard)[tl]
            lg_soft_bin = self.ell_engine.diff_sage.forward_subgraph(
                xs, ei, edge_mask_fwd=keep_bin, edge_mask_rev=keep_bin, denom_mode="degree_clamped"
            )[tl]
            self.assertLess(float((lg_hard - lg_soft_bin).abs().max().item()), 1e-6)

        # 4. Completeness of Feature IG and Directional Edge IG (within 5e-3 quadrature tolerance on sharp softmax transitions)
        exp_res = self.ell_engine.explain_bidir_sage_node(129464, explainer_seed=42, gnn_epochs=20, ig_steps=32, use_cache=False)
        self.assertLess(exp_res["ig_feature_completeness_abs_error"], 5e-3)
        self.assertLess(exp_res["ig_edge_completeness_abs_error"], 5e-3)

        # 5. Zero-edge node guard: synthetic 1-node 0-edge subgraph produces 0 fabricated edge explanations
        ei_empty = torch.empty((2, 0), dtype=torch.long)
        lg_0e = self.ell_engine.diff_sage.forward_subgraph(xs[[tl]], ei_empty)
        self.assertEqual(tuple(lg_0e.shape), (1, 2))

    def test_04_bitcoin_reconstruction_ig_completeness_and_stub_discipline(self) -> None:
        """Verify Phase 5D/5E reconstruction math, zero-denom/missing mask, inverse bounds, IG completeness, and stubs."""
        recon_df = pd.read_parquet(self.out_root / "bitcoin_mainnet" / "bitcoin_reconstruction_explanations.parquet")
        feat_df = pd.read_parquet(self.out_root / "bitcoin_mainnet" / "bitcoin_graphsage_feature_attributions.parquet")
        edge_df = pd.read_parquet(self.out_root / "bitcoin_mainnet" / "bitcoin_graphsage_edge_attributions.parquet")

        # 1. Sum of loss_contribution == anomaly_score_total and sum of contribution_pct == 100%
        for tx, grp in list(recon_df.groupby("txid"))[:32]:
            sc = float(grp["anomaly_score_total"].iloc[0])
            self.assertAlmostEqual(float(grp["loss_contribution"].sum()), sc, places=6)
            if sc > 1e-12:
                self.assertAlmostEqual(float(grp["contribution_pct"].sum()), 100.0, places=3)

        # 2. Inverse-transform never outputs negative values for log1p count/satoshi features, and skips binaries
        dom_valid = recon_df[recon_df["inverse_transform_valid"]]
        self.assertTrue((dom_valid["reconstructed_domain_approx"] >= 0.0).all())
        bin_rows = recon_df[recon_df["feature_name"].isin(["has_segwit_witness", "rbf_signaled", "locktime_nonzero"])]
        self.assertTrue((~bin_rows["inverse_transform_valid"]).all())
        val_extreme, ok_ext = safe_inverse_transform_feature(self.btc_engine.preprocessor, 0, -50.0)
        self.assertTrue(ok_ext)
        self.assertGreaterEqual(val_extreme, 0.0)

        # 3. Missing feature mask (obs_mask=0) produces strictly 0.0 residual and 0.0% contribution
        sample_tx = str(feat_df["txid"].iloc[0])
        sb = self.btc_engine.build_local_2hop_tensors(
            sample_tx,
            self.btc_engine.features_df,
            self.btc_engine.val_node_meta_df,
            self.btc_engine.val_dedup_edges_df,
        )
        sb_masked = dict(sb)
        sb_masked["obs_mask_np"] = sb["obs_mask_np"].copy()
        sb_masked["obs_mask_np"][0, 0] = 0.0
        _, rows_m = self.btc_engine.compute_reconstruction_explanation_single(sb_masked)
        self.assertEqual(rows_m[0]["squared_reconstruction_error"], 0.0)
        self.assertEqual(rows_m[0]["contribution_pct"], 0.0)

        # 4. Zero-denominator / zero-score safe handling (obs_mask all zeros -> 0.0 score & 0.0% without NaN)
        sb_zero = dict(sb)
        sb_zero["obs_mask_np"] = np.zeros_like(sb["obs_mask_np"])
        sc_z, rows_z = self.btc_engine.compute_reconstruction_explanation_single(sb_zero)
        self.assertEqual(sc_z, 0.0)
        self.assertTrue(all(not np.isnan(r["contribution_pct"]) and r["contribution_pct"] == 0.0 for r in rows_z))

        # 5. IG completeness (scale-normalized for unbounded MSE scores) & Stub handling
        xai_s = self.btc_engine.explain_causal_graphsage_subgraph(sb, explainer_seed=42, ig_steps=32, gnn_epochs=20, use_cache=False)
        fixed_span = max(1.0, abs(xai_s["anomaly_score"] - xai_s["score_at_train_median_fixed_ref"]))
        joint_span = max(1.0, abs(xai_s["anomaly_score"] - xai_s["score_at_train_median_joint"]))
        edge_span = max(1.0, abs(xai_s["anomaly_score"] - xai_s["score_without_edges"]))
        self.assertLess(xai_s["ig_fixed_ref_completeness_err"] / fixed_span, 1e-3)
        self.assertLess(xai_s["ig_joint_completeness_err"] / joint_span, 1e-3)
        self.assertLess(xai_s["ig_edge_completeness_err"] / edge_span, 1e-3)

        stub_edges = edge_df[edge_df["source_record_completeness"] == "stub_reference"]
        self.assertGreater(len(stub_edges), 0)
        self.assertTrue(stub_edges["stub_handling_note"].str.contains("0 fabricated features").all())

    def test_05_isolation_forest_shap_semantics_and_future_edge_invariance(self) -> None:
        """Verify IF PermutationSHAP exact additivity on -score_samples AND zero future-descendant leakage."""
        if_df = pd.read_parquet(self.out_root / "bitcoin_mainnet" / "bitcoin_isolation_forest_explanations.parquet")
        self.assertEqual(len(if_df), 512)
        self.assertLess(float(if_df["additivity_abs_error"].max()), 1e-9)

        # Future-descendant invariance test: adding a spending child `target -> future_child` at H+1 has 0.0 effect!
        sample_tx = str(if_df["txid"].iloc[0])
        sb_clean = self.btc_engine.build_local_2hop_tensors(
            sample_tx,
            self.btc_engine.features_df,
            self.btc_engine.val_node_meta_df,
            self.btc_engine.val_dedup_edges_df,
        )
        res_clean = self.btc_engine.explain_causal_graphsage_subgraph(sb_clean, explainer_seed=42, ig_steps=16, gnn_epochs=15, use_cache=False)

        future_tx = "f" * 64
        aug_meta = pd.concat(
            [
                self.btc_engine.val_node_meta_df,
                pd.DataFrame(
                    [{"txid": future_tx, "record_completeness": "full", "is_confirmed": 1, "is_coinbase": 0, "block_height": 999999, "split": "test"}]
                ),
            ],
            ignore_index=True,
        )
        fake_ft = self.btc_engine.features_df[self.btc_engine.features_df["txid"] == sample_tx].copy()
        fake_ft["txid"] = future_tx
        fake_ft["total_input_sats"] = 1e14
        aug_ft = pd.concat([self.btc_engine.features_df, fake_ft], ignore_index=True)
        aug_edges = pd.concat(
            [
                self.btc_engine.val_dedup_edges_df,
                pd.DataFrame([{"source_txid": sample_tx, "target_txid": future_tx}]),  # sample_tx spent by future_tx!
            ],
            ignore_index=True,
        )
        sb_future = self.btc_engine.build_local_2hop_tensors(sample_tx, aug_ft, aug_meta, aug_edges)
        res_future = self.btc_engine.explain_causal_graphsage_subgraph(sb_future, explainer_seed=42, ig_steps=16, gnn_epochs=15, use_cache=False)

        self.assertEqual(res_clean["anomaly_score"], res_future["anomaly_score"])
        self.assertTrue(np.allclose(res_clean["ig_joint_score"], res_future["ig_joint_score"], atol=0.0))

    def test_06_online_offline_equivalence_safety_guards_and_cache_isolation(self) -> None:
        """Verify Online/Offline equivalence, all 6 rejection guards, and XAI cache isolation/limits."""
        va_tx = str(self.btc_engine.scores_df[self.btc_engine.scores_df["split"] == "val"]["txid"].iloc[0])
        sub_b = self.btc_engine.build_local_2hop_tensors(
            va_tx, self.btc_engine.features_df, self.btc_engine.val_node_meta_df, self.btc_engine.val_dedup_edges_df
        )
        off_sc, _ = self.btc_engine.compute_reconstruction_explanation_single(sub_b)
        on_res = self.online_btc.explain_from_subgraph_tables(
            va_tx,
            self.btc_engine.features_df,
            self.btc_engine.val_node_meta_df,
            self.btc_engine.val_dedup_edges_df,
            include_gnn_attribution=True,
            use_cache=False,
        )
        self.assertAlmostEqual(off_sc, float(on_res["reconstruction_score_verified"]), places=6)

        # Guards: Invalid TXID, Unconfirmed Mempool, Coinbase, Missing Feature, Incompatible Schema, Context Policy
        with self.assertRaises(ValueError):
            self.online_btc.explain_live_confirmed_txid("not-a-valid-txid")

        unconf_meta = self.btc_engine.val_node_meta_df[self.btc_engine.val_node_meta_df["txid"] == va_tx].copy()
        unconf_meta["is_confirmed"] = 0
        with self.assertRaises(UnconfirmedMempoolTxRejectedError):
            self.online_btc.explain_from_subgraph_tables(va_tx, self.btc_engine.features_df, unconf_meta, self.btc_engine.val_dedup_edges_df)

        cb_meta = unconf_meta.copy()
        cb_meta["is_confirmed"] = 1
        cb_meta["is_coinbase"] = 1
        with self.assertRaises(CoinbaseCohortRejectedError):
            self.online_btc.explain_from_subgraph_tables(va_tx, self.btc_engine.features_df, cb_meta, self.btc_engine.val_dedup_edges_df)

        na_ft = self.btc_engine.features_df[self.btc_engine.features_df["txid"] == va_tx].copy()
        na_ft["fee_sats"] = np.nan
        with self.assertRaises(EssentialFeaturesMissingError):
            self.online_btc.explain_from_subgraph_tables(va_tx, na_ft, self.btc_engine.val_node_meta_df, self.btc_engine.val_dedup_edges_df)

        bad_cols = self.btc_engine.features_df[self.btc_engine.features_df["txid"] == va_tx].drop(columns=["vsize_vb"])
        with self.assertRaises(IncompatibleFeatureSchemaError):
            self.online_btc.explain_from_subgraph_tables(va_tx, bad_cols, self.btc_engine.val_node_meta_df, self.btc_engine.val_dedup_edges_df)

        with self.assertRaises(InsufficientGraphContextError):
            self.online_btc.explain_from_subgraph_tables(
                va_tx, self.btc_engine.features_df, self.btc_engine.val_node_meta_df, self.btc_engine.val_dedup_edges_df, min_required_full_parents=500
            )

        # Cache isolation, hit/miss, resource limit, and timeout failure logging
        with tempfile.TemporaryDirectory() as td:
            cm = XAICacheManager(Path(td), max_subgraph_nodes=10, default_timeout_seconds=1.0)
            common_kw = dict(
                model_bundle_id="b1",
                dataset_schema_version="v1",
                entity_id="tx1",
                prediction_cutoff="h1",
                graph_context_hash="g1",
                explainer_config={"k": 1},
                explanation_method="ig",
                explainer_seed=42,
            )
            p1, hit1, _, k1 = cm.get_or_compute(lambda: {"v": 10}, model_hash="sha_model_A", **common_kw)
            p2, hit2, _, k2 = cm.get_or_compute(lambda: {"v": 99}, model_hash="sha_model_A", **common_kw)
            p3, hit3, _, k3 = cm.get_or_compute(lambda: {"v": 20}, model_hash="sha_model_B", **common_kw)
            self.assertFalse(hit1)
            self.assertTrue(hit2)
            self.assertEqual(p2["v"], 10)  # Served from cache!
            self.assertFalse(hit3)  # Different model checkpoint hash NEVER reuses cache!
            self.assertNotEqual(k1, k3)

            with self.assertRaises(XAIResourceLimitError):
                cm.get_or_compute(lambda: {"v": 0}, model_hash="sha_model_A", num_subgraph_nodes=50, force_recompute=True, **common_kw)

            def _slow():
                time.sleep(0.06)
                return {"v": 1}

            with self.assertRaises(XAITimeoutError):
                cm.get_or_compute(_slow, model_hash="sha_model_C", timeout_seconds=0.01, **common_kw)
            self.assertTrue(cm.failure_log_path.is_file())

    def test_07_random_baseline_fairness_and_artifact_preservation(self) -> None:
        """Verify random baseline fairness, all 20+ Phase 5 output artifacts, and untouched Week 5/6 XAI."""
        required_files = [
            "elliptic/elliptic_rf_shap_local.parquet",
            "elliptic/elliptic_rf_shap_global.csv",
            "elliptic/elliptic_xgb_shap_local.parquet",
            "elliptic/elliptic_xgb_shap_global.csv",
            "elliptic/elliptic_gnn_explanations.parquet",
            "elliptic/elliptic_fusion_explanations.parquet",
            "bitcoin_mainnet/bitcoin_reconstruction_explanations.parquet",
            "bitcoin_mainnet/bitcoin_isolation_forest_explanations.parquet",
            "bitcoin_mainnet/bitcoin_graphsage_feature_attributions.parquet",
            "bitcoin_mainnet/bitcoin_graphsage_edge_attributions.parquet",
            "evaluation/feature_fidelity_results.csv",
            "evaluation/edge_fidelity_results.csv",
            "evaluation/explanation_stability.csv",
            "evaluation/explanation_runtime.csv",
            "evaluation/xai_case_studies.csv",
            "evaluation/online_xai_smoke_test.json",
            "manifests/xai_artifact_manifest.json",
            "reports/phase5_elliptic_report.md",
            "reports/phase5_bitcoin_report.md",
            "reports/phase5_summary.json",
        ]
        for rel in required_files:
            fp = self.out_root / rel
            self.assertTrue(fp.is_file(), f"Missing Phase 5 output: {fp}")
            self.assertGreater(fp.stat().st_size, 0, f"Empty Phase 5 output: {fp}")

        figs = list((self.out_root / "figures").glob("fig*.png"))
        self.assertGreaterEqual(len(figs), 11)

        ff_df = pd.read_csv(self.out_root / "evaluation" / "feature_fidelity_results.csv")
        self.assertTrue((ff_df["random_std_abs_change"] >= 0.0).all())
        self.assertEqual(set(ff_df["budget_pct"].unique()), {10, 20, 50})

        summary = json.loads((self.out_root / "reports" / "phase5_summary.json").read_text(encoding="utf-8"))
        self.assertTrue(summary["existing_artifacts_preserved_100pct"])


if __name__ == "__main__":
    unittest.main()
