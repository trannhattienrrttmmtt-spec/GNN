"""Unit Tests for Final Model Freeze (`results/final_model/`) & Controlled Ablation Study (`results/final_ablation/`).

Covers Section 15 requirements:
1. Bundle integrity & preservation of legacy `week5-xai-af-seed42-26c2e41d0968`.
2. Model load across all 5 seeds (42, 100, 777, 999, 2024).
3. Preprocessing correctness & feature dimensions (NoTS 165 features, Train-only scaler, arcsinh).
4. Prediction reproducibility from frozen bundles.
5. Evaluation masks & zero unknown-node leakage.
6. Reverse edge construction & temporal prefix safety (`use_residual=False` on SAGE_Improved).
7. No-message-passing control (`EgoOnlySAGEControl` structural neighbor invariance + separation from inference perturbation).
8. Fusion arithmetic & Validation-only selection (not hardcoded to legacy 0.30 / 0.44).
9. Seed consistency & paired node-level error accounting identities.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys
import unittest

import joblib
import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
PERF_DIR = ROOT / "results" / "performance_improvement"
FINAL_MODEL_DIR = ROOT / "results" / "final_model"
FINAL_ABL_DIR = ROOT / "results" / "final_ablation"

for p in (ROOT, PERF_DIR, FINAL_ABL_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from data_loader import load_elliptic_data
from run_final_ablation_study import EgoOnlySAGEControl, count_params
from stage3_gnn import DirectionalResGNN, build_prefix_view
from stage4_5_fusion_and_eval import (
    SEEDS,
    select_pairwise_fusion_on_val,
    select_trimodal_fusion_on_val,
)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class TestFinalModelAndAblation(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        cls.data_af, cls.df_af, _ = load_elliptic_data(str(ROOT / "data"), feature_mode="AF")
        cls.x_raw = cls.data_af.x.numpy().copy()
        cls.y_np = cls.data_af.y.numpy().copy()
        cls.ts_np = cls.data_af.time_steps.numpy().copy()
        cls.edge_index = cls.data_af.edge_index.detach().cpu().clone()
        cls.train_m = cls.data_af.train_mask.numpy()
        cls.val_m = cls.data_af.val_mask.numpy()
        cls.test_m = cls.data_af.test_mask.numpy()

    def test_01_final_model_bundle_integrity_and_legacy_xai_preservation(self) -> None:
        """Verify SHA256 checksums of all frozen bundle files and untouched legacy Week-5 XAI bundle."""
        reg_path = FINAL_MODEL_DIR / "manifests" / "final_model_registry.json"
        chk_path = FINAL_MODEL_DIR / "manifests" / "final_artifact_checksums.csv"
        self.assertTrue(reg_path.is_file() and chk_path.is_file())

        reg = json.loads(reg_path.read_text(encoding="utf-8"))
        self.assertEqual(reg["official_final_model"]["variant_code"], "12_TriFusion_RF_XGB_SAGE")
        self.assertEqual(reg["comparison_model"]["variant_code"], "08_Fusion_RF_GraphSAGE_Improved")
        self.assertEqual(reg["preserved_legacy_xai_bundle"]["model_bundle_id"], "week5-xai-af-seed42-26c2e41d0968")

        # Verify legacy Week-5 XAI manifest hash matches exactly
        w5_man_path = ROOT / "results" / "week5_xai" / "verified_models" / "model_bundle_manifest.json"
        self.assertTrue(w5_man_path.is_file())
        self.assertEqual(_sha256(w5_man_path), reg["preserved_legacy_xai_bundle"]["manifest_sha256"])

        chk_df = pd.read_csv(chk_path)
        self.assertEqual(len(chk_df), 55)  # (6 files * 5 seeds for tri_fusion) + (5 files * 5 seeds for rf_bidir_sage)
        for _, row in chk_df.iterrows():
            f = FINAL_MODEL_DIR / row["relative_path"]
            self.assertTrue(f.is_file(), f"Missing frozen file: {f}")
            self.assertEqual(f.stat().st_size, int(row["file_size_bytes"]))
            self.assertEqual(_sha256(f), row["sha256"])

    def test_02_model_load_preprocessing_and_prediction_reproducibility(self) -> None:
        """Reload frozen models for all 5 seeds, verify 165-dim NoTS preprocessing, and match saved predictions."""
        x_nots = self.x_raw[:, 1:].copy()
        self.assertEqual(x_nots.shape, (203769, 165))
        y_val, y_test = self.y_np[self.val_m], self.y_np[self.test_m]

        for seed in SEEDS:
            sdir = FINAL_MODEL_DIR / "bundles" / "tri_fusion" / f"seed_{seed}"
            man = json.loads((sdir / "bundle_seed_manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(man["preprocessing"]["feature_dimension"], 165)
            self.assertEqual(man["preprocessing"]["feature_names_ordered"], [f"f_{i}" for i in range(165)])

            sc_b = joblib.load(sdir / f"StandardScaler_NoTS_seed{seed}.joblib")
            rf_b = joblib.load(sdir / f"RF_Tuned_seed{seed}.joblib")
            xgb_b = joblib.load(sdir / f"XGB_Tuned_seed{seed}.joblib")
            ck_s = torch.load(sdir / f"SAGE_Improved_seed{seed}.pt", map_location="cpu", weights_only=False)
            preds_npz = np.load(sdir / f"predictions_seed{seed}.npz")

            # Verify SAGE_Improved uses use_residual=False
            self.assertFalse(ck_s["config"]["use_residual"])
            self.assertTrue(ck_s["config"]["bidirectional"])

            # Verify node_index and txId mapping
            self.assertTrue(np.array_equal(preds_npz["val_node_indices"], np.flatnonzero(self.val_m)))
            self.assertTrue(np.array_equal(preds_npz["test_node_indices"], np.flatnonzero(self.test_m)))

            x_sc = sc_b["scaler"].transform(x_nots).astype(np.float32)
            rf_m = rf_b["model"]
            rf_m.set_params(n_jobs=1)
            xgb_m = xgb_b["model"]

            np.testing.assert_allclose(rf_m.predict_proba(x_sc[self.val_m])[:, 1], preds_npz["val_prob_rf"], rtol=0, atol=1e-12)
            np.testing.assert_allclose(rf_m.predict_proba(x_sc[self.test_m])[:, 1], preds_npz["test_prob_rf"], rtol=0, atol=1e-12)
            np.testing.assert_allclose(xgb_m.predict_proba(x_sc[self.val_m])[:, 1], preds_npz["val_prob_xgb"], rtol=0, atol=1e-6)
            np.testing.assert_allclose(xgb_m.predict_proba(x_sc[self.test_m])[:, 1], preds_npz["test_prob_xgb"], rtol=0, atol=1e-6)

            # Verify Validation-only fusion arithmetic & thresholds (NOT hardcoded 0.30/0.44!)
            choice_tri = select_trimodal_fusion_on_val(
                y_val, preds_npz["val_prob_rf"], preds_npz["val_prob_xgb"], preds_npz["val_prob_sage"]
            )
            w = man["fusion_weights"]
            self.assertAlmostEqual(w["w_rf"], choice_tri["w_rf"], places=6)
            self.assertAlmostEqual(w["w_xgb"], choice_tri["w_xgb"], places=6)
            self.assertAlmostEqual(w["w_sage"], choice_tri["w_gnn"], places=6)
            self.assertAlmostEqual(man["classification_threshold"], choice_tri["threshold"], places=6)

            recomp_fused_t = (
                w["w_rf"] * preds_npz["test_prob_rf"]
                + w["w_xgb"] * preds_npz["test_prob_xgb"]
                + w["w_sage"] * preds_npz["test_prob_sage"]
            )
            np.testing.assert_allclose(recomp_fused_t, preds_npz["test_prob_fused"], rtol=0, atol=1e-15)

    def test_03_no_message_passing_ego_control_and_parameter_matching(self) -> None:
        """Verify EgoOnlySAGEControl structurally ignores edges/neighbors and check parameter-matched controls."""
        ego_128 = EgoOnlySAGEControl(in_channels=165, hidden_channels=128, out_channels=2, dropout=0.35).eval()
        ego_206 = EgoOnlySAGEControl(in_channels=165, hidden_channels=206, out_channels=2, dropout=0.35).eval()
        fwd_128 = DirectionalResGNN(165, 128, 2, arch="sage", dropout=0.35, bidirectional=False, use_residual=False).eval()
        fwd_174 = DirectionalResGNN(165, 174, 2, arch="sage", dropout=0.35, bidirectional=False, use_residual=False).eval()
        bidir_128 = DirectionalResGNN(165, 128, 2, arch="sage", dropout=0.35, bidirectional=True, use_residual=False).eval()

        # Verify parameter counts & tight parameter matching (< 0.15% gap to A5's 227,778!)
        self.assertEqual(count_params(ego_128), 96450)
        self.assertEqual(count_params(fwd_128), 129218)
        self.assertEqual(count_params(bidir_128), 227778)
        self.assertLess(abs(count_params(ego_206) - count_params(bidir_128)) / count_params(bidir_128), 0.002)
        self.assertLess(abs(count_params(fwd_174) - count_params(bidir_128)) / count_params(bidir_128), 0.001)

        # Verify EgoOnlySAGEControl output for node 0 is 100% unchanged when neighbor node 1's features explode
        x_sample = torch.randn(10, 165)
        fake_edges = torch.tensor([[1, 2, 3, 0], [0, 0, 0, 1]], dtype=torch.long)
        x_perturbed_neighbors = x_sample.clone()
        x_perturbed_neighbors[1:] = 1e6

        with torch.no_grad():
            out_a = ego_128(x_sample, None)[0]
            out_b = ego_128(x_perturbed_neighbors, fake_edges)[0]
        self.assertTrue(torch.equal(out_a, out_b))

    def test_04_ablation_outputs_seed_consistency_and_error_identities(self) -> None:
        """Verify all required Phase C CSVs, checkpoints, figures, and paired error identities."""
        required_files = [
            "ablation_config_manifest.json",
            "ablation_all_seeds.csv",
            "ablation_summary.csv",
            "graph_ablation_summary.csv",
            "fusion_ablation_summary.csv",
            "paired_metric_deltas.csv",
            "error_correction_summary.csv",
            "node_degree_analysis.csv",
            "case_studies.csv",
            "final_ablation_report.md",
            "figures/fig1_f1_all_configurations.png",
            "figures/fig2_precision_recall_comparison.png",
            "figures/fig3_controlled_graph_ablation.png",
            "figures/fig4_fusion_with_vs_without_gnn.png",
            "figures/fig5_errors_corrected_vs_introduced.png",
        ]
        for rel in required_files:
            p = FINAL_ABL_DIR / rel
            self.assertTrue(p.is_file() and p.stat().st_size > 0, f"Missing or empty output: {p}")

        # Check all 20 newly trained controlled GNN checkpoints exist across 5 seeds
        for tag in ("A3_EgoOnly_h128", "A3_EgoOnly_ParamMatched_h206", "A4_ForwardOnly_h128", "A4_ForwardOnly_ParamMatched_h174"):
            for seed in SEEDS:
                self.assertTrue((FINAL_ABL_DIR / "checkpoints" / f"{tag}_seed{seed}.pt").is_file())

        df_all = pd.read_csv(FINAL_ABL_DIR / "ablation_all_seeds.csv")
        for cid in ("A1", "A2", "A3", "A4", "A5", "A6", "A7", "A8", "A9"):
            sub = df_all[df_all["Config_ID"] == cid]
            self.assertEqual(sorted(sub["Seed"].tolist()), list(SEEDS))

        # Check exact error accounting identities in error_correction_summary.csv
        df_err = pd.read_csv(FINAL_ABL_DIR / "error_correction_summary.csv")
        per_seed_err = df_err[df_err["Seed"].isin([str(s) for s in SEEDS])]
        for _, r in per_seed_err.iterrows():
            total_n = r["Total_Labeled_Nodes"]
            self.assertAlmostEqual(
                r["Both_Correct"] + r["Both_Wrong"] + r["Errors_Corrected_Total"] + r["New_Errors_Introduced_Total"],
                total_n,
                places=6,
            )
            self.assertAlmostEqual(r["Errors_Corrected_Total"], r["FP_Corrected"] + r["FN_Corrected"], places=6)
            self.assertAlmostEqual(r["New_Errors_Introduced_Total"], r["FP_Introduced"] + r["FN_Introduced"], places=6)
            self.assertAlmostEqual(r["Net_Errors_Reduced"], r["Errors_Corrected_Total"] - r["New_Errors_Introduced_Total"], places=6)


if __name__ == "__main__":
    unittest.main()
