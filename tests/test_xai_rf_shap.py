"""Regression checks for the generated RF AF Tree SHAP Validation bundle."""
import hashlib
import json
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import shap

import xai_rf_shap
from xai_verified_bundle import sha256_file


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/week5_xai/shap"
BUNDLE = ROOT / "results/week5_xai/verified_models"


class VerifiedRFShapTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.manifest = json.loads((BUNDLE / "model_bundle_manifest.json").read_text(encoding="utf-8"))
        cls.local = pd.read_csv(OUT / "shap_local_explanations.csv")
        cls.global_importance = pd.read_csv(OUT / "shap_global_feature_importance.csv")
        cls.additivity = pd.read_csv(OUT / "shap_additivity_check.csv")
        cls.comparison = pd.read_csv(OUT / "shap_gat_feature_comparison.csv")

    def test_dependency_import_and_versions(self):
        self.assertEqual(shap.__version__, "0.46.0")
        self.assertEqual(np.__version__, "1.26.4")
        self.assertEqual(xai_rf_shap.sklearn.__version__, "1.6.1")

    def test_verified_rf_artifact_hash(self):
        rf_path = BUNDLE / self.manifest["artifacts"]["rf"]["copied_path"]
        self.assertEqual(sha256_file(rf_path), self.manifest["artifacts"]["rf"]["sha256"])

    def test_illicit_class_mapping(self):
        self.assertEqual(self.manifest["data_and_inference"]["class_mapping"]["Illicit"], 1)
        self.assertEqual(self.manifest["artifacts"]["rf"]["classes"], [0, 1])

    def test_recreated_locked_validation_vector(self):
        ctx = xai_rf_shap.load_verified_validation_inputs()
        self.assertEqual(len(ctx["val_nodes"]), self.manifest["data_and_inference"]["validation_rows"])
        self.assertEqual(ctx["prediction_vector_sha256"], self.manifest["prediction_vectors"]["p_rf_illicit"])

    def test_local_and_global_output_dimensions(self):
        self.assertEqual(self.local["node_index"].nunique(), 16)
        self.assertEqual(len(self.local), 16 * 166)
        self.assertTrue((self.local.groupby("node_index").size() == 166).all())
        self.assertEqual(len(self.global_importance), 166)
        self.assertEqual(self.comparison["node_index"].nunique(), 16)

    def test_shap_values_finite_and_additivity(self):
        values = self.local["shap_value_illicit_probability"].to_numpy(dtype=np.float64)
        self.assertTrue(np.isfinite(values).all())
        self.assertTrue(self.additivity["pass"].astype(bool).all())
        self.assertLessEqual(float(self.additivity["absolute_error"].max()), xai_rf_shap.ADDITIVITY_TOLERANCE)
        self.assertTrue(np.isfinite(self.additivity["reconstructed_output_probability"].to_numpy()).all())

    def test_global_ranking_consistency(self):
        ranks = self.global_importance.sort_values("rank")
        self.assertEqual(ranks["rank"].tolist(), list(range(1, 167)))
        values = ranks["mean_abs_shap_illicit_probability"].to_numpy(dtype=np.float64)
        self.assertTrue(np.isfinite(values).all())
        self.assertTrue(np.all(values[:-1] >= values[1:]))
        self.assertEqual(int(ranks["is_top_20"].sum()), 20)

    def test_gnnexplainer_node_mapping(self):
        selected = pd.read_csv(ROOT / "results/week5_xai/gnnexplainer/selected_validation_nodes.csv")
        local_ids = np.sort(self.local["node_index"].unique())
        self.assertTrue(np.array_equal(local_ids, np.sort(selected["node_index"].to_numpy(dtype=np.int64))))
        expected_tx = selected.set_index("node_index")["transaction_id"].to_dict()
        observed_tx = self.local.groupby("node_index")["transaction_id"].first().to_dict()
        self.assertEqual(expected_tx, observed_tx)

    def test_fixed_late_fusion_components(self):
        self.assertTrue(np.allclose(
            self.comparison["rf_weighted_probability_component"].to_numpy()
            + self.comparison["gat_weighted_probability_component"].to_numpy(),
            self.comparison["p_fusion_illicit"].to_numpy(), rtol=0, atol=1e-15,
        ))
        self.assertTrue(np.allclose(self.comparison["fusion_alpha_gat"].to_numpy(), 0.30, rtol=0, atol=1e-15))
        self.assertTrue(np.allclose(self.comparison["fusion_threshold"].to_numpy(), 0.44, rtol=0, atol=1e-15))

    def test_required_plots_and_report_exist(self):
        self.assertTrue((OUT / "shap_validation_report.md").is_file())
        self.assertTrue((OUT / "shap_summary.png").is_file())
        self.assertGreaterEqual(len(list((OUT / "shap_waterfall_examples").glob("waterfall_node_*.png"))), 1)


if __name__ == "__main__":
    unittest.main()
