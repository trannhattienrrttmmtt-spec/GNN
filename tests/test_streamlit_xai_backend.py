"""Integrity and transaction-mapping tests for the Streamlit XAI backend."""
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from streamlit_xai_backend import (
    ALPHA,
    EXPECTED_BUNDLE_ID,
    FUSION_THRESHOLD,
    artifact_signature,
    get_transaction_record,
    load_verified_xai_bundle,
)
from xai_verified_bundle import sha256_file, sha256_probability_vector


ROOT = Path(__file__).resolve().parents[1]


class StreamlitXaiBackendTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bundle = load_verified_xai_bundle(ROOT)

    def test_bundle_integrity_and_model_hashes(self):
        manifest = self.bundle["manifest"]
        self.assertEqual(manifest["model_bundle_id"], EXPECTED_BUNDLE_ID)
        for kind, model in (("rf", "rf"), ("gat", "gat")):
            artifact = manifest["artifacts"][kind]
            path = ROOT / "results/week5_xai/verified_models" / artifact["copied_path"]
            self.assertEqual(sha256_file(path), artifact["sha256"])
        self.assertEqual(self.bundle["rf_model"].__class__.__name__, "RandomForestClassifier")
        self.assertEqual(self.bundle["gat_metadata"]["feature_mode"], "AF")

    def test_saved_probability_vectors_and_fusion_arithmetic(self):
        val = self.bundle["validation"]
        manifest = self.bundle["manifest"]
        self.assertEqual(len(val), manifest["data_and_inference"]["validation_rows"])
        self.assertEqual(
            sha256_probability_vector(val["p_rf_illicit"].to_numpy(dtype=np.float64)),
            manifest["prediction_vectors"]["p_rf_illicit"],
        )
        expected = (1 - ALPHA) * val["p_rf_illicit"].to_numpy() + ALPHA * val["p_gat_illicit"].to_numpy()
        self.assertTrue(np.allclose(expected, val["p_fusion_illicit"].to_numpy(), rtol=0, atol=1e-15))
        self.assertTrue(np.array_equal((expected >= FUSION_THRESHOLD).astype(int), val["fusion_predicted_class"].to_numpy()))

    def test_transaction_node_time_mapping(self):
        val = self.bundle["validation"]
        for row in val.iloc[[0, len(val) // 2, -1]].itertuples(index=False):
            record = get_transaction_record(self.bundle, int(row.transaction_id))
            self.assertEqual(record["node_index"], int(row.node_index))
            self.assertEqual(record["time_step"], int(row.time_step))

    def test_saved_shap_and_gnn_explanations_match_transaction(self):
        node = sorted(self.bundle["gnn_by_node"])[0]
        txid = self.bundle["node_to_tx"][node]
        record = get_transaction_record(self.bundle, txid)
        self.assertIsNotNone(record["shap"])
        self.assertEqual(record["shap"]["transaction_id"].nunique(), 1)
        self.assertEqual(int(record["shap"]["transaction_id"].iloc[0]), txid)
        self.assertIsNotNone(record["gnn"])
        self.assertEqual(int(record["gnn"]["transaction_id"]), txid)

    def test_fusion_component_explanation_mapping_and_threshold(self):
        row = self.bundle["fusion_components"].iloc[0]
        record = get_transaction_record(self.bundle, int(row["transaction_id"]))
        self.assertEqual(record["node_index"], int(row["node_index"]))
        component = record["fusion_component"]
        self.assertAlmostEqual(component["rf_weighted_probability_component"] + component["gat_weighted_probability_component"], component["p_fusion_illicit_saved"], places=15)
        self.assertEqual(component["fusion_threshold"], FUSION_THRESHOLD)

    def test_missing_explanation_is_a_real_missing_state(self):
        explained = set(self.bundle["shap_local"]["transaction_id"].astype(int))
        unexplained = next(int(txid) for txid in self.bundle["validation"]["transaction_id"] if int(txid) not in explained)
        record = get_transaction_record(self.bundle, unexplained)
        self.assertIsNone(record["shap"])
        self.assertIsNone(record["gnn"])
        self.assertEqual(record["transaction_id"], unexplained)

    def test_unknown_transaction_returns_no_record(self):
        self.assertIsNone(get_transaction_record(self.bundle, -1))

    def test_missing_artifact_has_clear_error(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(FileNotFoundError, "manifest missing"):
                load_verified_xai_bundle(directory)

    def test_cache_signature_changes_when_artifact_changes(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            first = artifact_signature(root)
            manifest = root / "results/week5_xai/verified_models/model_bundle_manifest.json"
            manifest.parent.mkdir(parents=True)
            manifest.write_text("{}", encoding="utf-8")
            second = artifact_signature(root)
            self.assertNotEqual(first, second)

    def test_reliability_values_use_saved_validation_diagnostics(self):
        reliability = self.bundle["reliability"]
        self.assertAlmostEqual(reliability["feature_top_mean"], 0.478417, places=5)
        self.assertAlmostEqual(reliability["feature_random_mean"], 0.149109, places=5)
        self.assertEqual(reliability["feature_top_better_count"], 16)
        self.assertAlmostEqual(reliability["edge_top_mean"], 0.054290, places=5)
        self.assertAlmostEqual(reliability["edge_random_mean"], 0.065452, places=5)
        self.assertEqual(reliability["edge_unavailable_count"], 3)


if __name__ == "__main__":
    unittest.main()
