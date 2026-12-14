import json
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from xai_verified_bundle import sha256_file


ROOT = Path(__file__).resolve().parents[1]
PRED = ROOT / "results/week6_full_dataset_xai/predictions/full_predictions.parquet"
MANIFEST = ROOT / "results/week6_full_dataset_xai/predictions/full_predictions_manifest.json"


class FullDatasetPredictionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not PRED.is_file() or not MANIFEST.is_file():
            raise unittest.SkipTest("Full-dataset prediction artifact is not available.")
        cls.manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
        if sha256_file(PRED) != cls.manifest["prediction_sha256"]:
            raise AssertionError("Prediction artifact SHA256 mismatch.")
        cls.frame = pd.read_parquet(PRED)

    def test_full_node_mapping_and_probabilities(self):
        frame = self.frame
        self.assertEqual(len(frame), 203769)
        self.assertEqual(frame["node_index"].nunique(), 203769)
        self.assertEqual(frame["transaction_id"].nunique(), 203769)
        for column in ("p_rf", "p_gat", "p_fusion"):
            values = frame[column].to_numpy(dtype=np.float64)
            self.assertTrue(np.isfinite(values).all())
            self.assertTrue(np.all((values >= 0) & (values <= 1)))

    def test_fusion_and_threshold(self):
        frame = self.frame
        expected = 0.70 * frame["p_rf"].to_numpy() + 0.30 * frame["p_gat"].to_numpy()
        self.assertTrue(np.allclose(expected, frame["p_fusion"].to_numpy(), rtol=0, atol=1e-15))
        labels = np.where(expected >= 0.44, "Illicit", "Licit")
        self.assertTrue(np.array_equal(labels, frame["predicted_class"].to_numpy()))

    def test_unknowns_remain_unknown_and_receive_scores(self):
        unknown = self.frame[self.frame["ground_truth_status"] == "Unknown"]
        self.assertGreater(len(unknown), 0)
        self.assertTrue(np.isfinite(unknown[["p_rf", "p_gat", "p_fusion"]].to_numpy()).all())
        self.assertFalse((unknown["predicted_class"] == "Unknown").any())

    def test_validation_regression_gate_passed_without_test_metrics(self):
        gate = self.manifest["regression_gate"]
        self.assertTrue(gate["overall_pass"])
        self.assertEqual(gate["validation_nodes"], 2989)
        self.assertFalse(gate["test_labels_used"])
        self.assertFalse(gate["test_metrics_computed"])
        self.assertEqual(sum(x["mismatches"] for x in gate["gates"].values()), 0)


if __name__ == "__main__":
    unittest.main()
