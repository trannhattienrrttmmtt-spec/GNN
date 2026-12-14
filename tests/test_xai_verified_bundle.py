"""Integrity and fixed-fusion checks for the current verified XAI bundle."""
import csv
import json
import unittest
from pathlib import Path

import joblib
import numpy as np
import torch

from xai_verified_bundle import (GAT_COPY, OUTPUT_DIR, RF_COPY, fuse_probabilities,
                                 sha256_file, _load_gat, _load_rf)


class VerifiedBundleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.manifest = json.loads((OUTPUT_DIR / "model_bundle_manifest.json").read_text(encoding="utf-8"))

    def test_copied_artifacts_match_manifest_and_load(self):
        self.assertEqual(sha256_file(RF_COPY), self.manifest["artifacts"]["rf"]["sha256"])
        self.assertEqual(sha256_file(GAT_COPY), self.manifest["artifacts"]["gat"]["sha256"])
        rf_bundle, rf = _load_rf(RF_COPY)
        model, checkpoint, metadata = _load_gat(GAT_COPY, torch.device("cpu"))
        model_second_load, checkpoint_second, metadata_second = _load_gat(GAT_COPY, torch.device("cpu"))
        self.assertEqual(rf.n_features_in_, 166)
        self.assertEqual(list(rf.classes_), [0, 1])
        self.assertEqual(rf.n_jobs, 1)
        self.assertEqual(metadata["seed"], 42)
        self.assertEqual(model.model_type, "gat")
        self.assertEqual(set(model.state_dict()), set(checkpoint["state_dict"]))
        self.assertEqual(metadata, metadata_second)
        self.assertEqual(set(checkpoint["state_dict"]), set(checkpoint_second["state_dict"]))
        for key, tensor in model.state_dict().items():
            self.assertTrue(torch.equal(tensor, model_second_load.state_dict()[key]), key)

    def test_fixed_fusion_math(self):
        p_rf = np.array([0.0, 0.2, 0.8, 1.0])
        p_gat = np.array([1.0, 0.4, 0.6, 0.0])
        actual = fuse_probabilities(p_rf, p_gat, alpha=0.30)
        np.testing.assert_allclose(actual, 0.70 * p_rf + 0.30 * p_gat, rtol=0, atol=1e-15)

    def test_saved_validation_fusion_and_component_sums(self):
        with (OUTPUT_DIR / "fusion_validation_predictions.csv").open(encoding="utf-8-sig", newline="") as stream:
            rows = list(csv.DictReader(stream))
        p_rf = np.asarray([float(r["p_rf_illicit"]) for r in rows], dtype=np.float64)
        p_gat = np.asarray([float(r["p_gat_illicit"]) for r in rows], dtype=np.float64)
        p_fusion = np.asarray([float(r["p_fusion_illicit"]) for r in rows], dtype=np.float64)
        self.assertEqual(len(rows), self.manifest["data_and_inference"]["validation_rows"])
        self.assertTrue(all(r["model_bundle_id"] == self.manifest["model_bundle_id"] for r in rows))
        np.testing.assert_allclose(p_fusion, fuse_probabilities(p_rf, p_gat, 0.30), rtol=0, atol=1e-15)
        np.testing.assert_allclose(
            np.asarray([float(r["rf_weighted_contribution"]) + float(r["gat_weighted_contribution"]) for r in rows]),
            p_fusion, rtol=0, atol=1e-15)

    def test_locked_vector_hashes(self):
        with (OUTPUT_DIR / "rf_validation_predictions.csv").open(encoding="utf-8-sig", newline="") as stream:
            rf_rows = list(csv.DictReader(stream))
        with (OUTPUT_DIR / "gat_validation_predictions.csv").open(encoding="utf-8-sig", newline="") as stream:
            gat_rows = list(csv.DictReader(stream))
        with (OUTPUT_DIR / "fusion_validation_predictions.csv").open(encoding="utf-8-sig", newline="") as stream:
            fusion_rows = list(csv.DictReader(stream))
        vectors = {
            "p_rf_illicit": [float(r["p_rf_illicit"]) for r in rf_rows],
            "p_gat_illicit": [float(r["p_gat_illicit"]) for r in gat_rows],
            "p_fusion_illicit": [float(r["p_fusion_illicit"]) for r in fusion_rows],
        }
        from xai_verified_bundle import sha256_probability_vector
        for name, values in vectors.items():
            self.assertEqual(sha256_probability_vector(values),
                             self.manifest["prediction_vectors"][name])


if __name__ == "__main__":
    unittest.main()
