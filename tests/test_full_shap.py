import json
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from xai_verified_bundle import sha256_file


ROOT = Path(__file__).resolve().parents[1]
SHAP_DIR = ROOT / "results/week6_full_dataset_xai/shap"


class FullShapTests(unittest.TestCase):
    def test_available_shap_shards_have_full_masks_and_additivity(self):
        manifest_path = SHAP_DIR / "shap_manifest.json"
        if not manifest_path.is_file():
            raise unittest.SkipTest("Full SHAP has not started.")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        self.assertEqual(manifest["model_bundle_id"], "week5-xai-af-seed42-26c2e41d0968")
        shards = manifest.get("shards", {})
        if not shards:
            raise unittest.SkipTest("No full SHAP shard is complete yet.")
        name, entry = sorted(shards.items())[0]
        path = SHAP_DIR / "shards" / name
        self.assertEqual(sha256_file(path), entry["sha256"])
        frame = pd.read_parquet(path)
        feature_columns = ["shap_{:03d}".format(i) for i in range(166)]
        values = frame[feature_columns].to_numpy(dtype=np.float64)
        self.assertEqual(values.shape[1], 166)
        self.assertTrue(np.isfinite(values).all())
        expected = frame["base_value_illicit_probability"].to_numpy() + frame[feature_columns].sum(axis=1).to_numpy()
        self.assertTrue(np.allclose(expected, frame["p_rf_illicit"].to_numpy(), rtol=0, atol=1e-5))
        self.assertTrue(frame["additivity_valid"].astype(bool).all())

    def test_resume_manifest_records_config_and_shard_checksums(self):
        path = SHAP_DIR / "shap_manifest.json"
        if not path.is_file():
            raise unittest.SkipTest("Full SHAP manifest is not available.")
        manifest = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(manifest["config"]["shap_version"], "0.46.0")
        self.assertEqual(manifest["config"]["feature_perturbation"], "tree_path_dependent")
        for name, entry in manifest["shards"].items():
            shard = SHAP_DIR / "shards" / name
            self.assertTrue(shard.is_file())
            self.assertEqual(sha256_file(shard), entry["sha256"])
            self.assertEqual(entry["bundle_id"], manifest["model_bundle_id"])


if __name__ == "__main__":
    unittest.main()
