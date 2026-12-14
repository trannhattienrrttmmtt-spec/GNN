import hashlib
import json
import sqlite3
import unittest
from pathlib import Path

import numpy as np

from xai_verified_bundle import sha256_file


ROOT = Path(__file__).resolve().parents[1]
GNN_DIR = ROOT / "results/week6_full_dataset_xai/gnnexplainer"


class FullGNNExplainerTests(unittest.TestCase):
    def test_generated_node_records_have_valid_masks_and_equivalence(self):
        db_path = GNN_DIR / "node_checkpoint.sqlite3"
        if not db_path.is_file():
            raise unittest.SkipTest("Full GNNExplainer worker has not generated records.")
        with sqlite3.connect(str(db_path)) as db:
            rows = db.execute("SELECT status,record_json,record_sha256,bundle_id,config_id FROM nodes WHERE status IN ('READY','NO_MESSAGE_EDGES')").fetchall()
        self.assertGreater(len(rows), 0)
        for status, raw, digest, bundle_id, config_id in rows:
            self.assertEqual(hashlib.sha256(raw.encode("utf-8")).hexdigest(), digest)
            self.assertEqual(bundle_id, "week5-xai-af-seed42-26c2e41d0968")
            self.assertTrue(config_id)
            record = json.loads(raw)
            mask = np.asarray(record["feature_mask"], dtype=np.float64)
            self.assertEqual(mask.shape, (166,))
            self.assertTrue(np.isfinite(mask).all())
            self.assertLessEqual(record["full_prefix_subgraph_abs_probability_difference"], 1e-5)
            self.assertEqual(record["model_state_sha256_before"], record["model_state_sha256_after"])
            if status == "NO_MESSAGE_EDGES":
                self.assertIsNone(record["edge_mask"])
                self.assertEqual(record["subgraph_edges"], [])
            else:
                self.assertEqual(len(record["edge_mask"]), len(record["subgraph_edges"]))

    def test_exported_shards_are_atomic_and_checksummed(self):
        progress_path = GNN_DIR / "progress_manifest.json"
        if not progress_path.is_file():
            raise unittest.SkipTest("GNNExplainer progress manifest is not available.")
        progress = json.loads(progress_path.read_text(encoding="utf-8"))
        self.assertEqual(progress["bundle_id"], "week5-xai-af-seed42-26c2e41d0968")
        for entry in progress.get("shards", []):
            path = ROOT / entry["path"]
            self.assertEqual(sha256_file(path), entry["sha256"])
            lines = path.read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(lines), entry["rows"])
            self.assertEqual(len({json.loads(line)["node_index"] for line in lines}), entry["rows"])


if __name__ == "__main__":
    unittest.main()
