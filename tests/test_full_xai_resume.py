import json
import sqlite3
import tempfile
import unittest
from pathlib import Path

from generate_full_gnnexplainer import (
    _config,
    _finish_node,
    _get_node_status,
    _init_db,
    _store_processing,
)
from generate_full_predictions import _atomic_json, _atomic_parquet
import pandas as pd


class FullXaiResumeTests(unittest.TestCase):
    def test_node_checkpoint_resume_and_duplicate_prevention(self):
        with tempfile.TemporaryDirectory() as temp:
            db_path = Path(temp) / "nodes.sqlite3"
            cfg = _config("cpu")
            db = _init_db(db_path, "week5-xai-af-seed42-26c2e41d0968", "a" * 64, cfg, False)
            cfg_id = dict(db.execute("SELECT key,value FROM metadata"))["config_id"]
            _store_processing(db, 7, 7007, 3, 1, "week5-xai-af-seed42-26c2e41d0968", cfg_id)
            record = {"node_index": 7, "bundle_id": "week5-xai-af-seed42-26c2e41d0968", "feature_mask": [0.1]}
            _finish_node(db, 7, 7007, 3, "READY", 1, record, 0.2, None,
                         "week5-xai-af-seed42-26c2e41d0968", cfg_id)
            db.close()
            resumed = _init_db(db_path, "week5-xai-af-seed42-26c2e41d0968", "a" * 64, cfg, True)
            status = _get_node_status(resumed, 7)
            self.assertEqual(status[0], "READY")
            self.assertEqual(resumed.execute("SELECT COUNT(*) FROM nodes WHERE node_index=7").fetchone()[0], 1)
            resumed.close()

    def test_existing_checkpoint_rejects_non_resume_open(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "nodes.sqlite3"
            cfg = _config("cpu")
            db = _init_db(path, "week5-xai-af-seed42-26c2e41d0968", "b" * 64, cfg, False)
            db.close()
            with self.assertRaisesRegex(RuntimeError, "use --resume"):
                _init_db(path, "week5-xai-af-seed42-26c2e41d0968", "b" * 64, cfg, False)

    def test_atomic_outputs_are_readable_and_leave_no_temporary_files(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            json_path = root / "state.json"
            _atomic_json({"status": "PASS"}, json_path)
            self.assertEqual(json.loads(json_path.read_text())["status"], "PASS")
            parquet_path = root / "tiny.parquet"
            _atomic_parquet(pd.DataFrame({"node_index": [1], "value": [0.5]}), parquet_path)
            self.assertEqual(pd.read_parquet(parquet_path).iloc[0]["value"], 0.5)
            self.assertEqual(list(root.glob("*.tmp*")), [])


if __name__ == "__main__":
    unittest.main()
