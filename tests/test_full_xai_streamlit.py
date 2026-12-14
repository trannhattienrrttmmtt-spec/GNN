import unittest
import sqlite3
import tempfile
from pathlib import Path
from unittest.mock import patch

from streamlit.testing.v1 import AppTest
import streamlit_xai_backend as backend

from streamlit_xai_backend import (
    get_full_dataset_record_by_node,
    get_full_dataset_transaction_record,
    load_full_dataset_xai_index,
)


ROOT = Path(__file__).resolve().parents[1]


class FullXaiStreamlitTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bundle = load_full_dataset_xai_index(ROOT)

    def test_transaction_node_lookup_and_invalid_ids(self):
        first = self.bundle["predictions"].iloc[0]
        by_tx = get_full_dataset_transaction_record(self.bundle, int(first["transaction_id"]))
        by_node = get_full_dataset_record_by_node(self.bundle, int(first["node_index"]))
        self.assertEqual(by_tx["node_index"], by_node["node_index"])
        self.assertEqual(by_tx["transaction_id"], by_node["transaction_id"])
        self.assertIsNone(get_full_dataset_transaction_record(self.bundle, -123))
        self.assertIsNone(get_full_dataset_record_by_node(self.bundle, -1))

    def test_unknown_has_prediction_but_is_not_ground_truth_licit(self):
        unknown = self.bundle["predictions"]
        unknown = unknown[unknown["ground_truth_status"] == "Unknown"].iloc[0]
        record = get_full_dataset_record_by_node(self.bundle, int(unknown["node_index"]))
        self.assertEqual(record["ground_truth_status"], "Unknown")
        self.assertIn(record["prediction"]["predicted_class"], ("Illicit", "Licit"))
        self.assertTrue(0.0 <= float(record["prediction"]["p_fusion"]) <= 1.0)

    def test_three_demo_transactions_match_saved_predictions_and_explanations(self):
        expected = {
            17387772: ("Illicit", True),
            232431890: ("Unknown", False),
            232014511: ("Illicit", False),
        }
        for txid, (ground_truth, agree) in expected.items():
            with self.subTest(transaction_id=txid):
                record = get_full_dataset_transaction_record(self.bundle, txid)
                self.assertIsNotNone(record)
                pred = record["prediction"]
                self.assertEqual(record["ground_truth_status"], ground_truth)
                self.assertEqual(record["shap_status"], "READY")
                self.assertEqual(record["gnn_status"], "READY")
                self.assertTrue(record["gnn"]["edge_mask"])
                self.assertAlmostEqual(float(pred["p_fusion"]),
                                       0.70 * float(pred["p_rf"]) + 0.30 * float(pred["p_gat"]), places=12)
                self.assertEqual((float(pred["p_rf"]) >= 0.5) == (float(pred["p_gat"]) >= 0.5), agree)
                self.assertEqual(pred["predicted_class"], "Illicit" if float(pred["p_fusion"]) >= 0.44 else "Licit")

    def test_no_message_edges_and_pending_explanation_are_distinguished(self):
        no_message = get_full_dataset_transaction_record(self.bundle, 230333930)
        self.assertIsNotNone(no_message)
        self.assertEqual(no_message["gnn_status"], "NO_MESSAGE_EDGES")
        self.assertIsNone(no_message["gnn"]["edge_mask"])
        self.assertIsNotNone(no_message["gnn"]["feature_mask"])

        from contextlib import closing
        db = self.bundle["root"] / "results/week6_full_dataset_xai/gnnexplainer/node_checkpoint.sqlite3"
        with closing(sqlite3.connect("file:{}?mode=ro".format(db.as_posix()), uri=True)) as conn:
            ready_nodes = {row[0] for row in conn.execute("SELECT node_index FROM nodes WHERE status IN ('READY','NO_MESSAGE_EDGES')")}
        pending = next((int(x) for x in self.bundle["predictions"].index if int(x) not in ready_nodes), None)
        if pending is not None:
            pending_record = get_full_dataset_record_by_node(self.bundle, pending)
            self.assertEqual(pending_record["shap_status"], "READY")
            self.assertEqual(pending_record["gnn_status"], "NOT_YET_GENERATED")
            self.assertIsNone(pending_record["gnn"])
        else:
            # All 203,769 nodes are now 100% generated; verify NOT_YET_GENERATED branch cleanly without locking SQLite on Windows
            self.assertEqual(len(ready_nodes), len(self.bundle["predictions"]))
            with tempfile.TemporaryDirectory() as tmp_dir:
                tmp_root = Path(tmp_dir) / "empty_root"
                tmp_root.mkdir(parents=True, exist_ok=True)
                partial_root_bundle = dict(self.bundle)
                partial_root_bundle["root"] = tmp_root
                partial_root_bundle["gnn_progress"] = {"processing": 0}
                gnn_status, gnn_payload = backend._full_gnn_record(partial_root_bundle, 0)
                self.assertEqual(gnn_status, "NOT_YET_GENERATED")
                self.assertIsNone(gnn_payload)

    def test_missing_or_corrupt_selected_artifact_fails_closed(self):
        first = self.bundle["predictions"].iloc[0]
        txid = int(first["transaction_id"])
        with tempfile.TemporaryDirectory() as temp_dir:
            broken_bundle = dict(self.bundle)
            broken_bundle["root"] = Path(temp_dir)
            with self.assertRaisesRegex(RuntimeError, "SHAP shard is missing"):
                get_full_dataset_transaction_record(broken_bundle, txid)

            db = Path(temp_dir) / "results/week6_full_dataset_xai/gnnexplainer/node_checkpoint.sqlite3"
            db.parent.mkdir(parents=True, exist_ok=True)
            db.write_bytes(b"not a sqlite database")
            with self.assertRaisesRegex(RuntimeError, "corrupt or unreadable"):
                backend._full_gnn_record(broken_bundle, int(first["node_index"]))

    def test_streamlit_explainable_ai_route_smoke(self):
        at = AppTest.from_file(str(ROOT / "app.py")).run(timeout=180)
        self.assertEqual(len(at.exception), 0, [str(e.value) for e in at.exception])
        at.sidebar.radio[0].set_value("▤  Nghiên cứu mô hình")
        at.run(timeout=180)
        self.assertEqual(len(at.exception), 0, [str(e.value) for e in at.exception])
        self.assertGreaterEqual(len(at.get("plotly_chart")), 1)

    def test_all_five_streamlit_pages_render_without_app_exceptions(self):
        labels = [
            "◫  Tổng quan",
            "⌕  Phân tích giao dịch",
            "◉  Giám sát trực tiếp",
            "▤  Nghiên cứu mô hình",
            "⚙  Cài đặt",
        ]
        at = AppTest.from_file(str(ROOT / "app.py")).run(timeout=180)
        for label in labels:
            with self.subTest(page=label):
                at.sidebar.radio[0].set_value(label)
                at.run(timeout=180)
                self.assertEqual(len(at.exception), 0, [str(e.value) for e in at.exception])

    def test_transaction_detection_withholds_test_ground_truth(self):
        at = AppTest.from_file(str(ROOT / "app.py")).run(timeout=180)
        at.sidebar.radio[0].set_value("⌕  Phân tích giao dịch")
        at.run(timeout=180)
        mode_radio = next(r for r in at.radio if r.label == "Chế độ phân tích")
        mode_radio.set_value("Elliptic Research")
        at.run(timeout=180)
        tx_in = next(x for x in at.text_input if "Elliptic Transaction ID" in x.label)
        tx_in.set_value("70023047")
        next(x for x in at.button if x.label == "Phân tích").click()
        at.run(timeout=180)
        self.assertEqual(len(at.exception), 0, [str(e.value) for e in at.exception])
        rendered_text = "\n".join(x.value for x in at.markdown)
        self.assertIn("Ẩn nhãn Test", rendered_text)


if __name__ == "__main__":
    unittest.main()
