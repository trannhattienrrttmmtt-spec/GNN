import json
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch_geometric.explain import Explainer, GNNExplainer
from torch_geometric.explain.config import ModelConfig

from data_loader import load_elliptic_data
from run_gnn import build_temporal_prefix
from xai_gat_explainer import (EXPECTED_BUNDLE_ID, OUTPUT_DIR, _local_target_subgraph,
                               _model_state_hash, select_validation_nodes,
                               verify_bundle_gate)
from xai_verified_bundle import GAT_COPY, _load_gat


class GNNExplainerValidationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.manifest, cls.predictions = verify_bundle_gate()

    def test_deterministic_validation_sample(self):
        first, summary_a = select_validation_nodes(self.predictions)
        second, summary_b = select_validation_nodes(self.predictions)
        self.assertEqual(first.to_dict("records"), second.to_dict("records"))
        self.assertEqual(summary_a, summary_b)
        self.assertLessEqual(len(first), 20)
        self.assertTrue((first["time_step"] <= 34).all())

    def test_verified_checkpoint_load_and_explainer_api(self):
        model, checkpoint, metadata = _load_gat(GAT_COPY, torch.device("cpu"))
        self.assertEqual(metadata["seed"], 42)
        self.assertFalse(model.training)
        before = _model_state_hash(model)
        explainer = Explainer(
            model=model, algorithm=GNNExplainer(epochs=1), explanation_type="model",
            node_mask_type="attributes", edge_mask_type="object",
            model_config=ModelConfig(mode="multiclass_classification", task_level="node", return_type="raw"))
        self.assertEqual(explainer.model_config.mode.value, "multiclass_classification")
        self.assertEqual(before, _model_state_hash(model))

    def test_full_prefix_and_k_hop_equivalence_on_selected_node(self):
        selected_path = OUTPUT_DIR / "selected_validation_nodes.csv"
        self.assertTrue(selected_path.is_file(), "run xai_gat_explainer.py before this integration test")
        selected = pd.read_csv(selected_path)
        row = selected.iloc[0]
        data, frame, _ = load_elliptic_data(str(Path(__file__).resolve().parents[1] / "data"), "AF")
        # Use the already saved scaler statistics; no fitting.
        from xai_verified_bundle import _scaler_from_saved_statistics, OUTPUT_DIR as BUNDLE_DIR
        bundle = __import__("joblib").load(BUNDLE_DIR / "rf_af_seed42_reconstructed.joblib")
        raw = data.x.numpy()
        data.x = torch.from_numpy(_scaler_from_saved_statistics(
            bundle["scaler_mean"], bundle["scaler_scale"]).transform(raw).astype(np.float32))
        view = build_temporal_prefix(data, 34, torch.device("cpu"))
        model, _, _ = _load_gat(GAT_COPY, torch.device("cpu"))
        global_idx = int(row["node_index"])
        prefix_idx = int(view["global_to_local"][global_idx])
        subset, edge_index, local_target, x_sub = _local_target_subgraph(view, prefix_idx)
        with torch.no_grad():
            full = torch.softmax(model(view["x"], view["edge_index"])[prefix_idx], dim=-1)[1]
            local = torch.softmax(model(x_sub, edge_index)[local_target], dim=-1)[1]
        self.assertAlmostEqual(float(full), float(local), delta=1e-5)
        self.assertEqual(int(subset[local_target]), prefix_idx)

    def test_generated_masks_are_finite_and_shape_consistent(self):
        path = OUTPUT_DIR / "gat_explanations.json"
        self.assertTrue(path.is_file(), "run xai_gat_explainer.py before this output test")
        content = json.loads(path.read_text(encoding="utf-8"))
        for exp in content["explanations"]:
            self.assertEqual(len(exp["target_feature_importance"]), 166)
            self.assertTrue(np.isfinite(exp["target_feature_importance"]).all())
            if exp["edge_mask_available"]:
                self.assertEqual(len(exp["subgraph_edges"]), exp["number_of_subgraph_edges"])
                values = [e["edge_importance"] for e in exp["subgraph_edges"]]
                self.assertTrue(np.isfinite(values).all())


if __name__ == "__main__":
    unittest.main()
