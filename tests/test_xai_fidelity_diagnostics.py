import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from xai_fidelity_diagnostics import OUTPUT_DIR, FEATURE_RANDOM_DRAWS


class FidelityDiagnosticTests(unittest.TestCase):
    def test_feature_fidelity_uses_all_16_nodes_and_fixed_draw_budget(self):
        path = OUTPUT_DIR / "feature_fidelity_summary.csv"
        self.assertTrue(path.is_file(), "run xai_fidelity_diagnostics.py first")
        data = pd.read_csv(path)
        self.assertEqual(len(data), 16)
        self.assertTrue((data.random_draws == FEATURE_RANDOM_DRAWS).all())
        self.assertTrue(np.isfinite(data.top_abs_delta_predicted_class).all())
        self.assertTrue(np.isfinite(data.random_abs_delta_pred_mean).all())

    def test_edge_receptive_field_mapping_and_fidelity_reproduction(self):
        edges_path = OUTPUT_DIR / "edge_receptive_field_audit.csv"
        self.assertTrue(edges_path.is_file(), "run xai_fidelity_diagnostics.py first")
        edges = pd.read_csv(edges_path)
        self.assertTrue(edges.edge_is_original_directed_edge.all())
        self.assertTrue((edges.direction == "source_to_target").all())
        summary = pd.read_csv(OUTPUT_DIR / "edge_branch_diagnostics.csv")
        self.assertEqual(len(summary), 16)
        self.assertTrue(np.isfinite(summary.manual_forward_reconstruction_max_abs_probability_difference).all())
        self.assertTrue((summary.manual_forward_reconstruction_max_abs_probability_difference <= 1e-5).all())


if __name__ == "__main__":
    unittest.main()
