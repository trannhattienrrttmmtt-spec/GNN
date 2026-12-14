import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from xai_gat_explainer import EXPECTED_BUNDLE_ID, OUTPUT_DIR as GAT_OUTPUT, verify_bundle_gate
from xai_late_fusion import OUTPUT_DIR as FUSION_OUTPUT, build_fusion_component_explanations


class VerifiedLateFusionTests(unittest.TestCase):
    def test_selected_fusion_components_match_locked_bundle(self):
        manifest, full = verify_bundle_gate()
        output_path = FUSION_OUTPUT / "fusion_component_explanations.csv"
        self.assertTrue(output_path.is_file(), "run xai_late_fusion.py before this output test")
        result = pd.read_csv(output_path)
        selected = pd.read_csv(GAT_OUTPUT / "selected_validation_nodes.csv")
        self.assertEqual(set(result.node_index), set(selected.node_index))
        self.assertTrue((result.model_bundle_id == EXPECTED_BUNDLE_ID).all())
        np.testing.assert_allclose(result.p_fusion_illicit_recomputed,
                                   .7 * result.p_rf_illicit + .3 * result.p_gat_illicit,
                                   rtol=0, atol=1e-15)
        np.testing.assert_allclose(result.p_fusion_illicit_recomputed,
                                   result.p_fusion_illicit_saved, rtol=0, atol=1e-15)
        expected = full.set_index("node_index").loc[result.node_index, "p_fusion_illicit"].to_numpy()
        np.testing.assert_allclose(result.p_fusion_illicit_saved, expected, rtol=0, atol=1e-15)
        self.assertTrue((result.fusion_threshold == manifest["fusion"]["threshold"]).all())


if __name__ == "__main__":
    unittest.main()
