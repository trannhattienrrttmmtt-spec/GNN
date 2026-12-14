"""Explain fixed Late Fusion components for selected verified Validation nodes."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from xai_gat_explainer import (EXPECTED_BUNDLE_ID, OUTPUT_DIR as GAT_OUTPUT_DIR,
                               verify_bundle_gate)
from xai_verified_bundle import OUTPUT_DIR as BUNDLE_DIR, sha256_file


OUTPUT_DIR = Path(__file__).resolve().parent / "results/week5_xai/fusion_explanations"
ALPHA = 0.30
THRESHOLD = 0.44
TOLERANCE = 1e-15


def build_fusion_component_explanations() -> pd.DataFrame:
    manifest, fusion = verify_bundle_gate()
    selected_path = GAT_OUTPUT_DIR / "selected_validation_nodes.csv"
    if not selected_path.is_file():
        raise FileNotFoundError("Run verified GNNExplainer selection first: {}".format(selected_path))
    selected = pd.read_csv(selected_path)
    selected_ids = selected["node_index"].to_numpy(dtype=np.int64)
    fusion = fusion[fusion["node_index"].isin(selected_ids)].copy()
    if len(fusion) != len(selected_ids):
        raise RuntimeError("Some selected Validation nodes are absent from the verified fusion vector.")
    fusion = fusion.sort_values("node_index", kind="stable").reset_index(drop=True)
    selected = selected.sort_values("node_index", kind="stable").reset_index(drop=True)
    if not np.array_equal(fusion["node_index"].to_numpy(), selected["node_index"].to_numpy()):
        raise RuntimeError("Selected node mapping mismatch in Fusion component output.")
    if not np.array_equal(fusion["transaction_id"].to_numpy(), selected["transaction_id"].to_numpy()):
        raise RuntimeError("Selected transaction IDs mismatch in Fusion component output.")

    p_rf = fusion["p_rf_illicit"].to_numpy(dtype=np.float64)
    p_gat = fusion["p_gat_illicit"].to_numpy(dtype=np.float64)
    saved_fusion = fusion["p_fusion_illicit"].to_numpy(dtype=np.float64)
    rf_contribution = (1.0 - ALPHA) * p_rf
    gat_contribution = ALPHA * p_gat
    p_fusion = rf_contribution + gat_contribution
    if not np.allclose(p_fusion, saved_fusion, rtol=0, atol=TOLERANCE):
        raise RuntimeError("Recomputed selected-node fusion differs from the verified bundle output.")
    threshold = manifest["fusion"]["threshold"]
    if float(threshold) != THRESHOLD or float(manifest["fusion"]["alpha"]) != ALPHA:
        raise RuntimeError("Verified bundle alpha/threshold differ from the requested fixed configuration.")

    out = selected[["node_index", "transaction_id", "time_step", "group_membership"]].copy()
    out["model_bundle_id"] = EXPECTED_BUNDLE_ID
    out["p_rf_illicit"] = p_rf
    out["rf_weight"] = 1.0 - ALPHA
    out["rf_weighted_probability_component"] = rf_contribution
    out["p_gat_illicit"] = p_gat
    out["gat_weight"] = ALPHA
    out["gat_weighted_probability_component"] = gat_contribution
    out["p_fusion_illicit_recomputed"] = p_fusion
    out["p_fusion_illicit_saved"] = saved_fusion
    out["fusion_threshold"] = THRESHOLD
    out["fusion_predicted_class"] = (p_fusion >= THRESHOLD).astype(np.int64)
    out["component_terms_are_algebraic_not_shap_or_causal_attributions"] = True

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUTPUT_DIR / "fusion_component_explanations.csv"
    out.to_csv(path, index=False, encoding="utf-8-sig", float_format="%.17g")
    rf_metrics, gat_metrics, fusion_metrics = manifest["validation_metrics"].values()
    report = [
        "# Verified Late Fusion component explanations", "",
        "Bundle ID: `{}`. This report uses only the new verified bundle, not the historical November 6 Late Fusion checkpoint.".format(EXPECTED_BUNDLE_ID),
        "", "For each selected Validation transaction, `RF contribution = 0.70 × P_RF`, `GAT contribution = 0.30 × P_GAT`, and `P_fusion = RF contribution + GAT contribution`. Final prediction uses the fixed 0.44 threshold. All selected-row recomputations match the bundle CSV within absolute tolerance {:.1e}.".format(TOLERANCE),
        "", "These weighted probability terms are algebraic components of the probability average. They are not SHAP values, feature attributions, or causal explanations. GNNExplainer explains only the GAT component; no claim is made that it explains the full Fusion model.",
        "", "| Full Validation metric | RF | GAT | Fusion |", "|---|---:|---:|---:|",
        "| F1 | {:.6f} | {:.6f} | {:.6f} |".format(rf_metrics["f1"], gat_metrics["f1"], fusion_metrics["f1"]),
        "| PR-AUC | {:.6f} | {:.6f} | {:.6f} |".format(rf_metrics["pr_auc"], gat_metrics["pr_auc"], fusion_metrics["pr_auc"]),
        "", "Explained selected nodes: {}. CSV SHA256: `{}`.".format(len(out), sha256_file(path)),
        "Historical Late Fusion GAT provenance remains UNVERIFIED. No Test inference/scoring was performed.",
    ]
    (OUTPUT_DIR / "fusion_explanation_report.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    return out


if __name__ == "__main__":
    result = build_fusion_component_explanations()
    print("Wrote {} fixed-config Fusion component rows.".format(len(result)))
