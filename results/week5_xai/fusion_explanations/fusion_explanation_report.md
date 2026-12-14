# Verified Late Fusion component explanations

Bundle ID: `week5-xai-af-seed42-26c2e41d0968`. This report uses only the new verified bundle, not the historical November 6 Late Fusion checkpoint.

For each selected Validation transaction, `RF contribution = 0.70 × P_RF`, `GAT contribution = 0.30 × P_GAT`, and `P_fusion = RF contribution + GAT contribution`. Final prediction uses the fixed 0.44 threshold. All selected-row recomputations match the bundle CSV within absolute tolerance 1.0e-15.

These weighted probability terms are algebraic components of the probability average. They are not SHAP values, feature attributions, or causal explanations. GNNExplainer explains only the GAT component; no claim is made that it explains the full Fusion model.

| Full Validation metric | RF | GAT | Fusion |
|---|---:|---:|---:|
| F1 | 0.974206 | 0.805556 | 0.975321 |
| PR-AUC | 0.992255 | 0.881901 | 0.991066 |

Explained selected nodes: 16. CSV SHA256: `c4a07a14d2a91b9c8e207f54449aa8ae150f758cd5b743927fbfde4bd6401839`.
Historical Late Fusion GAT provenance remains UNVERIFIED. No Test inference/scoring was performed.
