# XAI validation gate report

**Status: BLOCKED before explanation generation.**

All checks described below used Validation only. No Test inference/scoring, training, threshold selection, or model modification was performed.

## Checks that passed

- RF artifact class order was checked; Illicit is class `1`.
- RF AF uses 166 features in the established order and the saved scaler statistics rather than fitting a new scaler.
- RF Validation reproduction: F1=0.974206, threshold=0.44, PR-AUC=0.992255, TP=491, FP=9, FN=17. This agrees with the saved validation reference to its reported precision.
- The stored Late Fusion configuration was read without refitting: seed 42, alpha=0.30, threshold=0.44.
- PyG 2.6.1 explanation API signatures were inspected; this API inspection is not a claim that an explanation has been run or validated.

## Blocking check

The available `AF_gat_seed42.pt` reproduces Validation F1=0.805556 at threshold=0.50 (PR-AUC=0.881901). Saved Late Fusion metadata attributes the seed-42 GAT component to Validation F1=0.811280 at threshold=0.54 (PR-AUC=0.885374). Since the GAT predictions cannot be established as the predictions used by the saved Late Fusion artifact, no explanation based on that pairing is trustworthy.

## Not run / not claimed

- TreeExplainer values, SHAP additivity, feature rankings, and plots: SHAP is absent and package download failed due unavailable network.
- GNNExplainer masks, neighborhood equivalence, edge/feature fidelity, empty-neighborhood behavior, and seed stability: not run because the GAT inference gate failed.
- Late Fusion contributions and group A–F selection: not generated because current GAT probabilities do not match the saved Late Fusion provenance.
- Unit tests and Streamlit integration: not run; the required inference/XAI preconditions are unmet.

No explanation outputs were fabricated. Existing Week 4 artifacts and `app.py` were left unchanged.
