# RF AF Tree SHAP — Validation report

## Gate and scope

- SHAP: `0.46.0`; NumPy: `1.26.4`; scikit-learn: `1.6.1`; dependency gate: PASS (`pip check` reported no broken requirements).
- Verified bundle: `week5-xai-af-seed42-26c2e41d0968`.
- RF artifact SHA256: `246d540ea11c787b98ff4898a80c1d709a484ff629662ecddc543deb30c5c97a` (matches bundle manifest).
- Recreated all 2989 RF Validation probabilities and matched the locked vector exactly; vector SHA256 `6eb24fc5d8bfdcb95c282a65a6137eb0b210e9280bed6e072f3bb87206e6cbc5`.
- RF preprocessing uses the artifact's saved scaler statistics, strict AF order, and float32 model inputs; scaler was not fit again.
- Illicit class mapping: label 1, RF class index 1. No training or Test inference/scoring was performed.

## SHAP method

`TreeExplainer` uses `model_output=raw` and `feature_perturbation=tree_path_dependent`. Before interpreting raw output as probability, its complete two-class output was compared with sklearn `predict_proba` on every explained observation; maximum absolute difference was 8.88e-16. Therefore the Illicit class raw output is the same probability output for this artifact. The global Validation sample contains 512 nodes, sampled without replacement with seed 20261114 and sorted by node index. The same 16 saved GNNExplainer Validation nodes receive local explanations. Tree path cover supplies the reference baseline; no separate background rows are passed.
Feature names are `AF_feature_0` through `AF_feature_165`; feature 0 is `time_step`. The remaining AF feature names are intentionally not assigned semantic meanings.

## Additivity

After confirming raw-output/probability equivalence above, every local and global sample passed `base_value + sum(SHAP) = RF predict_proba[:, Illicit]` within absolute tolerance 1.0e-05. Maximum absolute error: 5.27355937e-15; checked observations: 528.

## Global top 20 features

Ranked by mean absolute SHAP over 512 Validation nodes:

| Rank | Feature | Mean absolute SHAP (Illicit probability) |
|---:|---|---:|
| 1 | AF_feature_53 | 0.0381753546 |
| 2 | AF_feature_55 | 0.0284514281 |
| 3 | AF_feature_47 | 0.0219776823 |
| 4 | AF_feature_41 | 0.0198175257 |
| 5 | AF_feature_49 | 0.0167775646 |
| 6 | AF_feature_90 | 0.0148312529 |
| 7 | AF_feature_100 | 0.0140468789 |
| 8 | AF_feature_52 | 0.0138605752 |
| 9 | AF_feature_43 | 0.0137083366 |
| 10 | AF_feature_29 | 0.0119302987 |
| 11 | AF_feature_58 | 0.0119071136 |
| 12 | AF_feature_14 | 0.0113542577 |
| 13 | AF_feature_18 | 0.0110940626 |
| 14 | AF_feature_103 | 0.0104594625 |
| 15 | AF_feature_132 | 0.00983693282 |
| 16 | AF_feature_16 | 0.00951670275 |
| 17 | AF_feature_31 | 0.00905862572 |
| 18 | AF_feature_101 | 0.00905417447 |
| 19 | AF_feature_5 | 0.00903275758 |
| 20 | AF_feature_60 | 0.0090181042 |

## RF SHAP vs GAT GNNExplainer

On the 16 common Validation nodes, compare only top-20 rankings. Mean Jaccard overlap: 0.1057; nodes with at least one shared feature: 16/16. SHAP signed contributions and GNNExplainer feature masks are different quantities and are not compared numerically. This is component-level explanation; it is not a unified attribution for Late Fusion.

## Late Fusion context

Selected-row Fusion values were read from the verified bundle: `P_fusion = 0.70 × P_RF + 0.30 × P_GAT`, fixed threshold 0.44. This SHAP result explains RF only; existing GNNExplainer results explain GAT only.

## Limitations

The global sample is a deterministic 512-row Validation subset (or all rows if fewer are available), not a full-Validation global explanation. Tree-path-dependent SHAP uses fitted tree path-cover statistics as its reference, so correlated features can affect attribution allocation differently than an interventional background would. Features are anonymized, so importance does not establish semantic meaning or causality. No feature selection or model tuning was performed.

## Artifacts

- `shap_validation_samples.csv` — selected local/global sample membership.
- `shap_local_explanations.csv` — long-form per-node, per-feature SHAP contributions and top positive/negative ranks.
- `shap_global_feature_importance.csv` — 166-feature global ranking.
- `shap_additivity_check.csv` — base value, reconstructed output, actual probability, error, and pass for each observation.
- `shap_summary.png` and `shap_waterfall_examples/` — global summary and deterministic decision-stratum examples.
- `shap_gat_feature_comparison.csv` — ranking overlap and the locked RF/GAT/Fusion probabilities for the 16 common nodes.

SHAP validation status: PASS. Ready for review before any Streamlit integration; Streamlit was not modified.
