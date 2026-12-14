# Hybrid GraphSAGE AF Ablation

**Protocol:** Post-hoc ablation. Blend Test results had been observed before this analysis. No model was retrained, no blend weight was selected from Test, and each variant threshold was selected using Validation steps 31–34 only.

## Artifact and reproduction check

- Evaluated seeds: 42, 100, 777, 999, 2024
- Per seed, the saved `.joblib` contains RF and XGBoost estimators and metadata pointing to a matching GraphSAGE encoder.
- Estimator input: 166 raw AF features in `data_loader.py` order followed by 96 GraphSAGE embeddings scaled by 0.25 (262 columns total).
- GraphSAGE inputs use the Train-fitted scaler persisted in the encoder checkpoint. Embeddings follow the stored temporal prefix protocol.
- Seed-42 Blend reproduced the v2 CSV row: threshold 0.18, Validation F1 0.843841, Test F1 0.513841.

## Mean ± standard deviation

| Variant | Seeds | Precision | Recall | Illicit F1 | PR-AUC | Threshold |
|---|---:|---:|---:|---:|---:|---:|
| RF-only | 5 | 0.5756 ± 0.0875 | 0.5645 ± 0.0596 | 0.5655 ± 0.0531 | 0.5928 ± 0.0713 | 0.30 ± 0.16 |
| XGB-only | 5 | 0.6359 ± 0.1420 | 0.5555 ± 0.0705 | 0.5903 ± 0.0971 | 0.6100 ± 0.0977 | 0.52 ± 0.36 |
| Blend 0.65 RF + 0.35 XGBoost | 5 | 0.6205 ± 0.1120 | 0.5573 ± 0.0645 | 0.5845 ± 0.0780 | 0.6129 ± 0.0785 | 0.38 ± 0.16 |

## Paired component differences from the Blend

Positive values mean that standalone component exceeds the Blend for that metric on the same seed; these are descriptive post-hoc comparisons, not independent confirmation.

| Variant minus Blend | Δ Illicit F1 mean ± std | Δ PR-AUC mean ± std |
|---|---:|---:|
| RF-only | -0.0189 ± 0.0329 | -0.0201 ± 0.0078 |
| XGB-only | 0.0059 ± 0.0231 | -0.0029 ± 0.0226 |

## Findings from these five post-hoc seeds

- RF-only is 0.5655 mean Test F1, 0.0189 below Blend; its F1 std is 0.0531 (the lowest of the three), so it is the most stable by F1 in this small paired set.
- XGB-only is 0.5903 mean Test F1, 0.0059 above Blend; Blend has 0.0029 higher mean PR-AUC than XGB-only. Therefore the blend did not improve thresholded F1 over XGB-only on average, while its ranking metric was slightly higher.
- XGB-only has the largest cross-seed variability (F1 std 0.0971, PR-AUC std 0.0977); Blend is intermediate (F1 std 0.0780, PR-AUC std 0.0785). These differences are descriptive and do not establish which method generalizes best beyond this already-observed Test set.


## Interpretation limits

- A component contributes positively to the Blend only if its paired results support that claim; the blended probabilities are nonlinear after thresholding, so standalone F1 is not an additive contribution.
- The five seeds share one fixed Test split and the Blend Test result was already observed. Treat all Test comparisons here as post-hoc diagnostics, not a fresh unbiased model-selection result.
- Full per-seed values and confusion counts are in `hybrid_ablation_all_seeds.csv`.
