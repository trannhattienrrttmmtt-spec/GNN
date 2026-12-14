# Verified XAI bundle — Validation report

## Identity and scope

- Bundle ID: `week5-xai-af-seed42-26c2e41d0968`
- This is a new XAI bundle built from the current, checksummed Week-4 artifacts. It is distinct from the historical November 6 Late Fusion result.
- Validation only: 2989 labeled nodes (508 Illicit), time steps 31–34; node_index ascending.
- No Test prediction, metric, threshold selection, or training was performed.
- Feature order: `time_step`, then `f_0` through `f_164` (names `AF_feature_0` through `AF_feature_165`).
- Class mapping: Licit=0, Illicit=1, Unknown=-1. RF classes are `[0, 1]`; GAT output column 1 is treated as Illicit.
- Saved scaler stats came from artifact metadata; no fit was performed during bundle inference.

- RF probability inference used one worker in memory for reproducible tree-vote summation; the copied estimator artifact was not modified.
## Validation results

| Model | Threshold | PR-AUC | Precision | Recall | F1 | TP | FP | FN | TN |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| RF | 0.440000 | 0.992255 | 0.982000 | 0.966535 | 0.974206 | 491 | 9 | 17 | 2472 |
| GAT | 0.500000 | 0.881901 | 0.880841 | 0.742126 | 0.805556 | 377 | 51 | 131 | 2430 |
| RF + GAT fusion | 0.440000 | 0.991066 | 0.978218 | 0.972441 | 0.975321 | 494 | 11 | 14 | 2470 |

GAT uses its checkpoint threshold 0.500000; Fusion uses the requested fixed alpha 0.30 and threshold 0.44. No threshold was reselected.

## Probability-vector lock

| Vector | Rows | SHA256 |
|---|---:|---|
| RF Illicit probability | 2989 | `6eb24fc5d8bfdcb95c282a65a6137eb0b210e9280bed6e072f3bb87206e6cbc5` |
| GAT Illicit probability | 2989 | `4f2bd56973d2362a9e9811ef4682dc54bb5e114af512a0dc4aad4371309ee415` |
| Fused probability | 2989 | `0c93fa90ec224addb47b6f226f4da41b32407c6894ab1d88d174c661139d4051` |

Node mapping CSV SHA256: `f61609b4a35e54d7ed722a658773ceeb3549a07f36f3b32fde27b471222f854c`.
Fusion contribution check: PASS; for each row `0.70*P_RF + 0.30*P_GAT = P_fusion` within absolute tolerance 1e-15.

## Historical result boundary

A. Historical Late Fusion on 2026-11-06: the original GAT checkpoint is missing and its provenance remains UNVERIFIED.
B. New verified XAI bundle: current GAT checkpoint SHA256 `062c8b6de6000f30c92a6bacf89a132cebbb67e7e2c82a7ecbc95444c46b2975` and RF artifact SHA256 `246d540ea11c787b98ff4898a80c1d709a484ff629662ecddc543deb30c5c97a`; Validation probabilities are locked in this bundle.

This bundle does not reproduce or claim the historical Test F1=0.8116. Its Validation metrics are not Test metrics.
