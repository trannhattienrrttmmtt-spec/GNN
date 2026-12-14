# Late Fusion Validation gate

**Status: UNVERIFIED; current-artifact reproduction FAILS saved-metric comparison.**

## Provenance chain

The Week 4 script `analyze_late_fusion.py` resolves GAT seed 42 to `checkpoints/week4_temporal_v2/AF_gat_seed42.pt`; the saved `late_fusion_metadata.json` records the same path. The script loads a strict `GNNModel` state dict, checks AF/seed/architecture/scaler metadata, then performs full-batch inference on `build_temporal_prefix(..., 34, ...)`, applying softmax column 1 for Illicit. The saved run is dated November 6, 2026.

The checkpoint now at the named path was written on November 13, 2026 (embedded metadata and filesystem last-write time). The metadata's GAT seed-42 Validation F1/threshold are 0.805556/0.50 instead of the November 6 Fusion metadata's 0.811280/0.54. No checkpoint checksum or original GAT probability vector was recorded in the saved Late Fusion artifacts. Current source and outputs are untracked, so Git does not supply the missing checkpoint history.

## Fixed-configuration Validation comparison

No parameter was reselected. The saved configuration was applied as-is: `P_fusion = 0.70 * P_RF + 0.30 * P_GAT`, final threshold 0.44.

| Measure | Saved Late Fusion record | Recomputed with current artifacts | Result |
|---|---:|---:|---|
| GAT standalone threshold | 0.54 | 0.54 applied | Fixed for comparison |
| GAT Validation F1 | 0.811280 | 0.800875 | Mismatch |
| GAT Validation PR-AUC | 0.885374 | 0.881901 | Mismatch |
| Fusion alpha | 0.30 | 0.30 | Same |
| Fusion threshold | 0.44 | 0.44 | Same |
| Fusion Validation F1 | 0.976285 | 0.975321 | Mismatch |
| Fusion Validation PR-AUC | 0.991142 | 0.991066 | Mismatch |

RF independently reproduces at Validation F1=0.974206 and PR-AUC=0.992255 using its saved artifact. This does not repair the missing GAT provenance.

Metrics are aggregate evidence only. Since historical probability vectors were not saved, matching these aggregate values would not prove node-wise probability equality even if they matched. No Test inference/scoring was done.

## Decision

The GAT checkpoint-to-fusion provenance gate is UNVERIFIED and the current-artifact aggregate reproduction fails. Do not run GNNExplainer or Late Fusion XAI and do not update the Week 4 output to make it match. Recover the original hashed checkpoint/probability vector from backup or obtain authorization for a separately documented Week 4 rebuild; lock model, scaler, script hash, prediction-vector hash, alpha and threshold in its provenance before reopening XAI.
