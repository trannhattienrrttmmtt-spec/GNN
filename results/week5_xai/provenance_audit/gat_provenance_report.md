# GAT checkpoint provenance audit

Audit date: 2026-11-14. Scope: locate the seed-42 AF GAT artifact used by the saved Week 4 Late Fusion result and verify its current Validation inference. No training, Test inference/scoring, threshold search, checkpoint edits, or XAI generation were performed.

## Finding

The exact historical GAT checkpoint used to create the November 6 Late Fusion outputs was **not found**. The path recorded by the Late Fusion metadata is `checkpoints\week4_temporal_v2\AF_gat_seed42.pt`, but the file currently at that path is a later artifact:

- Current absolute path: `C:\Users\Admin\Elliptic-GNN\checkpoints\week4_temporal_v2\AF_gat_seed42.pt`
- Size: 176,402 bytes
- SHA256: `062C8B6DE6000F30C92A6BACF89A132CEBBB67E7E2C82A7ECBC95444C46B2975`
- Windows creation time: 2026-11-06 22:20:05 UTC
- Windows last-write time: 2026-11-13 17:06:29 UTC
- Checkpoint metadata `created_utc`: 2026-11-13 17:06:29.950543 UTC
- Current metadata: seed 42, AF, GAT, artifact_version 2, Validation F1 0.805556, threshold 0.50.

The Late Fusion metadata was created 2026-11-06 23:18:45 UTC and points to that same relative path. It records seed-42 GAT Validation F1 0.811280, PR-AUC 0.885374 and standalone threshold 0.54. It contains no checkpoint hash or probability-vector reference. The current file's last-write and embedded creation times are seven days later than that result. This is strong evidence that the checkpoint at the shared path was overwritten by a later Week 4 artifact; the exact historical checkpoint bytes and the save event are unavailable, so the overwrite operation itself cannot be reconstructed from a run log.

The current `run_gnn.py` save-path rule writes `{feature_mode}_{model_type}_seed{seed}.pt` into the checkpoint directory, which is the same pathname. The present root-level `checkpoints\best_gnn_gat.pt` is **not** the missing seed-42 model: its SHA256 is identical to `AF_gat_seed999.pt`, and its metadata says seed 999. No Git history can recover the missing binary: the relevant project files/artifacts are untracked in the current working tree; `git log` contains only the initial commit and a README update. The only discovered W&B offline run is from October 16 and has no model checkpoint in its files. No other seed-42 AF GAT checkpoint or archive/backup was found in the repository.

## Inventory and candidate disposition

`gat_checkpoint_inventory.csv` contains every serialized GAT checkpoint found in the repository, with absolute path, size, SHA256, seed, feature mode, state-dict keys/shapes, architecture metadata, training/loss configuration, scaler metadata, timestamps and recorded provenance fields.

- `AF_gat_seed42.pt`: the only current seed-42 AF GAT candidate; internally reproducible, but it is the November 13 artifact and cannot represent the November 6 probabilities without contradicting its timestamp/metrics.
- `AF_gat_seed100/777/999/2024.pt`: other seeds, not eligible replacements for seed 42.
- `best_gnn_gat.pt`: byte-identical to `AF_gat_seed999.pt`, not seed 42.
- `LF_gat_seed42.pt` and other LF checkpoints: 94 features, so they cannot be the 166-feature AF model referenced by Late Fusion.
- Loss/graph-ablation checkpoints inspected in the repository are GraphSAGE or other architectures; none is a seed-42 AF GAT replacement.

No candidate was selected based on metric closeness.

## Current seed-42 checkpoint contents

- Architecture: two GAT message-passing layers (`conv1`, `conv2`) plus a skip projection and classifier. First GAT layer: 4 heads × 24 channels = 96. Second layer: one 96-channel output head. Hidden width 96, input 166, output 2.
- Dropout: 0.25.
- Loss/config metadata: class-weighted focal loss, gamma 1.5, class weights `[1.0, 8.107989311218262]`; AdamW, learning rate 0.002, weight decay 0.0001; configured 150 epochs and Validation interval 10.
- Selection/protocol metadata: best Validation F1 selection, Train prefix through step 30, Validation prefix through step 34, directed Elliptic edges, Train-only StandardScaler, unknown nodes retained for message passing and excluded from supervised metrics.
- Scaler: 166 means and 166 scales. These agree with the current Train-only AF scaler within `rtol=1e-7, atol=1e-8`.
- Class mapping: output column 1 and dataset label 1 are Illicit.
- Missing provenance fields: `best_epoch`, `training_seconds`, source-code commit/hash, checkpoint SHA in the Late Fusion metadata, and original node probability vectors.

## Validation inference result

The current checkpoint loads strictly into the current `GNNModel`; the current AF feature order, Train-only scaler, data-loader node order, directed temporal prefix and Validation mask reproduce its own checkpoint metadata. On 2,989 labeled Validation nodes (508 Illicit), CPU and CUDA probabilities differ by at most `1.1920929e-07` and are `allclose(rtol=1e-5, atol=1e-6)`.

At the checkpoint threshold 0.50: F1 0.805556, precision 0.880841, recall 0.742126, PR-AUC 0.881901; TP=377, FP=51, FN=131, TN=2430 (428 predicted Illicit).

At the saved Late Fusion GAT threshold 0.54: F1 0.800875, precision 0.901478, recall 0.720472, PR-AUC 0.881901; TP=366, FP=40, FN=142, TN=2441 (406 predicted Illicit).

The probability summary at 0.54 inference is min 0.058080, max 0.913885, mean 0.258468, standard deviation 0.239318. Changing a decision threshold does not change PR-AUC; the PR-AUC mismatch confirms a probability/ranking mismatch, not merely a threshold mismatch.

The full per-check row set is in `gat_validation_reproduction.csv`. Test nodes and labels were not selected or scored; the graph prefix ended at time step 34.

## Gate status

- Current checkpoint numerical inference: **PASS for the current November 13 artifact**.
- Historical GAT model provenance to the November 6 Late Fusion output: **UNVERIFIED** (historical bytes/hash absent; current checkpoint changed later).
- Late Fusion reproduction using the current RF artifact plus current GAT probabilities at the saved alpha 0.30 / threshold 0.44: **FAIL** against saved aggregate metrics. Current F1 0.975321 and PR-AUC 0.991066 versus saved F1 0.976285 and PR-AUC 0.991142. These are aggregate comparisons only; original per-node probabilities were not saved, so exact vector equality cannot be tested.
- Late Fusion XAI gate: **UNVERIFIED / do not proceed**.

No checkpoint or Week 4 result was modified. Do not substitute seed 999 or another seed. The gate can be reopened only if the original November 6 seed-42 checkpoint/probability vector is recovered from an external backup, or if a separately authorized Week 4 reproducibility run creates a new documented baseline.
