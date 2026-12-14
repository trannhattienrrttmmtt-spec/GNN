# Checkpoint integrity report

Both Week-4 source artifacts were copied byte-for-byte; no Week-4 file was changed.

| Model | Source | Bundle copy | Bytes | SHA256 | Copy integrity |
|---|---|---|---:|---|---|
| RF AF seed 42 | `results\week4_temporal_v2\late_fusion\rf_af_seed42_reconstructed.joblib` | `rf_af_seed42_reconstructed.joblib` | 9819622 | `246d540ea11c787b98ff4898a80c1d709a484ff629662ecddc543deb30c5c97a` | PASS |
| GAT AF seed 42 current | `checkpoints\week4_temporal_v2\AF_gat_seed42.pt` | `AF_gat_seed42_current.pt` | 176402 | `062c8b6de6000f30c92a6bacf89a132cebbb67e7e2c82a7ecbc95444c46b2975` | PASS |

Historical distinction: the November 6 GAT checkpoint is not available. The bundle copy is explicitly the current checkpoint created November 13; its source path's historical name does not establish identity with the older file.

Strict `state_dict` loading into the metadata-defined GAT architecture: PASS.
Saved RF/GAT scaler means and scales agree within `rtol=1e-7, atol=1e-8`: PASS.
No checkpoint was trained, updated, or overwritten by this process.
