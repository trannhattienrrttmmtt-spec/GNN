# Verified Model Bundle — Pairwise Fusion (RF_Tuned + BiDir-GraphSAGE Improved)

- **Variant Code**: `08_Fusion_RF_GraphSAGE_Improved`
- **Scientific Selection Role**: `HIGHEST_OBSERVED_TEST_F1_POSTHOC (Rank #6/16 overall, #5/13 std-thresh on Val F1 = 0.9807 ± 0.0006)`
- **Seeds Included**: `42, 100, 777, 999, 2024` (100% binary checkpoints included under `models/`)
- **Validation Illicit F1 (`31–34`)**: `0.9807 ± 0.0006`
- **Test Illicit F1 (`35–49`)**: `0.8235 ± 0.0038`
- **Preprocessing**: Drop `time_step` col 0 (`165` features `f_0..f_164`), `StandardScaler` fit strictly on `Train (1–30, 26,905 labeled nodes)`, plus `5.0 * arcsinh(z / 5.0)` for `BiDir-GraphSAGE` (`SAGE_NoTS_Clip_BiDir_NoRes_CE25`, `use_residual=False`).
- **Isolation Notice**: Completely isolated from `results/week5_xai/verified_models` and `results/week6_full_dataset_xai`.
