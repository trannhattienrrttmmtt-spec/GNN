# Verified Model Bundle — Tri-Fusion (RF_Tuned + XGB_Tuned + BiDir-GraphSAGE Improved)

- **Variant Code**: `12_TriFusion_RF_XGB_SAGE`
- **Scientific Selection Role**: `OFFICIAL_VALIDATION_SELECTED_MODEL (Rank #1/16 on Val F1 = 0.9848 ± 0.0006)`
- **Seeds Included**: `42, 100, 777, 999, 2024` (100% binary checkpoints included under `models/`)
- **Validation Illicit F1 (`31–34`)**: `0.9848 ± 0.0006`
- **Test Illicit F1 (`35–49`)**: `0.8149 ± 0.0092`
- **Preprocessing**: Drop `time_step` col 0 (`165` features `f_0..f_164`), `StandardScaler` fit strictly on `Train (1–30, 26,905 labeled nodes)`, plus `5.0 * arcsinh(z / 5.0)` for `BiDir-GraphSAGE` (`SAGE_NoTS_Clip_BiDir_NoRes_CE25`, `use_residual=False`).
- **Isolation Notice**: Completely isolated from `results/week5_xai/verified_models` and `results/week6_full_dataset_xai`.
