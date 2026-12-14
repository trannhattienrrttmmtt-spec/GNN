# Week 5 XAI audit — held at inference gate

Date: 2026-11-14

## Scope

Read-only audit of the Week 4 RF/GAT/Late Fusion artifacts and the installed XAI APIs. No model was trained, no checkpoint or dataset was changed, and no Test labels or metrics were used in this audit.

## Artifacts and configuration inspected

- RF: `results/week4_temporal_v2/late_fusion/rf_af_seed42_reconstructed.joblib`.
- GAT seed 42: `checkpoints/week4_temporal_v2/AF_gat_seed42.pt`.
- Late Fusion metadata: `results/week4_temporal_v2/late_fusion/late_fusion_metadata.json`.
- Inference/preprocessing: `data_loader.py`, `run_gnn.py`, `models.py`, and `analyze_late_fusion.py`.
- Elliptic AF has 166 ordered features; labels map Licit=0, Illicit=1, Unknown=-1. The graph prefix and supervised split use Train time steps <=30, Validation 31–34, and Test >=35. Scaling is fit on Train only.
- Late Fusion seed 42 is recorded as alpha=0.30 and threshold=0.44.

## Validation-only reproduction

| Component | Artifact expectation | Reproduced from current artifact | Status |
|---|---:|---:|---|
| RF AF Validation F1 | 0.9742 | 0.974206; threshold 0.44; PR-AUC 0.992255 | Match within rounding |
| GAT AF seed 42 Validation F1 | 0.811280; threshold 0.54; PR-AUC 0.885374 in saved Late Fusion record | 0.805556; threshold 0.50; PR-AUC 0.881901 from the present checkpoint | **Mismatch** |

The RF artifact stores the model and scaler statistics, and its Validation reproduction agrees with the recorded Week 3/late-fusion validation reference. Metadata says this RF artifact was reconstructed for the Week 4 Late Fusion experiment because the original RF artifact was not found; it is not evidence that an original Week 3 RF checkpoint was available.

The current seed-42 GAT checkpoint metadata itself reports Validation F1=0.805556 and threshold=0.50. The Late Fusion metadata records seed-42 GAT Validation F1=0.811280 and threshold=0.54. These are not the same inference result. Other GAT seed checkpoints were inspected; no second seed-42 GAT checkpoint was found under `checkpoints/`.

## Environment

- PyTorch Geometric 2.6.1 is installed. Its current `Explainer`, `GNNExplainer`, and `ModelConfig` signatures were inspected locally.
- SHAP is not installed (`importlib` found no `shap` package). `pip install --dry-run shap` could not reach the package index because DNS/network access is unavailable.

## Decision

The GAT prediction mismatch fails the required inference gate. GAT explanations, Late Fusion explanations, disagreements, fidelity/stability results, and Streamlit integration are therefore not produced. SHAP execution is also unavailable in this environment. No XAI CSV, image, JSON, or fabricated explanation artifact was written.

To resume, first identify the exact seed-42 GAT checkpoint used to create the saved Late Fusion metadata/results, or regenerate those Week 4 artifacts under the documented protocol in a separately authorized run. Then install a compatible SHAP package and rerun Validation-only reproduction before explanation work.
