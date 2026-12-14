# Week 6 — Streamlit XAI integration report

## Status

**PASS for local Streamlit AppTest and saved-artifact integration.** The existing Dark Navy FinTech dashboard was retained. Transaction Detection now has a separate Validation-only lookup for the checksummed Week-5 verified bundle. Its existing checkpoint inference remains a distinct workflow and is not presented as output from the verified bundle.

## Verified bundle and scope

- Bundle: `week5-xai-af-seed42-26c2e41d0968`.
- Validation scope: 2,989 nodes, time steps 31–34, AF with 166 features.
- Positive class: Illicit.
- RF threshold: 0.44; GAT standalone threshold: 0.50; Fusion threshold: 0.44.
- Fusion: `P_fusion = 0.70 × P_RF + 0.30 × P_GAT`.
- Validation F1 from the bundle report: RF 0.974206, GAT 0.805556, Fusion 0.975321. These are Validation metrics, not Test results.
- Backend validates the manifest, model SHA256, prediction CSV and vector checksums, mapping, bundle IDs, finite probabilities, Fusion arithmetic, and locked threshold labels before returning values.
- No model was trained and no Test inference or scoring was run.

## Files changed or reused

- `app.py` — added a Validation-only verified-bundle panel to Transaction Detection. Users can look up by Transaction ID or node index. It shows RF, GAT, and Fusion probabilities with each model's own threshold. The legacy checkpoint inference remains visibly separate.
- `streamlit_xai_backend.py` — reused the existing integrity-checking artifact loader and transaction record lookup; no new prediction/explanation path was added.
- `tests/test_streamlit_xai_backend.py` — reused existing backend integrity, prediction, mapping, Fusion, missing-artifact, and missing-explanation tests.
- `results/week6_streamlit_integration/week6_integration_report.md` — this report.

No checkpoint, model artifact, prediction vector, scaler, split, threshold, or Week 3/4 metric was changed.

## Features verified

- **Transaction Detection:** AppTest passed for both Transaction ID and node-index lookup. The UI showed all three saved probabilities and no exception. The lookup is limited to bundle Validation rows; it does not run inference for out-of-bundle transactions.
- **Random Forest SHAP:** Explainable AI route rendered saved node-specific SHAP output. The backend maps explanation rows to the selected transaction and leaves missing explanations unavailable instead of borrowing another node's explanation. Saved additivity report: PASS, 528 checks, maximum absolute error `5.27e-15`.
- **GAT GNNExplainer:** Explainable AI route rendered the saved target subgraph/feature visualization (3 Plotly charts total on the route). The saved explanations preserve directed edges and target identity; no online explainer run is performed. The graph artifact is the saved computational subgraph.
- **RF + GAT Late Fusion:** The UI presents saved weighted components and Fusion result using alpha 0.30 and threshold 0.44. Backend verifies the saved Fusion probabilities against the locked component vectors. Weighted terms are described as probability decomposition, not SHAP attribution.
- **Explanation reliability and analytics:** UI uses saved Validation diagnostics and distinguishes the 16-node GNNExplainer sample, 512-row SHAP sample, and 2,989-row prediction bundle. It reports edge fidelity below random baseline and does not label these measurements as per-transaction confidence.
- **Missing explanations:** The UI explicitly marks SHAP/GNNExplainer as not computed for a selected transaction when no saved entry exists; no cross-node fallback is used.
- **Historical result boundary:** The bundle is distinct from the historical November 6 Late Fusion result. The historical GAT checkpoint provenance remains unverified. Test F1 `0.8116` is not attributed to this bundle.

## Checks run

- `python -m py_compile app.py streamlit_xai_backend.py tests/test_streamlit_xai_backend.py` — PASS.
- `import app` and `import streamlit_xai_backend` in the project Python environment — PASS (Python 3.9).
- `python -m pip check` — PASS, no broken requirements.
- `python -m unittest discover -s tests -v` — **31 tests PASS**.
- Streamlit AppTest — Transaction Detection (Transaction ID): PASS, 3 verified model metrics rendered, 0 exceptions.
- Streamlit AppTest — Transaction Detection (node index): PASS, 3 verified model metrics rendered, 0 exceptions.
- Streamlit AppTest — Explainable AI: PASS, 3 Plotly charts rendered, 0 exceptions.
- Streamlit AppTest — Model Analytics: PASS, 3 Plotly charts rendered, 0 exceptions.
- ChronoWave reference scan in app, backend, tests, and web modules — no references found.

The smoke tests used Streamlit AppTest; an external browser session and a long-running Streamlit server were not started.

## Remaining limitations

- Only saved Validation predictions are shown by the verified panel. It does not produce new predictions for Train, Test, or other transactions.
- Local SHAP and GNNExplainer outputs are available only for the previously explained Validation sample (16 nodes); other nodes show an unavailable state.
- This verifies app routes and rendered components with AppTest, not browser-specific layout on every screen size.
- PyTorch emitted a TypedStorage deprecation warning during import/smoke testing; it did not prevent loading or rendering.

## Run the demo

From `C:\Users\Admin\Elliptic-GNN`:

```powershell
python -m streamlit run app.py
```
