# Week 5 — Streamlit XAI integration report

## Status

**Integrated and smoke-tested with Streamlit AppTest.** The existing dark navy AML app and its Overview, Transaction Detection, Blockchain Network, and Model Analytics content remain in place. The Explainable AI navigation page now reads only verified saved artifacts; it does not run RF/GAT prediction or recompute SHAP/GNNExplainer during reruns.

## Files changed

- `app.py` — replaced the XAI placeholder with the transaction explanation dashboard and added a compact XAI ranking section to Model Analytics.
- `streamlit_xai_backend.py` — content-addressed cached bundle loader, artifact integrity and mapping checks, plus transaction-specific accessors.
- `tests/test_streamlit_xai_backend.py` — backend integrity, mapping, Fusion, missing explanation/artifact, reliability, and cache-key tests.
- `results/week5_xai/streamlit_integration_report.md` — this report.

No checkpoint, verified SHAP/GNNExplainer/Fusion artifact, Week 3/4 result, threshold, scaler, split, Streamlit theme, or non-XAI page was changed. No model was trained and no Test inference/scoring was run.

## Verified model bundle

- Bundle: `week5-xai-af-seed42-26c2e41d0968`.
- RF SHA256: `246d540ea11c787b98ff4898a80c1d709a484ff629662ecddc543deb30c5c97a`.
- GAT SHA256: `062c8b6de6000f30c92a6bacf89a132cebbb67e7e2c82a7ecbc95444c46b2975`.
- Class mapping: Licit = 0, Illicit = 1.
- Fusion: `P = 0.70 × P_RF + 0.30 × P_GAT`; threshold = 0.44.
- Bundle Validation F1 shown in the UI: RF 0.974206, GAT 0.805556, Fusion 0.975321. These are bundle Validation metrics, not Test performance.
- The historical November 6 Late Fusion result/provenance is not presented as this bundle. Test F1 = 0.8116 is not shown as the new bundle's performance.

The loader verifies model hashes, saved prediction CSV hashes and vector hashes, mapping hash, strict AF feature order, saved scaler metadata, bundle IDs, and node/transaction/time-step mappings. It loads the RF and GAT artifacts once per content signature through `st.cache_resource`. A changed or missing file invalidates the cache; a failed integrity check produces an error instead of stale prediction content. Transaction records are looked up per selected ID and are not cached across IDs.

## Explainable AI page

The page includes:

1. Searchable Validation transaction selector and Transaction ID search form. Only mapped Validation nodes are selectable.
2. RF, GAT, and Fusion Illicit probabilities, bundle Validation F1 context, and saved explanation availability for the selected transaction.
3. RF Tree SHAP waterfall built from that transaction's saved per-feature values, base/reconstructed probability, additivity status, and positive/negative feature lists. The chart shows the ten largest absolute contributions and groups the rest; no other transaction's plot is reused.
4. GNNExplainer's saved target subgraph, target-node highlight, directed edges, saved edge masks, and target feature masks. The full feature mask comes from the matching node's saved explanation JSON because the compact feature CSV does not contain all selected nodes. No attention values or new edges are substituted.
5. Saved RF/GAT weighted terms, Fusion probability, fixed 0.44 threshold, and final class. UI text explains that 70%/30% are blend weights, not causal effect sizes, and the two component explanations do not form a unified Fusion attribution.
6. Validation-sample fidelity values with their sample sizes and limitations.

If a Validation transaction lacks SHAP or GNNExplainer artifacts, that section says the explanation has not been computed for this transaction. It never falls back to an explanation from another node.

## XAI Analytics in Model Analytics

The page now includes separate RF and GAT top-feature rankings. RF mean absolute SHAP uses the saved sample of 512 Validation nodes; the GAT mean feature mask uses 16 nodes with saved GNNExplainer outputs. Mean top-20 Jaccard overlap is 0.1057. The UI states that the sample sizes and attribution quantities differ and does not compare their raw values on one scale.

## Reliability values displayed

- Feature masking, 16 Validation nodes: top-feature mean absolute probability change 0.478417; random-feature mean 0.149109; top exceeded the per-node random mean on 16/16 nodes.
- Edge deletion, 13 nodes with explicit message edges: top-edge mean change 0.054290; random-edge mean 0.065452. Top-edge deletion has not beaten the random baseline. Three nodes have no explicit message edges and are not counted in that comparison.
- The page identifies these as small-sample Validation sensitivity tests, notes feature-mask distribution-shift risk, and avoids causal or confidence claims.

## Tests and smoke checks

- `python -m py_compile app.py streamlit_xai_backend.py tests/test_streamlit_xai_backend.py` — PASS.
- `python -m unittest tests.test_streamlit_xai_backend tests.test_xai_rf_shap -v` — 20 tests PASS.
- `python -m pip check` — PASS, no broken requirements.
- Streamlit AppTest on Explainable AI with a saved SHAP/GNNExplainer node — no exceptions; SHAP waterfall, graph, and feature chart rendered (3 Plotly charts).
- AppTest on a Validation node with no saved explanation — no exceptions; missing-explanation notices shown without reusing another node's data.
- AppTest Transaction ID search — selected the requested Validation transaction, no exceptions.
- AppTest Model Analytics route — no exceptions; XAI rankings rendered.

These are AppTest runtime smoke checks; no external browser session was started.

## Run the web demo

From `C:\Users\Admin\Elliptic-GNN`:

```powershell
python -m streamlit run app.py
```

## Remaining limitations

- Only the 16 selected Validation nodes have local SHAP and GNNExplainer outputs; the page explicitly marks other Validation nodes as unexplained.
- Global RF SHAP is based on a deterministic 512-node Validation sample. GNNExplainer feature ranking is based on 16 nodes.
- Edge-top masking did not outperform its random baseline in the saved diagnostics; this is disclosed in the page.
- Tree SHAP and GNNExplainer explain their own RF and GAT components. Their outputs are not a unified attribution for Late Fusion.
- Elliptic feature names are anonymized; the UI does not assign them semantic meanings or causal interpretations.
- The graph view is limited to the saved GNNExplainer subgraph (UI guard: at most 40 nodes/80 edges); it does not run a new graph inference.
