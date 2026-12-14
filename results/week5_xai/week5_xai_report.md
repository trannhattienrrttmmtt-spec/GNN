# Week 5 XAI report

## Outcome

The Week 5 XAI implementation was stopped at the inference validation gate. The saved seed-42 Late Fusion record and the available seed-42 GAT checkpoint do not reproduce the same Validation result, so explanations for GAT or the combined RF/GAT prediction cannot be attributed reliably.

## Answers to requested questions

1. **Did SHAP explain RF successfully?** No. RF Validation inference reproduces, but SHAP is not installed and the package index could not be reached. No SHAP values or plots were created.
2. **Which features rank highest?** Not available; no SHAP calculation was performed. Features remain anonymous (`AF_feature_0` … `AF_feature_165`); feature 0 is the time step.
3. **Did GNNExplainer explain GAT?** No. GAT checkpoint inference does not match the seed-42 GAT result recorded by Late Fusion.
4. **Which edges are important?** None can be reported; no edge masks were generated.
5. **When do RF and GAT disagree?** Not reported. The mismatch means the available GAT probabilities are not verified as the probabilities used for the saved Late Fusion analysis.
6. **How did probability fusion change decisions?** No new decisions or transaction explanations were calculated. The saved configuration is alpha=0.30 and threshold=0.44, but this does not repair the component provenance mismatch.
7. **Did explanations pass fidelity checks?** No fidelity check was run; there are no explanations to evaluate.
8. **Are explanations stable?** Stability was not evaluated.
9. **Can this be integrated into Streamlit?** Not yet. Existing `app.py` was not changed.
10. **Research limitations:** the GAT checkpoint/provenance mismatch blocks valid component and fusion explanations; SHAP is unavailable in the current offline environment; anonymous features limit semantic interpretation; no causal conclusions can be drawn from feature or edge attribution.

## Guardrails observed

- No RF or GAT training, checkpoint updates, dataset changes, split changes, or threshold changes.
- No Test data or metrics used.
- No ChronoWave code or artifact used.
- Week 4 pipeline and Streamlit files were left unchanged.
- No synthetic explanation output was created.

## Addendum — new verified bundle run

The preceding status described the historical Late Fusion provenance gate. A separate bundle was subsequently created from the current checksummed RF/GAT artifacts; it does not restore the November 6 GAT checkpoint. On that new bundle, GNNExplainer completed for 16 Validation nodes, with full-prefix/subgraph probability difference at most `1.79e-7`. Late Fusion component terms were verified against the bundle vectors using alpha `0.30` and threshold `0.44`.

- GNNExplainer details, fidelity/stability results: [gnnexplainer validation report](gnnexplainer/gnnexplainer_validation_report.md).
- New bundle component-level Fusion output: [fusion explanation report](fusion_explanations/fusion_explanation_report.md).
- Historical checkpoint provenance remains UNVERIFIED. SHAP is still not installed, and Streamlit was not changed.

See [week5_xai_audit.md](week5_xai_audit.md) for artifact and metric details, and [xai_validation_report.md](xai_validation_report.md) for the gate results.
