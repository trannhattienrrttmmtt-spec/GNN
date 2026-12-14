# GNNExplainer Validation report

Bundle `week5-xai-af-seed42-26c2e41d0968`; verified GAT SHA256 `062c8b6de6000f30c92a6bacf89a132cebbb67e7e2c82a7ecbc95444c46b2975`.
No training, Test inference/scoring, checkpoint edits, SHAP install, or Streamlit changes were performed.

## API and computational subgraph

PyG 2.6.1 API used: `Explainer` + `GNNExplainer`, `ModelConfig(mode='multiclass_classification', task_level='node', return_type='raw')`, model explanation type, attribute node masks and object edge masks. The model emits two raw logits; the predicted-class target is selected by the model. The GAT remains in eval mode and its state hash did not change.
The GAT has two message-passing layers. Each sample uses a two-hop incoming (`source_to_target`) node set and the induced subgraph on those nodes; original edge direction is preserved. PyG 2.6.1's `directed=True` option was rejected after a smoke check showed that its returned edge mask omitted an earlier-hop edge (target probability error 0.18747); the chosen induced subgraph passed full-prefix equivalence. No manual self-loop or graph edge was added. `GATConv`'s configured internal self-loop behavior applies identically in full-prefix and subgraph calls. Unknown nodes in the prefix are retained.
For every explained node, full-prefix vs subgraph probability and subgraph vs locked-bundle probability were required to differ by at most 1.0e-05.

## Sample selection

Selection seed 4206; up to 3 per category, at most 20 unique nodes, candidate order is seeded permutation of sorted node_index. Groups E/F use Validation labels only for offline error categorization; labels are not passed to GNNExplainer.
| Group | Candidate count | Selected count |
|---|---:|---:|
| A | 377 | 3 |
| B | 123 | 3 |
| C | 51 | 3 |
| D | 2438 | 3 |
| E | 3 | 3 |
| F | 2 | 2 |

Unique explained Validation nodes: 16.

## Explanation checks

- Feature mask finite and 166 features for each sample: PASS.
- Edge mask finite and length equals directed k-hop input edge count: PASS where available; availability is recorded per node.
- Full-prefix/subgraph target probability equivalence: PASS for all generated explanations.
- GAT state frozen and eval mode retained: PASS.
- Edge masks are GNNExplainer masks. GAT attention coefficients were not extracted or described as explanation.
- Feature names remain anonymous `AF_feature_0` … `AF_feature_165`; feature 0 corresponds to `time_step`.
- Subgraph illustration shows up to 20 highest-mask edges per displayed sample; full subgraphs and masks are in JSON/CSV.

## Fidelity and stability

Fidelity deletes the top 20% edges by mask and compares the predicted-class and Illicit probabilities with deletion of the same count of uniformly sampled random edges. Per-node changes are in `explanation_fidelity.csv`. For predicted-class probability, top-edge deletion changed more than random on 3 of 13 nodes, random deletion changed more on 5, and 5 tied; mean absolute change was 0.054290 (top) vs 0.065452 (random). Thus top-edge fidelity did not consistently exceed the random baseline. This is an intervention sensitivity check, not causal evidence.
Fidelity was unavailable for 3 additional samples whose computational subgraph had no non-self message edges.
Stability was evaluated on the first selected examples in groups A, C, and E (where present), with predetermined seeds 17, 42, 2026 and 30 epochs per run. Pairwise Spearman and top-20%-Jaccard results are in `explanation_stability.csv`; they are reported as measured, not cherry-picked.
Pairwise means over 9 comparisons: edge-mask Spearman 0.556, edge top-20%-Jaccard 0.667, feature-mask Spearman 0.797, feature top-20%-Jaccard 0.303. These values describe only the small selected stability subset.

## Selected-sample feature summary

Top mean target-feature masks among selected nodes: AF_feature_163 (0.5364), AF_feature_3 (0.5341), AF_feature_162 (0.5337), AF_feature_155 (0.5336), AF_feature_161 (0.5281), AF_feature_132 (0.5278), AF_feature_53 (0.5249), AF_feature_119 (0.5245), AF_feature_89 (0.5228), AF_feature_82 (0.5226).
This is an average over the selected Validation sample, not a global population attribution.

## Limitations

GNNExplainer masks are model-dependent feature/edge importance scores. They do not prove causal effects. Edge deletion changes the graph input and can be out of distribution. The historical November 6 GAT provenance remains unverified; all outputs here are bound to the new verified bundle only.
