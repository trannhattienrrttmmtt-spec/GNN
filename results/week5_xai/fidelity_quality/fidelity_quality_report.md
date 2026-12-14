# GNNExplainer fidelity quality audit

Verified bundle: `week5-xai-af-seed42-26c2e41d0968`. This audit reads only the existing 16 Validation explanations and locked bundle vectors. No model/checkpoint/GNNExplainer changes, training, Test inference/scoring, or threshold selection were performed.

## Edge-fidelity implementation and topology

The saved edge mask is indexed in the same order as the original directed `edge_index` passed to the PyG explainer. Audit confirms each saved source→target pair exists in the original directed edge list, maps to the same local computational edge, and uses only nodes through time step 34. For a two-layer `source_to_target` GAT, target-relevant explicit edges are those entering the target at layer 2 or entering one-hop predecessors at layer 1.
All 14 selected top-20%-mask edges (100.0%) end at nodes in the target's two-layer receptive calculation: 7 are layer-1 edges into a one-hop target neighbor and 7 are layer-2 edges into the target. No top-ranked edge was an induced-only edge outside target computation. See `edge_receptive_field_audit.csv`.
Recomputed top/random edge deletions with the same mask ordering, 20% count and fixed seed `9031 + node_index` reproduce the saved fidelity file; maximum absolute metric difference: 9.54e-17.
GATConv has `add_self_loops=True` in both layers. Fidelity deletes explicit Elliptic edges only; each forward still adds its architectural self-loops. The skip projection also remains active. The comparison is therefore the marginal effect of external directed edges with self-loops and skip path retained.
The low top-edge result is not explained by a detected indexing, direction, target-mapping, or wrong-neighborhood bug: those checks pass, all 14 top-ranked edges are used in the target's two-layer calculation, and the saved perturbation metrics reproduce. Possible contributing mechanisms, not individually proven, are the tiny discrete neighborhoods, GAT attention renormalization after an edge is removed, and the always-present self-loop and skip paths.

## Edge reliance and branch ablations

The `edge_branch_diagnostics.csv` compares the original output with (a) no explicit edges while GATConv self-loops remain, (b) skip-only, and (c) message-only with self-loops. The manual branch reconstruction matches the frozen model forward before reporting the ablations. Mean absolute Illicit-probability change after removing all explicit edges was 0.065455 overall (0.080559 among the 13 nodes that had explicit edges). Mean full-vs-skip-only output difference was 0.224039; mean full-vs-message-only difference was 0.414585. The skip-only ablation was closer to the original on average, consistent with the skip path carrying substantial signal; this is an architectural sensitivity observation, not causal attribution.
Three nodes have no explicit computational message edges: 127157, 129926, 123453. For these nodes top/random edge fidelity is unavailable; self-loop and skip branches still produce a prediction.
For the other 13 nodes, top-edge deletion changed predicted-class probability more than random on 3, random more than top on 5, and tied on 5. Mean absolute changes: top 0.054290; random 0.065452. The observed results do not show top-edge deletion beating the random baseline consistently.
Subgraphs are small: external edge counts by node are {0: 3, 1: 2, 2: 8, 3: 2, 7: 1}; top-20% deletion removes {0: 3, 1: 12, 2: 1} edges by node. In 12 of the 13 nonempty subgraphs only one edge is deleted, so the random baseline often samples from a tiny discrete set; ties and random wins are expected to be common.

## Feature fidelity

For each of the same 16 target nodes, mask the top `ceil(0.20 × 166)=34` target features from the saved GNNExplainer feature mask. Baseline is zero in the Train-standardized input space (the Train mean in raw-feature space). The identical 34-feature count is zeroed in 100 random draws per node using fixed seed `98000 + node_index`. Only target-node features are changed; neighboring node features and graph edges remain fixed.
Mean top-feature-mask absolute change in predicted-class probability: 0.478417; mean of per-node random-draw means: 0.149109. Top-mask change exceeded the random mean for 16 of 16 nodes.
Mean top-feature-mask absolute change in Illicit probability: 0.478417; mean of per-node random-draw means: 0.149109. Top-mask change exceeded the random mean for 16 of 16 nodes.
Per-node random-draw means, standard deviations, 2.5/97.5 percentiles and empirical fractions at least as large as the top-mask change are in `feature_fidelity_summary.csv`; all draws are in `feature_fidelity_random_draws.csv`.
Feature masking may create out-of-distribution inputs. The differences are sensitivity measurements, not causal effects or proof that features explain the prediction.

## Model integrity

GAT checkpoint SHA256: `062c8b6de6000f30c92a6bacf89a132cebbb67e7e2c82a7ecbc95444c46b2975`. State hash before and after: `f2b67b50ea9e3498e3e2107cae38b437ee17e8e509751bd7363383bd15f105d0` / `f2b67b50ea9e3498e3e2107cae38b437ee17e8e509751bd7363383bd15f105d0`. Weights remained unchanged. Model remains in evaluation mode.
Historical November 6 GAT checkpoint provenance remains UNVERIFIED; this audit is for the new verified bundle only.
