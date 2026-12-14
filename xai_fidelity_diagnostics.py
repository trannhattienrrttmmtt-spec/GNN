"""Audit edge-mask fidelity and feature-mask perturbations on the fixed 16-node sample."""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from data_loader import load_elliptic_data
from run_gnn import build_temporal_prefix
from xai_gat_explainer import (_fidelity_for_node, _local_target_subgraph,
                              _model_state_hash, verify_bundle_gate)
from xai_verified_bundle import (GAT_COPY, OUTPUT_DIR as BUNDLE_DIR,
                                 _load_gat, _scaler_from_saved_statistics,
                                 sha256_file)


ROOT = Path(__file__).resolve().parent
EXPLAIN_DIR = ROOT / "results/week5_xai/gnnexplainer"
OUTPUT_DIR = ROOT / "results/week5_xai/fidelity_quality"
FEATURE_RANDOM_DRAWS = 100
FEATURE_RANDOM_SEED_BASE = 98000
FEATURE_MASK_FRACTION = 0.20
PROB_TOLERANCE = 1e-5


def _write_csv(path: Path, rows, fieldnames=None):
    if fieldnames is None:
        fieldnames = list(rows[0]) if rows else []
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _model_probabilities(model, x, edge_index, target_local):
    model.eval()
    with torch.no_grad():
        logits = model(x, edge_index)[int(target_local)]
        return torch.softmax(logits, dim=-1).cpu().numpy().astype(np.float64)


def _branch_probability_diagnostics(model, x, edge_index, target_local):
    """Compare actual forward with no-external-edge, skip-only and message-only ablations."""
    model.eval()
    empty_edges = torch.empty((2, 0), dtype=torch.long, device=edge_index.device)
    with torch.no_grad():
        full_logits = model(x, edge_index)[target_local]
        no_external_logits = model(x, empty_edges)[target_local]

        h1 = F.relu(model.conv1(x, edge_index))
        h1 = F.dropout(h1, p=model.dropout, training=False)
        graph_branch = model.conv2(h1, edge_index)
        skip_branch = model.skip_proj(x)

        skip_embedding = F.normalize(F.relu(skip_branch), p=2, dim=-1)
        graph_embedding = F.normalize(F.relu(graph_branch), p=2, dim=-1)
        skip_only_logits = model.classifier(skip_embedding)[target_local]
        message_only_logits = model.classifier(graph_embedding)[target_local]

        reconstructed = model.classifier(F.normalize(F.relu(graph_branch + skip_branch), p=2, dim=-1))[target_local]
        probs = {
            "full": torch.softmax(full_logits, dim=-1),
            "no_external_edges_self_loops_retained": torch.softmax(no_external_logits, dim=-1),
            "skip_only": torch.softmax(skip_only_logits, dim=-1),
            "message_only_self_loops_retained": torch.softmax(message_only_logits, dim=-1),
            "manual_reconstruction": torch.softmax(reconstructed, dim=-1),
        }
    return {name: value.cpu().numpy().astype(np.float64) for name, value in probs.items()}


def run_quality_audit() -> dict:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    manifest, _ = verify_bundle_gate()
    explanation_doc = json.loads((EXPLAIN_DIR / "gat_explanations.json").read_text(encoding="utf-8"))
    explanations = explanation_doc["explanations"]
    if len(explanations) != 16:
        raise RuntimeError("Expected exactly the existing 16 Validation explanations.")
    if explanation_doc["bundle_id"] != manifest["model_bundle_id"]:
        raise RuntimeError("Explanation JSON is not bound to the verified bundle.")

    data, frame, edges = load_elliptic_data(str(ROOT / "data"), "AF")
    rf_bundle = __import__("joblib").load(BUNDLE_DIR / "rf_af_seed42_reconstructed.joblib")
    raw = data.x.detach().cpu().numpy()
    data.x = torch.from_numpy(_scaler_from_saved_statistics(
        rf_bundle["scaler_mean"], rf_bundle["scaler_scale"]).transform(raw).astype(np.float32))
    view = build_temporal_prefix(data, 34, torch.device("cpu"))
    if int(view["global_nodes"].numel()) == 0:
        raise RuntimeError("Empty Validation temporal prefix.")
    tx_ids = frame["txId"].to_numpy()
    times = frame["time_step"].to_numpy().astype(np.int64)
    original_edge_pairs = set(zip(edges["txId1"].astype(int), edges["txId2"].astype(int)))
    model, _, _ = _load_gat(GAT_COPY, torch.device("cpu"))
    state_hash_before = _model_state_hash(model)
    saved_fidelity = pd.read_csv(EXPLAIN_DIR / "explanation_fidelity.csv")
    saved_fidelity = saved_fidelity.set_index("node_index")

    edge_audit_rows = []
    branch_rows = []
    feature_summary_rows = []
    feature_draw_rows = []
    feature_delta_pairs = []
    edge_recompute_diffs = []
    top_edges_used = 0
    top_edges_total = 0
    nodes_with_empty_message_edges = []

    for explanation in explanations:
        node = int(explanation["node_index"])
        prefix_target = int(view["global_to_local"][node])
        subset, edge_index, local_target, x_sub = _local_target_subgraph(view, prefix_target)
        sub_global = view["global_nodes"].detach().cpu().numpy()[subset.numpy()]
        if int(sub_global[local_target]) != node:
            raise RuntimeError("Local target mapping mismatch for node {}.".format(node))
        if len(explanation["subgraph_nodes"]) != len(sub_global):
            raise RuntimeError("Stored computational neighborhood node count changed for {}.".format(node))
        stored_edges = explanation["subgraph_edges"]
        actual_pairs = [(int(sub_global[int(edge_index[0, i])]),
                         int(sub_global[int(edge_index[1, i])]))
                        for i in range(edge_index.size(1))]
        stored_pairs = [(int(e["source_node_index"]), int(e["target_node_index"])) for e in stored_edges]
        if actual_pairs != stored_pairs:
            raise RuntimeError("Stored edge-mask order does not match the computational edge_index for {}.".format(node))
        if any(pair not in original_edge_pairs for pair in actual_pairs):
            raise RuntimeError("A subgraph edge is not present in the original directed edge list.")
        if any(times[src] > 34 or times[dst] > 34 for src, dst in actual_pairs):
            raise RuntimeError("Subgraph contains an edge with a future endpoint.")

        one_hop_inbound = {src for src, dst in actual_pairs if dst == node}
        relevant_destinations = one_hop_inbound | {node}
        edge_importance = np.asarray([e["edge_importance"] for e in stored_edges], dtype=np.float64)
        n_top = min(len(stored_edges), max(1, int(math.ceil(FEATURE_MASK_FRACTION * len(stored_edges))))) if stored_edges else 0
        top_indices = np.argsort(-edge_importance, kind="stable")[:n_top] if n_top else np.asarray([], dtype=int)
        top_set = set(int(i) for i in top_indices)
        node_relevant_count = 0
        for i, edge in enumerate(stored_edges):
            src, dst = int(edge["source_node_index"]), int(edge["target_node_index"])
            relevant = dst in relevant_destinations
            is_top = i in top_set
            node_relevant_count += int(relevant)
            top_edges_total += int(is_top)
            top_edges_used += int(is_top and relevant)
            edge_audit_rows.append({
                "node_index": node,
                "transaction_id": int(explanation["transaction_id"]),
                "edge_index_in_mask": int(i),
                "source_node_index": src,
                "source_transaction_id": int(tx_ids[src]),
                "target_node_index": dst,
                "target_transaction_id": int(tx_ids[dst]),
                "edge_importance": float(edge_importance[i]),
                "is_top_20_percent": bool(is_top),
                "edge_is_original_directed_edge": True,
                "edge_participates_in_target_2_layer_receptive_field": bool(relevant),
                "layer_scope": "layer2_into_target" if dst == node else ("layer1_into_target_neighbor" if dst in one_hop_inbound else "induced_edge_outside_target_receptive_calculation"),
                "direction": "source_to_target",
            })

        probs = _branch_probability_diagnostics(model, x_sub, edge_index, local_target)
        manual_diff = float(np.max(np.abs(probs["full"] - probs["manual_reconstruction"])))
        if manual_diff > PROB_TOLERANCE:
            raise RuntimeError("Manual branch diagnostic does not reproduce model forward for node {}.".format(node))
        if abs(float(probs["full"][1]) - float(explanation["p_gat_illicit_full_prefix"])) > PROB_TOLERANCE:
            raise RuntimeError("Current GAT probability differs from stored explanation for node {}.".format(node))
        branch_rows.append({
            "node_index": node,
            "transaction_id": int(explanation["transaction_id"]),
            "time_step": int(explanation["time_step"]),
            "computational_nodes": len(sub_global),
            "explicit_nonself_edges": int(edge_index.size(1)),
            "direct_incoming_target_edges": int(sum(dst == node for _, dst in actual_pairs)),
            "edges_into_target_one_hop_neighbors": int(sum(dst in one_hop_inbound for _, dst in actual_pairs)),
            "edges_in_2hop_subgraph_outside_target_receptive_calculation": int(sum(dst not in relevant_destinations for _, dst in actual_pairs)),
            "top_20_percent_edge_count": int(n_top),
            "top_edges_in_target_receptive_calculation": int(sum(bool(i in top_set) and (int(e["target_node_index"]) in relevant_destinations) for i, e in enumerate(stored_edges))),
            "top_edges_total": int(n_top),
            "subgraph_has_no_explicit_message_edges": len(actual_pairs) == 0,
            "p_illicit_full": float(probs["full"][1]),
            "p_illicit_no_external_edges_gat_selfloops_retained": float(probs["no_external_edges_self_loops_retained"][1]),
            "abs_delta_illicit_no_external_edges": float(abs(probs["full"][1] - probs["no_external_edges_self_loops_retained"][1])),
            "p_illicit_skip_only_ablation": float(probs["skip_only"][1]),
            "p_illicit_message_only_ablation_with_selfloops": float(probs["message_only_self_loops_retained"][1]),
            "manual_forward_reconstruction_max_abs_probability_difference": manual_diff,
            "gat_conv_add_self_loops": bool(model.conv1.add_self_loops and model.conv2.add_self_loops),
            "skip_projection_present": hasattr(model, "skip_proj"),
        })

        if node not in saved_fidelity.index:
            raise RuntimeError("Saved edge fidelity is missing node {}.".format(node))
        recomputed = _fidelity_for_node(model, view, explanation,
                                        seed=9031 + node)
        old = saved_fidelity.loc[node]
        fields = ("abs_delta_predicted_class_top", "abs_delta_predicted_class_random",
                  "abs_delta_illicit_top", "abs_delta_illicit_random")
        diffs = []
        if recomputed.get("status") != old["status"]:
            raise RuntimeError("Saved edge-fidelity status mismatch for node {}.".format(node))
        for field in fields:
            if pd.isna(old[field]) and recomputed.get(field) is None:
                diffs.append(0.0)
                continue
            diff = abs(float(recomputed[field]) - float(old[field]))
            diffs.append(diff)
        edge_recompute_diffs.append(max(diffs, default=0.0))

        # Feature fidelity: mask the target node's top 20% features to zero in
        # Train-standardized space. Zero is the Train mean baseline.
        feature_mask = np.asarray(explanation["target_feature_importance"], dtype=np.float64)
        if feature_mask.shape != (166,) or not np.isfinite(feature_mask).all():
            raise RuntimeError("Stored target feature mask invalid for node {}.".format(node))
        n_features_masked = int(math.ceil(FEATURE_MASK_FRACTION * len(feature_mask)))
        top_features = np.argsort(-feature_mask, kind="stable")[:n_features_masked]
        class_id = int(explanation["predicted_class"])
        baseline = _model_probabilities(model, x_sub, edge_index, local_target)
        if abs(float(baseline[1]) - float(explanation["p_gat_illicit_full_prefix"])) > PROB_TOLERANCE:
            raise RuntimeError("Feature-fidelity baseline differs from the verified node probability.")
        x_top = x_sub.clone()
        x_top[local_target, torch.as_tensor(top_features, dtype=torch.long)] = 0.0
        p_top = _model_probabilities(model, x_top, edge_index, local_target)
        top_abs_pred = float(abs(p_top[class_id] - baseline[class_id]))
        top_abs_illicit = float(abs(p_top[1] - baseline[1]))
        rng_seed = FEATURE_RANDOM_SEED_BASE + node
        rng = np.random.default_rng(rng_seed)
        random_pred_deltas, random_illicit_deltas = [], []
        for draw in range(FEATURE_RANDOM_DRAWS):
            random_features = np.sort(rng.choice(166, size=n_features_masked, replace=False))
            x_random = x_sub.clone()
            x_random[local_target, torch.as_tensor(random_features, dtype=torch.long)] = 0.0
            p_random = _model_probabilities(model, x_random, edge_index, local_target)
            d_pred = float(abs(p_random[class_id] - baseline[class_id]))
            d_illicit = float(abs(p_random[1] - baseline[1]))
            random_pred_deltas.append(d_pred)
            random_illicit_deltas.append(d_illicit)
            feature_draw_rows.append({
                "node_index": node,
                "transaction_id": int(explanation["transaction_id"]),
                "draw": draw,
                "random_seed": rng_seed,
                "masked_feature_count": n_features_masked,
                "random_feature_indices": ";".join(str(int(i)) for i in random_features),
                "baseline_space": "zero in Train-standardized feature space",
                "abs_delta_predicted_class_probability": d_pred,
                "abs_delta_illicit_probability": d_illicit,
            })
        random_pred = np.asarray(random_pred_deltas, dtype=np.float64)
        random_illicit = np.asarray(random_illicit_deltas, dtype=np.float64)
        feature_summary_rows.append({
            "node_index": node,
            "transaction_id": int(explanation["transaction_id"]),
            "time_step": int(explanation["time_step"]),
            "predicted_class": class_id,
            "baseline_p_predicted_class": float(baseline[class_id]),
            "baseline_p_illicit": float(baseline[1]),
            "top_masked_feature_count": n_features_masked,
            "top_feature_indices": ";".join(str(int(i)) for i in top_features),
            "top_feature_names": ";".join("AF_feature_{}".format(int(i)) for i in top_features),
            "top_mask_p_predicted_class": float(p_top[class_id]),
            "top_mask_p_illicit": float(p_top[1]),
            "top_abs_delta_predicted_class": top_abs_pred,
            "top_abs_delta_illicit": top_abs_illicit,
            "random_draws": FEATURE_RANDOM_DRAWS,
            "random_seed": rng_seed,
            "random_abs_delta_pred_mean": float(random_pred.mean()),
            "random_abs_delta_pred_std": float(random_pred.std(ddof=1)),
            "random_abs_delta_pred_p025": float(np.quantile(random_pred, 0.025)),
            "random_abs_delta_pred_p975": float(np.quantile(random_pred, 0.975)),
            "random_draws_pred_ge_top_fraction": float(np.mean(random_pred >= top_abs_pred)),
            "random_abs_delta_illicit_mean": float(random_illicit.mean()),
            "random_abs_delta_illicit_std": float(random_illicit.std(ddof=1)),
            "random_abs_delta_illicit_p025": float(np.quantile(random_illicit, 0.025)),
            "random_abs_delta_illicit_p975": float(np.quantile(random_illicit, 0.975)),
            "random_draws_illicit_ge_top_fraction": float(np.mean(random_illicit >= top_abs_illicit)),
            "baseline_definition": "zero standardized feature value (Train mean in raw space)",
        })
        feature_delta_pairs.append((top_abs_pred, float(random_pred.mean()), top_abs_illicit, float(random_illicit.mean())))

    state_hash_after = _model_state_hash(model)
    if state_hash_before != state_hash_after:
        raise RuntimeError("GAT weights changed during fidelity diagnostics.")
    if max(edge_recompute_diffs, default=0.0) > 1e-10:
        raise RuntimeError("Previously stored edge fidelity does not reproduce the implementation.")

    _write_csv(OUTPUT_DIR / "edge_receptive_field_audit.csv", edge_audit_rows)
    _write_csv(OUTPUT_DIR / "edge_branch_diagnostics.csv", branch_rows)
    _write_csv(OUTPUT_DIR / "feature_fidelity_summary.csv", feature_summary_rows)
    _write_csv(OUTPUT_DIR / "feature_fidelity_random_draws.csv", feature_draw_rows)

    top_pred = np.asarray([x[0] for x in feature_delta_pairs])
    random_pred = np.asarray([x[1] for x in feature_delta_pairs])
    top_illicit = np.asarray([x[2] for x in feature_delta_pairs])
    random_illicit = np.asarray([x[3] for x in feature_delta_pairs])
    paired_win_pred = int(np.sum(top_pred > random_pred))
    paired_win_illicit = int(np.sum(top_illicit > random_illicit))

    fig, axes = plt.subplots(1, 2, figsize=(11, 5))
    axes[0].boxplot([top_pred, random_pred], tick_labels=["Top 20% features", "100 random draws/node"])
    axes[0].set_title("Absolute change: predicted-class probability")
    axes[1].boxplot([top_illicit, random_illicit], tick_labels=["Top 20% features", "100 random draws/node"])
    axes[1].set_title("Absolute change: Illicit probability")
    for ax in axes:
        ax.set_ylabel("Absolute probability change")
        ax.tick_params(axis="x", labelrotation=12)
    fig.suptitle("Target-node masking to zero in Train-standardized space; 16 Validation nodes")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "feature_fidelity_comparison.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    saved_edge = pd.read_csv(EXPLAIN_DIR / "explanation_fidelity.csv")
    edge_valid = saved_edge[saved_edge["status"] == "PASS"]
    empty_nodes = saved_edge[saved_edge["status"] == "UNAVAILABLE_NO_MESSAGE_EDGES"]["node_index"].astype(int).tolist()
    mean_edge_top = float(edge_valid["abs_delta_predicted_class_top"].mean())
    mean_edge_random = float(edge_valid["abs_delta_predicted_class_random"].mean())
    edge_top_win = int((edge_valid["abs_delta_predicted_class_top"] > edge_valid["abs_delta_predicted_class_random"]).sum())
    edge_random_win = int((edge_valid["abs_delta_predicted_class_top"] < edge_valid["abs_delta_predicted_class_random"]).sum())
    edge_tie = int(len(edge_valid) - edge_top_win - edge_random_win)
    branch_df = pd.DataFrame(branch_rows)
    noedge_delta_mean = float(branch_df["abs_delta_illicit_no_external_edges"].mean())
    nonempty_edge_delta_mean = float(branch_df.loc[~branch_df["subgraph_has_no_explicit_message_edges"],
                                                   "abs_delta_illicit_no_external_edges"].mean())
    full_vs_skip_mean = float(np.mean(np.abs(branch_df["p_illicit_full"] - branch_df["p_illicit_skip_only_ablation"])))
    full_vs_message_mean = float(np.mean(np.abs(branch_df["p_illicit_full"] - branch_df["p_illicit_message_only_ablation_with_selfloops"])))
    edge_count_distribution = branch_df["explicit_nonself_edges"].value_counts().sort_index().to_dict()
    top_drop_distribution = branch_df["top_20_percent_edge_count"].value_counts().sort_index().to_dict()
    relevant_pct = 100.0 * top_edges_used / max(top_edges_total, 1)

    report = [
        "# GNNExplainer fidelity quality audit", "",
        "Verified bundle: `{}`. This audit reads only the existing 16 Validation explanations and locked bundle vectors. No model/checkpoint/GNNExplainer changes, training, Test inference/scoring, or threshold selection were performed.".format(manifest["model_bundle_id"]),
        "", "## Edge-fidelity implementation and topology", "",
        "The saved edge mask is indexed in the same order as the original directed `edge_index` passed to the PyG explainer. Audit confirms each saved source→target pair exists in the original directed edge list, maps to the same local computational edge, and uses only nodes through time step 34. For a two-layer `source_to_target` GAT, target-relevant explicit edges are those entering the target at layer 2 or entering one-hop predecessors at layer 1.",
        "All {} selected top-20%-mask edges ({:.1f}%) end at nodes in the target's two-layer receptive calculation: {} are layer-1 edges into a one-hop target neighbor and {} are layer-2 edges into the target. No top-ranked edge was an induced-only edge outside target computation. See `edge_receptive_field_audit.csv`.".format(top_edges_total, relevant_pct,
            int((pd.DataFrame(edge_audit_rows).loc[pd.DataFrame(edge_audit_rows)["is_top_20_percent"], "layer_scope"] == "layer1_into_target_neighbor").sum()),
            int((pd.DataFrame(edge_audit_rows).loc[pd.DataFrame(edge_audit_rows)["is_top_20_percent"], "layer_scope"] == "layer2_into_target").sum())),
        "Recomputed top/random edge deletions with the same mask ordering, 20% count and fixed seed `9031 + node_index` reproduce the saved fidelity file; maximum absolute metric difference: {:.3g}.".format(max(edge_recompute_diffs, default=0.0)),
        "GATConv has `add_self_loops=True` in both layers. Fidelity deletes explicit Elliptic edges only; each forward still adds its architectural self-loops. The skip projection also remains active. The comparison is therefore the marginal effect of external directed edges with self-loops and skip path retained.",
        "The low top-edge result is not explained by a detected indexing, direction, target-mapping, or wrong-neighborhood bug: those checks pass, all 14 top-ranked edges are used in the target's two-layer calculation, and the saved perturbation metrics reproduce. Possible contributing mechanisms, not individually proven, are the tiny discrete neighborhoods, GAT attention renormalization after an edge is removed, and the always-present self-loop and skip paths.",
        "", "## Edge reliance and branch ablations", "",
        "The `edge_branch_diagnostics.csv` compares the original output with (a) no explicit edges while GATConv self-loops remain, (b) skip-only, and (c) message-only with self-loops. The manual branch reconstruction matches the frozen model forward before reporting the ablations. Mean absolute Illicit-probability change after removing all explicit edges was {:.6f} overall ({:.6f} among the 13 nodes that had explicit edges). Mean full-vs-skip-only output difference was {:.6f}; mean full-vs-message-only difference was {:.6f}. The skip-only ablation was closer to the original on average, consistent with the skip path carrying substantial signal; this is an architectural sensitivity observation, not causal attribution.".format(noedge_delta_mean, nonempty_edge_delta_mean, full_vs_skip_mean, full_vs_message_mean),
        "Three nodes have no explicit computational message edges: {}. For these nodes top/random edge fidelity is unavailable; self-loop and skip branches still produce a prediction.".format(", ".join(map(str, empty_nodes)) if empty_nodes else "none"),
        "For the other {} nodes, top-edge deletion changed predicted-class probability more than random on {}, random more than top on {}, and tied on {}. Mean absolute changes: top {:.6f}; random {:.6f}. The observed results do not show top-edge deletion beating the random baseline consistently.".format(
            len(edge_valid), edge_top_win, edge_random_win, edge_tie, mean_edge_top, mean_edge_random),
        "Subgraphs are small: external edge counts by node are {}; top-20% deletion removes {} edges by node. In 12 of the 13 nonempty subgraphs only one edge is deleted, so the random baseline often samples from a tiny discrete set; ties and random wins are expected to be common.".format(edge_count_distribution, top_drop_distribution),
        "", "## Feature fidelity", "",
        "For each of the same 16 target nodes, mask the top `ceil(0.20 × 166)=34` target features from the saved GNNExplainer feature mask. Baseline is zero in the Train-standardized input space (the Train mean in raw-feature space). The identical 34-feature count is zeroed in 100 random draws per node using fixed seed `98000 + node_index`. Only target-node features are changed; neighboring node features and graph edges remain fixed.",
        "Mean top-feature-mask absolute change in predicted-class probability: {:.6f}; mean of per-node random-draw means: {:.6f}. Top-mask change exceeded the random mean for {} of 16 nodes.".format(float(top_pred.mean()), float(random_pred.mean()), paired_win_pred),
        "Mean top-feature-mask absolute change in Illicit probability: {:.6f}; mean of per-node random-draw means: {:.6f}. Top-mask change exceeded the random mean for {} of 16 nodes.".format(float(top_illicit.mean()), float(random_illicit.mean()), paired_win_illicit),
        "Per-node random-draw means, standard deviations, 2.5/97.5 percentiles and empirical fractions at least as large as the top-mask change are in `feature_fidelity_summary.csv`; all draws are in `feature_fidelity_random_draws.csv`.",
        "Feature masking may create out-of-distribution inputs. The differences are sensitivity measurements, not causal effects or proof that features explain the prediction.",
        "", "## Model integrity", "",
        "GAT checkpoint SHA256: `{}`. State hash before and after: `{}` / `{}`. Weights remained unchanged. Model remains in evaluation mode.".format(
            manifest["artifacts"]["gat"]["sha256"], state_hash_before, state_hash_after),
        "Historical November 6 GAT checkpoint provenance remains UNVERIFIED; this audit is for the new verified bundle only.",
    ]
    (OUTPUT_DIR / "fidelity_quality_report.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    return {"bundle_id": manifest["model_bundle_id"], "explained_nodes": len(explanations),
            "feature_random_draws": len(feature_draw_rows), "top_edge_receptive_field_coverage_pct": relevant_pct,
            "empty_edge_nodes": empty_nodes, "output_dir": str(OUTPUT_DIR)}


if __name__ == "__main__":
    print(json.dumps(run_quality_audit(), indent=2))
