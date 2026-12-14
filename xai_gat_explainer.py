"""Validation-only GNNExplainer for the immutable Week-5 verified bundle."""
from __future__ import annotations

import csv
import hashlib
import json
import math
import random
import time
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import joblib
import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr
from torch_geometric.explain import Explainer, GNNExplainer
from torch_geometric.explain.config import ModelConfig
from torch_geometric.utils import k_hop_subgraph

from data_loader import load_elliptic_data
from run_gnn import build_temporal_prefix
from xai_verified_bundle import (GAT_COPY, OUTPUT_DIR as BUNDLE_DIR,
                                 sha256_file, sha256_probability_vector,
                                 _load_gat, _load_rf)


OUTPUT_DIR = Path(__file__).resolve().parent / "results/week5_xai/gnnexplainer"
EXPECTED_BUNDLE_ID = "week5-xai-af-seed42-26c2e41d0968"
SAMPLE_SEED = 4206
MAX_PER_GROUP = 3
MAX_NODES = 20
EXPLAINER_EPOCHS = 60
STABILITY_EPOCHS = 30
STABILITY_SEEDS = (17, 42, 2026)
STABILITY_GROUPS = ("A", "C", "E")
PROBABILITY_TOLERANCE = 1e-5
EDGE_FLOW = "source_to_target"
TOP_COUNT = 20


def _write_csv(path: Path, rows: List[Dict], fieldnames: List[str] = None) -> None:
    if fieldnames is None:
        fieldnames = list(rows[0]) if rows else []
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _sha256_json(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def verify_bundle_gate() -> Tuple[dict, pd.DataFrame]:
    manifest = json.loads((BUNDLE_DIR / "model_bundle_manifest.json").read_text(encoding="utf-8"))
    if manifest.get("model_bundle_id") != EXPECTED_BUNDLE_ID:
        raise RuntimeError("Verified bundle ID mismatch.")
    if sha256_file(GAT_COPY) != manifest["artifacts"]["gat"]["sha256"]:
        raise RuntimeError("Verified GAT artifact SHA256 mismatch.")
    if sha256_file(BUNDLE_DIR / "rf_af_seed42_reconstructed.joblib") != manifest["artifacts"]["rf"]["sha256"]:
        raise RuntimeError("Verified RF artifact SHA256 mismatch.")
    if sha256_file(BUNDLE_DIR / "node_index_mapping.csv") != manifest["data_and_inference"]["node_index_mapping_sha256"]:
        raise RuntimeError("Verified node-index mapping checksum mismatch.")
    rf_bundle, rf_model = _load_rf(BUNDLE_DIR / "rf_af_seed42_reconstructed.joblib")
    gat_model, _, gat_metadata = _load_gat(GAT_COPY, torch.device("cpu"))
    rf_mean = np.asarray(rf_bundle["scaler_mean"], dtype="<f8")
    rf_scale = np.asarray(rf_bundle["scaler_scale"], dtype="<f8")
    gat_mean = np.asarray(gat_metadata["scaler_mean"], dtype=np.float64)
    gat_scale = np.asarray(gat_metadata["scaler_scale"], dtype=np.float64)
    if not np.allclose(rf_mean, gat_mean, rtol=1e-7, atol=1e-8) or not np.allclose(rf_scale, gat_scale, rtol=1e-7, atol=1e-8):
        raise RuntimeError("RF and GAT saved scaler metadata differ.")
    scaler_hash = hashlib.sha256(rf_mean.tobytes() + rf_scale.tobytes()).hexdigest()
    if scaler_hash != manifest["data_and_inference"]["scaler_statistics_sha256"]:
        raise RuntimeError("Scaler metadata checksum differs from the manifest.")
    feature_order = manifest["data_and_inference"]["feature_order"]
    expected_order = [{"index": i, "name": "AF_feature_{}".format(i),
                       "source_column": "time_step" if i == 0 else "f_{}".format(i - 1)}
                      for i in range(166)]
    if feature_order != expected_order or manifest["data_and_inference"]["feature_count"] != 166:
        raise RuntimeError("Verified bundle AF feature order/width mismatch.")
    classes = manifest["data_and_inference"]["class_mapping"]
    if classes != {"Licit": 0, "Illicit": 1, "Unknown": -1,
                   "rf_positive_class_index": list(rf_model.classes_).index(1),
                   "gat_positive_output_column": 1}:
        raise RuntimeError("Verified bundle class mapping mismatch.")
    if manifest["fusion"]["alpha"] != 0.30 or manifest["fusion"]["threshold"] != 0.44:
        raise RuntimeError("Verified bundle alpha/threshold were changed.")
    for name, file_info in manifest["validation_prediction_files"].items():
        path = BUNDLE_DIR / name
        if not path.is_file() or path.stat().st_size != file_info["bytes"] or sha256_file(path) != file_info["sha256"]:
            raise RuntimeError("Validation prediction file integrity mismatch: {}".format(name))
    node_mapping = pd.read_csv(BUNDLE_DIR / "node_index_mapping.csv")
    if node_mapping["node_index"].duplicated().any() or (node_mapping["time_step"] > 34).any():
        raise RuntimeError("Verified bundle node mapping has duplicate/future nodes.")
    files = {
        "rf": pd.read_csv(BUNDLE_DIR / "rf_validation_predictions.csv", float_precision="round_trip"),
        "gat": pd.read_csv(BUNDLE_DIR / "gat_validation_predictions.csv", float_precision="round_trip"),
        "fusion": pd.read_csv(BUNDLE_DIR / "fusion_validation_predictions.csv", float_precision="round_trip"),
    }
    expected_vectors = {
        "p_rf_illicit": files["rf"]["p_rf_illicit"].to_numpy(dtype=np.float64),
        "p_gat_illicit": files["gat"]["p_gat_illicit"].to_numpy(dtype=np.float64),
        "p_fusion_illicit": files["fusion"]["p_fusion_illicit"].to_numpy(dtype=np.float64),
    }
    for name, vector in expected_vectors.items():
        if sha256_probability_vector(vector) != manifest["prediction_vectors"][name]:
            raise RuntimeError("{} prediction-vector checksum mismatch.".format(name))
    frame = files["fusion"]
    mapping = node_mapping.set_index("node_index")
    try:
        mapped_tx = mapping.loc[frame["node_index"], "transaction_id"].to_numpy()
        mapped_time = mapping.loc[frame["node_index"], "time_step"].to_numpy()
    except KeyError as exc:
        raise RuntimeError("Validation row is absent from the saved temporal-prefix node mapping.") from exc
    if not np.array_equal(mapped_tx, frame["transaction_id"].to_numpy()) or not np.array_equal(mapped_time, frame["time_step"].to_numpy()):
        raise RuntimeError("Validation node_index/transaction/time mapping does not match the bundle.")
    for name in ("rf", "gat"):
        component = files[name]
        if not np.array_equal(component["node_index"].to_numpy(), frame["node_index"].to_numpy()):
            raise RuntimeError("Bundle prediction node ordering mismatch.")
        if not np.array_equal(component["transaction_id"].to_numpy(), frame["transaction_id"].to_numpy()):
            raise RuntimeError("Bundle transaction-ID mapping mismatch.")
    frame["rf_predicted_class_at_0.44"] = files["rf"]["rf_predicted_class_at_0.44"].to_numpy(dtype=np.int64)
    frame["gat_predicted_class_at_checkpoint_threshold"] = files["gat"][
        "gat_predicted_class_at_checkpoint_threshold"].to_numpy(dtype=np.int64)
    expected_fusion = 0.70 * expected_vectors["p_rf_illicit"] + 0.30 * expected_vectors["p_gat_illicit"]
    if not np.allclose(expected_fusion, expected_vectors["p_fusion_illicit"], rtol=0, atol=1e-15):
        raise RuntimeError("Verified bundle fusion arithmetic no longer matches its components.")
    return manifest, frame


def classify_validation_groups(frame: pd.DataFrame) -> Dict[str, List[int]]:
    """Return node indexes for A-F; labels are used only to define E/F offline."""
    rf_pred = frame["rf_predicted_class_at_0.44"].to_numpy(dtype=np.int64)
    gat_pred = frame["gat_predicted_class_at_checkpoint_threshold"].to_numpy(dtype=np.int64)
    fusion_pred = frame["fusion_predicted_class"].to_numpy(dtype=np.int64)
    y = frame["validation_label_for_offline_scoring"].to_numpy(dtype=np.int64)
    node_index = frame["node_index"].to_numpy(dtype=np.int64)
    groups = {
        "A": (rf_pred == 1) & (gat_pred == 1),
        "B": (rf_pred == 1) & (gat_pred == 0),
        "C": (rf_pred == 0) & (gat_pred == 1),
        "D": (rf_pred == 0) & (gat_pred == 0),
        "E": (fusion_pred == y) & (rf_pred != y),
        "F": (fusion_pred != y) & (rf_pred == y),
    }
    return {name: node_index[mask].tolist() for name, mask in groups.items()}


def select_validation_nodes(frame: pd.DataFrame, seed: int = SAMPLE_SEED,
                            max_per_group: int = MAX_PER_GROUP,
                            max_nodes: int = MAX_NODES) -> Tuple[pd.DataFrame, Dict[str, Dict[str, int]]]:
    candidates = classify_validation_groups(frame)
    rng = np.random.default_rng(seed)
    membership = {}
    for group, nodes in candidates.items():
        for node in nodes:
            membership.setdefault(int(node), []).append(group)
    chosen: List[int] = []
    selected_by_group: Dict[str, List[int]] = {name: [] for name in candidates}
    # Fixed group order and seeded candidate order. Duplicate nodes carry all group labels.
    for group, nodes in candidates.items():
        ordered = np.asarray(sorted(nodes), dtype=np.int64)
        if ordered.size:
            ordered = rng.permutation(ordered)
        for node in ordered:
            node = int(node)
            if len(selected_by_group[group]) >= max_per_group:
                break
            if node not in chosen:
                if len(chosen) >= max_nodes:
                    break
                chosen.append(node)
            if group in membership[node] and node not in selected_by_group[group]:
                selected_by_group[group].append(node)
    indexed = frame.set_index("node_index", drop=False)
    rows = []
    for node in chosen:
        source = indexed.loc[node]
        rows.append({
            "node_index": node,
            "transaction_id": int(source["transaction_id"]),
            "time_step": int(source["time_step"]),
            "group_membership": ",".join(membership[node]),
            "validation_label_for_offline_analysis_only": int(source["validation_label_for_offline_scoring"]),
            "p_rf_illicit": float(source["p_rf_illicit"]),
            "p_gat_illicit": float(source["p_gat_illicit"]),
            "p_fusion_illicit": float(source["p_fusion_illicit"]),
            "bundle_id": EXPECTED_BUNDLE_ID,
        })
    summary = {g: {"candidate_count": len(candidates[g]), "selected_count": len(selected_by_group[g])}
               for g in candidates}
    return pd.DataFrame(rows), summary


def make_explainer(model: torch.nn.Module, epochs: int) -> Explainer:
    return Explainer(
        model=model,
        algorithm=GNNExplainer(epochs=epochs, lr=0.01),
        explanation_type="model",
        node_mask_type="attributes",
        edge_mask_type="object",
        model_config=ModelConfig(
            mode="multiclass_classification",
            task_level="node",
            return_type="raw",
        ),
    )


def _model_state_hash(model: torch.nn.Module) -> str:
    digest = hashlib.sha256()
    for name, tensor in sorted(model.state_dict().items()):
        digest.update(name.encode())
        digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def _local_target_subgraph(view: dict, prefix_node_index: int):
    subset, edge_index, mapping, edge_mask = k_hop_subgraph(
        node_idx=int(prefix_node_index),
        num_hops=2,
        edge_index=view["edge_index"].detach().cpu(),
        relabel_nodes=True,
        num_nodes=int(view["x"].size(0)),
        flow=EDGE_FLOW,
        # PyG 2.6.1's directed=True output overwrites the edge mask on each
        # hop and omits earlier-hop edges needed by the target. Use the
        # induced subgraph on the incoming 2-hop set; original edge direction
        # is retained and full-prefix equivalence is checked per target.
        directed=False,
    )
    if mapping.numel() != 1:
        raise RuntimeError("Target node did not map to exactly one local subgraph index.")
    local_target = int(mapping.item())
    if int(subset[local_target]) != int(prefix_node_index):
        raise RuntimeError("K-hop local-to-prefix target mapping is incorrect.")
    x_sub = view["x"].detach().cpu()[subset]
    return subset, edge_index, local_target, x_sub


def _feature_mask_for_target(explanation, target_local: int, n_nodes: int, n_features: int) -> np.ndarray:
    mask = getattr(explanation, "node_mask", None)
    if mask is None:
        raise RuntimeError("GNNExplainer did not return a node feature mask.")
    values = mask.detach().cpu().numpy()
    if values.ndim == 2 and values.shape == (n_nodes, n_features):
        values = values[target_local]
    elif values.ndim == 2 and values.shape == (1, n_features):
        values = values[0]
    elif values.ndim == 1 and values.shape[0] == n_features:
        pass
    else:
        raise RuntimeError("Unexpected target feature-mask shape {}.".format(values.shape))
    if values.shape != (n_features,) or not np.isfinite(values).all():
        raise RuntimeError("Target feature mask has invalid shape or non-finite values.")
    return values.astype(np.float64)


def _run_one_explanation(model, view, global_target: int, tx_ids, times,
                         epochs: int, seed: int, expected_p_gat: float,
                         global_to_prefix: torch.Tensor) -> Dict:
    torch.manual_seed(int(seed))
    np.random.seed(int(seed))
    random.seed(int(seed))
    target_prefix = int(global_to_prefix[global_target])
    if target_prefix < 0:
        raise RuntimeError("Validation target is absent from the temporal prefix.")
    subset, edge_index, local_target, x_sub = _local_target_subgraph(view, target_prefix)
    edge_index = edge_index.to(x_sub.device)
    model.eval()
    before_hash = _model_state_hash(model)
    with torch.no_grad():
        full_logits = model(view["x"], view["edge_index"])[target_prefix]
        full_probs = torch.softmax(full_logits, dim=-1)
        sub_logits = model(x_sub, edge_index)[local_target]
        sub_probs = torch.softmax(sub_logits, dim=-1)
    p_full = float(full_probs[1].item())
    p_sub = float(sub_probs[1].item())
    probability_diff = abs(p_full - p_sub)
    if probability_diff > PROBABILITY_TOLERANCE:
        raise RuntimeError(
            "Full-prefix/subgraph target probability mismatch for node {}: {:.9g} > {:.1e}.".format(
                global_target, probability_diff, PROBABILITY_TOLERANCE))
    if abs(p_full - float(expected_p_gat)) > PROBABILITY_TOLERANCE:
        raise RuntimeError("Full-prefix GAT probability does not match the locked bundle vector for {}.".format(global_target))

    explainer = make_explainer(model, epochs)
    if not torch.allclose(explainer.model(x_sub, edge_index), model(x_sub, edge_index), rtol=0, atol=0):
        raise RuntimeError("Explainer model forward differs from the frozen GAT model.")
    predicted_class = int(torch.argmax(full_logits).item())
    start = time.perf_counter()
    explanation = explainer(x_sub, edge_index, index=local_target)
    elapsed = time.perf_counter() - start
    node_mask = _feature_mask_for_target(explanation, local_target, int(x_sub.size(0)), int(x_sub.size(1)))
    edge_mask = getattr(explanation, "edge_mask", None)
    if edge_mask is None:
        edge_values = None
    else:
        edge_values = edge_mask.detach().cpu().numpy().astype(np.float64).reshape(-1)
        if edge_values.shape != (int(edge_index.size(1)),) or not np.isfinite(edge_values).all():
            raise RuntimeError("GNNExplainer edge mask shape/non-finite validation failed for node {}.".format(global_target))
    after_hash = _model_state_hash(model)
    if before_hash != after_hash:
        raise RuntimeError("GNNExplainer changed the frozen model state for node {}.".format(global_target))
    if model.training:
        raise RuntimeError("GNNExplainer left the model in training mode.")

    global_nodes = view["global_nodes"].detach().cpu().numpy()[subset.numpy()]
    node_records = [{"local_subgraph_index": i,
                     "node_index": int(g),
                     "transaction_id": int(tx_ids[int(g)]),
                     "time_step": int(times[int(g)])}
                    for i, g in enumerate(global_nodes)]
    edge_records = []
    if edge_values is not None:
        local_edges = edge_index.detach().cpu().numpy()
        for e, value in enumerate(edge_values):
            src_local, dst_local = int(local_edges[0, e]), int(local_edges[1, e])
            src_global, dst_global = int(global_nodes[src_local]), int(global_nodes[dst_local])
            edge_records.append({
                "edge_index": e,
                "source_node_index": src_global,
                "source_transaction_id": int(tx_ids[src_global]),
                "target_node_index": dst_global,
                "target_transaction_id": int(tx_ids[dst_global]),
                "source_local_index": src_local,
                "target_local_index": dst_local,
                "edge_importance": float(value),
                "edge_mask_source": "GNNExplainer",
            })
    top_features = np.argsort(-node_mask, kind="stable")[:TOP_COUNT]
    top_edges = sorted(edge_records, key=lambda row: (-row["edge_importance"], row["edge_index"]))[:TOP_COUNT]
    feature_rows = [{"node_index": global_target, "transaction_id": int(tx_ids[global_target]),
                     "time_step": int(times[global_target]), "feature_index": int(i),
                     "feature_name": "AF_feature_{}".format(int(i)),
                     "importance": float(node_mask[i]), "rank": rank,
                     "mask_type": "GNNExplainer node attribute mask"}
                    for rank, i in enumerate(top_features, start=1)]
    return {
        "node_index": int(global_target),
        "transaction_id": int(tx_ids[global_target]),
        "time_step": int(times[global_target]),
        "predicted_class": predicted_class,
        "p_gat_illicit_full_prefix": p_full,
        "p_gat_illicit_subgraph": p_sub,
        "full_prefix_subgraph_abs_probability_difference": probability_diff,
        "probability_tolerance": PROBABILITY_TOLERANCE,
        "number_of_subgraph_nodes": int(len(node_records)),
        "number_of_subgraph_edges": int(edge_index.size(1)),
        "num_message_passing_layers": 2,
        "k_hop": 2,
        "edge_flow": EDGE_FLOW,
        "pyg_gatconv_implicit_self_loops": True,
        "manually_added_edges_or_self_loops": False,
        "explainer_seed": int(seed),
        "explainer_epochs": int(epochs),
        "explainer_runtime_seconds": float(elapsed),
        "node_mask_shape": list(explanation.node_mask.shape) if getattr(explanation, "node_mask", None) is not None else None,
        "target_feature_importance": node_mask.tolist(),
        "edge_mask_available": edge_values is not None,
        "edge_mask_shape": list(explanation.edge_mask.shape) if edge_values is not None else None,
        "edge_importance_source": "GNNExplainer edge mask; not GAT attention weights",
        "top_features": feature_rows,
        "top_edges": top_edges,
        "subgraph_nodes": node_records,
        "subgraph_edges": edge_records,
        "model_state_sha256_before": before_hash,
        "model_state_sha256_after": after_hash,
    }


def _fidelity_for_node(model, view, explanation: Dict, seed: int) -> Dict:
    edge_rows = explanation["subgraph_edges"]
    n_edges = len(edge_rows)
    base = {
        "node_index": explanation["node_index"],
        "transaction_id": explanation["transaction_id"],
        "subgraph_edge_count": n_edges,
        "perturbation_fraction": 0.20,
        "random_mask_seed": int(seed),
        "fidelity_interpretation": "probability change under edge deletion; not causal evidence",
    }
    if n_edges == 0:
        return {**base, "status": "UNAVAILABLE_NO_MESSAGE_EDGES", "original_p_predicted_class": None,
                "top_edge_mask_p_predicted_class": None, "random_edge_mask_p_predicted_class": None,
                "original_p_illicit": None, "top_edge_mask_p_illicit": None,
                "random_edge_mask_p_illicit": None}
    if not explanation["edge_mask_available"]:
        return {**base, "status": "UNAVAILABLE_NO_EDGE_MASK", "original_p_predicted_class": None,
                "top_edge_mask_p_predicted_class": None, "random_edge_mask_p_predicted_class": None,
                "original_p_illicit": None, "top_edge_mask_p_illicit": None,
                "random_edge_mask_p_illicit": None}
    global_target = int(explanation["node_index"])
    target_prefix = int(view["global_to_local"][global_target])
    subset, edge_index, local_target, x_sub = _local_target_subgraph(view, target_prefix)
    edge_index = edge_index.to(x_sub.device)
    values = np.asarray([r["edge_importance"] for r in edge_rows], dtype=np.float64)
    n_drop = max(1, int(math.ceil(0.20 * n_edges)))
    top_drop = np.argsort(-values, kind="stable")[:n_drop]
    rng = np.random.default_rng(seed)
    random_drop = np.sort(rng.choice(n_edges, size=n_drop, replace=False))
    keep_top = torch.ones(n_edges, dtype=torch.bool)
    keep_random = torch.ones(n_edges, dtype=torch.bool)
    keep_top[torch.as_tensor(top_drop)] = False
    keep_random[torch.as_tensor(random_drop)] = False
    model.eval()
    with torch.no_grad():
        original_logits = model(x_sub, edge_index)[local_target]
        top_logits = model(x_sub, edge_index[:, keep_top.to(edge_index.device)])[local_target]
        random_logits = model(x_sub, edge_index[:, keep_random.to(edge_index.device)])[local_target]
        probs = [torch.softmax(logits, dim=-1).cpu().numpy() for logits in
                 (original_logits, top_logits, random_logits)]
    predicted_class = int(np.argmax(probs[0]))
    return {
        **base,
        "status": "PASS",
        "dropped_edge_count_each": int(n_drop),
        "original_p_predicted_class": float(probs[0][predicted_class]),
        "top_edge_mask_p_predicted_class": float(probs[1][predicted_class]),
        "random_edge_mask_p_predicted_class": float(probs[2][predicted_class]),
        "abs_delta_predicted_class_top": float(abs(probs[1][predicted_class] - probs[0][predicted_class])),
        "abs_delta_predicted_class_random": float(abs(probs[2][predicted_class] - probs[0][predicted_class])),
        "original_p_illicit": float(probs[0][1]),
        "top_edge_mask_p_illicit": float(probs[1][1]),
        "random_edge_mask_p_illicit": float(probs[2][1]),
        "abs_delta_illicit_top": float(abs(probs[1][1] - probs[0][1])),
        "abs_delta_illicit_random": float(abs(probs[2][1] - probs[0][1])),
        "top_mask_edge_indices": ";".join(map(str, sorted(int(x) for x in top_drop))),
        "random_mask_edge_indices": ";".join(map(str, (int(x) for x in random_drop))),
    }


def _stability_stats(mask_a: np.ndarray, mask_b: np.ndarray) -> Tuple[float, float]:
    if mask_a.size == 0 or mask_b.size == 0:
        return float("nan"), float("nan")
    corr = spearmanr(mask_a, mask_b).statistic
    k = max(1, int(math.ceil(0.20 * len(mask_a))))
    top_a = set(np.argsort(-mask_a, kind="stable")[:k].tolist())
    top_b = set(np.argsort(-mask_b, kind="stable")[:k].tolist())
    union = top_a | top_b
    jaccard = len(top_a & top_b) / len(union) if union else 1.0
    return (float(corr) if np.isfinite(corr) else float("nan"), float(jaccard))


def _plot_examples(explanations: List[Dict], output: Path) -> None:
    if not explanations:
        return
    selected = explanations[:min(4, len(explanations))]
    fig, axes = plt.subplots(len(selected), 1, figsize=(12, 4 * len(selected)), squeeze=False)
    for ax, exp in zip(axes[:, 0], selected):
        graph = nx.DiGraph()
        for node in exp["subgraph_nodes"]:
            graph.add_node(node["node_index"])
        # Display only top 20 edges; complete edge masks remain in JSON/CSV.
        top_edges = exp["top_edges"][:TOP_COUNT]
        for edge in top_edges:
            u, v = edge["source_node_index"], edge["target_node_index"]
            old = graph.get_edge_data(u, v, {}).get("weight", 0.0)
            graph.add_edge(u, v, weight=max(old, edge["edge_importance"]))
        pos = nx.spring_layout(graph, seed=SAMPLE_SEED)
        node_colors = ["#E45756" if n == exp["node_index"] else "#72A0C1" for n in graph.nodes]
        nx.draw_networkx_nodes(graph, pos, node_color=node_colors, node_size=420, ax=ax)
        local_labels = {node["node_index"]: "L{}".format(node["local_subgraph_index"])
                        for node in exp["subgraph_nodes"]}
        nx.draw_networkx_labels(graph, pos, labels=local_labels, font_size=8, ax=ax)
        if graph.number_of_edges():
            weights = [graph[u][v]["weight"] for u, v in graph.edges]
            widths = [0.7 + 4.0 * float(w) for w in weights]
            nx.draw_networkx_edges(graph, pos, width=widths, edge_color=weights,
                                   edge_cmap=plt.cm.OrRd, arrows=True, arrowsize=12,
                                   connectionstyle="arc3,rad=0.08", ax=ax)
        ax.set_title("Node {} | tx {} | week {} | GAT P(Illicit)={:.3f} | class {}\nTop {} edges shown; complete computational subgraph and masks are saved separately".format(
            exp["node_index"], exp["transaction_id"], exp["time_step"],
            exp["p_gat_illicit_full_prefix"], exp["predicted_class"], len(top_edges)))
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(output, dpi=180, bbox_inches="tight")
    plt.close(fig)


def _plot_feature_means(explanations: List[Dict], output: Path) -> List[Dict]:
    if not explanations:
        return []
    matrix = np.asarray([e["target_feature_importance"] for e in explanations], dtype=np.float64)
    means = matrix.mean(axis=0)
    top = np.argsort(-means, kind="stable")[:TOP_COUNT]
    rows = [{"feature_index": int(i), "feature_name": "AF_feature_{}".format(int(i)),
             "mean_mask_importance_over_selected_validation_nodes": float(means[i]),
             "explained_node_count": int(len(explanations)), "rank": rank}
            for rank, i in enumerate(top, start=1)]
    names = ["AF_feature_{}".format(int(i)) for i in top[::-1]]
    values = means[top[::-1]]
    fig, ax = plt.subplots(figsize=(10, 7))
    ax.barh(names, values, color="#4C78A8")
    ax.set_xlabel("Mean GNNExplainer target feature mask")
    ax.set_title("Selected Validation samples only (not population-wide attribution)")
    fig.tight_layout()
    fig.savefig(output, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return rows


def run_explanations() -> dict:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    manifest, predictions = verify_bundle_gate()
    selected, group_summary = select_validation_nodes(predictions)
    if selected.empty:
        raise RuntimeError("No Validation nodes available for explanation.")
    _write_csv(OUTPUT_DIR / "selected_validation_nodes.csv", selected.to_dict("records"))

    data, frame, _ = load_elliptic_data(str(Path(__file__).resolve().parent / "data"), "AF")
    id_by_node = frame["txId"].to_numpy()
    time_by_node = frame["time_step"].to_numpy().astype(np.int64)
    if len(frame) != data.num_nodes:
        raise RuntimeError("Feature DataFrame and graph node count differ.")
    model, checkpoint, metadata = _load_gat(GAT_COPY, torch.device("cpu"))
    rf_mean = np.asarray(joblib.load(BUNDLE_DIR / "rf_af_seed42_reconstructed.joblib")["scaler_mean"])
    # Feature tensor preprocessing is recreated from the already verified saved scaler stats.
    raw = data.x.detach().cpu().numpy()
    rf_bundle = joblib.load(BUNDLE_DIR / "rf_af_seed42_reconstructed.joblib")
    rf_scale = np.asarray(rf_bundle["scaler_scale"])
    from xai_verified_bundle import _scaler_from_saved_statistics
    data.x = torch.from_numpy(_scaler_from_saved_statistics(rf_mean, rf_scale).transform(raw).astype(np.float32))
    view = build_temporal_prefix(data, 34, torch.device("cpu"))
    if int(time_by_node[view["global_nodes"].numpy()].max()) > 34:
        raise RuntimeError("Temporal prefix contains future nodes.")
    global_to_prefix = view["global_to_local"].detach().cpu()
    locked = predictions.set_index("node_index")
    model_hash_before = _model_state_hash(model)

    explanations: List[Dict] = []
    feature_rows: List[Dict] = []
    edge_rows: List[Dict] = []
    fidelity_rows: List[Dict] = []
    for row in selected.to_dict("records"):
        idx = int(row["node_index"])
        expected_p = float(locked.loc[idx, "p_gat_illicit"])
        explanation = _run_one_explanation(
            model, view, idx, id_by_node, time_by_node, EXPLAINER_EPOCHS,
            SAMPLE_SEED + idx, expected_p, global_to_prefix)
        explanation["bundle_id"] = EXPECTED_BUNDLE_ID
        explanation["group_membership"] = row["group_membership"]
        explanations.append(explanation)
        feature_rows.extend(explanation["top_features"])
        for edge in explanation["subgraph_edges"]:
            edge_rows.append({"node_index": idx, "transaction_id": explanation["transaction_id"],
                              "time_step": explanation["time_step"], **edge})
        fidelity_rows.append(_fidelity_for_node(model, view, explanation, seed=9031 + idx))

    # Stability uses three predetermined seeds on the first selected example in A, C and E.
    stability_targets = []
    for group in STABILITY_GROUPS:
        match = selected[selected["group_membership"].str.split(",").apply(lambda items: group in items)]
        if not match.empty:
            stability_targets.append(int(match.iloc[0]["node_index"]))
    stability_rows = []
    for idx in dict.fromkeys(stability_targets):
        expected_p = float(locked.loc[idx, "p_gat_illicit"])
        seed_runs = []
        for seed in STABILITY_SEEDS:
            run = _run_one_explanation(model, view, idx, id_by_node, time_by_node,
                                       STABILITY_EPOCHS, seed, expected_p, global_to_prefix)
            seed_runs.append(run)
        for a in range(len(seed_runs)):
            for b in range(a + 1, len(seed_runs)):
                edge_a = np.asarray([e["edge_importance"] for e in seed_runs[a]["subgraph_edges"]])
                edge_b = np.asarray([e["edge_importance"] for e in seed_runs[b]["subgraph_edges"]])
                feat_a = np.asarray(seed_runs[a]["target_feature_importance"])
                feat_b = np.asarray(seed_runs[b]["target_feature_importance"])
                edge_corr, edge_jaccard = _stability_stats(edge_a, edge_b)
                feat_corr, feat_jaccard = _stability_stats(feat_a, feat_b)
                stability_rows.append({
                    "node_index": idx, "transaction_id": int(id_by_node[idx]),
                    "seed_a": STABILITY_SEEDS[a], "seed_b": STABILITY_SEEDS[b],
                    "edge_mask_spearman": edge_corr,
                    "edge_top20pct_jaccard": edge_jaccard,
                    "feature_mask_spearman": feat_corr,
                    "feature_top20pct_jaccard": feat_jaccard,
                    "stability_epochs": STABILITY_EPOCHS,
                })

    model_hash_after = _model_state_hash(model)
    if model_hash_before != model_hash_after:
        raise RuntimeError("Frozen GAT weights changed during explanation.")
    if not explanations:
        raise RuntimeError("No successful GNNExplainer outputs; refusing to write success artifacts.")

    (OUTPUT_DIR / "gat_explanations.json").write_text(
        json.dumps({"bundle_id": EXPECTED_BUNDLE_ID,
                    "explainer": "torch_geometric.explain.Explainer + GNNExplainer",
                    "pyg_version": __import__("torch_geometric").__version__,
                    "model_config": {"mode": "multiclass_classification", "task_level": "node", "return_type": "raw"},
                    "explanation_type": "model", "node_mask_type": "attributes", "edge_mask_type": "object",
                    "model_weights_sha256_before_after": model_hash_before,
                    "explanations": explanations}, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8")
    _write_csv(OUTPUT_DIR / "gat_feature_importance.csv", feature_rows)
    _write_csv(OUTPUT_DIR / "gat_edge_importance.csv", edge_rows)
    _write_csv(OUTPUT_DIR / "explanation_fidelity.csv", fidelity_rows)
    _write_csv(OUTPUT_DIR / "explanation_stability.csv", stability_rows,
               ["node_index", "transaction_id", "seed_a", "seed_b", "edge_mask_spearman",
                "edge_top20pct_jaccard", "feature_mask_spearman", "feature_top20pct_jaccard",
                "stability_epochs"])
    _plot_examples(explanations, OUTPUT_DIR / "gat_subgraph_examples.png")
    feature_means = _plot_feature_means(explanations, OUTPUT_DIR / "gat_feature_importance.png")
    if feature_means:
        _write_csv(OUTPUT_DIR / "gat_feature_importance.csv", feature_rows + [
            {"node_index": "AGGREGATE_SELECTED_VALIDATION", "transaction_id": "", "time_step": "",
             "feature_index": row["feature_index"], "feature_name": row["feature_name"],
             "importance": row["mean_mask_importance_over_selected_validation_nodes"],
             "rank": row["rank"], "mask_type": "mean target mask over selected Validation nodes"}
            for row in feature_means])

    candidates = classify_validation_groups(predictions)
    fidelity_valid = [r for r in fidelity_rows if r.get("status") == "PASS"]
    top_better = sum(r["abs_delta_predicted_class_top"] > r["abs_delta_predicted_class_random"] for r in fidelity_valid)
    random_better = sum(r["abs_delta_predicted_class_top"] < r["abs_delta_predicted_class_random"] for r in fidelity_valid)
    fidelity_ties = len(fidelity_valid) - top_better - random_better
    mean_top_delta = float(np.mean([r["abs_delta_predicted_class_top"] for r in fidelity_valid])) if fidelity_valid else float("nan")
    mean_random_delta = float(np.mean([r["abs_delta_predicted_class_random"] for r in fidelity_valid])) if fidelity_valid else float("nan")
    mean_stability = {}
    for column in ("edge_mask_spearman", "edge_top20pct_jaccard", "feature_mask_spearman", "feature_top20pct_jaccard"):
        values = np.asarray([r[column] for r in stability_rows], dtype=np.float64)
        mean_stability[column] = float(np.nanmean(values)) if np.isfinite(values).any() else float("nan")
    report = [
        "# GNNExplainer Validation report", "",
        "Bundle `{}`; verified GAT SHA256 `{}`.".format(EXPECTED_BUNDLE_ID, manifest["artifacts"]["gat"]["sha256"]),
        "No training, Test inference/scoring, checkpoint edits, SHAP install, or Streamlit changes were performed.", "",
        "## API and computational subgraph", "",
        "PyG 2.6.1 API used: `Explainer` + `GNNExplainer`, `ModelConfig(mode='multiclass_classification', task_level='node', return_type='raw')`, model explanation type, attribute node masks and object edge masks. The model emits two raw logits; the predicted-class target is selected by the model. The GAT remains in eval mode and its state hash did not change.",
        "The GAT has two message-passing layers. Each sample uses a two-hop incoming (`source_to_target`) node set and the induced subgraph on those nodes; original edge direction is preserved. PyG 2.6.1's `directed=True` option was rejected after a smoke check showed that its returned edge mask omitted an earlier-hop edge (target probability error 0.18747); the chosen induced subgraph passed full-prefix equivalence. No manual self-loop or graph edge was added. `GATConv`'s configured internal self-loop behavior applies identically in full-prefix and subgraph calls. Unknown nodes in the prefix are retained.",
        "For every explained node, full-prefix vs subgraph probability and subgraph vs locked-bundle probability were required to differ by at most {:.1e}.".format(PROBABILITY_TOLERANCE),
        "", "## Sample selection", "",
        "Selection seed {}; up to {} per category, at most {} unique nodes, candidate order is seeded permutation of sorted node_index. Groups E/F use Validation labels only for offline error categorization; labels are not passed to GNNExplainer.".format(SAMPLE_SEED, MAX_PER_GROUP, MAX_NODES),
        "| Group | Candidate count | Selected count |", "|---|---:|---:|",
    ]
    for group in "ABCDEF":
        report.append("| {} | {} | {} |".format(group, group_summary[group]["candidate_count"], group_summary[group]["selected_count"]))
    report.extend(["", "Unique explained Validation nodes: {}.".format(len(explanations)),
                   "", "## Explanation checks", "",
                   "- Feature mask finite and 166 features for each sample: PASS.",
                   "- Edge mask finite and length equals directed k-hop input edge count: PASS where available; availability is recorded per node.",
                   "- Full-prefix/subgraph target probability equivalence: PASS for all generated explanations.",
                   "- GAT state frozen and eval mode retained: PASS.",
                   "- Edge masks are GNNExplainer masks. GAT attention coefficients were not extracted or described as explanation.",
                   "- Feature names remain anonymous `AF_feature_0` … `AF_feature_165`; feature 0 corresponds to `time_step`.",
                   "- Subgraph illustration shows up to 20 highest-mask edges per displayed sample; full subgraphs and masks are in JSON/CSV.",
                   "", "## Fidelity and stability", "",
                   "Fidelity deletes the top 20% edges by mask and compares the predicted-class and Illicit probabilities with deletion of the same count of uniformly sampled random edges. Per-node changes are in `explanation_fidelity.csv`. For predicted-class probability, top-edge deletion changed more than random on {} of {} nodes, random deletion changed more on {}, and {} tied; mean absolute change was {:.6f} (top) vs {:.6f} (random). Thus top-edge fidelity did not consistently exceed the random baseline. This is an intervention sensitivity check, not causal evidence.".format(top_better, len(fidelity_valid), random_better, fidelity_ties, mean_top_delta, mean_random_delta),
                   "Fidelity was unavailable for {} additional samples whose computational subgraph had no non-self message edges.".format(len(fidelity_rows) - len(fidelity_valid)),
                   "Stability was evaluated on the first selected examples in groups A, C, and E (where present), with predetermined seeds {} and {} epochs per run. Pairwise Spearman and top-20%-Jaccard results are in `explanation_stability.csv`; they are reported as measured, not cherry-picked.".format(", ".join(map(str, STABILITY_SEEDS)), STABILITY_EPOCHS),
                   "Pairwise means over {} comparisons: edge-mask Spearman {:.3f}, edge top-20%-Jaccard {:.3f}, feature-mask Spearman {:.3f}, feature top-20%-Jaccard {:.3f}. These values describe only the small selected stability subset.".format(
                       len(stability_rows), mean_stability["edge_mask_spearman"], mean_stability["edge_top20pct_jaccard"],
                       mean_stability["feature_mask_spearman"], mean_stability["feature_top20pct_jaccard"]),
                   "", "## Selected-sample feature summary", "",
                   "Top mean target-feature masks among selected nodes: {}.".format(", ".join("{} ({:.4f})".format(r["feature_name"], r["mean_mask_importance_over_selected_validation_nodes"]) for r in feature_means[:10])),
                   "This is an average over the selected Validation sample, not a global population attribution.",
                   "", "## Limitations", "",
                   "GNNExplainer masks are model-dependent feature/edge importance scores. They do not prove causal effects. Edge deletion changes the graph input and can be out of distribution. The historical November 6 GAT provenance remains unverified; all outputs here are bound to the new verified bundle only."])
    (OUTPUT_DIR / "gnnexplainer_validation_report.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    return {"bundle_id": EXPECTED_BUNDLE_ID, "selected": len(explanations),
            "groups": group_summary, "output_dir": str(OUTPUT_DIR)}


if __name__ == "__main__":
    result = run_explanations()
    print(json.dumps(result, indent=2))
