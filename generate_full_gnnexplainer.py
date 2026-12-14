"""Resumable per-node GNNExplainer for the immutable Week-5 GAT checkpoint."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import sqlite3
import tempfile
import time
from pathlib import Path
from typing import Dict, Iterable, List

import numpy as np
import pandas as pd
import psutil
import torch

from data_loader import load_elliptic_data
from run_gnn import build_temporal_prefix
from streamlit_xai_backend import EXPECTED_BUNDLE_ID, load_verified_xai_bundle
from xai_gat_explainer import (
    EDGE_FLOW,
    EXPLAINER_EPOCHS,
    PROBABILITY_TOLERANCE,
    _feature_mask_for_target,
    _local_target_subgraph,
    _model_state_hash,
    make_explainer,
)
from xai_verified_bundle import _scaler_from_saved_statistics, sha256_file


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results/week6_full_dataset_xai/gnnexplainer"
MAX_ATTEMPTS = 2
SHARD_RANGE_SIZE = 256


def _canonical_json(value: object) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _atomic_json(value: Dict[str, object], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=path.stem + ".", suffix=".tmp", dir=str(path.parent))
    os.close(fd)
    temp = Path(name)
    try:
        temp.write_text(json.dumps(value, indent=2, sort_keys=True), encoding="utf-8")
        os.replace(str(temp), str(path))
    finally:
        if temp.exists():
            temp.unlink()


def _atomic_text(text: str, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=path.stem + ".", suffix=".tmp", dir=str(path.parent))
    os.close(fd)
    temp = Path(name)
    try:
        temp.write_text(text, encoding="utf-8")
        os.replace(str(temp), str(path))
    finally:
        if temp.exists():
            temp.unlink()


def _config(device: str) -> Dict[str, object]:
    return {
        "configuration_version": "week5-gnnexplainer-60ep-full-v1",
        "algorithm": "torch_geometric.explain.Explainer + GNNExplainer",
        "pyg_version": "2.6.1",
        "epochs": EXPLAINER_EPOCHS,
        "learning_rate": 0.01,
        "explanation_type": "model",
        "node_mask_type": "attributes",
        "edge_mask_type": "object",
        "model_config": {"mode": "multiclass_classification", "task_level": "node", "return_type": "raw"},
        "subgraph": {"num_hops": 2, "flow": EDGE_FLOW, "directed": False,
                     "induced": True, "preserve_original_edge_direction": True},
        "target_selection": "predicted class from immutable verified GAT",
        "seed_rule": "4206 + node_index",
        "equivalence_tolerance": PROBABILITY_TOLERANCE,
        "device": device,
        "max_attempts_per_node": MAX_ATTEMPTS,
    }


def _init_db(path: Path, bundle_id: str, gat_sha: str, config: Dict[str, object], resume: bool) -> sqlite3.Connection:
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.exists()
    if exists and not resume:
        raise RuntimeError("GNNExplainer checkpoint DB exists; use --resume to continue safely.")
    db = sqlite3.connect(str(path), timeout=60)
    db.execute("PRAGMA journal_mode=WAL")
    db.execute("PRAGMA synchronous=FULL")
    db.execute("CREATE TABLE IF NOT EXISTS metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL)")
    db.execute("CREATE TABLE IF NOT EXISTS nodes (node_index INTEGER PRIMARY KEY, transaction_id INTEGER NOT NULL, time_step INTEGER NOT NULL, status TEXT NOT NULL, attempts INTEGER NOT NULL, record_json TEXT, record_sha256 TEXT, runtime_seconds REAL, error TEXT, bundle_id TEXT NOT NULL, config_id TEXT NOT NULL)")
    db.commit()
    metadata = {
        "bundle_id": bundle_id,
        "gat_sha256": gat_sha,
        "config_json": _canonical_json(config),
        "config_id": hashlib.sha256(_canonical_json(config).encode("utf-8")).hexdigest(),
        "schema_version": "1.0",
    }
    existing = dict(db.execute("SELECT key, value FROM metadata").fetchall())
    if existing and existing != metadata:
        db.close()
        raise RuntimeError("GNNExplainer resume database provenance/config mismatch.")
    if not existing:
        db.executemany("INSERT INTO metadata(key,value) VALUES(?,?)", list(metadata.items()))
        db.commit()
    return db


def _get_node_status(db: sqlite3.Connection, node_index: int):
    return db.execute("SELECT status, attempts, record_json, record_sha256, bundle_id, config_id FROM nodes WHERE node_index=?", (int(node_index),)).fetchone()


def _store_processing(db, node: int, tx: int, step: int, attempts: int, bundle_id: str, config_id: str) -> None:
    db.execute(
        "INSERT INTO nodes(node_index,transaction_id,time_step,status,attempts,bundle_id,config_id) VALUES(?,?,?,?,?,?,?) "
        "ON CONFLICT(node_index) DO UPDATE SET status=excluded.status, attempts=excluded.attempts, error=NULL",
        (int(node), int(tx), int(step), "PROCESSING", int(attempts), bundle_id, config_id),
    )
    db.commit()


def _finish_node(db, node: int, tx: int, step: int, status: str, attempts: int,
                 record: Dict[str, object] | None, elapsed: float, error: str | None,
                 bundle_id: str, config_id: str) -> None:
    text = _canonical_json(record) if record is not None else None
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest() if text is not None else None
    db.execute(
        "INSERT INTO nodes(node_index,transaction_id,time_step,status,attempts,record_json,record_sha256,runtime_seconds,error,bundle_id,config_id) "
        "VALUES(?,?,?,?,?,?,?,?,?,?,?) ON CONFLICT(node_index) DO UPDATE SET status=excluded.status, attempts=excluded.attempts, "
        "record_json=excluded.record_json, record_sha256=excluded.record_sha256, runtime_seconds=excluded.runtime_seconds, error=excluded.error",
        (int(node), int(tx), int(step), status, int(attempts), text, digest, float(elapsed), error, bundle_id, config_id),
    )
    db.commit()


def _explain_one_core(model, view: Dict[str, torch.Tensor], node: int, tx_ids: np.ndarray,
                 time_steps: np.ndarray, expected_p: float, device: torch.device,
                 bundle_id: str, config_id: str) -> Dict[str, object]:
    torch.manual_seed(4206 + int(node))
    np.random.seed(4206 + int(node))
    random.seed(4206 + int(node))
    global_to_prefix = view["global_to_local"].detach().cpu()
    prefix_target = int(global_to_prefix[int(node)])
    if prefix_target < 0:
        raise RuntimeError("Target is absent from its temporal prefix.")
    subset, local_edges, local_target, x_sub = _local_target_subgraph(view, prefix_target)
    x_sub = x_sub.to(device)
    local_edges = local_edges.to(device)
    model.eval()
    with torch.no_grad():
        full_logits = model(view["x"], view["edge_index"])[prefix_target]
        full_probability = float(torch.softmax(full_logits, dim=-1)[1].item())
        sub_logits = model(x_sub, local_edges)[local_target]
        sub_probability = float(torch.softmax(sub_logits, dim=-1)[1].item())
    if abs(full_probability - float(expected_p)) > PROBABILITY_TOLERANCE:
        raise RuntimeError("Target-time GAT probability differs from saved full prediction.")
    if abs(full_probability - sub_probability) > PROBABILITY_TOLERANCE:
        raise RuntimeError("Full-prefix/subgraph target probability equivalence failed.")

    state_before = _model_state_hash(model)
    explainer = make_explainer(model, EXPLAINER_EPOCHS)
    wrapped_logits = explainer.model(x_sub, local_edges)
    model_logits = model(x_sub, local_edges)
    if not torch.allclose(wrapped_logits, model_logits, rtol=1.0e-6, atol=1.0e-7):
        raise RuntimeError("Explainer wrapper changed the model's forward output.")
    t0 = time.perf_counter()
    explanation = explainer(x_sub, local_edges, index=int(local_target))
    runtime = time.perf_counter() - t0
    feature_mask = _feature_mask_for_target(explanation, int(local_target), int(x_sub.size(0)), 166)
    edge_mask_obj = getattr(explanation, "edge_mask", None)
    edge_mask = None
    if edge_mask_obj is not None and edge_mask_obj.numel() > 0:
        edge_mask = edge_mask_obj.detach().cpu().numpy().astype(np.float64).reshape(-1)
        if edge_mask.shape != (int(local_edges.size(1)),) or not np.isfinite(edge_mask).all():
            raise RuntimeError("GNNExplainer edge mask is invalid for the local directed edge list.")
    if local_edges.size(1) > 0 and edge_mask is None:
        raise RuntimeError("GNNExplainer omitted an edge mask for a non-empty computational graph.")
    state_after = _model_state_hash(model)
    if state_before != state_after or model.training:
        raise RuntimeError("GNNExplainer changed model weights or left eval mode.")

    prefix_global_nodes = view["global_nodes"].detach().cpu().numpy()
    subset_global_nodes = prefix_global_nodes[subset.detach().cpu().numpy()]
    node_map = [
        {"local_subgraph_index": int(i), "node_index": int(g), "transaction_id": int(tx_ids[int(g)]),
         "time_step": int(time_steps[int(g)])}
        for i, g in enumerate(subset_global_nodes)
    ]
    edge_records = []
    edge_global = local_edges.detach().cpu().numpy()
    for edge_i in range(int(local_edges.size(1))):
        src_local, dst_local = int(edge_global[0, edge_i]), int(edge_global[1, edge_i])
        row = {
            "source_node_index": int(subset_global_nodes[src_local]),
            "source_transaction_id": int(tx_ids[int(subset_global_nodes[src_local])]),
            "target_node_index": int(subset_global_nodes[dst_local]),
            "target_transaction_id": int(tx_ids[int(subset_global_nodes[dst_local])]),
            "edge_direction": "source_to_target",
        }
        if edge_mask is not None:
            row["edge_importance"] = float(edge_mask[edge_i])
            row["edge_mask_source"] = "GNNExplainer mask; not GAT attention"
        edge_records.append(row)

    status = "READY" if edge_mask is not None else "NO_MESSAGE_EDGES"
    return {
        "node_index": int(node),
        "transaction_id": int(tx_ids[int(node)]),
        "time_step": int(time_steps[int(node)]),
        "bundle_id": bundle_id,
        "explanation_config_id": config_id,
        "explanation_status": status,
        "predicted_class": int(torch.argmax(full_logits).item()),
        "p_gat_illicit": full_probability,
        "feature_mask": feature_mask.tolist(),
        "target_feature_importance": feature_mask.tolist(),
        "edge_mask": edge_mask.tolist() if edge_mask is not None else None,
        "target_local_index": int(local_target),
        "node_mapping": node_map,
        "subgraph_nodes": node_map,
        "subgraph_edges": edge_records,
        "subgraph_node_count": int(len(node_map)),
        "subgraph_edge_count": int(len(edge_records)),
        "num_hops": 2,
        "edge_flow": EDGE_FLOW,
        "preserve_directed_edges": True,
        "manually_added_edges_or_self_loops": False,
        "gatconv_internal_self_loop_behavior": "checkpoint layer configuration; no explicit graph edge added",
        "explainer_seed": int(4206 + int(node)),
        "explainer_epochs": int(EXPLAINER_EPOCHS),
        "explainer_runtime_seconds": float(runtime),
        "full_prefix_subgraph_abs_probability_difference": float(abs(full_probability - sub_probability)),
        "model_state_sha256_before": state_before,
        "model_state_sha256_after": state_after,
    }


def _db_summary(db: sqlite3.Connection) -> Dict[str, int]:
    counts = dict(db.execute("SELECT status, COUNT(*) FROM nodes GROUP BY status").fetchall())
    return {
        "ready": int(counts.get("READY", 0)),
        "no_message_edges_feature_ready": int(counts.get("NO_MESSAGE_EDGES", 0)),
        "processing": int(counts.get("PROCESSING", 0)),
        "failed": int(counts.get("FAILED", 0)),
        "complete_feature_explanations": int(counts.get("READY", 0) + counts.get("NO_MESSAGE_EDGES", 0)),
    }


def _write_progress(db: sqlite3.Connection, gat_sha: str, config: Dict[str, object],
                    index_start: int, index_end: int, total_nodes: int,
                    device: str, elapsed: float) -> Dict[str, object]:
    counts = _db_summary(db)
    progress = {
        "schema_version": "1.0",
        "updated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "bundle_id": EXPECTED_BUNDLE_ID,
        "gat_sha256": gat_sha,
        "configuration": config,
        "configuration_id": hashlib.sha256(_canonical_json(config).encode("utf-8")).hexdigest(),
        "requested_node_range": {"start_inclusive": index_start, "end_exclusive": index_end},
        "total_dataset_nodes": 203769,
        "requested_target_count": int(total_nodes),
        "predictions_available": 203769,
        "gnn_feature_explanations_ready": counts["complete_feature_explanations"],
        "gnn_edge_explanations_ready": counts["ready"],
        "no_message_edges": counts["no_message_edges_feature_ready"],
        "processing": counts["processing"],
        "failed": counts["failed"],
        "pending": max(0, 203769 - counts["complete_feature_explanations"] - counts["failed"]),
        "elapsed_seconds_this_run": float(elapsed),
        "device": device,
        "checkpoint_db": "gnnexplainer/node_checkpoint.sqlite3",
        "per_node_checkpointing": "SQLite transaction with node_index primary key and record SHA256",
    }
    _atomic_json(progress, OUT / "progress_manifest.json")
    return progress


def _export_shards(db: sqlite3.Connection) -> List[Dict[str, object]]:
    shard_dir = OUT / "shards"
    shard_dir.mkdir(parents=True, exist_ok=True)
    output_entries = []
    for start in range(0, 203769, SHARD_RANGE_SIZE):
        end = min(start + SHARD_RANGE_SIZE, 203769)
        rows = db.execute(
            "SELECT node_index,record_json,record_sha256,status FROM nodes "
            "WHERE node_index>=? AND node_index<? AND status IN ('READY','NO_MESSAGE_EDGES') ORDER BY node_index",
            (start, end),
        ).fetchall()
        if not rows:
            continue
        lines = []
        for node, record_json, record_hash, _ in rows:
            if hashlib.sha256(record_json.encode("utf-8")).hexdigest() != record_hash:
                raise RuntimeError("Per-node explanation checksum mismatch at node {}.".format(node))
            lines.append(record_json)
        path = shard_dir / "explanations_{:06d}_{:06d}.jsonl".format(start, end)
        _atomic_text("\n".join(lines) + "\n", path)
        output_entries.append({"path": str(path.relative_to(ROOT)), "node_range": [start, end],
                               "rows": len(rows), "sha256": sha256_file(path), "bytes": path.stat().st_size})
    return output_entries


def _write_failures(db: sqlite3.Connection) -> None:
    rows = db.execute("SELECT node_index,transaction_id,time_step,attempts,error FROM nodes WHERE status='FAILED' ORDER BY node_index").fetchall()
    import io
    stream = io.StringIO()
    pd.DataFrame(rows, columns=["node_index", "transaction_id", "time_step", "attempts", "error"]).to_csv(stream, index=False)
    _atomic_text(stream.getvalue(), ROOT / "results/week6_full_dataset_xai/full_dataset_failures.csv")


def _run_benchmark(root: Path, device_name: str) -> Dict[str, object]:
    bundle = load_verified_xai_bundle(root)
    gat_sha = bundle["manifest"]["artifacts"]["gat"]["sha256"]
    device = torch.device(device_name)
    model = bundle["gat_model"].to(device).eval()
    data, frame, _ = load_elliptic_data(str(root / "data"), feature_mode="AF")
    scaler = _scaler_from_saved_statistics(
        np.asarray(bundle["rf_bundle"]["scaler_mean"]), np.asarray(bundle["rf_bundle"]["scaler_scale"])
    )
    data.x = torch.from_numpy(scaler.transform(data.x.numpy()).astype(np.float32))
    predictions = pd.read_parquet(root / "results/week6_full_dataset_xai/predictions/full_predictions.parquet")
    if sha256_file(root / "results/week6_full_dataset_xai/predictions/full_predictions.parquet") != json.loads(
            (root / "results/week6_full_dataset_xai/predictions/full_predictions_manifest.json").read_text())["prediction_sha256"]:
        raise RuntimeError("Full-prediction integrity failed before the GNNExplainer benchmark.")
    predictions = predictions.set_index("node_index", drop=False)
    val_nodes = predictions.loc[predictions["split"] == "validation", "node_index"].to_numpy(dtype=np.int64)
    edges = data.edge_index.detach().cpu().numpy()
    inbound: List[List[int]] = [[] for _ in range(data.num_nodes)]
    for src, dst in edges.T:
        inbound[int(dst)].append(int(src))
    sizes = []
    times = data.time_steps.numpy().astype(np.int64)
    for node in val_nodes:
        target_time = int(times[int(node)])
        first = {parent for parent in inbound[int(node)] if int(times[parent]) <= target_time}
        second = set()
        for parent in first:
            second.update(candidate for candidate in inbound[parent] if int(times[candidate]) <= target_time)
        subset = first | second | {int(node)}
        sizes.append((len(subset), int(node)))
    sizes.sort()
    selected = []
    for q in (0.0, 0.5, 0.95, 1.0):
        selected.append(sizes[min(int(q * (len(sizes) - 1)), len(sizes) - 1)][1])
    selected = list(dict.fromkeys(selected))
    times = data.time_steps.numpy().astype(np.int64)
    tx_ids = frame["txId"].to_numpy(dtype=np.int64)
    metrics = []
    process = psutil.Process()
    for node in selected:
        step = int(times[node])
        view = build_temporal_prefix(data, step, device)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        rss_before = process.memory_info().rss
        cuda_before = torch.cuda.memory_allocated(device) if device.type == "cuda" else 0
        start = time.perf_counter()
        record = _explain_one_core(model, view, node, tx_ids, times,
                                   float(predictions.loc[node, "p_gat"]), device,
                                   EXPECTED_BUNDLE_ID, hashlib.sha256(_canonical_json(_config(device_name)).encode()).hexdigest())
        elapsed = time.perf_counter() - start
        metrics.append({
            "node_index": int(node), "time_step": step,
            "computed_subgraph_nodes": record["subgraph_node_count"],
            "computed_subgraph_edges": record["subgraph_edge_count"],
            "status": record["explanation_status"],
            "runtime_seconds": elapsed,
            "rss_before_bytes": int(rss_before),
            "rss_after_bytes": int(process.memory_info().rss),
            "cuda_allocated_before_bytes": int(cuda_before),
            "cuda_peak_bytes": int(torch.cuda.max_memory_allocated(device)) if device.type == "cuda" else 0,
            "equivalence_abs_diff": record["full_prefix_subgraph_abs_probability_difference"],
        })
        del view
    values = [row["runtime_seconds"] for row in metrics]
    output = {
        "bundle_id": EXPECTED_BUNDLE_ID,
        "gat_sha256": gat_sha,
        "configuration": _config(device_name),
        "validation_nodes_benchmarked": metrics,
        "mean_seconds_per_node": float(np.mean(values)),
        "median_seconds_per_node": float(np.median(values)),
        "estimated_hours_for_203769_at_benchmark_mean": float(np.mean(values) * 203769 / 3600),
        "device": device_name,
        "note": "Estimate is based on a small fixed Validation-only neighborhood sample; it is indicative and not a completion claim.",
    }
    _atomic_json(output, OUT / "gnnexplainer_benchmark.json")
    return output


def generate(batch_size: int = 25, resume: bool = False, start_index: int = 0,
             end_index: int = 203769, max_nodes: int | None = None,
             device_name: str = "auto") -> Dict[str, object]:
    if batch_size <= 0 or start_index < 0 or end_index <= start_index or end_index > 203769:
        raise ValueError("Invalid batch size or node-index range.")
    if device_name == "auto":
        device_name = "cuda" if torch.cuda.is_available() else "cpu"
    if device_name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable; use --device cpu.")
    device = torch.device(device_name)
    OUT.mkdir(parents=True, exist_ok=True)
    bundle = load_verified_xai_bundle(ROOT)
    model = bundle["gat_model"].to(device).eval()
    gat_sha = bundle["manifest"]["artifacts"]["gat"]["sha256"]
    config = _config(device_name)
    config_id = hashlib.sha256(_canonical_json(config).encode("utf-8")).hexdigest()
    db = _init_db(OUT / "node_checkpoint.sqlite3", EXPECTED_BUNDLE_ID, gat_sha, config, resume)

    prediction_path = ROOT / "results/week6_full_dataset_xai/predictions/full_predictions.parquet"
    prediction_manifest = json.loads((prediction_path.parent / "full_predictions_manifest.json").read_text(encoding="utf-8"))
    if sha256_file(prediction_path) != prediction_manifest.get("prediction_sha256"):
        db.close()
        raise RuntimeError("Full prediction integrity gate failed; GNNExplainer stopped.")
    prediction_frame = pd.read_parquet(prediction_path)
    if prediction_frame["node_index"].duplicated().any() or len(prediction_frame) != 203769:
        db.close()
        raise RuntimeError("Full predictions have duplicate/missing nodes.")
    predictions = prediction_frame.set_index("node_index", drop=False)

    data, frame, _ = load_elliptic_data(str(ROOT / "data"), feature_mode="AF")
    if data.num_nodes != 203769 or data.x.size(1) != 166 or frame["txId"].duplicated().any():
        db.close()
        raise RuntimeError("Dataset schema/mapping failed before explanation generation.")
    if (not np.array_equal(frame["txId"].to_numpy(dtype=np.int64), prediction_frame["transaction_id"].to_numpy(dtype=np.int64))
            or not np.array_equal(frame["time_step"].to_numpy(dtype=np.int64), prediction_frame["time_step"].to_numpy(dtype=np.int64))):
        db.close()
        raise RuntimeError("Full prediction node/transaction/time mapping mismatch.")
    scaler = _scaler_from_saved_statistics(
        np.asarray(bundle["rf_bundle"]["scaler_mean"]), np.asarray(bundle["rf_bundle"]["scaler_scale"])
    )
    data.x = torch.from_numpy(scaler.transform(data.x.numpy()).astype(np.float32))
    times = data.time_steps.numpy().astype(np.int64)
    tx_ids = frame["txId"].to_numpy(dtype=np.int64)
    selected_nodes = [int(i) for i in range(start_index, end_index)]
    if max_nodes is not None:
        if max_nodes <= 0:
            db.close()
            raise ValueError("max_nodes must be positive when supplied.")
        selected_nodes = selected_nodes[:max_nodes]

    process = psutil.Process()
    started = time.perf_counter()
    completed_in_run = 0
    prefix_cache = {}
    try:
        for node in selected_nodes:
            status_row = _get_node_status(db, node)
            if status_row:
                status, attempts, record_json, record_hash, old_bundle, old_config = status_row
                if old_bundle != EXPECTED_BUNDLE_ID or old_config != config_id:
                    raise RuntimeError("Existing node checkpoint provenance/config mismatch at {}.".format(node))
                if status in ("READY", "NO_MESSAGE_EDGES"):
                    if not record_json or hashlib.sha256(record_json.encode()).hexdigest() != record_hash:
                        raise RuntimeError("Saved node explanation checksum mismatch at {}.".format(node))
                    continue
                attempts = int(attempts)
                if attempts >= MAX_ATTEMPTS:
                    continue
            else:
                attempts = 0
            step = int(times[node])
            if step not in prefix_cache:
                prefix_cache.clear()
                prefix_cache[step] = build_temporal_prefix(data, step, device)
            expected_p = float(predictions.loc[node, "p_gat"])
            _store_processing(db, node, int(tx_ids[node]), step, attempts + 1, EXPECTED_BUNDLE_ID, config_id)
            node_started = time.perf_counter()
            try:
                record = _explain_one_core(model, prefix_cache[step], node, tx_ids, times,
                                           expected_p, device, EXPECTED_BUNDLE_ID, config_id)
                encoded = _canonical_json(record)
                if len(record["feature_mask"]) != 166 or not np.isfinite(np.asarray(record["feature_mask"], dtype=np.float64)).all():
                    raise RuntimeError("Feature mask shape/finiteness validation failed.")
                _finish_node(db, node, int(tx_ids[node]), step, record["explanation_status"], attempts + 1,
                             record, time.perf_counter() - node_started, None, EXPECTED_BUNDLE_ID, config_id)
            except Exception as exc:
                status = "FAILED"
                _finish_node(db, node, int(tx_ids[node]), step, status, attempts + 1, None,
                             time.perf_counter() - node_started, "{}: {}".format(type(exc).__name__, exc),
                             EXPECTED_BUNDLE_ID, config_id)
            completed_in_run += 1
            if completed_in_run % batch_size == 0:
                progress = _write_progress(db, gat_sha, config, start_index, end_index,
                                           len(selected_nodes), device_name, time.perf_counter() - started)
                print("GNNExplainer progress: {}/{} in requested range; feature-ready={}, failed={}, RSS={:.2f} GiB".format(
                    completed_in_run, len(selected_nodes), progress["gnn_feature_explanations_ready"],
                    progress["failed"], process.memory_info().rss / (1024 ** 3)), flush=True)
        progress = _write_progress(db, gat_sha, config, start_index, end_index,
                                   len(selected_nodes), device_name, time.perf_counter() - started)
        shards = _export_shards(db)
        _write_failures(db)
        progress["shards"] = shards
        _atomic_json(progress, OUT / "progress_manifest.json")
        return progress
    finally:
        db.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch-size", type=int, default=25)
    parser.add_argument("--start-index", type=int, default=0)
    parser.add_argument("--end-index", type=int, default=203769, help="exclusive node index")
    parser.add_argument("--max-nodes", type=int)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--benchmark-only", action="store_true")
    args = parser.parse_args()
    if args.benchmark_only:
        device = args.device
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        result = _run_benchmark(ROOT, device)
    else:
        result = generate(args.batch_size, args.resume, args.start_index,
                          args.end_index, args.max_nodes, args.device)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
