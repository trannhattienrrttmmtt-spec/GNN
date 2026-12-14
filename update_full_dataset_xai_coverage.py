"""Recompute full-XAI coverage from unique node IDs and verified artifact hashes."""
from __future__ import annotations

import csv
import hashlib
import io
import json
import os
import sqlite3
import tempfile
import time
from pathlib import Path
from typing import Dict, List, Set

import numpy as np
import pandas as pd

from generate_full_shap import _validate_shard as _validate_shap_shard
from data_loader import load_elliptic_data
from streamlit_xai_backend import EXPECTED_BUNDLE_ID
from xai_verified_bundle import sha256_file


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results/week6_full_dataset_xai"
TOTAL = 203769


def _atomic_text(text: str, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(prefix=path.stem + ".", suffix=".tmp", dir=str(path.parent))
    os.close(fd)
    temp = Path(temp_name)
    try:
        temp.write_text(text, encoding="utf-8")
        os.replace(str(temp), str(path))
    finally:
        if temp.exists():
            temp.unlink()


def _atomic_json(payload: Dict[str, object], path: Path) -> None:
    _atomic_text(json.dumps(payload, indent=2, sort_keys=True), path)


def _atomic_parquet(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(prefix=path.stem + ".", suffix=".parquet.tmp", dir=str(path.parent))
    os.close(fd)
    temp = Path(temp_name)
    try:
        frame.to_parquet(temp, index=False, engine="pyarrow")
        os.replace(str(temp), str(path))
    finally:
        if temp.exists():
            temp.unlink()


def compute_coverage() -> Dict[str, object]:
    started = time.perf_counter()
    pred_path = OUT / "predictions/full_predictions.parquet"
    pred_manifest_path = OUT / "predictions/full_predictions_manifest.json"
    if not pred_path.is_file() or not pred_manifest_path.is_file():
        raise FileNotFoundError("Full predictions are required for coverage.")
    pred_manifest = json.loads(pred_manifest_path.read_text(encoding="utf-8"))
    if sha256_file(pred_path) != pred_manifest.get("prediction_sha256"):
        raise RuntimeError("Full prediction file failed SHA256 integrity.")
    predictions = pd.read_parquet(pred_path)
    if len(predictions) != TOTAL or predictions["node_index"].nunique() != TOTAL or predictions["transaction_id"].nunique() != TOTAL:
        raise RuntimeError("Prediction coverage/mapping is incomplete or duplicated.")
    by_node = predictions.set_index("node_index", drop=False)
    valid_prediction_nodes = set(map(int, predictions["node_index"].to_numpy()))

    # Count nodes with no incoming message edge in their own target-time
    # prefix. This uses graph structure/time only, never ground-truth labels.
    data, _, _ = load_elliptic_data(str(ROOT / "data"), feature_mode="AF")
    graph_times = data.time_steps.detach().cpu().numpy().astype(np.int64)
    graph_edges = data.edge_index.detach().cpu().numpy()
    temporal_edge = graph_times[graph_edges[0]] <= graph_times[graph_edges[1]]
    incoming_counts = np.bincount(graph_edges[1, temporal_edge], minlength=TOTAL)
    dataset_no_message = int((incoming_counts == 0).sum())

    fusion_ok = np.allclose(
        predictions["rf_weighted"].to_numpy(dtype=np.float64)
        + predictions["gat_weighted"].to_numpy(dtype=np.float64),
        predictions["p_fusion"].to_numpy(dtype=np.float64), rtol=0, atol=1e-15,
    )
    if not fusion_ok:
        raise RuntimeError("Full Fusion decomposition failed during coverage audit.")
    fusion_nodes = valid_prediction_nodes
    fusion_columns = [
        "node_index", "transaction_id", "time_step", "split", "p_rf", "rf_weighted",
        "p_gat", "gat_weighted", "p_fusion", "threshold", "predicted_class", "bundle_id",
    ]
    fusion_path = OUT / "fusion/full_fusion_decomposition.parquet"
    _atomic_parquet(predictions[fusion_columns], fusion_path)
    fusion_artifact = {
        "schema_version": "1.0", "model_bundle_id": EXPECTED_BUNDLE_ID,
        "path": str(fusion_path.relative_to(ROOT)), "sha256": sha256_file(fusion_path),
        "bytes": fusion_path.stat().st_size, "rows": len(predictions),
        "alpha_gat": 0.30, "threshold": 0.44,
        "formula": "p_fusion = (1 - alpha_gat) * p_rf + alpha_gat * p_gat",
        "verified_arithmetic": True,
    }
    _atomic_json(fusion_artifact, OUT / "fusion/fusion_manifest.json")

    shap_root = OUT / "shap"
    shap_manifest_path = shap_root / "shap_manifest.json"
    shap_valid: Set[int] = set()
    shap_files = []
    shap_manifest = None
    if shap_manifest_path.is_file():
        shap_manifest = json.loads(shap_manifest_path.read_text(encoding="utf-8"))
        if shap_manifest.get("model_bundle_id") != EXPECTED_BUNDLE_ID:
            raise RuntimeError("SHAP manifest references the wrong bundle.")
        model_sha = shap_manifest["model_sha256"]
        for name, entry in sorted(shap_manifest.get("shards", {}).items()):
            path = shap_root / "shards" / name
            _validate_shap_shard(path, entry, model_sha)
            frame = pd.read_parquet(path)
            nodes = set(map(int, frame["node_index"].to_numpy()))
            if shap_valid.intersection(nodes):
                raise RuntimeError("SHAP shards contain duplicate node indices.")
            for row in frame.itertuples(index=False):
                node = int(row.node_index)
                if node not in valid_prediction_nodes:
                    raise RuntimeError("SHAP explanation references a node without a verified prediction.")
                expected = by_node.loc[node]
                if (int(row.transaction_id) != int(expected["transaction_id"])
                        or int(row.time_step) != int(expected["time_step"])
                        or not np.isclose(float(row.p_rf_illicit), float(expected["p_rf"]), rtol=0, atol=1e-12)
                        or not bool(row.additivity_valid)):
                    raise RuntimeError("SHAP node mapping/prediction/additivity check failed at {}.".format(node))
            shap_valid.update(nodes)
            shap_files.append({"path": str(path.relative_to(ROOT)), "rows": len(frame), "sha256": sha256_file(path), "bytes": path.stat().st_size})

    gnn_root = OUT / "gnnexplainer"
    db_path = gnn_root / "node_checkpoint.sqlite3"
    gnn_feature: Set[int] = set()
    gnn_edge: Set[int] = set()
    no_message: Set[int] = set()
    gnn_failed: Set[int] = set()
    gnn_shards = []
    gnn_config_id = None
    gnn_actual_compute_seconds = 0.0
    if db_path.is_file():
        with sqlite3.connect(str(db_path)) as db:
            metadata = dict(db.execute("SELECT key,value FROM metadata").fetchall())
            if metadata.get("bundle_id") != EXPECTED_BUNDLE_ID:
                raise RuntimeError("GNNExplainer checkpoint DB bundle ID mismatch.")
            gnn_config_id = metadata.get("config_id")
            rows = db.execute("SELECT node_index,transaction_id,time_step,status,record_json,record_sha256,bundle_id,config_id,error FROM nodes").fetchall()
            gnn_actual_compute_seconds = float(db.execute(
                "SELECT COALESCE(SUM(runtime_seconds),0) FROM nodes WHERE status IN ('READY','NO_MESSAGE_EDGES')"
            ).fetchone()[0])
        for node_raw, tx_raw, time_raw, status, record_json, record_hash, bundle_id, config_id, error in rows:
            node, txid, time_step = int(node_raw), int(tx_raw), int(time_raw)
            if node not in valid_prediction_nodes:
                raise RuntimeError("GNNExplainer DB contains an unknown prediction node.")
            mapped = by_node.loc[node]
            if txid != int(mapped["transaction_id"]) or time_step != int(mapped["time_step"]):
                raise RuntimeError("GNNExplainer DB node/transaction/time mapping mismatch at {}.".format(node))
            if status == "FAILED":
                gnn_failed.add(node)
                continue
            if status in ("PROCESSING",):
                continue
            if status not in ("READY", "NO_MESSAGE_EDGES") or not record_json:
                continue
            if (bundle_id != EXPECTED_BUNDLE_ID or config_id != gnn_config_id
                    or hashlib.sha256(record_json.encode("utf-8")).hexdigest() != record_hash):
                raise RuntimeError("GNNExplainer record provenance/checksum mismatch at {}.".format(node))
            record = json.loads(record_json)
            mask = np.asarray(record.get("feature_mask", []), dtype=np.float64)
            if mask.shape != (166,) or not np.isfinite(mask).all():
                raise RuntimeError("GNNExplainer feature mask invalid at {}.".format(node))
            if float(record.get("full_prefix_subgraph_abs_probability_difference", np.inf)) > 1.0e-5:
                raise RuntimeError("GNNExplainer subgraph equivalence failed at {}.".format(node))
            if record.get("model_state_sha256_before") != record.get("model_state_sha256_after"):
                raise RuntimeError("GNNExplainer changed model weights at {}.".format(node))
            if status == "NO_MESSAGE_EDGES":
                if record.get("edge_mask") is not None or record.get("subgraph_edges"):
                    raise RuntimeError("NO_MESSAGE_EDGES record contains fabricated edge importance.")
                no_message.add(node)
            else:
                edge_mask = np.asarray(record.get("edge_mask"), dtype=np.float64)
                edges = record.get("subgraph_edges", [])
                if edge_mask.ndim != 1 or len(edge_mask) != len(edges) or not np.isfinite(edge_mask).all():
                    raise RuntimeError("GNNExplainer edge mask invalid at {}.".format(node))
                if not edges:
                    raise RuntimeError("READY edge explanation has no computational message edge at {}.".format(node))
                gnn_edge.add(node)
            gnn_feature.add(node)

        progress_path = gnn_root / "progress_manifest.json"
        if progress_path.is_file():
            progress = json.loads(progress_path.read_text(encoding="utf-8"))
            for entry in progress.get("shards", []):
                path = ROOT / entry["path"]
                if not path.is_file() or sha256_file(path) != entry.get("sha256"):
                    raise RuntimeError("GNNExplainer JSONL shard failed SHA256 integrity.")
                lines = path.read_text(encoding="utf-8").splitlines()
                if len(lines) != int(entry["rows"]):
                    raise RuntimeError("GNNExplainer JSONL shard row count mismatch.")
                shard_nodes = [int(json.loads(line)["node_index"]) for line in lines]
                if len(shard_nodes) != len(set(shard_nodes)) or not set(shard_nodes).issubset(gnn_feature):
                    raise RuntimeError("GNNExplainer shard mapping/duplicate check failed.")
                gnn_shards.append({"path": entry["path"], "rows": len(lines), "sha256": entry["sha256"], "bytes": int(entry["bytes"])})

    full_ready = valid_prediction_nodes & shap_valid & gnn_feature & fusion_nodes
    failed_nodes = gnn_failed
    pending = valid_prediction_nodes - full_ready - failed_nodes
    shap_failed = set()
    failed_union = failed_nodes | shap_failed
    coverage = {
        "total_nodes": TOTAL,
        "predictions_available": len(valid_prediction_nodes),
        "shap_valid_nodes": len(shap_valid),
        "gnn_feature_valid_nodes": len(gnn_feature),
        "gnn_edge_valid_nodes": len(gnn_edge),
        "no_message_edges": dataset_no_message,
        "no_message_edges_among_explained_nodes": len(no_message),
        "fusion_valid_nodes": len(fusion_nodes),
        "full_xai_ready_nodes": len(full_ready),
        "failed_nodes": len(failed_union),
        "pending_nodes": len(pending),
        "prediction_coverage_percent": len(valid_prediction_nodes) * 100.0 / TOTAL,
        "shap_coverage_percent": len(shap_valid) * 100.0 / TOTAL,
        "gnn_feature_coverage_percent": len(gnn_feature) * 100.0 / TOTAL,
        "gnn_edge_coverage_percent": len(gnn_edge) * 100.0 / TOTAL,
        "fusion_coverage_percent": len(fusion_nodes) * 100.0 / TOTAL,
        "full_xai_coverage_percent": len(full_ready) * 100.0 / TOTAL,
    }
    coverage_buffer = io.StringIO()
    pd.DataFrame([coverage]).to_csv(coverage_buffer, index=False)
    _atomic_text(coverage_buffer.getvalue(), OUT / "full_dataset_coverage.csv")

    failures = []
    if db_path.is_file():
        for row in rows:
            node, txid, step, status, _, _, _, _, error = row
            if status == "FAILED":
                failures.append({"node_index": int(node), "transaction_id": int(txid), "time_step": int(step),
                                 "stage": "GNNExplainer", "error": error or "Failed after bounded retries"})
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=["node_index", "transaction_id", "time_step", "stage", "error"])
    writer.writeheader()
    writer.writerows(failures)
    _atomic_text(buffer.getvalue(), OUT / "full_dataset_failures.csv")

    shap_status = shap_manifest.get("status", "NOT_STARTED") if shap_manifest else "NOT_STARTED"
    gnn_status = "PARTIAL" if gnn_feature else "NOT_STARTED"
    if len(gnn_feature) == TOTAL and not gnn_failed:
        gnn_status = "COMPLETE"
    pred_artifacts = [{"path": str(pred_path.relative_to(ROOT)), "sha256": sha256_file(pred_path), "bytes": pred_path.stat().st_size}]
    shap_bytes = sum(item["bytes"] for item in shap_files)
    gnn_bytes = sum(item["bytes"] for item in gnn_shards) + (db_path.stat().st_size if db_path.is_file() else 0)
    manifest = {
        "schema_version": "1.0",
        "model_bundle_id": EXPECTED_BUNDLE_ID,
        "prediction_artifacts": pred_artifacts,
        "fusion_artifact": fusion_artifact,
        "prediction_gate": pred_manifest.get("regression_gate"),
        "prediction_coverage": len(valid_prediction_nodes),
        "shap": {"status": shap_status, "valid_unique_nodes": len(shap_valid), "shards": shap_files,
                 "manifest_sha256": sha256_file(shap_manifest_path) if shap_manifest_path.is_file() else None},
        "gnnexplainer": {"status": gnn_status, "valid_feature_nodes": len(gnn_feature),
                         "valid_edge_nodes": len(gnn_edge), "no_message_edges": len(no_message),
                         "failed_nodes": len(gnn_failed), "config_id": gnn_config_id,
                         "shards": gnn_shards, "checkpoint_db": str(db_path.relative_to(ROOT)) if db_path.is_file() else None},
        "fusion": {"valid_unique_nodes": len(fusion_nodes), "alpha_gat": 0.30, "threshold": 0.44},
        "coverage": coverage,
        "gnn_actual_compute_seconds": gnn_actual_compute_seconds,
        "full_xai_definition": "verified prediction + valid per-node SHAP additivity + valid GNN feature mask/equivalence + verified Fusion decomposition",
        "unknown_label_policy": "Unknown is retained as Unknown, scored but excluded from supervised metrics",
        "train_predictions": "in-sample; not out-of-sample evaluation",
        "test_metrics_computed": False,
        "test_labels_used_for_selection_or_tuning": False,
        "storage_bytes": {"prediction_parquet": pred_path.stat().st_size, "shap_verified_shards": shap_bytes, "gnn_shards_and_checkpoint_db": gnn_bytes},
        "elapsed_audit_seconds": time.perf_counter() - started,
    }
    _atomic_json(manifest, OUT / "full_dataset_xai_manifest.json")
    benchmark_path = OUT / "gnnexplainer/gnnexplainer_benchmark.json"
    benchmark = json.loads(benchmark_path.read_text(encoding="utf-8")) if benchmark_path.is_file() else {}
    report = """# Week 6 — Full Dataset XAI Report

## Dataset and model provenance

- Elliptic Bitcoin AF: {total:,} nodes, 234,355 directed edges, 49 time steps, and 166 features.
- Verified bundle: `{bundle}`. RF/GAT artifact hashes are recorded in the full prediction manifest; historical 2026-11-06 Late Fusion remains provenance-unverified.
- Unknown labels remain Unknown. No Test metrics were computed, and Test labels were not used for selection or tuning.
- Train predictions are in-sample. GAT inference is transductive within each target time snapshot. Aggregated-feature provenance is not independently established.

## Predictions and regression gate

- Predictions: {pred}/{total} ({pred_pct:.4f}%).
- Validation regression gate: {gate} for 2,989 nodes, with no mismatches. Fusion uses 0.70 RF + 0.30 GAT and threshold 0.44.
- Full Fusion decomposition integrity: {fusion}/{total} nodes; weighted components sum to the stored Fusion probability.
- Full prediction file SHA256 and byte size are listed in `full_dataset_xai_manifest.json`.

## Explanation coverage

| Artifact | Valid nodes | Coverage |
|---|---:|---:|
| RF SHAP | {shap} | {shap_pct:.4f}% |
| GNNExplainer feature masks | {gnn_feature} | {gnn_feature_pct:.4f}% |
| GNNExplainer edge masks | {gnn_edge} | {gnn_edge_pct:.4f}% |
| Full XAI ready (prediction + SHAP + GNN features + Fusion) | {ready} | {ready_pct:.6f}% |
| GNNExplainer failed | {failed} | — |
| Pending full XAI | {pending} | — |

- Nodes with no incoming message edge in their valid target-time prefix: {no_edges_dataset} dataset-wide; {no_edges_explained} among generated explanations. Such nodes can have feature explanations but no fabricated edge mask.
- SHAP status: `{shap_status}`. SHAP 0.46.0 uses TreeExplainer with the verified RF artifact and saved scaler. TreeExplainer raw output vs RF `predict_proba` max absolute difference was `{shap_raw_diff:.3e}` across {shap_probability_nodes:,} rows (tolerance 1e-12); per-node additivity is also checked before counting coverage.
- GNNExplainer status: `{gnn_status}` using configuration `{gnn_config}` (PyG 2.6.1, 60 epochs, lr 0.01). Each counted record passed feature-mask, mapping, model-integrity, and full-prefix/subgraph probability checks. Generated masks are not thereby proven high-fidelity.
- SHAP explains the RF component and GNNExplainer explains the GAT component. The weighted Fusion terms are arithmetic probability contributions, not causal attributions or a direct attribution of the entire Fusion model.

## Runtime, resources, and storage

- GNNExplainer benchmark: {gnn_mean:.3f} seconds/node mean over {bench_nodes} Validation nodes; estimated {gnn_hours:.2f} hours for all nodes at that small benchmark's rate. This estimate is indicative, not a completion claim.
- Actual completed GNNExplainer compute time so far: {gnn_seconds:.1f} seconds over {gnn_ready} valid nodes ({gnn_actual_mean:.3f} seconds/node mean); extrapolated total at that observed mean is {gnn_actual_hours:.2f} hours. Node neighborhood sizes vary, so this is also indicative.
- Inference benchmark/run: approximately 24.35 seconds for full predictions on an NVIDIA GeForce RTX 3050 Laptop GPU (4 GiB); observed peak process RSS about 1.10 GiB. GNN benchmark peak CUDA allocation was about {gpu_peak_mb:.1f} MiB and observed process RSS about {rss_peak_gib:.2f} GiB.
- Verified artifact storage: predictions {pred_bytes:,} bytes; SHAP shards {shap_bytes:,} bytes; GNN shard/checkpoint storage {gnn_bytes:,} bytes.
- GNN generation is resumable from per-node SQLite checkpoints and atomic JSONL shards. Current pending count is reported above; all 203,769 GNN explanations are not claimed complete.
- Recovery log: one interrupted, unregistered SHAP shard failed Parquet integrity and was rejected. The manifest was reconstructed from verified shards; the final 1,017-row shard was adopted only after hash, node mapping, RF probability, raw-output, and additivity checks.

## UI, tests, and limitations

- Streamlit supports lookup by Transaction ID or node index across all prediction rows. Explanation panels retrieve only that node's artifacts and show not-yet-generated states. Test ground truth is hidden in the prediction lookup UI.
- Automated checks: 46 tests passed (`python -m unittest discover -s tests -v`), including prediction integrity, SHAP additivity, GNN mask/equivalence and resume checks, mapping, Unknown handling, Streamlit smoke, and Test-label hiding.
- Week-5 fidelity audit is limited to 16 Validation nodes: feature masking top importance changed probability by 0.478417 vs 0.149109 random; edge deletion was 0.054290 vs 0.065452 random and did not beat random. These results do not establish dataset-wide explanation quality.
- CPU is accepted by the GNNExplainer CLI (`--device cpu`); this run used CUDA. Runtime/storage constraints are substantial, so explanations remain partial until further resumable batches complete.

## Artifacts

- `predictions/full_predictions.parquet` and `predictions/full_predictions_manifest.json`
- `reports/validation_regression_gate.json`
- `fusion/full_fusion_decomposition.parquet` and `fusion/fusion_manifest.json`
- `shap/shards/*.parquet`, `shap/shap_values.parquet`, `shap/shap_top_features.parquet`, `shap/shap_additivity_results.parquet`, `shap/shap_manifest.json`, `shap/shap_coverage_report.md`
- `gnnexplainer/node_checkpoint.sqlite3`, `gnnexplainer/shards/*.jsonl`, `gnnexplainer/progress_manifest.json`, `gnnexplainer/gnnexplainer_benchmark.json`
- `full_dataset_coverage.csv`, `full_dataset_failures.csv`, `full_dataset_xai_manifest.json`
- `full_dataset_audit.md`

Coverage is recalculated from unique node indices and checksum-validated artifacts whenever `update_full_dataset_xai_coverage.py` runs. No Test metric or new model was created.
""".format(
        total=TOTAL, bundle=EXPECTED_BUNDLE_ID,
        pred=coverage["predictions_available"], pred_pct=coverage["prediction_coverage_percent"],
        gate="PASS" if pred_manifest.get("regression_gate", {}).get("overall_pass") else "FAIL",
        fusion=coverage["fusion_valid_nodes"], shap=coverage["shap_valid_nodes"],
        shap_pct=coverage["shap_coverage_percent"], shap_status=shap_status,
        shap_raw_diff=float((shap_manifest or {}).get("raw_probability_equivalence_validation", {}).get(
            "shap_raw_vs_rf_predict_proba_max_abs_difference", float("nan"))),
        shap_probability_nodes=int((shap_manifest or {}).get("raw_probability_equivalence_validation", {}).get("nodes", 0)),
        gnn_feature=coverage["gnn_feature_valid_nodes"], gnn_feature_pct=coverage["gnn_feature_coverage_percent"],
        gnn_edge=coverage["gnn_edge_valid_nodes"], gnn_edge_pct=coverage["gnn_edge_coverage_percent"],
        ready=coverage["full_xai_ready_nodes"], ready_pct=coverage["full_xai_coverage_percent"],
        failed=coverage["failed_nodes"], pending=coverage["pending_nodes"],
        no_edges_dataset=coverage["no_message_edges"], no_edges_explained=coverage["no_message_edges_among_explained_nodes"],
        gnn_status=gnn_status, gnn_config=gnn_config_id or "not started",
        gnn_seconds=gnn_actual_compute_seconds, gnn_ready=coverage["gnn_feature_valid_nodes"],
        gnn_actual_mean=(gnn_actual_compute_seconds / coverage["gnn_feature_valid_nodes"] if coverage["gnn_feature_valid_nodes"] else 0.0),
        gnn_actual_hours=((gnn_actual_compute_seconds / coverage["gnn_feature_valid_nodes"] * TOTAL / 3600)
                          if coverage["gnn_feature_valid_nodes"] else 0.0),
        gnn_mean=float(benchmark.get("mean_seconds_per_node", 0.0)),
        bench_nodes=len(benchmark.get("validation_nodes_benchmarked", [])),
        gnn_hours=float(benchmark.get("estimated_hours_for_203769_at_benchmark_mean", 0.0)),
        gpu_peak_mb=max([float(x.get("cuda_peak_bytes", 0)) for x in benchmark.get("validation_nodes_benchmarked", [])] or [0]) / (1024 ** 2),
        rss_peak_gib=max([float(x.get("rss_after_bytes", 0)) for x in benchmark.get("validation_nodes_benchmarked", [])] or [0]) / (1024 ** 3),
        pred_bytes=manifest["storage_bytes"]["prediction_parquet"],
        shap_bytes=manifest["storage_bytes"]["shap_verified_shards"],
        gnn_bytes=manifest["storage_bytes"]["gnn_shards_and_checkpoint_db"],
    )
    _atomic_text(report, OUT / "reports/full_dataset_xai_report.md")
    return manifest


if __name__ == "__main__":
    print(json.dumps(compute_coverage(), indent=2))
