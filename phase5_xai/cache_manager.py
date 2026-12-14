# -*- coding: utf-8 -*-
"""Section 14 — Deterministic, Atomic, Checksum-Isolated XAI Cache Manager (`cache_manager.py`).

Guarantees:
1. Every cache key hashes all 9 mandatory provenance fields:
   - `model_bundle_id`
   - `model_hash`
   - `dataset_schema_version`
   - `entity_id` (TXID or Elliptic node_index/txId)
   - `prediction_cutoff`
   - `graph_context_hash`
   - `explainer_config`
   - `explanation_method`
   - `explainer_seed`
2. Never reuses explanations across different model checkpoints or graph contexts.
3. Supports cache hit/miss accounting, atomic `.tmp` + `os.replace` writes, resume across runs,
   structured failure logging (`cache_failures.jsonl`), per-explanation timeout checks, and subgraph resource limits.
"""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import time
from typing import Any, Callable, Dict, Optional, Tuple


class XAIResourceLimitError(RuntimeError):
    """Raised when an explanation request exceeds configured node/edge/memory bounds."""


class XAITimeoutError(TimeoutError):
    """Raised when an explanation computation exceeds its configured timeout budget."""


def canonical_json_sha256(obj: Any) -> str:
    payload = json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


class XAICacheManager:
    """Checksum-isolated file cache with atomic save, resume, timeout, and failure logging."""

    def __init__(
        self,
        cache_dir: Path,
        max_subgraph_nodes: int = 5000,
        max_subgraph_edges: int = 20000,
        default_timeout_seconds: float = 30.0,
    ) -> None:
        self.cache_dir = Path(cache_dir)
        self.entries_dir = self.cache_dir / "entries"
        self.entries_dir.mkdir(parents=True, exist_ok=True)
        self.failure_log_path = self.cache_dir / "cache_failures.jsonl"

        self.max_subgraph_nodes = int(max_subgraph_nodes)
        self.max_subgraph_edges = int(max_subgraph_edges)
        self.default_timeout_seconds = float(default_timeout_seconds)

        self.hits: int = 0
        self.misses: int = 0
        self.writes: int = 0
        self.failures: int = 0

    @staticmethod
    def build_cache_key_spec(
        *,
        model_bundle_id: str,
        model_hash: str,
        dataset_schema_version: str,
        entity_id: str,
        prediction_cutoff: Any,
        graph_context_hash: str,
        explainer_config: Dict[str, Any],
        explanation_method: str,
        explainer_seed: int,
    ) -> Dict[str, Any]:
        if not model_bundle_id or not model_hash:
            raise ValueError("model_bundle_id and model_hash must be non-empty.")
        return {
            "model_bundle_id": str(model_bundle_id),
            "model_hash": str(model_hash),
            "dataset_schema_version": str(dataset_schema_version),
            "entity_id": str(entity_id),
            "prediction_cutoff": str(prediction_cutoff),
            "graph_context_hash": str(graph_context_hash),
            "explainer_config": explainer_config,
            "explanation_method": str(explanation_method),
            "explainer_seed": int(explainer_seed),
        }

    @classmethod
    def compute_cache_key(cls, **kwargs: Any) -> Tuple[str, Dict[str, Any]]:
        spec = cls.build_cache_key_spec(**kwargs)
        return canonical_json_sha256(spec), spec

    def check_resource_limits(self, num_nodes: int, num_edges: int) -> None:
        if int(num_nodes) > self.max_subgraph_nodes:
            raise XAIResourceLimitError(
                f"Subgraph nodes ({num_nodes}) exceed XAI resource limit ({self.max_subgraph_nodes})."
            )
        if int(num_edges) > self.max_subgraph_edges:
            raise XAIResourceLimitError(
                f"Subgraph edges ({num_edges}) exceed XAI resource limit ({self.max_subgraph_edges})."
            )

    def _entry_path(self, cache_key: str) -> Path:
        prefix = cache_key[:2]
        sub = self.entries_dir / prefix
        sub.mkdir(parents=True, exist_ok=True)
        return sub / f"{cache_key}.json"

    def log_failure(self, spec: Dict[str, Any], error: BaseException, elapsed_ms: float) -> None:
        self.failures += 1
        rec = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "error_type": type(error).__name__,
            "error_message": str(error),
            "elapsed_ms": round(float(elapsed_ms), 4),
            "key_spec": spec,
        }
        with self.failure_log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    def get(self, cache_key: str, expected_spec: Optional[Dict[str, Any]] = None) -> Optional[Dict[str, Any]]:
        fpath = self._entry_path(cache_key)
        if not fpath.is_file():
            return None
        try:
            doc = json.loads(fpath.read_text(encoding="utf-8"))
            if doc.get("cache_key") != cache_key:
                return None
            if expected_spec is not None and doc.get("key_spec") != expected_spec:
                return None
            self.hits += 1
            return doc["payload"]
        except Exception:
            return None

    def put_atomic(self, cache_key: str, key_spec: Dict[str, Any], payload: Dict[str, Any]) -> Path:
        fpath = self._entry_path(cache_key)
        tmp_path = fpath.with_suffix(f".json.tmp.{os.getpid()}.{time.time_ns()}")
        envelope = {
            "cache_key": cache_key,
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "key_spec": key_spec,
            "payload": payload,
        }
        tmp_path.write_text(json.dumps(envelope, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp_path, fpath)
        self.writes += 1
        return fpath

    def get_or_compute(
        self,
        compute_fn: Callable[[], Dict[str, Any]],
        *,
        model_bundle_id: str,
        model_hash: str,
        dataset_schema_version: str,
        entity_id: str,
        prediction_cutoff: Any,
        graph_context_hash: str,
        explainer_config: Dict[str, Any],
        explanation_method: str,
        explainer_seed: int,
        num_subgraph_nodes: int = 1,
        num_subgraph_edges: int = 0,
        timeout_seconds: Optional[float] = None,
        force_recompute: bool = False,
    ) -> Tuple[Dict[str, Any], bool, float, str]:
        """Return `(payload, cache_hit, elapsed_ms, cache_key)`."""
        cache_key, spec = self.compute_cache_key(
            model_bundle_id=model_bundle_id,
            model_hash=model_hash,
            dataset_schema_version=dataset_schema_version,
            entity_id=entity_id,
            prediction_cutoff=prediction_cutoff,
            graph_context_hash=graph_context_hash,
            explainer_config=explainer_config,
            explanation_method=explanation_method,
            explainer_seed=explainer_seed,
        )

        t0 = time.perf_counter()
        if not force_recompute:
            cached = self.get(cache_key, expected_spec=spec)
            if cached is not None:
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                return cached, True, elapsed_ms, cache_key

        self.misses += 1
        budget_s = float(timeout_seconds if timeout_seconds is not None else self.default_timeout_seconds)
        try:
            self.check_resource_limits(num_subgraph_nodes, num_subgraph_edges)
            payload = compute_fn()
            elapsed_s = time.perf_counter() - t0
            if elapsed_s > budget_s:
                raise XAITimeoutError(
                    f"Explanation for {entity_id} ({explanation_method}) took {elapsed_s:.3f}s > budget {budget_s:.3f}s."
                )
            self.put_atomic(cache_key, spec, payload)
            return payload, False, elapsed_s * 1000.0, cache_key
        except Exception as exc:
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            self.log_failure(spec, exc, elapsed_ms)
            raise

    def stats_dict(self) -> Dict[str, Any]:
        total = self.hits + self.misses
        return {
            "cache_dir": str(self.cache_dir),
            "hits": self.hits,
            "misses": self.misses,
            "writes": self.writes,
            "failures": self.failures,
            "hit_rate": round(float(self.hits) / float(total), 4) if total > 0 else 0.0,
        }
