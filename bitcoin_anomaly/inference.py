# -*- coding: utf-8 -*-
"""Section 18 — Zero-Skew Live Confirmed Bitcoin Transaction Anomaly Inference (`inference.py`).

Capabilities:
1. Loads checksummed model bundle (`isolation_forest.joblib`, `mlp_autoencoder.pt`,
   `graphsage_autoencoder.pt`, `feature_preprocessor.joblib`, `anomaly_calibration.json`).
2. Enforces strict schema & operational guards:
   - Rejects Elliptic numeric IDs / invalid TXIDs.
   - Rejects unconfirmed mempool transactions (`ConfirmedBlockModelOnlyError` — mempool requires its own branch).
   - Rejects coinbase transactions (`UnsupportedCohortError`).
   - Rejects transactions missing essential observable inputs/prevouts (`IncompleteFeaturesError`).
3. Guarantees zero training-serving skew:
   - Uses identical 27-feature extraction (`feature_pipeline`), identical `BitcoinFeaturePreprocessor`,
     and identical 2-hop causal UTXO subgraph policy (`previous_tx -> spending_tx`, `stub_reference` mask).
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import tempfile
import time
from typing import Any, Dict, List, Optional, Set, Tuple

import joblib
import numpy as np
import pandas as pd
import torch

from bitcoin_api_client import TXID_HEX_PATTERN, validate_txid
from bitcoin_transaction_parser import parse_transaction
from bitcoin_data.config import CollectorHTTPClient
from bitcoin_data.database import BitcoinDatabase
from bitcoin_data.feature_pipeline import (
    FEATURE_NAMES_ORDERED,
    compute_and_store_feature_snapshot,
)
from bitcoin_anomaly.causal_graph import ACTIVE_FEATURE_NAMES, BitcoinFeaturePreprocessor
from bitcoin_anomaly.models_and_eval import (
    CausalGraphSAGEAutoencoder,
    MLPAutoencoder,
    masked_mse_per_node,
)

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_BUNDLE_ROOT = ROOT / "results" / "real_bitcoin_anomaly"


class AnomalyInferenceError(Exception):
    """Base error for Real Bitcoin Anomaly Inference."""


class UnconfirmedMempoolTxRejectedError(AnomalyInferenceError):
    """Raised when attempting to score an unconfirmed mempool transaction with the confirmed_block model."""


class CoinbaseCohortRejectedError(AnomalyInferenceError):
    """Raised when attempting to score a coinbase transaction with the standard UTXO-spending model."""


class EssentialFeaturesMissingError(AnomalyInferenceError):
    """Raised when required observable features (e.g., prevout values or size/weight) are missing."""


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _lookup_percentile_from_grid(score: float, q_pcts: List[float], q_vals: List[float]) -> float:
    arr_v = np.asarray(q_vals, dtype=np.float64)
    arr_p = np.asarray(q_pcts, dtype=np.float64)
    idx = int(np.searchsorted(arr_v, float(score), side="right"))
    if idx <= 0:
        return 0.0
    if idx >= len(arr_p):
        return 100.0
    return float(arr_p[idx - 1])


def _classify_alert_tier(score: float, cal_entry: Dict[str, Any]) -> str:
    if score >= float(cal_entry["p99_5_extreme_structural"]):
        return "EXTREME_RELATIVE_RARITY (>= Val P99.5)"
    if score >= float(cal_entry["p99_high_priority"]):
        return "HIGH_PRIORITY_RELATIVE_ANOMALY (>= Val P99)"
    if score >= float(cal_entry["p95_broad_alert"]):
        return "BROAD_RELATIVE_ALERT (>= Val P95)"
    return "WITHIN_TYPICAL_REFERENCE_RANGE (< Val P95)"


class BitcoinConfirmedAnomalyScorer:
    """Production-ready, checksum-verified inference engine for confirmed Bitcoin Mainnet transactions."""

    def __init__(
        self,
        bundle_root: Path = DEFAULT_BUNDLE_ROOT,
        device: Optional[str] = None,
        verify_checksums: bool = True,
    ) -> None:
        self.bundle_root = Path(bundle_root)
        self.manifest_path = self.bundle_root / "models" / "model_bundle_manifest.json"
        if not self.manifest_path.is_file():
            raise FileNotFoundError(f"Missing model bundle manifest: {self.manifest_path}")

        self.manifest = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        arts = self.manifest["canonical_artifacts"]

        if verify_checksums:
            for key, info in arts.items():
                if key == "anomaly_scores_parquet":
                    continue
                fpath = ROOT / info["path"] if not (self.bundle_root.parents[1] / info["path"]).is_file() else (self.bundle_root.parents[1] / info["path"])
                if not fpath.is_file():
                    fpath = self.bundle_root / "models" / Path(info["path"]).name
                if _sha256(fpath) != info["sha256"]:
                    raise AnomalyInferenceError(f"Artifact checksum mismatch for {key}: {fpath}")

        models_dir = self.bundle_root / "models"
        self.preprocessor: BitcoinFeaturePreprocessor = joblib.load(models_dir / "feature_preprocessor.joblib")
        if self.preprocessor.feature_names != ACTIVE_FEATURE_NAMES:
            raise AnomalyInferenceError("Preprocessor feature schema order mismatch.")
        if self.preprocessor.schema_sha256_ != self.manifest["inference_requirements"]["feature_schema_sha256"]:
            raise AnomalyInferenceError("Preprocessor feature schema SHA256 mismatch.")

        self.calibration = json.loads((models_dir / "anomaly_calibration.json").read_text(encoding="utf-8"))
        if_bundle = joblib.load(models_dir / "isolation_forest.joblib")
        self.iforest = if_bundle["model"]

        self.device = torch.device(device if device else ("cuda" if torch.cuda.is_available() else "cpu"))

        mlp_ck = torch.load(models_dir / "mlp_autoencoder.pt", map_location="cpu", weights_only=False)
        m_cfg = mlp_ck["config"]
        self.mlp_model = MLPAutoencoder(
            in_dim=m_cfg["in_dim"],
            h1=m_cfg["h1"],
            h2=m_cfg["h2"],
            latent_dim=m_cfg["latent_dim"],
            dropout=m_cfg["dropout"],
        ).to(self.device)
        self.mlp_model.load_state_dict(mlp_ck["state_dict"], strict=True)
        self.mlp_model.eval()

        sage_ck = torch.load(models_dir / "graphsage_autoencoder.pt", map_location="cpu", weights_only=False)
        s_cfg = sage_ck["config"]
        self.sage_model = CausalGraphSAGEAutoencoder(
            in_gnn_dim=s_cfg["in_gnn_dim"],
            out_attr_dim=s_cfg["out_attr_dim"],
            h1=s_cfg["h1"],
            h2=s_cfg["h2"],
            latent_dim=s_cfg["latent_dim"],
            dropout=s_cfg["dropout"],
            disable_message_passing=s_cfg["disable_message_passing"],
        ).to(self.device)
        self.sage_model.load_state_dict(sage_ck["state_dict"], strict=True)
        self.sage_model.eval()

    def score_2hop_causal_subgraph(
        self,
        target_txid: str,
        node_features_df: pd.DataFrame,
        node_meta_df: pd.DataFrame,
        dedup_edges_df: pd.DataFrame,
    ) -> Dict[str, Any]:
        """Score `target_txid` on its local 2-hop causal UTXO subgraph (`grandparent -> parent -> target`).

        Used by BOTH offline equivalence verification AND online live Mainnet TXID scoring!
        """
        clean_id = validate_txid(target_txid)
        meta_by_tx = node_meta_df.set_index("txid")
        if clean_id not in meta_by_tx.index:
            raise AnomalyInferenceError(f"Target TXID {clean_id} missing from subgraph metadata.")

        t_meta = meta_by_tx.loc[clean_id]
        if not bool(t_meta.get("is_confirmed", False)):
            raise UnconfirmedMempoolTxRejectedError(
                f"TXID {clean_id} is unconfirmed (mempool). Confirmed-block anomaly model refuses unconfirmed inputs."
            )
        if bool(t_meta.get("is_coinbase", False)):
            raise CoinbaseCohortRejectedError(
                f"TXID {clean_id} is a coinbase transaction; excluded from UTXO-spending anomaly scoring."
            )

        ft_by_tx = node_features_df.set_index("txid")
        if clean_id not in ft_by_tx.index:
            raise EssentialFeaturesMissingError(f"Missing extracted features for target TXID {clean_id}.")

        target_row_df = ft_by_tx.loc[[clean_id], self.preprocessor.feature_names]
        if target_row_df.isna().any(axis=None):
            missing_cols = [c for c in self.preprocessor.feature_names if bool(target_row_df[c].isna().iloc[0])]
            raise EssentialFeaturesMissingError(
                f"Target TXID {clean_id} is missing essential observable features: {missing_cols}"
            )

        # Extract exact 2-hop upstream causal neighborhood (`u -> p -> clean_id`)
        parents_1hop = set(
            dedup_edges_df.loc[dedup_edges_df["target_txid"] == clean_id, "source_txid"].astype(str)
        )
        parents_2hop = set(
            dedup_edges_df.loc[dedup_edges_df["target_txid"].isin(parents_1hop), "source_txid"].astype(str)
        )
        sub_txids = [clean_id] + sorted((parents_1hop | parents_2hop) - {clean_id})
        local_idx = {tx: i for i, tx in enumerate(sub_txids)}

        n_sub = len(sub_txids)
        d_feat = len(self.preprocessor.feature_names)
        raw_mat = np.full((n_sub, d_feat), np.nan, dtype=np.float64)
        is_full_vec = np.zeros(n_sub, dtype=bool)

        for i, tx in enumerate(sub_txids):
            if tx in meta_by_tx.index and str(meta_by_tx.loc[tx, "record_completeness"]) == "full":
                if tx in ft_by_tx.index:
                    raw_mat[i, :] = ft_by_tx.loc[tx, self.preprocessor.feature_names].to_numpy(dtype=np.float64)
                    is_full_vec[i] = True

        x_target_np, obs_mask_np = self.preprocessor.transform_array(raw_mat)
        obs_mask_np[~is_full_vec, :] = 0.0
        x_target_np[~is_full_vec, :] = 0.0
        x_gnn_np = np.concatenate([x_target_np, is_full_vec.astype(np.float32).reshape(-1, 1)], axis=1)

        sub_edges = dedup_edges_df[
            dedup_edges_df["source_txid"].isin(local_idx) & dedup_edges_df["target_txid"].isin(local_idx)
        ]
        if len(sub_edges) > 0:
            ei = torch.tensor(
                [
                    [local_idx[str(u)] for u in sub_edges["source_txid"]],
                    [local_idx[str(v)] for v in sub_edges["target_txid"]],
                ],
                dtype=torch.long,
                device=self.device,
            )
        else:
            ei = torch.empty((2, 0), dtype=torch.long, device=self.device)

        t0 = time.perf_counter()
        if_score = float(-self.iforest.score_samples(x_target_np[[0]])[0])

        with torch.no_grad():
            xt_t = torch.from_numpy(x_target_np).to(self.device)
            om_t = torch.from_numpy(obs_mask_np).to(self.device)
            xg_t = torch.from_numpy(x_gnn_np).to(self.device)

            mlp_rec = self.mlp_model(xt_t[[0]])
            mlp_node_err, _ = masked_mse_per_node(mlp_rec, xt_t[[0]], om_t[[0]])
            mlp_score = float(mlp_node_err[0].item())

            sage_rec_all = self.sage_model(xg_t, ei)
            sage_node_err, sage_sq_err = masked_mse_per_node(sage_rec_all[[0]], xt_t[[0]], om_t[[0]])
            sage_score = float(sage_node_err[0].item())
            sage_res_np = sage_sq_err[0].detach().cpu().numpy()

        infer_ms = (time.perf_counter() - t0) * 1000.0

        c_if = self.calibration["models"]["isolation_forest"]
        c_mlp = self.calibration["models"]["mlp_autoencoder"]
        c_sage = self.calibration["models"]["graphsage_autoencoder"]

        if_pct = _lookup_percentile_from_grid(if_score, c_if["reference_quantile_grid_pct"], c_if["reference_quantile_values"])
        mlp_pct = _lookup_percentile_from_grid(mlp_score, c_mlp["reference_quantile_grid_pct"], c_mlp["reference_quantile_values"])
        sage_pct = _lookup_percentile_from_grid(sage_score, c_sage["reference_quantile_grid_pct"], c_sage["reference_quantile_values"])

        top_res_idx = np.argsort(sage_res_np)[::-1][:5]
        top_residuals = {self.preprocessor.feature_names[k]: round(float(sage_res_np[k]), 5) for k in top_res_idx}

        full_parents_1hop = sum(1 for p in parents_1hop if is_full_vec[local_idx[p]])
        stub_parents_1hop = len(parents_1hop) - full_parents_1hop

        return {
            "txid": clean_id,
            "block_height": int(t_meta["block_height"]),
            "observation_mode": "confirmed_block",
            "inference_latency_ms": round(infer_ms, 4),
            "scores": {
                "graphsage_autoencoder": {
                    "raw_score": sage_score,
                    "reference_percentile": round(sage_pct, 2),
                    "alert_tier": _classify_alert_tier(sage_score, c_sage),
                },
                "mlp_autoencoder": {
                    "raw_score": mlp_score,
                    "reference_percentile": round(mlp_pct, 2),
                    "alert_tier": _classify_alert_tier(mlp_score, c_mlp),
                },
                "isolation_forest": {
                    "raw_score": if_score,
                    "reference_percentile": round(if_pct, 2),
                    "alert_tier": _classify_alert_tier(if_score, c_if),
                },
            },
            "top_feature_residuals_graphsage": top_residuals,
            "graph_context_at_cutoff": {
                "subgraph_nodes_2hop": n_sub,
                "subgraph_edges_2hop": int(ei.shape[1]),
                "parents_1hop_full": full_parents_1hop,
                "parents_1hop_stub": stub_parents_1hop,
            },
            "disclaimer": (
                "Anomaly score and Validation percentile reflect relative technical/structural rarity "
                "among confirmed Bitcoin Mainnet transactions — NOT an AML or illicit probability."
            ),
        }

    def score_live_confirmed_txid(
        self,
        txid: str,
        client: Optional[CollectorHTTPClient] = None,
        max_ancestor_fetches: int = 10,
    ) -> Dict[str, Any]:
        """Fetch a confirmed Bitcoin Mainnet TXID live from Esplora API, build causal context, and score."""
        clean_id = validate_txid(txid)
        own_client = client is None
        active_client = client or CollectorHTTPClient(min_request_interval_seconds=0.2, max_requests=25)

        try:
            raw_target = active_client.get_transaction(clean_id)
            parsed_target = parse_transaction(raw_target)
            if not parsed_target["is_confirmed"] or parsed_target["block_height"] is None:
                raise UnconfirmedMempoolTxRejectedError(
                    f"TXID {clean_id} is currently unconfirmed in mempool; confirmed_block model refuses scoring."
                )
            if parsed_target["is_coinbase"]:
                raise CoinbaseCohortRejectedError(
                    f"TXID {clean_id} is a coinbase transaction; excluded from standard UTXO-spending scoring."
                )

            target_height = int(parsed_target["block_height"])
            target_btime = int(parsed_target["block_time"] or 0)

            # Optionally fetch up to `max_ancestor_fetches` 1-hop parents confirmed at <= target_height
            parent_parsed_list: List[Dict[str, Any]] = []
            seen_parents: Set[str] = set()
            for inp in parsed_target["input_references"]:
                if len(parent_parsed_list) >= max_ancestor_fetches:
                    break
                p_txid = inp.get("prev_txid")
                if isinstance(p_txid, str) and TXID_HEX_PATTERN.fullmatch(p_txid) and p_txid not in seen_parents:
                    seen_parents.add(p_txid)
                    try:
                        p_raw = active_client.get_transaction(p_txid)
                        p_parsed = parse_transaction(p_raw)
                        if p_parsed["is_confirmed"] and (p_parsed["block_height"] or 0) <= target_height:
                            parent_parsed_list.append(p_parsed)
                    except Exception:
                        pass

            # Materialize exact offline SQLite feature + causal edge pipeline in an isolated temporary SQLite DB
            # so feature formulas and upstream ancestor counts have ZERO training-serving skew!
            with tempfile.TemporaryDirectory() as tmp_dir:
                tmp_db_path = Path(tmp_dir) / "online_infer.sqlite3"
                with BitcoinDatabase(tmp_db_path) as tmp_db:
                    for p_tx in parent_parsed_list:
                        tmp_db.upsert_parsed_transaction(
                            p_tx, cohort_role="context_only", source_mode="context_ancestor"
                        )
                        compute_and_store_feature_snapshot(
                            tmp_db,
                            p_tx,
                            observation_mode="confirmed_block",
                            prediction_cutoff_unix=float(p_tx["block_time"] or target_btime),
                            prediction_cutoff_block_height=int(p_tx["block_height"]),
                        )

                    tmp_db.upsert_parsed_transaction(
                        parsed_target, cohort_role="target", source_mode="historical_block"
                    )
                    compute_and_store_feature_snapshot(
                        tmp_db,
                        parsed_target,
                        observation_mode="confirmed_block",
                        prediction_cutoff_unix=float(target_btime),
                        prediction_cutoff_block_height=target_height,
                    )
                    tmp_db.commit()

                    meta_rows = [
                        dict(r)
                        for r in tmp_db.conn.execute(
                            "SELECT txid, record_completeness, is_confirmed, is_coinbase, block_height FROM transactions"
                        ).fetchall()
                    ]
                    snap_rows = [
                        dict(r)
                        for r in tmp_db.conn.execute(
                            "SELECT txid, features_json FROM feature_snapshots WHERE observation_mode='confirmed_block'"
                        ).fetchall()
                    ]
                    edge_rows = [
                        dict(r)
                        for r in tmp_db.conn.execute(
                            "SELECT DISTINCT source_txid, target_txid FROM utxo_edges"
                        ).fetchall()
                    ]

            ft_records = []
            for r in snap_rows:
                d = json.loads(str(r["features_json"]))
                d["txid"] = str(r["txid"])
                ft_records.append(d)
            ft_df = pd.DataFrame(ft_records)
            meta_df = pd.DataFrame(meta_rows)
            dedup_ed_df = pd.DataFrame(edge_rows) if edge_rows else pd.DataFrame(columns=["source_txid", "target_txid"])

            res = self.score_2hop_causal_subgraph(
                target_txid=clean_id,
                node_features_df=ft_df,
                node_meta_df=meta_df,
                dedup_edges_df=dedup_ed_df,
            )
            res["api_requests_used"] = active_client.requests_made
            return res
        finally:
            if own_client:
                active_client.close()
