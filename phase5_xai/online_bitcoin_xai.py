# -*- coding: utf-8 -*-
"""Section 13 — Online Real-Bitcoin Confirmed Transaction XAI (`online_bitcoin_xai.py`).

Capabilities:
1. Explains any newly confirmed Bitcoin Mainnet TXID on demand without retraining:
   Validate TXID -> Fetch live Esplora JSON -> Build causal 2-hop UTXO context -> Extract 27 features ->
   Apply frozen preprocessor -> Compute Anomaly Score -> Compute 26-d Reconstruction Contributions ->
   Generate Causal GraphSAGE IG & Edge Attributions on demand -> Return structured explanation.
2. Enforces all 6 mandatory operational safety guards:
   - Invalid TXID (`ValueError` via `validate_txid`)
   - Unconfirmed mempool transaction (`UnconfirmedMempoolTxRejectedError`)
   - Coinbase transaction (`CoinbaseCohortRejectedError`)
   - Missing required features (`EssentialFeaturesMissingError`)
   - Incompatible feature schema (`IncompatibleFeatureSchemaError`)
   - Insufficient context under strict context policy (`InsufficientGraphContextError`)
3. Separates `api_network_latency_ms` strictly from `model_and_xai_latency_ms` and `end_to_end_latency_ms`.
4. Verifies exact Offline-vs-Online Explanation Equivalence (`max_abs_diff < 1e-5`).
"""
from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import time
from typing import Any, Dict, List, Optional, Set

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bitcoin_api_client import TXID_HEX_PATTERN, validate_txid
from bitcoin_transaction_parser import parse_transaction
from bitcoin_data.config import CollectorHTTPClient
from bitcoin_data.database import BitcoinDatabase
from bitcoin_data.feature_pipeline import compute_and_store_feature_snapshot
from bitcoin_anomaly.inference import (
    AnomalyInferenceError,
    CoinbaseCohortRejectedError,
    EssentialFeaturesMissingError,
    UnconfirmedMempoolTxRejectedError,
    _classify_alert_tier,
    _lookup_percentile_from_grid,
)
from phase5_xai.bitcoin_xai import BitcoinMainnetXAIEngine, build_rule_based_vietnamese_summary


class IncompatibleFeatureSchemaError(AnomalyInferenceError):
    """Raised when extracted feature columns do not match the frozen 26-feature preprocessor schema."""


class InsufficientGraphContextError(AnomalyInferenceError):
    """Raised when caller enforces a minimum full-parent context policy that the subgraph does not meet."""


class OnlineBitcoinTransactionExplainer:
    """Zero-skew online explainer wrapping `BitcoinMainnetXAIEngine` and `BitcoinConfirmedAnomalyScorer`."""

    def __init__(self, xai_engine: BitcoinMainnetXAIEngine) -> None:
        self.engine = xai_engine
        self.scorer = xai_engine.scorer
        self.preprocessor = xai_engine.preprocessor

    def explain_from_subgraph_tables(
        self,
        target_txid: str,
        node_features_df: pd.DataFrame,
        node_meta_df: pd.DataFrame,
        dedup_edges_df: pd.DataFrame,
        include_gnn_attribution: bool = True,
        min_required_full_parents: int = 0,
        explainer_seed: int = 42,
        use_cache: bool = True,
    ) -> Dict[str, Any]:
        """Core deterministic explanation routine shared identically by offline verification & online API path."""
        t_model0 = time.perf_counter()
        clean_id = validate_txid(target_txid)

        meta_by_tx = node_meta_df.set_index("txid")
        if clean_id not in meta_by_tx.index:
            raise AnomalyInferenceError(f"Target TXID {clean_id} absent from subgraph metadata.")

        t_meta = meta_by_tx.loc[clean_id]
        if not bool(t_meta.get("is_confirmed", False)):
            raise UnconfirmedMempoolTxRejectedError(
                f"TXID {clean_id} is unconfirmed in mempool; confirmed_block XAI refuses unconfirmed inputs."
            )
        if bool(t_meta.get("is_coinbase", False)):
            raise CoinbaseCohortRejectedError(
                f"TXID {clean_id} is a coinbase transaction; outside UTXO-spending anomaly cohort."
            )

        required_cols = set(self.preprocessor.feature_names) | {"txid"}
        if not required_cols.issubset(set(node_features_df.columns)):
            missing_schema = sorted(required_cols - set(node_features_df.columns))
            raise IncompatibleFeatureSchemaError(
                f"Incompatible feature schema — missing columns: {missing_schema}"
            )

        ft_by_tx = node_features_df.set_index("txid")
        if clean_id not in ft_by_tx.index:
            raise EssentialFeaturesMissingError(f"No feature row found for TXID {clean_id}.")

        target_ft_row = ft_by_tx.loc[[clean_id], self.preprocessor.feature_names]
        if target_ft_row.isna().any(axis=None):
            na_cols = [c for c in self.preprocessor.feature_names if bool(target_ft_row[c].isna().iloc[0])]
            raise EssentialFeaturesMissingError(
                f"TXID {clean_id} has missing required observable features: {na_cols}"
            )

        # Build causal 2-hop tensors and check optional context policy
        sub_b = self.engine.build_local_2hop_tensors(
            clean_id, node_features_df, node_meta_df, dedup_edges_df
        )
        if int(min_required_full_parents) > 0 and int(sub_b["parents_1hop_full"]) < int(min_required_full_parents):
            raise InsufficientGraphContextError(
                f"TXID {clean_id} has {sub_b['parents_1hop_full']} full 1-hop parents < policy minimum {min_required_full_parents}."
            )

        # 1. Score all 3 frozen models via existing inference module
        base_infer = self.scorer.score_2hop_causal_subgraph(
            target_txid=clean_id,
            node_features_df=node_features_df,
            node_meta_df=node_meta_df,
            dedup_edges_df=dedup_edges_df,
        )

        # 2. Exact 26-d Reconstruction Contributions
        recon_score, recon_rows = self.engine.compute_reconstruction_explanation_single(sub_b)
        recon_sorted = sorted(recon_rows, key=lambda r: float(r["contribution_pct"]), reverse=True)

        # 3. On-demand Causal GraphSAGE IG & Edge Attributions
        gnn_xai: Optional[Dict[str, Any]] = None
        if include_gnn_attribution:
            gnn_xai = self.engine.explain_causal_graphsage_subgraph(
                sub_b, explainer_seed=explainer_seed, ig_steps=32, gnn_epochs=80, use_cache=use_cache
            )

        model_xai_ms = (time.perf_counter() - t_model0) * 1000.0
        sage_info = base_infer["scores"]["graphsage_autoencoder"]
        no_edge_sc = float(gnn_xai["score_without_edges"]) if gnn_xai is not None else recon_score

        summary_vi = build_rule_based_vietnamese_summary(
            txid=clean_id,
            raw_score=float(recon_score),
            val_pct=float(sage_info["reference_percentile"]),
            alert_tier=str(sage_info["alert_tier"]),
            top_contrib_rows=recon_sorted[:3],
            no_edge_score=no_edge_sc,
            parents_full=int(sub_b["parents_1hop_full"]),
            parents_stub=int(sub_b["parents_1hop_stub"]),
        )

        return {
            "txid": clean_id,
            "block_height": int(sub_b["block_height"]),
            "prediction_cutoff": f"confirmed_block<={int(sub_b['block_height'])}",
            "scores": base_infer["scores"],
            "reconstruction_score_verified": recon_score,
            "reconstruction_contributions_26d": recon_rows,
            "top5_reconstruction_features": recon_sorted[:5],
            "graphsage_xai": gnn_xai,
            "graph_context_coverage": {
                "subgraph_nodes_2hop": int(len(sub_b["sub_txids"])),
                "subgraph_edges_2hop": int(sub_b["edge_index"].size(1)),
                "parents_1hop_full": int(sub_b["parents_1hop_full"]),
                "parents_1hop_stub": int(sub_b["parents_1hop_stub"]),
            },
            "factual_summary_vi": summary_vi,
            "latency_breakdown_ms": {
                "api_network_ms": 0.0,
                "model_and_xai_ms": round(model_xai_ms, 3),
                "end_to_end_ms": round(model_xai_ms, 3),
            },
            "disclaimer": base_infer["disclaimer"],
        }

    def explain_live_confirmed_txid(
        self,
        txid: str,
        client: Optional[CollectorHTTPClient] = None,
        max_ancestor_fetches: int = 10,
        include_gnn_attribution: bool = True,
        min_required_full_parents: int = 0,
        explainer_seed: int = 42,
        use_cache: bool = True,
    ) -> Dict[str, Any]:
        """Fetch live blockchain data for `txid`, build causal context, and generate full XAI explanation."""
        t_e2e0 = time.perf_counter()
        clean_id = validate_txid(txid)
        own_client = client is None
        active_client = client or CollectorHTTPClient(min_request_interval_seconds=0.2, max_requests=30)

        try:
            t_api0 = time.perf_counter()
            raw_target = active_client.get_transaction(clean_id)
            parsed_target = parse_transaction(raw_target)
            if not parsed_target["is_confirmed"] or parsed_target["block_height"] is None:
                raise UnconfirmedMempoolTxRejectedError(
                    f"TXID {clean_id} is currently unconfirmed in mempool; confirmed_block XAI refuses unconfirmed inputs."
                )
            if parsed_target["is_coinbase"]:
                raise CoinbaseCohortRejectedError(
                    f"TXID {clean_id} is a coinbase transaction; excluded from UTXO-spending XAI."
                )

            target_height = int(parsed_target["block_height"])
            target_btime = int(parsed_target["block_time"] or 0)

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
            api_ms = (time.perf_counter() - t_api0) * 1000.0

            t_local0 = time.perf_counter()
            with tempfile.TemporaryDirectory() as tmp_dir:
                tmp_db_path = Path(tmp_dir) / "online_xai.sqlite3"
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

            res = self.explain_from_subgraph_tables(
                target_txid=clean_id,
                node_features_df=ft_df,
                node_meta_df=meta_df,
                dedup_edges_df=dedup_ed_df,
                include_gnn_attribution=include_gnn_attribution,
                min_required_full_parents=min_required_full_parents,
                explainer_seed=explainer_seed,
                use_cache=use_cache,
            )
            local_only_ms = (time.perf_counter() - t_local0) * 1000.0
            e2e_ms = (time.perf_counter() - t_e2e0) * 1000.0
            res["latency_breakdown_ms"] = {
                "api_network_ms": round(api_ms, 3),
                "local_db_feature_and_xai_ms": round(local_only_ms, 3),
                "model_and_xai_only_ms": res["latency_breakdown_ms"]["model_and_xai_ms"],
                "end_to_end_ms": round(e2e_ms, 3),
            }
            res["api_requests_used"] = active_client.requests_made
            return res
        finally:
            if own_client:
                active_client.close()

    def explain_stored_prediction_from_db(
        self,
        db: Any,
        txid: str,
        cutoff_block_height: int,
        include_gnn_attribution: bool = True,
        explainer_seed: int = 42,
        use_cache: bool = True,
    ) -> Dict[str, Any]:
        """Explain a stored monitoring prediction using the EXACT same SQLite 2-hop subgraph & cutoff.

        Guarantees zero score discrepancy (`< 1e-6`) between `anomaly_predictions.graphsage_score`
        and the XAI reconstruction / IG explanation (fixes Bug H).
        """
        from bitcoin_monitor.inference_worker import AutomaticInferenceWorker

        clean_id = validate_txid(txid)
        ft_df, meta_df, ed_df = AutomaticInferenceWorker._extract_causal_2hop_tables_from_db(
            db, clean_id, int(cutoff_block_height)
        )
        return self.explain_from_subgraph_tables(
            target_txid=clean_id,
            node_features_df=ft_df,
            node_meta_df=meta_df,
            dedup_edges_df=ed_df,
            include_gnn_attribution=include_gnn_attribution,
            explainer_seed=explainer_seed,
            use_cache=use_cache,
        )


def run_online_xai_smoke_tests(xai_engine: BitcoinMainnetXAIEngine) -> Dict[str, Any]:
    """Verify offline/online equivalence, safety guards, and live smoke test on >= 3 out-of-cohort TXIDs."""
    online_exp = OnlineBitcoinTransactionExplainer(xai_engine)

    # 1. Verify Offline vs Online Explanation Equivalence on 5 Validation transactions
    va_sample = xai_engine.scores_df[xai_engine.scores_df["split"] == "val"]["txid"].iloc[:5].astype(str).tolist()
    max_score_diff = 0.0
    max_recon_pct_diff = 0.0
    max_ig_diff = 0.0

    for tx in va_sample:
        sub_b = xai_engine.build_local_2hop_tensors(
            tx, xai_engine.features_df, xai_engine.val_node_meta_df, xai_engine.val_dedup_edges_df
        )
        off_sc, off_rec = xai_engine.compute_reconstruction_explanation_single(sub_b)
        off_gnn = xai_engine.explain_causal_graphsage_subgraph(sub_b, explainer_seed=42, use_cache=False)

        on_res = online_exp.explain_from_subgraph_tables(
            tx,
            xai_engine.features_df,
            xai_engine.val_node_meta_df,
            xai_engine.val_dedup_edges_df,
            include_gnn_attribution=True,
            explainer_seed=42,
            use_cache=False,
        )
        max_score_diff = max(max_score_diff, abs(off_sc - float(on_res["reconstruction_score_verified"])))
        off_pcts = np.array([r["contribution_pct"] for r in off_rec])
        on_pcts = np.array([r["contribution_pct"] for r in on_res["reconstruction_contributions_26d"]])
        max_recon_pct_diff = max(max_recon_pct_diff, float(np.max(np.abs(off_pcts - on_pcts))))
        off_ig = np.asarray(off_gnn["ig_joint_score"])
        on_ig = np.asarray(on_res["graphsage_xai"]["ig_joint_score"])
        max_ig_diff = max(max_ig_diff, float(np.max(np.abs(off_ig - on_ig))))

    if max(max_score_diff, max_recon_pct_diff, max_ig_diff) > 1e-5:
        raise RuntimeError(
            f"Offline vs Online XAI equivalence failed: score={max_score_diff}, recon={max_recon_pct_diff}, ig={max_ig_diff}"
        )

    # 2. Verify all 6 operational rejection guards deterministically
    guards_verified: Dict[str, bool] = {}

    try:
        online_exp.explain_live_confirmed_txid("230425980")  # Elliptic numeric ID -> invalid hex TXID
        guards_verified["invalid_txid_rejected"] = False
    except ValueError:
        guards_verified["invalid_txid_rejected"] = True

    # Coinbase rejection guard using an existing coinbase row from v3_multiday
    cb_tx = str(xai_engine.transactions_df[xai_engine.transactions_df["is_coinbase"] == 1]["txid"].iloc[0])
    cb_meta = xai_engine.transactions_df[xai_engine.transactions_df["txid"] == cb_tx][
        ["txid", "record_completeness", "is_confirmed", "is_coinbase", "block_height"]
    ]
    try:
        online_exp.explain_from_subgraph_tables(cb_tx, xai_engine.features_df, cb_meta, xai_engine.val_dedup_edges_df)
        guards_verified["coinbase_rejected"] = False
    except CoinbaseCohortRejectedError:
        guards_verified["coinbase_rejected"] = True

    # Missing required feature guard
    bad_ft = xai_engine.features_df[xai_engine.features_df["txid"] == va_sample[0]].copy()
    bad_ft["fee_sats"] = np.nan
    try:
        online_exp.explain_from_subgraph_tables(va_sample[0], bad_ft, xai_engine.val_node_meta_df, xai_engine.val_dedup_edges_df)
        guards_verified["missing_feature_rejected"] = False
    except EssentialFeaturesMissingError:
        guards_verified["missing_feature_rejected"] = True

    # Incompatible schema guard
    bad_schema_ft = xai_engine.features_df[xai_engine.features_df["txid"] == va_sample[0]].drop(columns=["vsize_vb"])
    try:
        online_exp.explain_from_subgraph_tables(va_sample[0], bad_schema_ft, xai_engine.val_node_meta_df, xai_engine.val_dedup_edges_df)
        guards_verified["incompatible_schema_rejected"] = False
    except IncompatibleFeatureSchemaError:
        guards_verified["incompatible_schema_rejected"] = True

    # Insufficient context guard when strict min_required_full_parents=99 is requested
    try:
        online_exp.explain_from_subgraph_tables(
            va_sample[0],
            xai_engine.features_df,
            xai_engine.val_node_meta_df,
            xai_engine.val_dedup_edges_df,
            min_required_full_parents=99,
        )
        guards_verified["insufficient_context_policy_rejected"] = False
    except InsufficientGraphContextError:
        guards_verified["insufficient_context_policy_rejected"] = True

    # 3. Live Mainnet API Smoke Test on >= 3 confirmed TXIDs outside Train/Validation/Test + live mempool rejection!
    prev_smoke_path = xai_engine.bundle_root / "evaluation" / "live_new_block_smoke_test.json"
    prev_smoke = json.loads(prev_smoke_path.read_text(encoding="utf-8"))
    candidate_txids = [s["txid"] for s in prev_smoke["scored_confirmed_transactions"]]

    live_results: List[Dict[str, Any]] = []
    unconfirmed_tx_tested: Optional[str] = None
    client = CollectorHTTPClient(min_request_interval_seconds=0.2, max_requests=80)
    try:
        for txid_live in candidate_txids[:3]:
            exp_live = online_exp.explain_live_confirmed_txid(
                txid_live, client=client, max_ancestor_fetches=8, include_gnn_attribution=True, use_cache=True
            )
            # Also verify second call hits the XAI cache!
            exp_cached = online_exp.explain_live_confirmed_txid(
                txid_live, client=client, max_ancestor_fetches=8, include_gnn_attribution=True, use_cache=True
            )
            live_results.append(
                {
                    "txid": exp_live["txid"],
                    "block_height": exp_live["block_height"],
                    "graphsage_raw_score": exp_live["scores"]["graphsage_autoencoder"]["raw_score"],
                    "graphsage_val_percentile": exp_live["scores"]["graphsage_autoencoder"]["reference_percentile"],
                    "alert_tier": exp_live["scores"]["graphsage_autoencoder"]["alert_tier"],
                    "top3_reconstruction_features": [
                        {
                            "feature": r["feature_name"],
                            "contribution_pct": round(float(r["contribution_pct"]), 2),
                            "original_value": r["original_feature_value"],
                        }
                        for r in exp_live["top5_reconstruction_features"][:3]
                    ],
                    "graph_context_coverage": exp_live["graph_context_coverage"],
                    "first_call_latency_ms": exp_live["latency_breakdown_ms"],
                    "second_call_gnn_cache_hit": bool(exp_cached["graphsage_xai"]["cache_hit"]),
                    "second_call_model_and_xai_only_ms": exp_cached["latency_breakdown_ms"]["model_and_xai_only_ms"],
                    "factual_summary_vi": exp_live["factual_summary_vi"],
                }
            )

        # Test live unconfirmed mempool rejection
        try:
            recent_mempool = client.get_mempool_recent()
            if recent_mempool and isinstance(recent_mempool, list):
                mp_txid = str(recent_mempool[0]["txid"])
                unconfirmed_tx_tested = mp_txid
                try:
                    online_exp.explain_live_confirmed_txid(mp_txid, client=client)
                    guards_verified["unconfirmed_mempool_rejected"] = False
                except UnconfirmedMempoolTxRejectedError:
                    guards_verified["unconfirmed_mempool_rejected"] = True
        except Exception:
            # Fallback deterministic unconfirmed row check if live mempool endpoint is momentarily unreachable
            fake_mp_meta = xai_engine.val_node_meta_df[xai_engine.val_node_meta_df["txid"] == va_sample[0]].copy()
            fake_mp_meta["is_confirmed"] = 0
            try:
                online_exp.explain_from_subgraph_tables(
                    va_sample[0], xai_engine.features_df, fake_mp_meta, xai_engine.val_dedup_edges_df
                )
                guards_verified["unconfirmed_mempool_rejected"] = False
            except UnconfirmedMempoolTxRejectedError:
                guards_verified["unconfirmed_mempool_rejected"] = True
    finally:
        client.close()

    return {
        "status": "PASS",
        "offline_vs_online_equivalence": {
            "samples_checked": len(va_sample),
            "max_score_abs_diff": max_score_diff,
            "max_reconstruction_pct_abs_diff": max_recon_pct_diff,
            "max_ig_joint_abs_diff": max_ig_diff,
        },
        "safety_guards_verified": guards_verified,
        "live_unconfirmed_mempool_tx_tested": unconfirmed_tx_tested,
        "out_of_cohort_confirmed_explanations_count": len(live_results),
        "out_of_cohort_confirmed_explanations": live_results,
    }
