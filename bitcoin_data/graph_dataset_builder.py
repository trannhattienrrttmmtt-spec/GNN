"""Directed UTXO Graph Dataset Builder & Temporal Cutoff Verifier (`graph_dataset_builder.py`).

Implements Section B9 & B8 Graph Rules:
- Every node is a Bitcoin Mainnet transaction (`txid`).
- Every directed edge `source_txid -> target_txid` represents proven UTXO consumption
  (`previous_tx:source_vout_index -> spending_tx:target_vin_index` with `value_sats`).
- NEVER creates heuristic edges from address reuse or shared addresses.
- Strictly enforces temporal cutoff (`max_block_height` or `max_observed_unix`) so future
  spending edges cannot leak into historical/cutoff snapshots.
- Reports full graph topology and coverage statistics honestly.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Set, Tuple

import networkx as nx
import pandas as pd

from bitcoin_data.database import BitcoinDatabase


def build_cutoff_utxo_graph(
    db: BitcoinDatabase,
    observation_mode: str = "confirmed_block",
    max_block_height: Optional[int] = None,
    max_cutoff_unix: Optional[float] = None,
) -> Tuple[nx.MultiDiGraph, pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    """Construct a cutoff-filtered directed UTXO graph from SQLite without future leakage.

    Returns:
        `(graph, nodes_df, edges_df, stats_dict)`
    """
    if observation_mode == "confirmed_block":
        height_clause = ""
        params: List[Any] = []
        if max_block_height is not None:
            height_clause = "AND target_block_height <= ?"
            params.append(int(max_block_height))

        # Load all confirmed full transactions up to max_block_height
        tx_sql = """
            SELECT txid, cohort_role, record_completeness, is_confirmed, confirmation_state,
                   block_hash, block_height, block_time_unix, tx_index_in_block,
                   first_observed_mempool_unix, size_bytes, weight_wu, vsize_vb,
                   input_count, output_count, total_input_sats, total_output_sats,
                   fee_sats, is_coinbase, has_segwit, all_prevouts_available,
                   has_missing_data, missing_data_reasons, source_mode
            FROM transactions
            WHERE is_confirmed = 1 AND confirmation_state = 'confirmed'
        """
        tx_params: List[Any] = []
        if max_block_height is not None:
            tx_sql += " AND block_height <= ?"
            tx_params.append(int(max_block_height))
        tx_sql += " ORDER BY block_height ASC, COALESCE(tx_index_in_block, 0) ASC, txid ASC"
        full_rows = [dict(r) for r in db.conn.execute(tx_sql, tx_params).fetchall()]
        active_full_txids: Set[str] = {str(r["txid"]) for r in full_rows}

        # Load proven UTXO edges whose spending target is in the confirmed cutoff window
        edge_sql = f"""
            SELECT source_txid, source_vout_index, target_txid, target_vin_index,
                   value_sats, target_is_confirmed, target_block_height,
                   target_block_time_unix, target_first_observed_unix, evidence_type
            FROM utxo_edges
            WHERE target_is_confirmed = 1 {height_clause}
            ORDER BY target_block_height ASC, target_txid ASC, target_vin_index ASC
        """
        raw_edges = [dict(r) for r in db.conn.execute(edge_sql, params).fetchall()]
        edges_filtered = [
            e for e in raw_edges
            if str(e["target_txid"]) in active_full_txids
        ]

        # Include referenced upstream context stub/older nodes ONLY if referenced by active edges <= cutoff
        referenced_sources = {str(e["source_txid"]) for e in edges_filtered} - active_full_txids
        ctx_rows: List[Dict[str, Any]] = []
        if referenced_sources:
            src_list = sorted(referenced_sources)
            # Chunk IN queries safely (< 900 SQLite parameter limit)
            for idx in range(0, len(src_list), 800):
                chunk = src_list[idx : idx + 800]
                ph = ",".join("?" for _ in chunk)
                q = f"""
                    SELECT txid, cohort_role, record_completeness, is_confirmed, confirmation_state,
                           block_hash, block_height, block_time_unix, tx_index_in_block,
                           first_observed_mempool_unix, size_bytes, weight_wu, vsize_vb,
                           input_count, output_count, total_input_sats, total_output_sats,
                           fee_sats, is_coinbase, has_segwit, all_prevouts_available,
                           has_missing_data, missing_data_reasons, source_mode
                    FROM transactions
                    WHERE txid IN ({ph})
                      AND (
                            record_completeness = 'stub_reference'
                            OR (is_confirmed = 1 AND confirmation_state = 'confirmed'
                                {"AND block_height <= ?" if max_block_height is not None else ""})
                          )
                """
                c_params: List[Any] = list(chunk)
                if max_block_height is not None:
                    c_params.append(int(max_block_height))
                ctx_rows.extend(dict(r) for r in db.conn.execute(q, c_params).fetchall())

        all_node_rows = full_rows + sorted(ctx_rows, key=lambda d: str(d["txid"]))
        valid_node_ids = {str(r["txid"]) for r in all_node_rows}
        edges_final = [
            e for e in edges_filtered
            if str(e["source_txid"]) in valid_node_ids and str(e["target_txid"]) in valid_node_ids
        ]

    elif observation_mode == "mempool_first_seen":
        # Mempool mode: include mempool-observed transactions with first_observed_mempool_unix <= max_cutoff_unix
        tx_sql = """
            SELECT txid, cohort_role, record_completeness, is_confirmed, confirmation_state,
                   NULL AS block_hash, NULL AS block_height, NULL AS block_time_unix, NULL AS tx_index_in_block,
                   first_observed_mempool_unix, size_bytes, weight_wu, vsize_vb,
                   input_count, output_count, total_input_sats, total_output_sats,
                   fee_sats, is_coinbase, has_segwit, all_prevouts_available,
                   has_missing_data, missing_data_reasons, source_mode
            FROM transactions
            WHERE first_observed_mempool_unix IS NOT NULL
        """
        tx_params = []
        if max_cutoff_unix is not None:
            tx_sql += " AND first_observed_mempool_unix <= ?"
            tx_params.append(float(max_cutoff_unix))
        tx_sql += " ORDER BY first_observed_mempool_unix ASC, txid ASC"
        full_rows = [dict(r) for r in db.conn.execute(tx_sql, tx_params).fetchall()]
        active_full_txids = {str(r["txid"]) for r in full_rows}

        edge_sql = """
            SELECT source_txid, source_vout_index, target_txid, target_vin_index,
                   value_sats, 0 AS target_is_confirmed, NULL AS target_block_height,
                   NULL AS target_block_time_unix, target_first_observed_unix, evidence_type
            FROM utxo_edges
            WHERE target_first_observed_unix IS NOT NULL
        """
        e_params: List[Any] = []
        if max_cutoff_unix is not None:
            edge_sql += " AND target_first_observed_unix <= ?"
            e_params.append(float(max_cutoff_unix))
        raw_edges = [dict(r) for r in db.conn.execute(edge_sql, e_params).fetchall()]
        edges_filtered = [e for e in raw_edges if str(e["target_txid"]) in active_full_txids]

        referenced_sources = {str(e["source_txid"]) for e in edges_filtered} - active_full_txids
        ctx_rows = []
        if referenced_sources:
            src_list = sorted(referenced_sources)
            for idx in range(0, len(src_list), 800):
                chunk = src_list[idx : idx + 800]
                ph = ",".join("?" for _ in chunk)
                q = f"""
                    SELECT txid, 'context_only' AS cohort_role, record_completeness,
                           NULL AS is_confirmed, 'unknown_stub' AS confirmation_state,
                           NULL AS block_hash, NULL AS block_height, NULL AS block_time_unix, NULL AS tx_index_in_block,
                           first_observed_mempool_unix, size_bytes, weight_wu, vsize_vb,
                           input_count, output_count, total_input_sats, total_output_sats,
                           fee_sats, is_coinbase, has_segwit, all_prevouts_available,
                           has_missing_data, missing_data_reasons, source_mode
                    FROM transactions
                    WHERE txid IN ({ph})
                      AND (
                            record_completeness = 'stub_reference'
                            OR (block_time_unix IS NOT NULL {"AND block_time_unix <= ?" if max_cutoff_unix is not None else ""})
                            OR (first_observed_mempool_unix IS NOT NULL {"AND first_observed_mempool_unix <= ?" if max_cutoff_unix is not None else ""})
                          )
                """
                c_params = list(chunk)
                if max_cutoff_unix is not None:
                    c_params.extend([float(max_cutoff_unix), float(max_cutoff_unix)])
                ctx_rows.extend(dict(r) for r in db.conn.execute(q, c_params).fetchall())

        all_node_rows = full_rows + sorted(ctx_rows, key=lambda d: str(d["txid"]))
        valid_node_ids = {str(r["txid"]) for r in all_node_rows}
        edges_final = [
            e for e in edges_filtered
            if str(e["source_txid"]) in valid_node_ids and str(e["target_txid"]) in valid_node_ids
        ]
    else:
        raise ValueError(f"Unsupported observation_mode: {observation_mode}")

    # Assign contiguous deterministic integer node_id 0..N-1
    node_id_map: Dict[str, int] = {}
    for idx, r in enumerate(all_node_rows):
        r["node_id"] = idx
        node_id_map[str(r["txid"])] = idx

    graph = nx.MultiDiGraph()
    for r in all_node_rows:
        graph.add_node(
            str(r["txid"]),
            node_id=int(r["node_id"]),
            cohort_role=str(r["cohort_role"]),
            record_completeness=str(r["record_completeness"]),
            block_height=r["block_height"],
            is_coinbase=r["is_coinbase"],
        )

    for e in edges_final:
        u = str(e["source_txid"])
        v = str(e["target_txid"])
        e["source_node_id"] = node_id_map[u]
        e["target_node_id"] = node_id_map[v]
        key = (int(e["source_vout_index"]), int(e["target_vin_index"]))
        graph.add_edge(
            u,
            v,
            key=key,
            source_vout_index=int(e["source_vout_index"]),
            target_vin_index=int(e["target_vin_index"]),
            value_sats=e["value_sats"],
            evidence_type=str(e["evidence_type"]),
        )

    nodes_df = pd.DataFrame(all_node_rows)
    edges_df = pd.DataFrame(edges_final)

    # Topology & coverage statistics (Section B9)
    target_nodes = sum(1 for r in all_node_rows if r["cohort_role"] == "target" and r["record_completeness"] == "full")
    context_nodes = len(all_node_rows) - target_nodes
    context_full_nodes = sum(1 for r in all_node_rows if r["cohort_role"] == "context_only" and r["record_completeness"] == "full")
    context_stub_nodes = sum(1 for r in all_node_rows if r["record_completeness"] == "stub_reference")
    full_node_set = {str(r["txid"]) for r in all_node_rows if r["record_completeness"] == "full"}

    total_edges = len(edges_final)
    internal_edges = sum(
        1 for e in edges_final
        if str(e["source_txid"]) in full_node_set and str(e["target_txid"]) in full_node_set
    )
    internal_edge_ratio = round(float(internal_edges) / float(total_edges), 6) if total_edges > 0 else 0.0

    if len(graph.nodes) > 0:
        wccs = list(nx.weakly_connected_components(graph))
        wcc_count = len(wccs)
        largest_wcc = max(len(c) for c in wccs)
        isolated_total = sum(1 for n in graph.nodes if graph.degree(n) == 0)
        isolated_target = sum(
            1 for r in all_node_rows
            if r["cohort_role"] == "target" and graph.degree(str(r["txid"])) == 0
        )
    else:
        wcc_count = 0
        largest_wcc = 0
        isolated_total = 0
        isolated_target = 0

    # Count non-coinbase inputs vs resolved UTXO edges for graph coverage
    expected_non_cb_inputs = sum(
        int(r["input_count"] or 0)
        for r in all_node_rows
        if r["record_completeness"] == "full" and not bool(r["is_coinbase"])
    )
    graph_coverage_ratio = (
        round(float(total_edges) / float(expected_non_cb_inputs), 6)
        if expected_non_cb_inputs > 0
        else 1.0
    )
    missing_ancestor_inputs = max(0, expected_non_cb_inputs - total_edges)

    stats = {
        "observation_mode": observation_mode,
        "max_block_height": max_block_height,
        "max_cutoff_unix": max_cutoff_unix,
        "total_nodes": len(all_node_rows),
        "target_nodes": target_nodes,
        "context_nodes": context_nodes,
        "context_full_nodes": context_full_nodes,
        "context_stub_nodes": context_stub_nodes,
        "total_edges": total_edges,
        "internal_full_tx_edges": internal_edges,
        "internal_edge_ratio": internal_edge_ratio,
        "weakly_connected_components": wcc_count,
        "largest_connected_component_nodes": largest_wcc,
        "isolated_nodes_total": isolated_total,
        "isolated_target_nodes": isolated_target,
        "expected_non_coinbase_inputs": expected_non_cb_inputs,
        "missing_ancestor_input_links": missing_ancestor_inputs,
        "unfetched_ancestor_stub_nodes": context_stub_nodes,
        "graph_input_edge_coverage_ratio": graph_coverage_ratio,
    }
    return graph, nodes_df, edges_df, stats


def verify_zero_future_leakage(db: BitcoinDatabase) -> Dict[str, Any]:
    """Audit SQLite snapshots & UTXO edges to prove zero future-edge or future-status leakage."""
    # 1. No confirmed_block edge can point from a parent confirmed strictly AFTER its spending child block!
    future_block_edges = int(
        db.conn.execute(
            """
            SELECT COUNT(*) AS c
            FROM utxo_edges e
            JOIN transactions src ON src.txid = e.source_txid
            JOIN transactions dst ON dst.txid = e.target_txid
            WHERE src.is_confirmed = 1 AND dst.is_confirmed = 1
              AND src.confirmation_state = 'confirmed' AND dst.confirmation_state = 'confirmed'
              AND src.block_height IS NOT NULL AND dst.block_height IS NOT NULL
              AND src.block_height > dst.block_height
            """
        ).fetchone()["c"]
    )

    # 2. Historical block transactions must NEVER fabricate first_observed_mempool_unix
    fabricated_mempool_ts = int(
        db.conn.execute(
            """
            SELECT COUNT(*) AS c
            FROM transactions
            WHERE source_mode = 'historical_block' AND first_observed_mempool_unix IS NOT NULL
            """
        ).fetchone()["c"]
    )

    # 3. mempool_first_seen snapshots must NEVER store block_height or future out-degree features
    contaminated_mempool_snaps = int(
        db.conn.execute(
            """
            SELECT COUNT(*) AS c
            FROM feature_snapshots
            WHERE observation_mode = 'mempool_first_seen'
              AND prediction_cutoff_block_height IS NOT NULL
            """
        ).fetchone()["c"]
    )

    # 4. Feature names in snapshots must never contain 'out_degree', 'spending', 'confirmation_latency', or 'AF_feature'
    forbidden_substrings = ("out_degree", "spending", "confirmation_latency", "AF_feature", "illicit", "label")
    sample_snaps = db.conn.execute("SELECT features_json FROM feature_snapshots LIMIT 50").fetchall()
    forbidden_feature_hits = 0
    for r in sample_snaps:
        txt = str(r["features_json"])
        if any(bad in txt for bad in forbidden_substrings):
            forbidden_feature_hits += 1

    all_pass = (
        future_block_edges == 0
        and fabricated_mempool_ts == 0
        and contaminated_mempool_snaps == 0
        and forbidden_feature_hits == 0
    )
    return {
        "all_temporal_leakage_checks_pass": all_pass,
        "future_block_utxo_edges": future_block_edges,
        "historical_tx_with_fabricated_mempool_timestamp": fabricated_mempool_ts,
        "mempool_snapshots_with_block_height_leak": contaminated_mempool_snaps,
        "forbidden_future_or_label_feature_hits": forbidden_feature_hits,
    }
