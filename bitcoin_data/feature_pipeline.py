"""Leak-Free Observable Feature Extraction Pipeline (`feature_pipeline.py`).

Implements 27 domain-authentic Bitcoin Mainnet features (Section B7 & B8):
- Reuses and extends Phase 1 observable features (`bitcoin_feature_extractor.py`).
- Strictly separates two independent observation modes:
  1. `confirmed_block` (cutoff = block_time_unix & block_height; reproducible from blockchain history)
  2. `mempool_first_seen` (cutoff = first_observed_mempool_unix; never uses block height/confirmation latency)
- NEVER imputes missing values with 0 (missing values remain `None` in JSON and `NaN` in Parquet).
- NEVER uses future spending transactions, future out-degree, future confirmation status,
  future confirmation latency, or future graph edges/statistics.
- NEVER creates anonymous Elliptic-style `AF_feature_*` columns.
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Set, Tuple

from bitcoin_api_client import validate_txid
from bitcoin_data.database import BitcoinDatabase

FEATURE_SCHEMA_VERSION = "bitcoin_mainnet_gad_v2.0"

FEATURE_DEFINITIONS: List[Dict[str, str]] = [
    {
        "name": "number_of_inputs",
        "dtype": "int64",
        "unit": "count",
        "formula": "len(vin)",
        "missing_value_policy": "None/NaN only if vin list unavailable",
        "coinbase_policy": "1 (single coinbase input)",
        "prediction_time_availability": "Available immediately in both mempool_first_seen and confirmed_block modes",
    },
    {
        "name": "number_of_outputs",
        "dtype": "int64",
        "unit": "count",
        "formula": "len(vout)",
        "missing_value_policy": "None/NaN only if vout list unavailable",
        "coinbase_policy": "Exact count of coinbase outputs",
        "prediction_time_availability": "Available immediately in both mempool_first_seen and confirmed_block modes",
    },
    {
        "name": "fee_sats",
        "dtype": "float64_nullable_int",
        "unit": "satoshis",
        "formula": "total_input_sats - total_output_sats (or Esplora verified fee)",
        "missing_value_policy": "Remain None/NaN when prevout values are missing or coinbase has no spendable input",
        "coinbase_policy": "None/NaN for coinbase (or 0 only if explicitly reported 0; never conflated with missing)",
        "prediction_time_availability": "Available at cutoff when input prevouts are known",
    },
    {
        "name": "fee_rate_sat_vb",
        "dtype": "float64",
        "unit": "sat/vB",
        "formula": "fee_sats / ceil(weight_wu / 4)",
        "missing_value_policy": "Remain None/NaN if fee_sats is None or vsize_vb <= 0",
        "coinbase_policy": "None/NaN for coinbase transactions (coinbase does not pay mempool relay fee)",
        "prediction_time_availability": "Available at cutoff when fee_sats and weight_wu are known",
    },
    {
        "name": "total_input_sats",
        "dtype": "float64_nullable_int",
        "unit": "satoshis",
        "formula": "sum(vin[i].prevout.value)",
        "missing_value_policy": "Remain None/NaN if ANY input prevout value is missing (never imputed to 0)",
        "coinbase_policy": "None/NaN (coinbase mints block subsidy + fees rather than spending UTXO inputs)",
        "prediction_time_availability": "Available at cutoff when upstream prevout values are resolved",
    },
    {
        "name": "total_output_sats",
        "dtype": "float64_nullable_int",
        "unit": "satoshis",
        "formula": "sum(vout[j].value)",
        "missing_value_policy": "Remain None/NaN if any vout value is missing",
        "coinbase_policy": "Total newly minted subsidy + collected block fees in satoshis",
        "prediction_time_availability": "Available immediately in both modes",
    },
    {
        "name": "transaction_size_bytes",
        "dtype": "float64_nullable_int",
        "unit": "bytes",
        "formula": "raw serialized transaction byte length",
        "missing_value_policy": "Remain None/NaN if size unavailable",
        "coinbase_policy": "Exact serialized byte size",
        "prediction_time_availability": "Available immediately in both modes",
    },
    {
        "name": "transaction_weight_wu",
        "dtype": "float64_nullable_int",
        "unit": "weight_units",
        "formula": "base_size_bytes * 3 + total_size_bytes (BIP-141)",
        "missing_value_policy": "Remain None/NaN if weight unavailable",
        "coinbase_policy": "Exact BIP-141 weight units",
        "prediction_time_availability": "Available immediately in both modes",
    },
    {
        "name": "vsize_vb",
        "dtype": "float64_nullable_int",
        "unit": "vbytes",
        "formula": "ceil(transaction_weight_wu / 4)",
        "missing_value_policy": "Remain None/NaN if transaction_weight_wu unavailable",
        "coinbase_policy": "Exact virtual size in vbytes",
        "prediction_time_availability": "Available immediately in both modes",
    },
    {
        "name": "is_coinbase",
        "dtype": "int64",
        "unit": "indicator_0_1",
        "formula": "1 if vin[0].is_coinbase else 0",
        "missing_value_policy": "Never missing for valid parsed transactions",
        "coinbase_policy": "1 (explicitly separates coinbase cohort)",
        "prediction_time_availability": "Available immediately in confirmed_block mode (coinbase never enters mempool)",
    },
    {
        "name": "has_segwit_witness",
        "dtype": "int64",
        "unit": "indicator_0_1",
        "formula": "1 if any input has witness stack or weight < 4 * size else 0",
        "missing_value_policy": "None/NaN only if inputs and size/weight are missing",
        "coinbase_policy": "1 if SegWit witness commitment present else 0",
        "prediction_time_availability": "Available immediately in both modes",
    },
    {
        "name": "distinct_prev_tx_count",
        "dtype": "float64_nullable_int",
        "unit": "count",
        "formula": "len(set(vin[i].prev_txid)) for non-coinbase inputs",
        "missing_value_policy": "None/NaN if any non-coinbase input lacks prev_txid",
        "coinbase_policy": "0 (coinbase has zero upstream parent transactions)",
        "prediction_time_availability": "Available immediately from transaction inputs at cutoff",
    },
    {
        "name": "avg_input_sats",
        "dtype": "float64",
        "unit": "satoshis",
        "formula": "total_input_sats / number_of_inputs",
        "missing_value_policy": "None/NaN if total_input_sats is None or number_of_inputs == 0",
        "coinbase_policy": "None/NaN",
        "prediction_time_availability": "Available at cutoff when all input prevouts are known",
    },
    {
        "name": "std_input_sats",
        "dtype": "float64",
        "unit": "satoshis",
        "formula": "sqrt(mean((vin_val - avg_input_sats)^2)) (population std ddof=0; 0.0 when 1 input)",
        "missing_value_policy": "None/NaN if any input prevout value is missing",
        "coinbase_policy": "None/NaN",
        "prediction_time_availability": "Available at cutoff when all input prevouts are known",
    },
    {
        "name": "max_input_sats",
        "dtype": "float64_nullable_int",
        "unit": "satoshis",
        "formula": "max(vin[i].prevout.value)",
        "missing_value_policy": "None/NaN if any input prevout value is missing",
        "coinbase_policy": "None/NaN",
        "prediction_time_availability": "Available at cutoff when all input prevouts are known",
    },
    {
        "name": "min_input_sats",
        "dtype": "float64_nullable_int",
        "unit": "satoshis",
        "formula": "min(vin[i].prevout.value)",
        "missing_value_policy": "None/NaN if any input prevout value is missing",
        "coinbase_policy": "None/NaN",
        "prediction_time_availability": "Available at cutoff when all input prevouts are known",
    },
    {
        "name": "avg_output_sats",
        "dtype": "float64",
        "unit": "satoshis",
        "formula": "total_output_sats / number_of_outputs",
        "missing_value_policy": "None/NaN if total_output_sats is None or number_of_outputs == 0",
        "coinbase_policy": "Computed over coinbase outputs",
        "prediction_time_availability": "Available immediately in both modes",
    },
    {
        "name": "std_output_sats",
        "dtype": "float64",
        "unit": "satoshis",
        "formula": "sqrt(mean((vout_val - avg_output_sats)^2)) (population std ddof=0; 0.0 when 1 output)",
        "missing_value_policy": "None/NaN if any output value is missing or number_of_outputs == 0",
        "coinbase_policy": "Computed over coinbase outputs",
        "prediction_time_availability": "Available immediately in both modes",
    },
    {
        "name": "max_output_sats",
        "dtype": "float64_nullable_int",
        "unit": "satoshis",
        "formula": "max(vout[j].value)",
        "missing_value_policy": "None/NaN if any output value is missing or number_of_outputs == 0",
        "coinbase_policy": "Maximum output value in satoshis",
        "prediction_time_availability": "Available immediately in both modes",
    },
    {
        "name": "min_output_sats",
        "dtype": "float64_nullable_int",
        "unit": "satoshis",
        "formula": "min(vout[j].value)",
        "missing_value_policy": "None/NaN if any output value is missing or number_of_outputs == 0",
        "coinbase_policy": "Minimum output value in satoshis (0 if OP_RETURN present)",
        "prediction_time_availability": "Available immediately in both modes",
    },
    {
        "name": "fee_to_input_ratio",
        "dtype": "float64",
        "unit": "ratio",
        "formula": "fee_sats / total_input_sats (when total_input_sats > 0)",
        "missing_value_policy": "None/NaN if fee_sats is None or total_input_sats is None or total_input_sats == 0",
        "coinbase_policy": "None/NaN",
        "prediction_time_availability": "Available at cutoff when input prevouts are known",
    },
    {
        "name": "input_to_output_count_ratio",
        "dtype": "float64",
        "unit": "ratio",
        "formula": "number_of_inputs / number_of_outputs (when number_of_outputs > 0)",
        "missing_value_policy": "None/NaN if number_of_outputs == 0",
        "coinbase_policy": "1 / number_of_outputs",
        "prediction_time_availability": "Available immediately in both modes",
    },
    {
        "name": "op_return_output_count",
        "dtype": "int64",
        "unit": "count",
        "formula": "sum(1 for out in vout if out.script_type == 'op_return')",
        "missing_value_policy": "0 when no OP_RETURN outputs exist",
        "coinbase_policy": "Count of OP_RETURN commitment outputs (often >= 1 in SegWit blocks)",
        "prediction_time_availability": "Available immediately in both modes",
    },
    {
        "name": "rbf_signaled",
        "dtype": "int64",
        "unit": "indicator_0_1",
        "formula": "1 if any non-coinbase input has sequence < 0xfffffffe (BIP-125) else 0",
        "missing_value_policy": "None/NaN if non-coinbase input sequences are missing",
        "coinbase_policy": "0",
        "prediction_time_availability": "Available immediately in both modes",
    },
    {
        "name": "locktime_nonzero",
        "dtype": "int64",
        "unit": "indicator_0_1",
        "formula": "1 if locktime > 0 else 0",
        "missing_value_policy": "None/NaN if locktime is missing",
        "coinbase_policy": "1 if locktime > 0 else 0",
        "prediction_time_availability": "Available immediately in both modes",
    },
    {
        "name": "observed_utxo_in_degree_at_cutoff",
        "dtype": "int64",
        "unit": "edges",
        "formula": "count of directed UTXO edges (u -> txid) stored in graph whose parent u existed <= prediction_cutoff",
        "missing_value_policy": "0 for coinbase; lower-bounded by context node budget if ancestor stubs were capped",
        "coinbase_policy": "0",
        "prediction_time_availability": "Strictly causal (inputs only spend UTXOs created at or before prediction_cutoff; zero future out-degree used)",
    },
    {
        "name": "observed_ancestor_2hop_count_at_cutoff",
        "dtype": "int64",
        "unit": "nodes",
        "formula": "distinct 1-hop and 2-hop upstream UTXO ancestors in local DB with creation <= prediction_cutoff",
        "missing_value_policy": "0 for coinbase; reflects locally observed ancestor graph up to cutoff (never full-chain degree)",
        "coinbase_policy": "0",
        "prediction_time_availability": "Strictly causal upstream-only lookup filtered by <= prediction_cutoff (never touches future child spenders)",
    },
]

FEATURE_NAMES_ORDERED: List[str] = [item["name"] for item in FEATURE_DEFINITIONS]


def _pop_std(values: List[int]) -> Tuple[float, float]:
    n = len(values)
    mean_v = float(sum(values)) / float(n)
    if n <= 1:
        return mean_v, 0.0
    var_v = sum((float(v) - mean_v) ** 2 for v in values) / float(n)
    return mean_v, math.sqrt(max(0.0, var_v))


def query_causal_upstream_graph_stats(
    db: BitcoinDatabase,
    txid: str,
    observation_mode: str,
    prediction_cutoff_unix: float,
    prediction_cutoff_block_height: Optional[int],
) -> Tuple[int, int]:
    """Compute strictly past/present upstream UTXO in-degree and 2-hop ancestor count at `prediction_cutoff`.

    Anti-Leakage Invariant (Section B8):
    - Only traverses incoming UTXO edges `parent -> tx` and `grandparent -> parent` (never outgoing `tx -> child`!).
    - Filters parent/grandparent nodes so no transaction confirmed/observed AFTER `prediction_cutoff` can contribute.
    """
    clean_id = validate_txid(txid)

    if observation_mode == "confirmed_block":
        if prediction_cutoff_block_height is None:
            raise ValueError("confirmed_block mode requires prediction_cutoff_block_height.")
        # Parent u must be either a stub_reference (created before spending tx by UTXO consensus)
        # or confirmed at block_height <= prediction_cutoff_block_height (never unconfirmed or future block > cutoff)
        rows_1hop = db.conn.execute(
            """
            SELECT e.source_txid
            FROM utxo_edges e
            JOIN transactions u ON u.txid = e.source_txid
            WHERE e.target_txid = ?
              AND (
                    u.record_completeness = 'stub_reference'
                    OR (u.is_confirmed = 1 AND u.confirmation_state = 'confirmed' AND u.block_height <= ?)
                  )
            """,
            (clean_id, int(prediction_cutoff_block_height)),
        ).fetchall()
        in_degree = len(rows_1hop)
        parents_1hop: Set[str] = {str(r["source_txid"]) for r in rows_1hop}
        if not parents_1hop:
            return 0, 0

        placeholders = ",".join("?" for _ in parents_1hop)
        params: List[Any] = list(parents_1hop) + [int(prediction_cutoff_block_height)]
        rows_2hop = db.conn.execute(
            f"""
            SELECT DISTINCT e.source_txid
            FROM utxo_edges e
            JOIN transactions g ON g.txid = e.source_txid
            WHERE e.target_txid IN ({placeholders})
              AND (
                    g.record_completeness = 'stub_reference'
                    OR (g.is_confirmed = 1 AND g.confirmation_state = 'confirmed' AND g.block_height <= ?)
                  )
            """,
            params,
        ).fetchall()
        ancestors_2hop = (parents_1hop | {str(r["source_txid"]) for r in rows_2hop}) - {clean_id}
        return in_degree, len(ancestors_2hop)

    if observation_mode == "mempool_first_seen":
        # In mempool_first_seen mode, we must NOT use future block confirmation of `txid` or any neighbor!
        # Valid upstream parents at cutoff t0: stub_reference, confirmed with block_time_unix <= t0,
        # or mempool tx with first_observed_mempool_unix <= t0.
        rows_1hop = db.conn.execute(
            """
            SELECT e.source_txid
            FROM utxo_edges e
            JOIN transactions u ON u.txid = e.source_txid
            WHERE e.target_txid = ?
              AND (
                    u.record_completeness = 'stub_reference'
                    OR (u.block_time_unix IS NOT NULL AND u.block_time_unix <= ?)
                    OR (u.first_observed_mempool_unix IS NOT NULL AND u.first_observed_mempool_unix <= ?)
                  )
            """,
            (clean_id, float(prediction_cutoff_unix), float(prediction_cutoff_unix)),
        ).fetchall()
        in_degree = len(rows_1hop)
        parents_1hop = {str(r["source_txid"]) for r in rows_1hop}
        if not parents_1hop:
            return 0, 0

        placeholders = ",".join("?" for _ in parents_1hop)
        params = list(parents_1hop) + [float(prediction_cutoff_unix), float(prediction_cutoff_unix)]
        rows_2hop = db.conn.execute(
            f"""
            SELECT DISTINCT e.source_txid
            FROM utxo_edges e
            JOIN transactions g ON g.txid = e.source_txid
            WHERE e.target_txid IN ({placeholders})
              AND (
                    g.record_completeness = 'stub_reference'
                    OR (g.block_time_unix IS NOT NULL AND g.block_time_unix <= ?)
                    OR (g.first_observed_mempool_unix IS NOT NULL AND g.first_observed_mempool_unix <= ?)
                  )
            """,
            params,
        ).fetchall()
        ancestors_2hop = (parents_1hop | {str(r["source_txid"]) for r in rows_2hop}) - {clean_id}
        return in_degree, len(ancestors_2hop)

    raise ValueError(f"Unsupported observation_mode: {observation_mode}")


def compute_and_store_feature_snapshot(
    db: BitcoinDatabase,
    parsed_tx: Dict[str, Any],
    observation_mode: str,
    prediction_cutoff_unix: float,
    prediction_cutoff_block_height: Optional[int] = None,
    immutable_if_exists: bool = False,
) -> Dict[str, Any]:
    """Compute leak-free 27-feature vector at `prediction_cutoff` and persist to `feature_snapshots`."""
    txid = validate_txid(parsed_tx["txid"])

    if observation_mode == "confirmed_block":
        if not bool(parsed_tx.get("is_confirmed")) or prediction_cutoff_block_height is None:
            raise ValueError("confirmed_block snapshot requires a confirmed transaction with block_height.")
    elif observation_mode == "mempool_first_seen":
        if prediction_cutoff_block_height is not None:
            raise ValueError("mempool_first_seen snapshot must NOT set prediction_cutoff_block_height.")
    else:
        raise ValueError(f"Unknown observation_mode: {observation_mode}")

    in_refs: List[Dict[str, Any]] = list(parsed_tx.get("input_references") or [])
    out_refs: List[Dict[str, Any]] = list(parsed_tx.get("output_references") or [])

    is_cb = bool(parsed_tx.get("is_coinbase", False))
    num_in: Optional[int] = int(parsed_tx["input_count"]) if isinstance(parsed_tx.get("input_count"), int) else len(in_refs)
    num_out: Optional[int] = int(parsed_tx["output_count"]) if isinstance(parsed_tx.get("output_count"), int) else len(out_refs)

    size_b = parsed_tx.get("transaction_size")
    weight_wu = parsed_tx.get("transaction_weight")
    vsize_vb = parsed_tx.get("vsize")

    # Coinbase fee / input value policy: explicitly None rather than fake 0
    if is_cb:
        fee_sats: Optional[int] = None
        fee_rate: Optional[float] = None
        total_in_sats: Optional[int] = None
        avg_in: Optional[float] = None
        std_in: Optional[float] = None
        max_in: Optional[int] = None
        min_in: Optional[int] = None
        fee_to_in_ratio: Optional[float] = None
        distinct_prev_cnt: Optional[int] = 0
        rbf_sig: Optional[int] = 0
    else:
        raw_fee = parsed_tx.get("fee_sats")
        fee_sats = int(raw_fee) if isinstance(raw_fee, int) and not isinstance(raw_fee, bool) else None
        if fee_sats is not None and isinstance(vsize_vb, int) and vsize_vb > 0:
            fee_rate = round(float(fee_sats) / float(vsize_vb), 6)
        else:
            fee_rate = None

        all_prev = bool(parsed_tx.get("all_prevouts_available", False)) and len(in_refs) > 0
        if all_prev:
            in_vals = [int(inp["value_sats"]) for inp in in_refs]
            total_in_sats = sum(in_vals)
            avg_i, std_i = _pop_std(in_vals)
            avg_in = round(avg_i, 4)
            std_in = round(std_i, 4)
            max_in = max(in_vals)
            min_in = min(in_vals)
            fee_to_in_ratio = (
                round(float(fee_sats) / float(total_in_sats), 8)
                if (fee_sats is not None and total_in_sats > 0)
                else None
            )
        else:
            total_in_sats = None
            avg_in = None
            std_in = None
            max_in = None
            min_in = None
            fee_to_in_ratio = None

        prev_ids = [inp.get("prev_txid") for inp in in_refs]
        if len(in_refs) > 0 and all(isinstance(p, str) and len(p) == 64 for p in prev_ids):
            distinct_prev_cnt = len(set(prev_ids))
        else:
            distinct_prev_cnt = None

        seqs = [inp.get("sequence") for inp in in_refs]
        if len(in_refs) > 0 and all(isinstance(sq, int) and not isinstance(sq, bool) for sq in seqs):
            rbf_sig = 1 if any(int(sq) < 0xFFFFFFFE for sq in seqs) else 0
        else:
            rbf_sig = None

    # Output statistics
    total_out_sats = parsed_tx.get("total_output_sats")
    out_vals = [out.get("value_sats") for out in out_refs]
    if len(out_refs) > 0 and all(isinstance(v, int) and not isinstance(v, bool) for v in out_vals):
        clean_out_vals = [int(v) for v in out_vals]
        avg_o, std_o = _pop_std(clean_out_vals)
        avg_out: Optional[float] = round(avg_o, 4)
        std_out: Optional[float] = round(std_o, 4)
        max_out: Optional[int] = max(clean_out_vals)
        min_out: Optional[int] = min(clean_out_vals)
    else:
        avg_out = None
        std_out = None
        max_out = None
        min_out = None

    op_ret_cnt = sum(1 for out in out_refs if bool(out.get("is_op_return")))
    in_out_ratio: Optional[float] = (
        round(float(num_in) / float(num_out), 6)
        if (isinstance(num_in, int) and isinstance(num_out, int) and num_out > 0)
        else None
    )

    has_segwit: Optional[int] = None
    if len(in_refs) > 0:
        if any(bool(inp.get("has_witness")) for inp in in_refs):
            has_segwit = 1
        elif isinstance(size_b, int) and isinstance(weight_wu, int) and weight_wu < size_b * 4:
            has_segwit = 1
        else:
            has_segwit = 0

    locktime_val = parsed_tx.get("locktime")
    locktime_nz: Optional[int] = (
        (1 if int(locktime_val) > 0 else 0)
        if (isinstance(locktime_val, int) and not isinstance(locktime_val, bool))
        else None
    )

    in_deg_cutoff, anc_2hop_cutoff = query_causal_upstream_graph_stats(
        db=db,
        txid=txid,
        observation_mode=observation_mode,
        prediction_cutoff_unix=prediction_cutoff_unix,
        prediction_cutoff_block_height=prediction_cutoff_block_height,
    )

    features: Dict[str, Any] = {
        "number_of_inputs": num_in,
        "number_of_outputs": num_out,
        "fee_sats": fee_sats,
        "fee_rate_sat_vb": fee_rate,
        "total_input_sats": total_in_sats,
        "total_output_sats": total_out_sats,
        "transaction_size_bytes": size_b,
        "transaction_weight_wu": weight_wu,
        "vsize_vb": vsize_vb,
        "is_coinbase": 1 if is_cb else 0,
        "has_segwit_witness": has_segwit,
        "distinct_prev_tx_count": distinct_prev_cnt,
        "avg_input_sats": avg_in,
        "std_input_sats": std_in,
        "max_input_sats": max_in,
        "min_input_sats": min_in,
        "avg_output_sats": avg_out,
        "std_output_sats": std_out,
        "max_output_sats": max_out,
        "min_output_sats": min_out,
        "fee_to_input_ratio": fee_to_in_ratio,
        "input_to_output_count_ratio": in_out_ratio,
        "op_return_output_count": op_ret_cnt,
        "rbf_signaled": rbf_sig,
        "locktime_nonzero": locktime_nz,
        "observed_utxo_in_degree_at_cutoff": in_deg_cutoff,
        "observed_ancestor_2hop_count_at_cutoff": anc_2hop_cutoff,
    }

    assert list(features.keys()) == FEATURE_NAMES_ORDERED
    missing_fields = [k for k, v in features.items() if v is None]

    db.upsert_feature_snapshot(
        txid=txid,
        observation_mode=observation_mode,
        prediction_cutoff_unix=prediction_cutoff_unix,
        prediction_cutoff_block_height=prediction_cutoff_block_height,
        schema_version=FEATURE_SCHEMA_VERSION,
        is_coinbase=is_cb,
        features=features,
        missing_fields=missing_fields,
        immutable_if_exists=immutable_if_exists,
    )

    return {
        "txid": txid,
        "observation_mode": observation_mode,
        "prediction_cutoff_unix": float(prediction_cutoff_unix),
        "prediction_cutoff_block_height": prediction_cutoff_block_height,
        "features": features,
        "missing_fields": missing_fields,
    }
