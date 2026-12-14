from __future__ import annotations

from typing import Any, Dict, List, Optional, Set

import networkx as nx


OBSERVABLE_FEATURE_DESCRIPTIONS: Dict[str, str] = {
    "number_of_inputs": "Số lượng đầu vào UTXO (vin) của giao dịch",
    "number_of_outputs": "Số lượng đầu ra UTXO (vout) được tạo mới",
    "fee_sats": "Phí giao dịch tính bằng satoshis (nguyên)",
    "fee_rate_sat_vb": "Mức phí trên mỗi virtual byte (sat/vB, chỉ tính khi vsize hợp lệ)",
    "total_input_sats": "Tổng giá trị đầu vào (sats, chỉ tính khi đủ toàn bộ prevout)",
    "total_output_sats": "Tổng giá trị đầu ra (sats, gồm cả tiền chuyển và change output)",
    "transaction_size": "Kích thước giao dịch thô (bytes)",
    "transaction_weight": "Trọng lượng giao dịch theo BIP-141 (Weight Units - WU)",
    "is_coinbase": "Giao dịch phát hành khối mới (Coinbase transaction)",
    "is_confirmed": "Trạng thái đã được xác nhận vào khối trên Bitcoin Mainnet",
    "has_segwit_witness": "Có dữ liệu nhân chứng SegWit (witness) trong đầu vào",
    "known_previous_transactions_count": "Số giao dịch nguồn UTXO duy nhất được tham chiếu trực tiếp",
    "known_spending_transactions_count": "Số giao dịch tiêu thụ UTXO duy nhất đã biết từ outspends",
    "observed_graph_in_degree": "Bậc vào quan sát được trên đồ thị UTXO con (số cạnh UTXO đi vào)",
    "observed_graph_out_degree": "Bậc ra quan sát được trên đồ thị UTXO con (số cạnh UTXO đi ra)",
}


def extract_observable_features(
    parsed_tx: Dict[str, Any],
    graph: Optional[nx.Graph] = None,
) -> Dict[str, Any]:
    """Extract strictly observable on-chain Bitcoin features from a normalized transaction.

    Rules enforced:
    - Missing or unverified values remain None (never imputed with 0).
    - Never uses Elliptic anonymized names (AF_feature_0 ... AF_feature_165).
    - Never maps or projects features into the 166-dim Elliptic model space.
    """
    if not isinstance(parsed_tx, dict) or "txid" not in parsed_tx:
        raise ValueError("Cần cung cấp dict giao dịch đã chuẩn hóa hợp lệ từ bitcoin_transaction_parser.")

    txid = str(parsed_tx["txid"]).lower()
    input_refs = parsed_tx.get("input_references")
    output_refs = parsed_tx.get("output_references")

    number_of_inputs: Optional[int] = (
        int(parsed_tx["input_count"])
        if isinstance(parsed_tx.get("input_count"), int)
        else (len(input_refs) if isinstance(input_refs, list) else None)
    )
    number_of_outputs: Optional[int] = (
        int(parsed_tx["output_count"])
        if isinstance(parsed_tx.get("output_count"), int)
        else (len(output_refs) if isinstance(output_refs, list) else None)
    )

    fee_sats: Optional[int] = parsed_tx.get("fee_sats")
    vsize: Optional[int] = parsed_tx.get("vsize")
    if (
        isinstance(fee_sats, int)
        and not isinstance(fee_sats, bool)
        and isinstance(vsize, int)
        and not isinstance(vsize, bool)
        and vsize > 0
    ):
        fee_rate_sat_vb: Optional[float] = round(float(fee_sats) / float(vsize), 4)
    else:
        fee_rate_sat_vb = None

    total_input_sats: Optional[int] = parsed_tx.get("total_input_sats")
    total_output_sats: Optional[int] = parsed_tx.get("total_output_sats")
    transaction_size: Optional[int] = parsed_tx.get("transaction_size")
    transaction_weight: Optional[int] = parsed_tx.get("transaction_weight")
    is_coinbase: Optional[bool] = (
        bool(parsed_tx["is_coinbase"]) if isinstance(parsed_tx.get("is_coinbase"), bool) else None
    )
    is_confirmed: Optional[bool] = (
        bool(parsed_tx["is_confirmed"]) if isinstance(parsed_tx.get("is_confirmed"), bool) else None
    )

    # Determine SegWit witness presence only when evidence exists
    has_segwit_witness: Optional[bool] = None
    if isinstance(input_refs, list) and len(input_refs) > 0:
        if any(bool(inp.get("has_witness")) for inp in input_refs):
            has_segwit_witness = True
        elif (
            isinstance(transaction_size, int)
            and isinstance(transaction_weight, int)
            and transaction_weight < transaction_size * 4
        ):
            has_segwit_witness = True
        else:
            has_segwit_witness = False

    # Count unique upstream previous transactions (0 for coinbase; None if non-coinbase input refs missing)
    known_previous_transactions_count: Optional[int]
    if is_coinbase is True:
        known_previous_transactions_count = 0
    elif isinstance(input_refs, list) and len(input_refs) > 0:
        prev_txids: Set[str] = set()
        missing_prev_ref = False
        for inp in input_refs:
            p_txid = inp.get("prev_txid")
            if isinstance(p_txid, str) and p_txid:
                prev_txids.add(p_txid)
            else:
                missing_prev_ref = True
        known_previous_transactions_count = None if missing_prev_ref else len(prev_txids)
    else:
        known_previous_transactions_count = None

    # Count unique downstream spending transactions ONLY when outspends were actually retrieved
    known_spending_transactions_count: Optional[int]
    outspends_known = bool(parsed_tx.get("outspends_known", False))
    if not outspends_known or not isinstance(output_refs, list):
        known_spending_transactions_count = None
    elif len(output_refs) == 0:
        known_spending_transactions_count = 0
    elif any(out.get("is_spent") is None for out in output_refs):
        known_spending_transactions_count = None
    else:
        spending_txids: Set[str] = {
            str(out["spending_txid"])
            for out in output_refs
            if out.get("is_spent") is True and isinstance(out.get("spending_txid"), str) and out.get("spending_txid")
        }
        # If an output is marked spent=True without a spending_txid in API response, treat count as incomplete
        if any(out.get("is_spent") is True and not out.get("spending_txid") for out in output_refs):
            known_spending_transactions_count = None
        else:
            known_spending_transactions_count = len(spending_txids)

    # Observed degrees on the constructed UTXO subgraph (None if no graph passed)
    if graph is not None and graph.is_directed() and txid in graph:
        observed_graph_in_degree: Optional[int] = int(graph.in_degree(txid))
        observed_graph_out_degree: Optional[int] = int(graph.out_degree(txid))
    else:
        observed_graph_in_degree = None
        observed_graph_out_degree = None

    features: Dict[str, Any] = {
        "number_of_inputs": number_of_inputs,
        "number_of_outputs": number_of_outputs,
        "fee_sats": fee_sats,
        "fee_rate_sat_vb": fee_rate_sat_vb,
        "total_input_sats": total_input_sats,
        "total_output_sats": total_output_sats,
        "transaction_size": transaction_size,
        "transaction_weight": transaction_weight,
        "is_coinbase": is_coinbase,
        "is_confirmed": is_confirmed,
        "has_segwit_witness": has_segwit_witness,
        "known_previous_transactions_count": known_previous_transactions_count,
        "known_spending_transactions_count": known_spending_transactions_count,
        "observed_graph_in_degree": observed_graph_in_degree,
        "observed_graph_out_degree": observed_graph_out_degree,
    }

    missing_fields: List[str] = [key for key, val in features.items() if val is None]

    return {
        "txid": txid,
        "feature_namespace": "bitcoin_mainnet_observable",
        "features": features,
        "missing_fields": missing_fields,
        "descriptions": dict(OBSERVABLE_FEATURE_DESCRIPTIONS),
        "elliptic_compatible": False,
        "feature_distinction": {
            "observable_blockchain_features": (
                "15 đặc trưng kỹ thuật đo trực tiếp từ cấu trúc UTXO, kích thước, phí, trạng thái khối "
                "và liên kết chi tiêu trực tiếp trên mạng Bitcoin Mainnet công khai."
            ),
            "elliptic_proprietary_features": (
                "166 đặc trưng ẩn danh của bộ dữ liệu nghiên cứu Elliptic (AF_feature_0 ... AF_feature_165, "
                "gồm 94 đặc trưng cục bộ và 72 đặc trưng tổng hợp lân cận theo từng time step cố định) "
                "không công bố công thức gốc và không thể ánh xạ trực tiếp từ JSON giao dịch thô."
            ),
        },
    }
