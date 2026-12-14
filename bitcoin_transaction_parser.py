from __future__ import annotations

from datetime import datetime, timezone
from decimal import Decimal
from typing import Any, Dict, List, Optional

from bitcoin_api_client import COINBASE_ZERO_TXID, TXID_HEX_PATTERN, validate_txid


SATS_PER_BTC_INT: int = 100_000_000
SATS_PER_BTC_DEC: Decimal = Decimal("100000000")


class TransactionParseError(ValueError):
    """Raised when raw transaction JSON violates basic Bitcoin structural invariants."""


def _is_strict_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def sats_to_btc(sats: Optional[int]) -> Optional[Decimal]:
    """Convert integer satoshis to exact Decimal BTC (1 BTC = 100,000,000 sats)."""
    if sats is None:
        return None
    if not _is_strict_int(sats):
        raise TransactionParseError("Giá trị satoshis phải là số nguyên (integer).")
    return (Decimal(sats) / SATS_PER_BTC_DEC).quantize(Decimal("0.00000001"))


def btc_to_sats(btc_amount: Any) -> int:
    """Convert exact Decimal/string BTC value into integer satoshis without float drift."""
    if isinstance(btc_amount, float):
        dec = Decimal(str(btc_amount))
    elif isinstance(btc_amount, (Decimal, str, int)) and not isinstance(btc_amount, bool):
        dec = Decimal(btc_amount)
    else:
        raise TransactionParseError("Giá trị BTC không hợp lệ.")
    scaled = dec * SATS_PER_BTC_DEC
    if scaled != scaled.to_integral_value():
        raise TransactionParseError("Độ chính xác vượt quá 1 satoshi (1e-8 BTC).")
    return int(scaled)


def format_btc_display(sats: Optional[int], include_unit: bool = True) -> str:
    """Format integer satoshis into human-readable BTC string for UI display only."""
    btc_dec = sats_to_btc(sats)
    if btc_dec is None:
        return "Không xác định (Thiếu prevout)"
    formatted = "{:,.8f}".format(btc_dec)
    return "{} BTC".format(formatted) if include_unit else formatted


def format_sats_display(sats: Optional[int]) -> str:
    if sats is None:
        return "Không xác định"
    return "{:,} sats".format(int(sats))


def parse_transaction(
    raw_tx: Dict[str, Any],
    raw_status: Optional[Dict[str, Any]] = None,
    raw_outspends: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Normalize an Esplora Bitcoin Mainnet transaction JSON into verified integer-satoshi schema.

    Guarantees:
    - Financial calculations are performed strictly in integer satoshis.
    - Unconfirmed transactions never receive fabricated block_height or block_time.
    - total_input_sats is None if coinbase or if any input lacks a valid prevout value.
    - Missing addresses remain None (never replaced with fake address strings).
    """
    if not isinstance(raw_tx, dict):
        raise TransactionParseError("Dữ liệu giao dịch thô phải là một dict.")

    txid = validate_txid(raw_tx.get("txid"))

    vin_raw = raw_tx.get("vin")
    vout_raw = raw_tx.get("vout")
    if not isinstance(vin_raw, list) or not isinstance(vout_raw, list):
        raise TransactionParseError("Giao dịch thiếu danh sách 'vin' hoặc 'vout' hợp lệ.")

    # Status normalization (raw_status overrides raw_tx['status'] if explicitly supplied)
    status_obj = raw_status if isinstance(raw_status, dict) else raw_tx.get("status")
    if status_obj is not None and not isinstance(status_obj, dict):
        raise TransactionParseError("Trường 'status' không đúng định dạng dict.")

    is_confirmed = bool((status_obj or {}).get("confirmed", False))
    confirmation_status = "Confirmed" if is_confirmed else "Unconfirmed"

    if is_confirmed:
        raw_height = (status_obj or {}).get("block_height")
        block_height = int(raw_height) if _is_strict_int(raw_height) and raw_height >= 0 else None
        raw_bhash = (status_obj or {}).get("block_hash")
        block_hash = str(raw_bhash).lower() if isinstance(raw_bhash, str) and TXID_HEX_PATTERN.fullmatch(raw_bhash) else None
        raw_btime = (status_obj or {}).get("block_time")
        block_time = int(raw_btime) if _is_strict_int(raw_btime) and raw_btime > 0 else None
        block_time_utc = (
            datetime.fromtimestamp(block_time, tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
            if block_time is not None
            else None
        )
    else:
        # Strictly never fabricate block height or timestamp for unconfirmed mempool transactions
        block_height = None
        block_hash = None
        block_time = None
        block_time_utc = None

    # Version, locktime, size, weight, vsize
    raw_version = raw_tx.get("version")
    transaction_version = int(raw_version) if _is_strict_int(raw_version) else None

    raw_locktime = raw_tx.get("locktime")
    locktime = int(raw_locktime) if _is_strict_int(raw_locktime) and raw_locktime >= 0 else None

    raw_size = raw_tx.get("size")
    transaction_size = int(raw_size) if _is_strict_int(raw_size) and raw_size > 0 else None

    raw_weight = raw_tx.get("weight")
    transaction_weight = int(raw_weight) if _is_strict_int(raw_weight) and raw_weight > 0 else None

    # BIP-141 virtual size: exact ceil(weight / 4) only when weight is known and valid
    if transaction_weight is not None:
        vsize: Optional[int] = (transaction_weight + 3) // 4
    elif _is_strict_int(raw_tx.get("vsize")) and int(raw_tx["vsize"]) > 0:
        vsize = int(raw_tx["vsize"])
    else:
        vsize = None

    # Parse Inputs (vin)
    is_coinbase = False
    input_references: List[Dict[str, Any]] = []
    all_prevouts_available = len(vin_raw) > 0

    for idx, vin_item in enumerate(vin_raw):
        if not isinstance(vin_item, dict):
            raise TransactionParseError("Phần tử vin[{}] không hợp lệ.".format(idx))

        raw_prev_txid = vin_item.get("txid")
        raw_vout_idx = vin_item.get("vout")
        item_coinbase = bool(vin_item.get("is_coinbase", False)) or (
            isinstance(raw_prev_txid, str)
            and raw_prev_txid == COINBASE_ZERO_TXID
            and raw_vout_idx in (4294967295, -1, None)
        )
        if item_coinbase:
            is_coinbase = True
            all_prevouts_available = False

        if not item_coinbase and isinstance(raw_prev_txid, str) and TXID_HEX_PATTERN.fullmatch(raw_prev_txid):
            prev_txid: Optional[str] = raw_prev_txid.lower()
            if prev_txid == COINBASE_ZERO_TXID:
                prev_txid = None
        else:
            prev_txid = None

        prev_vout_index = (
            int(raw_vout_idx)
            if (not item_coinbase and _is_strict_int(raw_vout_idx) and raw_vout_idx >= 0)
            else None
        )

        prevout = vin_item.get("prevout")
        prevout_available = False
        in_value_sats: Optional[int] = None
        in_address: Optional[str] = None
        in_script_type: Optional[str] = None

        if not item_coinbase and isinstance(prevout, dict):
            raw_val = prevout.get("value")
            if _is_strict_int(raw_val):
                if raw_val < 0:
                    raise TransactionParseError("Giá trị prevout satoshis âm không hợp lệ tại vin[{}].".format(idx))
                prevout_available = True
                in_value_sats = int(raw_val)
            raw_addr = prevout.get("scriptpubkey_address")
            if isinstance(raw_addr, str) and raw_addr.strip():
                in_address = raw_addr.strip()
            raw_stype = prevout.get("scriptpubkey_type")
            if isinstance(raw_stype, str) and raw_stype.strip():
                in_script_type = raw_stype.strip()

        if not prevout_available:
            all_prevouts_available = False

        witness = vin_item.get("witness")
        has_witness = isinstance(witness, list) and len(witness) > 0
        raw_seq = vin_item.get("sequence")
        sequence = int(raw_seq) if _is_strict_int(raw_seq) else None

        input_references.append(
            {
                "input_index": idx,
                "is_coinbase": item_coinbase,
                "prev_txid": prev_txid,
                "prev_vout_index": prev_vout_index,
                "prevout_available": prevout_available,
                "value_sats": in_value_sats,
                "value_btc": sats_to_btc(in_value_sats),
                "address": in_address,
                "script_type": in_script_type,
                "has_witness": has_witness,
                "sequence": sequence,
            }
        )

    # Parse Outputs (vout) + Outspends linkage
    if raw_outspends is not None and not isinstance(raw_outspends, list):
        raise TransactionParseError("Dữ liệu outspends phải là một list hoặc None.")

    output_references: List[Dict[str, Any]] = []
    all_outputs_valid = True
    output_sum_sats = 0

    for idx, vout_item in enumerate(vout_raw):
        if not isinstance(vout_item, dict):
            raise TransactionParseError("Phần tử vout[{}] không hợp lệ.".format(idx))

        raw_val = vout_item.get("value")
        if _is_strict_int(raw_val):
            if raw_val < 0:
                raise TransactionParseError("Giá trị vout satoshis âm không hợp lệ tại vout[{}].".format(idx))
            out_value_sats: Optional[int] = int(raw_val)
            output_sum_sats += out_value_sats
        else:
            out_value_sats = None
            all_outputs_valid = False

        raw_addr = vout_item.get("scriptpubkey_address")
        out_address = raw_addr.strip() if isinstance(raw_addr, str) and raw_addr.strip() else None

        raw_stype = vout_item.get("scriptpubkey_type")
        out_script_type = raw_stype.strip() if isinstance(raw_stype, str) and raw_stype.strip() else None
        is_op_return = out_script_type == "op_return"

        is_spent: Optional[bool] = None
        spending_txid: Optional[str] = None
        spending_vin_index: Optional[int] = None

        if raw_outspends is not None and idx < len(raw_outspends):
            spend_info = raw_outspends[idx]
            if isinstance(spend_info, dict) and isinstance(spend_info.get("spent"), bool):
                is_spent = bool(spend_info["spent"])
                if is_spent:
                    raw_spend_txid = spend_info.get("txid")
                    if isinstance(raw_spend_txid, str) and TXID_HEX_PATTERN.fullmatch(raw_spend_txid):
                        spending_txid = raw_spend_txid.lower()
                    raw_spend_vin = spend_info.get("vin")
                    if _is_strict_int(raw_spend_vin) and raw_spend_vin >= 0:
                        spending_vin_index = int(raw_spend_vin)

        output_references.append(
            {
                "output_index": idx,
                "value_sats": out_value_sats,
                "value_btc": sats_to_btc(out_value_sats),
                "address": out_address,
                "script_type": out_script_type,
                "is_op_return": is_op_return,
                "is_spent": is_spent,
                "spending_txid": spending_txid,
                "spending_vin_index": spending_vin_index,
            }
        )

    total_output_sats: Optional[int] = output_sum_sats if all_outputs_valid else None
    total_input_sats: Optional[int] = (
        sum(int(inp["value_sats"]) for inp in input_references)
        if (not is_coinbase and all_prevouts_available)
        else None
    )

    # Fee calculation in integer satoshis
    raw_fee = raw_tx.get("fee")
    if is_coinbase:
        fee_sats: Optional[int] = 0 if (_is_strict_int(raw_fee) and raw_fee == 0) else None
    elif _is_strict_int(raw_fee) and raw_fee >= 0:
        fee_sats = int(raw_fee)
    elif (
        total_input_sats is not None
        and total_output_sats is not None
        and total_input_sats >= total_output_sats
    ):
        fee_sats = total_input_sats - total_output_sats
    else:
        fee_sats = None

    return {
        "txid": txid,
        "is_confirmed": is_confirmed,
        "confirmation_status": confirmation_status,
        "block_height": block_height,
        "block_hash": block_hash,
        "block_time": block_time,
        "block_time_utc": block_time_utc,
        "fee_sats": fee_sats,
        "fee_btc": sats_to_btc(fee_sats),
        "transaction_size": transaction_size,
        "transaction_weight": transaction_weight,
        "vsize": vsize,
        "input_count": len(input_references),
        "output_count": len(output_references),
        "all_prevouts_available": all_prevouts_available,
        "total_input_sats": total_input_sats,
        "total_output_sats": total_output_sats,
        "total_input_btc": sats_to_btc(total_input_sats),
        "total_output_btc": sats_to_btc(total_output_sats),
        "is_coinbase": is_coinbase,
        "input_references": input_references,
        "output_references": output_references,
        "transaction_version": transaction_version,
        "locktime": locktime,
        "outspends_known": raw_outspends is not None,
        "accounting_disclaimer": (
            "Tổng giá trị đầu ra (total_output) phản ánh tổng tất cả các UTXO được tạo ra trong giao dịch "
            "(bao gồm cả tiền thừa/change output nếu có), không đồng nghĩa với số BTC thực chuyển cho một người nhận duy nhất. "
            "Địa chỉ hiển thị không xác định danh tính chủ sở hữu thực tế."
        ),
    }
