from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bitcoin_api_client import BitcoinAPIClient, UpstreamAPIError
from bitcoin_feature_extractor import extract_observable_features
from bitcoin_graph_builder import build_utxo_graph
from bitcoin_transaction_parser import parse_transaction


# Block #170 Satoshi -> Hal Finney transaction (immutable, universally verifiable on Bitcoin Mainnet)
BLOCK170_TXID = "f4184fc596403b9d638783cf57adfe4c75c605f6356fbc91338530e9831e9e16"


def main() -> int:
    out_path = Path(__file__).resolve().parent / "live_smoke_test_result.json"
    record = {
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "txid_tested": BLOCK170_TXID,
        "status": "NOT RUN",
        "primary_mempool_space": None,
        "fallback_blockstream_info": None,
        "details": {},
    }

    primary_client = BitcoinAPIClient(
        providers=("https://mempool.space/api", "https://blockstream.info/api"),
        timeout_seconds=8.0,
        max_retries=1,
    )

    try:
        bundle = primary_client.get_related_transactions(
            BLOCK170_TXID,
            max_depth=1,
            max_nodes=8,
            max_api_requests=10,
        )
    except UpstreamAPIError as exc:
        record["status"] = "NOT RUN"
        record["reason"] = "Network/API unreachable from current environment: {}".format(exc)
        out_path.write_text(json.dumps(record, indent=2, ensure_ascii=False), encoding="utf-8")
        print("LIVE SMOKE TEST STATUS: NOT RUN")
        print("Reason:", record["reason"])
        return 0
    except Exception as exc:
        record["status"] = "FAIL"
        record["reason"] = str(exc)
        out_path.write_text(json.dumps(record, indent=2, ensure_ascii=False), encoding="utf-8")
        print("LIVE SMOKE TEST STATUS: FAIL -", exc)
        return 1

    raw_center = bundle["transactions"][BLOCK170_TXID]
    parsed = parse_transaction(raw_center, raw_outspends=bundle["outspends"].get(BLOCK170_TXID))
    graph = build_utxo_graph(
        BLOCK170_TXID,
        bundle["transactions"],
        bundle["outspends"],
        max_nodes=8,
        upstream_incomplete=bundle["is_incomplete"],
        upstream_reasons=bundle["truncation_reasons"],
    )
    observable = extract_observable_features(parsed, graph=graph)

    assert parsed["txid"] == BLOCK170_TXID
    assert parsed["is_confirmed"] is True
    assert parsed["block_height"] == 170
    assert parsed["input_count"] == 1
    assert parsed["output_count"] == 2
    assert parsed["total_input_sats"] == 5_000_000_000
    assert parsed["total_output_sats"] == 5_000_000_000
    assert parsed["fee_sats"] == 0
    assert graph.number_of_nodes() >= 2
    assert graph.number_of_edges() >= 1

    record["primary_mempool_space"] = {
        "provider_used": bundle["provider_used"],
        "api_requests_made": bundle["api_requests_made"],
        "confirmed": parsed["is_confirmed"],
        "block_height": parsed["block_height"],
        "block_time_utc": parsed["block_time_utc"],
        "total_input_sats": parsed["total_input_sats"],
        "total_output_sats": parsed["total_output_sats"],
        "fee_sats": parsed["fee_sats"],
        "graph_nodes": graph.number_of_nodes(),
        "graph_edges": graph.number_of_edges(),
        "observable_features": observable["features"],
    }

    # Also test Blockstream fallback provider explicitly with 1 bounded request
    fallback_client = BitcoinAPIClient(
        providers=("https://blockstream.info/api",),
        timeout_seconds=8.0,
        max_retries=1,
    )
    try:
        fb_status = fallback_client.get_transaction_status(BLOCK170_TXID)
        record["fallback_blockstream_info"] = {
            "reachable": True,
            "confirmed": fb_status.get("confirmed"),
            "block_height": fb_status.get("block_height"),
        }
    except Exception as exc:
        record["fallback_blockstream_info"] = {
            "reachable": False,
            "error": str(exc),
        }

    record["status"] = "PASS"
    out_path.write_text(json.dumps(record, indent=2, ensure_ascii=False), encoding="utf-8")
    print("LIVE SMOKE TEST STATUS: PASS")
    print(json.dumps(record, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
