# -*- coding: utf-8 -*-
"""Phase 3B — Multi-Day Temporal Dataset Expansion (`phase3b_expand_dataset.py`).

Expands the Bitcoin Mainnet confirmed dataset from the 3-block Phase 2 pilot (`10,000` target txs)
to a 7-window, 12-day dataset (`>= 50,000` target txs; pre-registered target `63,832` target txs
across `16` blocks) WITHOUT overwriting Phase 2 (`data/bitcoin_live/` remains 100% untouched).

Pre-registered Sampling Rule (locked BEFORE viewing any transactions or anomaly scores):
- Anchor spacing: 288 blocks (~2.0 days) backwards from Pilot start height `978,723`:
  - W1 (Day -12, 2026-11-22): whole consecutive blocks [976995, 976996]
  - W2 (Day -10, 2026-11-23): whole consecutive blocks [977283, 977284, 977285]
  - W3 (Day -8,  2026-11-25): whole consecutive blocks [977571, 977572]
  - W4 (Day -6,  2026-11-27): whole consecutive blocks [977859, 977860]
  - W5 (Day -4,  2026-11-30): whole consecutive blocks [978147, 978148]
  - W6 (Day -2,  2026-12-02): whole consecutive blocks [978435, 978436]
  - W7 (Day  0,  2026-12-04): existing Pilot blocks [978723, 978724, 978725] (10,000 target txs)
- Zero cherry-picking by fee, BTC value, or graph structure; collects every transaction in each block.
- Fully resumable per 25-tx page via `HistoricalBlockCollector`.
"""
from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import sys
import time
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bitcoin_data.config import CollectorHTTPClient, CollectorLimits
from bitcoin_data.database import BitcoinDatabase
from bitcoin_data.dataset_exporter import export_processed_dataset

PHASE2_DB = ROOT / "data" / "bitcoin_live" / "bitcoin_transactions.sqlite3"
ANOMALY_DIR = ROOT / "results" / "real_bitcoin_anomaly"
DATASETS_DIR = ANOMALY_DIR / "datasets"
V3_DB_PATH = DATASETS_DIR / "bitcoin_mainnet_v3_multiday.sqlite3"
V3_EXPORT_DIR = DATASETS_DIR / "v3_multiday"
SAMPLING_PLAN_PATH = DATASETS_DIR / "sampling_plan_v3_multiday.json"
V3_DATASET_VERSION = "bitcoin-mainnet-utxo-gad-v3.0-multiday"

PREREGISTERED_WINDOWS: List[Dict[str, Any]] = [
    {"window_id": "W1", "day_offset": -12, "intended_split": "train", "blocks": [976995, 976996]},
    {"window_id": "W2", "day_offset": -10, "intended_split": "train", "blocks": [977283, 977284, 977285]},
    {"window_id": "W3", "day_offset": -8, "intended_split": "train", "blocks": [977571, 977572]},
    {"window_id": "W4", "day_offset": -6, "intended_split": "train", "blocks": [977859, 977860]},
    {"window_id": "W5", "day_offset": -4, "intended_split": "train", "blocks": [978147, 978148]},
    {"window_id": "W6", "day_offset": -2, "intended_split": "val", "blocks": [978435, 978436]},
    {"window_id": "W7", "day_offset": 0, "intended_split": "test", "blocks": [978723, 978724, 978725]},
]


def collect_whole_block_resumable(
    db: BitcoinDatabase,
    client: CollectorHTTPClient,
    block_height: int,
    max_context_nodes: int = 250_000,
) -> Dict[str, Any]:
    """Collect 100% of transactions in `block_height` as `target` with per-page atomic resume."""
    from bitcoin_transaction_parser import parse_transaction
    from bitcoin_data.config import ESPLORA_BLOCK_PAGE_SIZE
    from bitcoin_data.feature_pipeline import compute_and_store_feature_snapshot

    bhash = client.get_block_hash(block_height)
    bmeta = client.get_block_metadata(bhash)
    db.upsert_block(bmeta, provider_used=client.last_provider_used, commit=True)

    tx_count = int(bmeta["tx_count"])
    block_ts = int(bmeta["timestamp"])

    # Determine already-collected contiguous pages for this block
    existing_indices = {
        int(r["tx_index_in_block"])
        for r in db.conn.execute(
            """
            SELECT tx_index_in_block FROM transactions
            WHERE block_height = ? AND block_hash = ? AND record_completeness = 'full'
              AND tx_index_in_block IS NOT NULL
            """,
            (block_height, bhash),
        ).fetchall()
    }
    if len(existing_indices) >= tx_count:
        return {
            "block_height": block_height,
            "block_hash": bhash,
            "tx_count": tx_count,
            "newly_collected": 0,
            "status": "ALREADY_COMPLETE",
        }

    # Fast O(1) context count tracker to avoid repeated COUNT(*) scans while enforcing budget
    ctx_count_Holder = [db.count_context_nodes()]
    newly_collected = 0

    for start_idx in range(0, tx_count, ESPLORA_BLOCK_PAGE_SIZE):
        expected_end = min(tx_count, start_idx + ESPLORA_BLOCK_PAGE_SIZE)
        if all(i in existing_indices for i in range(start_idx, expected_end)):
            continue

        page_txs = client.get_block_txs_page(bhash, start_idx)
        try:
            for offset, raw_tx in enumerate(page_txs):
                tx_idx = start_idx + offset
                raw_status = dict(raw_tx.get("status") or {})
                raw_status["confirmed"] = True
                raw_status.setdefault("block_height", block_height)
                raw_status.setdefault("block_hash", bhash)
                raw_status.setdefault("block_time", block_ts)

                parsed = parse_transaction(raw_tx, raw_status=raw_status)
                allow_ctx = None if ctx_count_Holder[0] < max_context_nodes else 0
                res = db.upsert_parsed_transaction(
                    parsed_tx=parsed,
                    cohort_role="target",
                    source_mode="historical_block",
                    provider_used=client.last_provider_used,
                    tx_index_in_block=tx_idx,
                    first_observed_mempool_unix=None,
                    max_context_nodes=allow_ctx,
                )
                ctx_count_Holder[0] += int(res["edges_inserted"])
                if res["is_new_full"]:
                    newly_collected += 1

                compute_and_store_feature_snapshot(
                    db=db,
                    parsed_tx=parsed,
                    observation_mode="confirmed_block",
                    prediction_cutoff_unix=float(block_ts),
                    prediction_cutoff_block_height=block_height,
                )

            db.save_checkpoint(
                collector_name="phase3b_multiday_historical",
                cursor={"block_height": block_height, "block_hash": bhash, "next_start_index": expected_end},
                target_goal=60_000,
                target_collected=db.count_target_transactions(confirmed_only=True),
                context_collected=db.count_context_nodes(),
                requests_made=client.requests_made,
                errors_count=0,
                status="IN_PROGRESS",
                resume_command="python bitcoin_anomaly/phase3b_expand_dataset.py",
                commit=True,
            )
        except Exception:
            db.rollback()
            raise

    return {
        "block_height": block_height,
        "block_hash": bhash,
        "tx_count": tx_count,
        "newly_collected": newly_collected,
        "status": "COMPLETED",
    }


def main() -> None:
    t0 = time.monotonic()
    DATASETS_DIR.mkdir(parents=True, exist_ok=True)
    V3_EXPORT_DIR.mkdir(parents=True, exist_ok=True)

    # Save pre-registered sampling plan before collecting
    plan_doc = {
        "dataset_version": V3_DATASET_VERSION,
        "preregistered_rule": "7 multi-day windows spaced strictly by 288 blocks (~48h) from Pilot block 978723; consecutive whole blocks within W1..W6 + existing Pilot W7; zero value/fee/anomaly filtering.",
        "windows": PREREGISTERED_WINDOWS,
        "phase2_original_preserved": True,
        "phase2_original_db": str(PHASE2_DB),
        "v3_extended_db": str(V3_DB_PATH),
    }
    SAMPLING_PLAN_PATH.write_text(json.dumps(plan_doc, indent=2, ensure_ascii=False), encoding="utf-8")

    # Initialize v3 SQLite DB by copying Phase 2 DB once (preserving Phase 2 DB untouched!)
    if not V3_DB_PATH.is_file():
        print(f"[Phase 3B] Initializing {V3_DB_PATH} from Phase 2 pilot DB (Phase 2 DB untouched)...")
        shutil.copy2(str(PHASE2_DB), str(V3_DB_PATH))

    blocks_to_collect = [
        h
        for w in PREREGISTERED_WINDOWS
        if w["window_id"] != "W7"
        for h in w["blocks"]
    ]

    block_results: List[Dict[str, Any]] = []
    stop_reason = "COMPLETED_ALL_WINDOWS"

    with BitcoinDatabase(V3_DB_PATH) as db:
        client = CollectorHTTPClient(
            timeout_seconds=15.0,
            max_retries=3,
            backoff_base_seconds=1.2,
            min_request_interval_seconds=0.18,
            max_requests=3500,
            error_logger=lambda ep, et, st, msg: db.log_error(
                "phase3b_multiday_historical", ep, et, st, msg, commit=False
            ),
        )
        try:
            for idx, height in enumerate(blocks_to_collect, start=1):
                b_t0 = time.monotonic()
                res = collect_whole_block_resumable(db, client, block_height=height, max_context_nodes=250_000)
                dt = round(time.monotonic() - b_t0, 2)
                tot_target = db.count_target_transactions(confirmed_only=True)
                print(
                    f"[{idx:02d}/{len(blocks_to_collect):02d}] Block #{height} ({res['tx_count']} txs, +{res['newly_collected']} new) "
                    f"-> {res['status']} in {dt}s | Total confirmed target={tot_target:,} | HTTP reqs={client.requests_made}"
                )
                block_results.append(res)
        except Exception as exc:
            stop_reason = f"PAUSED_ON_ERROR: {exc.__class__.__name__}: {exc}"
            print(f"[Phase 3B] Stopped safely ({stop_reason}). Resume with: python bitcoin_anomaly/phase3b_expand_dataset.py")
        finally:
            final_target = db.count_target_transactions(confirmed_only=True)
            db.save_checkpoint(
                collector_name="phase3b_multiday_historical",
                cursor={"completed_blocks": [r["block_height"] for r in block_results]},
                target_goal=60_000,
                target_collected=final_target,
                context_collected=db.count_context_nodes(),
                requests_made=client.requests_made,
                errors_count=0 if stop_reason == "COMPLETED_ALL_WINDOWS" else 1,
                status="COMPLETED" if stop_reason == "COMPLETED_ALL_WINDOWS" else stop_reason,
                resume_command="python bitcoin_anomaly/phase3b_expand_dataset.py",
                commit=True,
            )
            client.close()

    # Export v3_multiday Parquet dataset with distinct dataset_version in manifest
    with BitcoinDatabase(V3_DB_PATH, readonly=True) as ro_db:
        exp_res = export_processed_dataset(
            db=ro_db,
            out_dir=V3_EXPORT_DIR,
            observation_mode="confirmed_block",
        )

    # Stamp v3 dataset_version & multi-day window metadata into v3 dataset_manifest.json
    man_path = V3_EXPORT_DIR / "dataset_manifest.json"
    man = json.loads(man_path.read_text(encoding="utf-8"))
    man["dataset_version"] = V3_DATASET_VERSION
    man["parent_pilot_dataset_version"] = "bitcoin-mainnet-utxo-gad-v2.0"
    man["sampling_plan"] = PREREGISTERED_WINDOWS
    man["expansion_summary"] = {
        "stop_reason": stop_reason,
        "elapsed_seconds": round(time.monotonic() - t0, 2),
        "blocks_processed": block_results,
    }
    man_path.write_text(json.dumps(man, indent=2, ensure_ascii=False), encoding="utf-8")

    print(
        f"[Phase 3B] Exported {V3_DATASET_VERSION} to {V3_EXPORT_DIR}: "
        f"target={exp_res['counts']['target_transactions']:,}, "
        f"context={exp_res['counts']['context_nodes']:,}, "
        f"edges={exp_res['counts']['edge_count']:,} in {round(time.monotonic() - t0, 2)}s!"
    )


if __name__ == "__main__":
    main()
