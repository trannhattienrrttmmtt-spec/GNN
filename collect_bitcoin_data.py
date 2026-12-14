"""CLI Entrypoint (`collect_bitcoin_data.py`) for Real Bitcoin Mainnet Data Collection.

Supported verified commands (Section B12):
  python collect_bitcoin_data.py historical --target 10000 --resume
  python collect_bitcoin_data.py live --resume
  python collect_bitcoin_data.py status
  python collect_bitcoin_data.py export
  python collect_bitcoin_data.py verify
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
from typing import Any, Dict

import pandas as pd

from bitcoin_data.config import (
    CollectorHTTPClient,
    CollectorLimits,
    DEFAULT_DB_PATH,
    DEFAULT_MAX_CONTEXT_NODES,
    DEFAULT_MIN_CONFIRMATIONS,
    DEFAULT_POLL_INTERVAL_SECONDS,
    DEFAULT_PROCESSED_DIR,
    DEFAULT_RATE_INTERVAL_SECONDS,
    DEFAULT_TIMEOUT_SECONDS,
)
from bitcoin_data.database import BitcoinDatabase
from bitcoin_data.dataset_exporter import export_processed_dataset
from bitcoin_data.graph_dataset_builder import (
    build_cutoff_utxo_graph,
    verify_zero_future_leakage,
)
from bitcoin_data.historical_collector import HistoricalBlockCollector
from bitcoin_data.live_collector import LiveMempoolCollector


def _make_client(db: BitcoinDatabase, collector_name: str, args: argparse.Namespace) -> CollectorHTTPClient:
    def _err_logger(endpoint: str, err_type: str, status: int | None, msg: str) -> None:
        db.log_error(
            collector_name=collector_name,
            endpoint_or_txid=endpoint,
            error_type=err_type,
            http_status=status,
            error_message=msg,
            commit=False,
        )

    return CollectorHTTPClient(
        timeout_seconds=float(getattr(args, "timeout", DEFAULT_TIMEOUT_SECONDS)),
        min_request_interval_seconds=float(getattr(args, "rate_interval", DEFAULT_RATE_INTERVAL_SECONDS)),
        max_requests=getattr(args, "max_requests", None),
        error_logger=_err_logger,
    )


def cmd_historical(args: argparse.Namespace) -> int:
    limits = CollectorLimits(
        max_requests=args.max_requests,
        max_runtime_seconds=args.max_runtime,
        max_context_nodes=args.max_context_nodes,
        min_request_interval_seconds=args.rate_interval,
        timeout_seconds=args.timeout,
        min_confirmations=args.min_confirmations,
    )
    with BitcoinDatabase(Path(args.db)) as db:
        client = _make_client(db, HistoricalBlockCollector.COLLECTOR_NAME, args)
        try:
            collector = HistoricalBlockCollector(db=db, client=client, limits=limits)
            result = collector.collect(
                target_transactions=args.target,
                resume=bool(args.resume),
                start_height=args.start_height,
                complete_final_block=bool(args.complete_final_block),
            )
        finally:
            client.close()

    print(json.dumps(result, indent=2, ensure_ascii=False))
    if result["target_collected"] < result["target_goal"]:
        print(f"\n[RESUME COMMAND]: {result['resume_command']}")
    return 0


def cmd_live(args: argparse.Namespace) -> int:
    limits = CollectorLimits(
        max_requests=args.max_requests,
        max_runtime_seconds=args.max_runtime,
        max_context_nodes=args.max_context_nodes,
        min_request_interval_seconds=args.rate_interval,
        timeout_seconds=args.timeout,
        poll_interval_seconds=args.poll_interval,
    )
    with BitcoinDatabase(Path(args.db)) as db:
        client = _make_client(db, LiveMempoolCollector.COLLECTOR_NAME, args)
        try:
            collector = LiveMempoolCollector(db=db, client=client, limits=limits)
            result = collector.collect(
                max_new_transactions=args.max_txs,
                resume=bool(args.resume),
                track_confirmations=not bool(args.no_confirmation_check),
            )
        finally:
            client.close()

    print(json.dumps(result, indent=2, ensure_ascii=False))
    print(f"\n[RESUME COMMAND]: {result['resume_command']}")
    return 0


def cmd_status(args: argparse.Namespace) -> int:
    db_path = Path(args.db)
    if not db_path.is_file():
        print(json.dumps({"exists": False, "db_path": str(db_path)}, indent=2, ensure_ascii=False))
        return 0
    with BitcoinDatabase(db_path, readonly=True) as db:
        summary = db.get_database_summary()
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


def cmd_export(args: argparse.Namespace) -> int:
    db_path = Path(args.db)
    if not db_path.is_file():
        print(f"ERROR: Database does not exist yet: {db_path}", file=sys.stderr)
        return 1
    with BitcoinDatabase(db_path, readonly=True) as db:
        res = export_processed_dataset(
            db=db,
            out_dir=Path(args.out_dir),
            observation_mode=args.mode,
            max_block_height=args.max_block_height,
        )
    print(json.dumps(res, indent=2, ensure_ascii=False))
    return 0


def cmd_verify(args: argparse.Namespace) -> int:
    db_path = Path(args.db)
    if not db_path.is_file():
        print(f"ERROR: Missing SQLite database: {db_path}", file=sys.stderr)
        return 1

    with BitcoinDatabase(db_path, readonly=True) as db:
        tables = db.list_tables()
        missing_tables = [t for t in BitcoinDatabase.REQUIRED_TABLES if t not in tables]
        fk_violations = db.conn.execute("PRAGMA foreign_key_check;").fetchall()
        dup_txids = int(
            db.conn.execute(
                "SELECT COUNT(*) - COUNT(DISTINCT txid) AS d FROM transactions"
            ).fetchone()["d"]
        )
        leakage = verify_zero_future_leakage(db)
        _, _, _, g_stats = build_cutoff_utxo_graph(db, observation_mode="confirmed_block")
        summary = db.get_database_summary()

    proc_dir = Path(args.processed_dir)
    manifest_ok = None
    if (proc_dir / "dataset_manifest.json").is_file():
        man = json.loads((proc_dir / "dataset_manifest.json").read_text(encoding="utf-8"))
        manifest_ok = True
        for fname, info in man.get("file_hashes", {}).items():
            fpath = proc_dir / fname
            if not fpath.is_file():
                manifest_ok = False
                break
            digest = hashlib.sha256(fpath.read_bytes()).hexdigest()
            if digest != info["sha256"]:
                manifest_ok = False
                break
        # Verify Parquet files are readable
        for pq_name in ("transactions.parquet", "features.parquet", "edges.parquet", "node_mapping.parquet"):
            if (proc_dir / pq_name).is_file():
                _ = pd.read_parquet(proc_dir / pq_name, engine="pyarrow")

    all_valid = (
        len(missing_tables) == 0
        and len(fk_violations) == 0
        and dup_txids == 0
        and leakage["all_temporal_leakage_checks_pass"]
        and (manifest_ok in (None, True))
    )

    report: Dict[str, Any] = {
        "overall_valid": all_valid,
        "missing_tables": missing_tables,
        "foreign_key_violations": len(fk_violations),
        "duplicate_txids": dup_txids,
        "temporal_leakage_audit": leakage,
        "confirmed_graph_stats": g_stats,
        "processed_export_verified": manifest_ok,
        "database_summary": summary,
    }
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0 if all_valid else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="collect_bitcoin_data.py",
        description="Real Bitcoin Mainnet Data Collector & Leak-Free UTXO Graph Dataset Exporter",
    )
    sub = parser.add_subparsers(dest="subcommand", required=True)

    # historical
    p_hist = sub.add_parser("historical", help="Collect confirmed Bitcoin transactions via block pagination")
    p_hist.add_argument("--target", type=int, default=10_000, help="Target number of confirmed transactions")
    p_hist.add_argument("--resume", action="store_true", help="Resume safely from SQLite checkpoint with reorg check")
    p_hist.add_argument("--start-height", type=int, default=None, help="Optional explicit starting block height")
    p_hist.add_argument("--min-confirmations", type=int, default=DEFAULT_MIN_CONFIRMATIONS, help="Minimum block confirmations")
    p_hist.add_argument("--complete-final-block", action="store_true", help="Finish remaining pages of final block as context_only")
    p_hist.add_argument("--max-requests", type=int, default=2500, help="Maximum HTTP requests in this run")
    p_hist.add_argument("--max-runtime", type=float, default=900.0, help="Maximum runtime in seconds")
    p_hist.add_argument("--max-context-nodes", type=int, default=DEFAULT_MAX_CONTEXT_NODES, help="Maximum context_only nodes")
    p_hist.add_argument("--rate-interval", type=float, default=DEFAULT_RATE_INTERVAL_SECONDS, help="Min interval between HTTP requests (s)")
    p_hist.add_argument("--timeout", type=float, default=DEFAULT_TIMEOUT_SECONDS, help="HTTP timeout in seconds")
    p_hist.add_argument("--db", type=str, default=str(DEFAULT_DB_PATH), help="Path to SQLite database")
    p_hist.set_defaults(func=cmd_historical)

    # live
    p_live = sub.add_parser("live", help="Collect newly observed mempool transactions via bounded REST polling")
    p_live.add_argument("--resume", action="store_true", help="Resume from live checkpoint and log collection gaps")
    p_live.add_argument("--max-txs", type=int, default=50, help="Maximum new mempool transactions to collect")
    p_live.add_argument("--max-requests", type=int, default=300, help="Maximum HTTP requests in this run")
    p_live.add_argument("--max-runtime", type=float, default=120.0, help="Maximum runtime in seconds")
    p_live.add_argument("--poll-interval", type=float, default=DEFAULT_POLL_INTERVAL_SECONDS, help="Mempool polling interval in seconds")
    p_live.add_argument("--max-context-nodes", type=int, default=DEFAULT_MAX_CONTEXT_NODES, help="Maximum context_only nodes")
    p_live.add_argument("--rate-interval", type=float, default=DEFAULT_RATE_INTERVAL_SECONDS, help="Min interval between HTTP requests (s)")
    p_live.add_argument("--timeout", type=float, default=DEFAULT_TIMEOUT_SECONDS, help="HTTP timeout in seconds")
    p_live.add_argument("--no-confirmation-check", action="store_true", help="Skip end-of-run confirmation transition check")
    p_live.add_argument("--db", type=str, default=str(DEFAULT_DB_PATH), help="Path to SQLite database")
    p_live.set_defaults(func=cmd_live)

    # status
    p_stat = sub.add_parser("status", help="Display SQLite collection progress, graph stats, and checkpoints")
    p_stat.add_argument("--db", type=str, default=str(DEFAULT_DB_PATH), help="Path to SQLite database")
    p_stat.set_defaults(func=cmd_status)

    # export
    p_exp = sub.add_parser("export", help="Export leak-free Parquet dataset, schema, manifest, and quality report")
    p_exp.add_argument("--db", type=str, default=str(DEFAULT_DB_PATH), help="Path to SQLite database")
    p_exp.add_argument("--out-dir", type=str, default=str(DEFAULT_PROCESSED_DIR), help="Output processed directory")
    p_exp.add_argument(
        "--mode",
        type=str,
        choices=["confirmed_block", "mempool_first_seen"],
        default="confirmed_block",
        help="Observation mode to export",
    )
    p_exp.add_argument("--max-block-height", type=int, default=None, help="Optional block cutoff height")
    p_exp.set_defaults(func=cmd_export)

    # verify
    p_ver = sub.add_parser("verify", help="Verify SQLite integrity, foreign keys, temporal anti-leakage, and Parquet hashes")
    p_ver.add_argument("--db", type=str, default=str(DEFAULT_DB_PATH), help="Path to SQLite database")
    p_ver.add_argument("--processed-dir", type=str, default=str(DEFAULT_PROCESSED_DIR), help="Processed export directory")
    p_ver.set_defaults(func=cmd_verify)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
