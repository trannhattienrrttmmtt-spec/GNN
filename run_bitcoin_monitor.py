# -*- coding: utf-8 -*-
"""Section 24 — Independent CLI for Continuous Real-Bitcoin Anomaly Monitoring (`run_bitcoin_monitor.py`).

Commands:
  python run_bitcoin_monitor.py start [--poll-interval 12] [--confirmation-depth 1] [--smoke-test]
  python run_bitcoin_monitor.py status
  python run_bitcoin_monitor.py pause
  python run_bitcoin_monitor.py resume
  python run_bitcoin_monitor.py stop
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bitcoin_data.config import DEFAULT_DB_PATH
from bitcoin_monitor.service import (
    BitcoinMonitoringService,
    MonitorConfig,
    pause_monitoring,
    resume_monitoring,
    start_monitoring_subprocess,
    stop_monitoring,
)
from bitcoin_monitor.service_state import get_service_status


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Continuous Real-Bitcoin Anomaly Monitoring Service CLI")
    sub = p.add_subparsers(dest="command", required=True)

    def _add_common(sp):
        sp.add_argument("--db", type=Path, default=DEFAULT_DB_PATH, help="SQLite monitoring DB path")

    p_start = sub.add_parser("start", help="Start background monitoring daemon (or bounded --smoke-test)")
    _add_common(p_start)
    p_start.add_argument("--poll-interval", type=float, default=12.0)
    p_start.add_argument("--confirmation-depth", type=int, default=1)
    p_start.add_argument("--max-queue-size", type=int, default=5000)
    p_start.add_argument("--smoke-test", action="store_true", help="Run bounded foreground smoke test")
    p_start.add_argument("--max-cycles", type=int, default=None)
    p_start.add_argument("--max-block-pages", type=int, default=2)
    p_start.add_argument("--max-mempool-txs", type=int, default=8)

    p_worker = sub.add_parser("_worker", help="Internal foreground worker entrypoint")
    _add_common(p_worker)
    p_worker.add_argument("--session-id", type=str, default=None)
    p_worker.add_argument("--poll-interval", type=float, default=12.0)
    p_worker.add_argument("--confirmation-depth", type=int, default=1)
    p_worker.add_argument("--max-queue-size", type=int, default=5000)
    p_worker.add_argument("--max-cycles", type=int, default=None)
    p_worker.add_argument("--max-block-pages", type=int, default=2)
    p_worker.add_argument("--max-mempool-txs", type=int, default=8)

    for cmd_name in ("status", "pause", "resume", "stop"):
        sp = sub.add_parser(cmd_name, help=f"{cmd_name.capitalize()} monitoring service")
        _add_common(sp)

    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "start":
        if args.smoke_test:
            cfg = MonitorConfig(
                poll_interval_seconds=min(float(args.poll_interval), 3.0),
                confirmation_depth=int(args.confirmation_depth),
                max_queue_size=int(args.max_queue_size),
                max_cycles=int(args.max_cycles) if args.max_cycles is not None else 1,
                max_block_pages_per_cycle=int(args.max_block_pages),
                max_mempool_txs_per_cycle=int(args.max_mempool_txs),
            )
            svc = BitcoinMonitoringService(db_path=args.db, config=cfg)
            res = svc.run_forever()
            print(json.dumps(res, indent=2, ensure_ascii=False))
            return 0
        res = start_monitoring_subprocess(
            db_path=args.db,
            poll_interval=args.poll_interval,
            confirmation_depth=args.confirmation_depth,
            max_queue_size=args.max_queue_size,
            max_cycles=args.max_cycles,
        )
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return 0

    if args.command == "_worker":
        cfg = MonitorConfig(
            poll_interval_seconds=float(args.poll_interval),
            confirmation_depth=int(args.confirmation_depth),
            max_queue_size=int(args.max_queue_size),
            max_cycles=args.max_cycles,
            max_block_pages_per_cycle=int(args.max_block_pages),
            max_mempool_txs_per_cycle=int(args.max_mempool_txs),
        )
        svc = BitcoinMonitoringService(db_path=args.db, config=cfg, session_id=args.session_id)
        svc.run_forever()
        return 0

    if args.command == "status":
        print(json.dumps(get_service_status(args.db), indent=2, ensure_ascii=False))
        return 0
    if args.command == "pause":
        print(json.dumps(pause_monitoring(args.db), indent=2, ensure_ascii=False))
        return 0
    if args.command == "resume":
        print(json.dumps(resume_monitoring(args.db), indent=2, ensure_ascii=False))
        return 0
    if args.command == "stop":
        print(json.dumps(stop_monitoring(args.db), indent=2, ensure_ascii=False))
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
