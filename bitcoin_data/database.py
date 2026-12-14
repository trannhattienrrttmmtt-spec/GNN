"""SQLite Persistence Layer (`bitcoin_transactions.sqlite3`) for Real Bitcoin Mainnet Data.

Implements all 9 required tables (Section B6):
- blocks
- transactions
- transaction_inputs
- transaction_outputs
- utxo_edges
- feature_snapshots
- transaction_status_history
- collector_checkpoints
- collection_errors

Design Guarantees:
- Parameterized SQL (`?`) everywhere (zero string interpolation of values).
- Strictly unique `txid` primary key in `transactions`.
- All monetary values stored as integer satoshis (`INTEGER`).
- Privacy-preserving: does NOT store personal info or raw wallet address strings.
- Explicitly distinguishes `confirmed` vs `unconfirmed`, `target` vs `context_only`,
  `full` vs `stub_reference`, and `has_missing_data` (never assigns fake Normal/Illicit labels).
"""
from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

from bitcoin_api_client import validate_txid
from bitcoin_data.config import DEFAULT_DB_PATH, validate_block_hash


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS blocks (
    block_hash TEXT PRIMARY KEY,
    block_height INTEGER NOT NULL,
    prev_block_hash TEXT,
    merkle_root TEXT,
    timestamp_unix INTEGER NOT NULL,
    mediantime_unix INTEGER,
    tx_count INTEGER NOT NULL,
    size_bytes INTEGER,
    weight_wu INTEGER,
    version INTEGER,
    bits INTEGER,
    nonce INTEGER,
    in_best_chain INTEGER NOT NULL DEFAULT 1,
    reorg_detected INTEGER NOT NULL DEFAULT 0,
    provider_used TEXT,
    collected_at_utc TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_blocks_height ON blocks(block_height);
CREATE INDEX IF NOT EXISTS idx_blocks_best_chain ON blocks(in_best_chain, block_height);

CREATE TABLE IF NOT EXISTS transactions (
    txid TEXT PRIMARY KEY,
    cohort_role TEXT NOT NULL CHECK (cohort_role IN ('target', 'context_only')),
    record_completeness TEXT NOT NULL CHECK (record_completeness IN ('full', 'stub_reference')),
    is_confirmed INTEGER CHECK (is_confirmed IN (0, 1) OR is_confirmed IS NULL),
    confirmation_state TEXT NOT NULL CHECK (
        confirmation_state IN ('confirmed', 'unconfirmed', 'reorg_orphaned', 'unknown_stub')
    ),
    block_hash TEXT,
    block_height INTEGER,
    block_time_unix INTEGER,
    tx_index_in_block INTEGER,
    first_observed_mempool_unix REAL,
    first_observed_utc TEXT,
    version INTEGER,
    locktime INTEGER,
    size_bytes INTEGER,
    weight_wu INTEGER,
    vsize_vb INTEGER,
    input_count INTEGER,
    output_count INTEGER,
    total_input_sats INTEGER,
    total_output_sats INTEGER,
    fee_sats INTEGER,
    is_coinbase INTEGER CHECK (is_coinbase IN (0, 1) OR is_coinbase IS NULL),
    has_segwit INTEGER CHECK (has_segwit IN (0, 1) OR has_segwit IS NULL),
    all_prevouts_available INTEGER CHECK (all_prevouts_available IN (0, 1) OR all_prevouts_available IS NULL),
    has_missing_data INTEGER NOT NULL DEFAULT 0 CHECK (has_missing_data IN (0, 1)),
    missing_data_reasons TEXT,
    source_mode TEXT NOT NULL CHECK (source_mode IN ('historical_block', 'live_mempool', 'context_ancestor')),
    provider_used TEXT,
    ingested_at_utc TEXT NOT NULL,
    updated_at_utc TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_tx_cohort ON transactions(cohort_role, record_completeness);
CREATE INDEX IF NOT EXISTS idx_tx_confirmed ON transactions(is_confirmed, confirmation_state);
CREATE INDEX IF NOT EXISTS idx_tx_block_height ON transactions(block_height);
CREATE INDEX IF NOT EXISTS idx_tx_missing ON transactions(has_missing_data);
CREATE INDEX IF NOT EXISTS idx_tx_first_observed ON transactions(first_observed_mempool_unix);

CREATE TABLE IF NOT EXISTS transaction_inputs (
    txid TEXT NOT NULL,
    input_index INTEGER NOT NULL,
    is_coinbase INTEGER NOT NULL CHECK (is_coinbase IN (0, 1)),
    prev_txid TEXT,
    prev_vout_index INTEGER,
    prevout_available INTEGER NOT NULL CHECK (prevout_available IN (0, 1)),
    value_sats INTEGER,
    script_type TEXT,
    has_witness INTEGER NOT NULL CHECK (has_witness IN (0, 1)),
    sequence INTEGER,
    PRIMARY KEY (txid, input_index),
    FOREIGN KEY (txid) REFERENCES transactions(txid) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_txin_prev ON transaction_inputs(prev_txid, prev_vout_index);

CREATE TABLE IF NOT EXISTS transaction_outputs (
    txid TEXT NOT NULL,
    output_index INTEGER NOT NULL,
    value_sats INTEGER,
    script_type TEXT,
    is_op_return INTEGER NOT NULL CHECK (is_op_return IN (0, 1)),
    PRIMARY KEY (txid, output_index),
    FOREIGN KEY (txid) REFERENCES transactions(txid) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS utxo_edges (
    source_txid TEXT NOT NULL,
    source_vout_index INTEGER NOT NULL,
    target_txid TEXT NOT NULL,
    target_vin_index INTEGER NOT NULL,
    value_sats INTEGER,
    target_is_confirmed INTEGER NOT NULL CHECK (target_is_confirmed IN (0, 1)),
    target_block_height INTEGER,
    target_block_time_unix INTEGER,
    target_first_observed_unix REAL,
    evidence_type TEXT NOT NULL,
    created_at_utc TEXT NOT NULL,
    PRIMARY KEY (source_txid, source_vout_index, target_txid, target_vin_index),
    FOREIGN KEY (source_txid) REFERENCES transactions(txid) ON DELETE CASCADE,
    FOREIGN KEY (target_txid) REFERENCES transactions(txid) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_edges_source ON utxo_edges(source_txid);
CREATE INDEX IF NOT EXISTS idx_edges_target ON utxo_edges(target_txid);
CREATE INDEX IF NOT EXISTS idx_edges_cutoff_block ON utxo_edges(target_is_confirmed, target_block_height);
CREATE INDEX IF NOT EXISTS idx_edges_cutoff_mempool ON utxo_edges(target_first_observed_unix);

CREATE TABLE IF NOT EXISTS feature_snapshots (
    txid TEXT NOT NULL,
    observation_mode TEXT NOT NULL CHECK (observation_mode IN ('confirmed_block', 'mempool_first_seen')),
    prediction_cutoff_unix REAL NOT NULL,
    prediction_cutoff_block_height INTEGER,
    schema_version TEXT NOT NULL,
    is_coinbase INTEGER NOT NULL CHECK (is_coinbase IN (0, 1)),
    has_missing_features INTEGER NOT NULL CHECK (has_missing_features IN (0, 1)),
    missing_feature_count INTEGER NOT NULL,
    features_json TEXT NOT NULL,
    missing_fields_json TEXT NOT NULL,
    created_at_utc TEXT NOT NULL,
    PRIMARY KEY (txid, observation_mode),
    FOREIGN KEY (txid) REFERENCES transactions(txid) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_fs_mode_cutoff ON feature_snapshots(observation_mode, prediction_cutoff_unix);

CREATE TABLE IF NOT EXISTS transaction_status_history (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    txid TEXT NOT NULL,
    old_status TEXT,
    new_status TEXT NOT NULL,
    block_hash TEXT,
    block_height INTEGER,
    block_time_unix INTEGER,
    observed_at_utc TEXT NOT NULL,
    provider_used TEXT,
    note TEXT
);

CREATE INDEX IF NOT EXISTS idx_status_hist_txid ON transaction_status_history(txid, id);

CREATE TABLE IF NOT EXISTS collector_checkpoints (
    collector_name TEXT PRIMARY KEY,
    cursor_json TEXT NOT NULL,
    target_goal INTEGER,
    target_collected INTEGER NOT NULL DEFAULT 0,
    context_collected INTEGER NOT NULL DEFAULT 0,
    requests_made INTEGER NOT NULL DEFAULT 0,
    errors_count INTEGER NOT NULL DEFAULT 0,
    status TEXT NOT NULL,
    started_at_utc TEXT,
    updated_at_utc TEXT NOT NULL,
    resume_command TEXT
);

CREATE TABLE IF NOT EXISTS collection_errors (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    collector_name TEXT NOT NULL,
    endpoint_or_txid TEXT,
    error_type TEXT NOT NULL,
    http_status INTEGER,
    error_message TEXT NOT NULL,
    occurred_at_utc TEXT NOT NULL,
    resolved INTEGER NOT NULL DEFAULT 0
);

CREATE INDEX IF NOT EXISTS idx_errors_collector ON collection_errors(collector_name, occurred_at_utc);
"""


def _strict_optional_int(val: Any) -> Optional[int]:
    if val is None:
        return None
    if isinstance(val, bool) or not isinstance(val, int):
        raise ValueError(f"Giá trị số nguyên (satoshis/index) không hợp lệ: {val!r}")
    return int(val)


class BitcoinDatabase:
    """Thread-safe / Windows-safe SQLite manager for collected Bitcoin Mainnet data."""

    REQUIRED_TABLES: Tuple[str, ...] = (
        "blocks",
        "transactions",
        "transaction_inputs",
        "transaction_outputs",
        "utxo_edges",
        "feature_snapshots",
        "transaction_status_history",
        "collector_checkpoints",
        "collection_errors",
    )

    def __init__(self, db_path: Path = DEFAULT_DB_PATH, readonly: bool = False) -> None:
        self.db_path = Path(db_path)
        self.readonly = bool(readonly)
        if self.readonly:
            if not self.db_path.is_file():
                raise FileNotFoundError(f"Chưa tồn tại cơ sở dữ liệu SQLite: {self.db_path}")
            uri = f"file:{self.db_path.as_posix()}?mode=ro"
            self.conn = sqlite3.connect(uri, uri=True, timeout=15.0)
        else:
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
            self.conn = sqlite3.connect(str(self.db_path), timeout=20.0)
            self.conn.execute("PRAGMA journal_mode = WAL;")
            self.conn.execute("PRAGMA synchronous = NORMAL;")
            self.conn.execute("PRAGMA foreign_keys = ON;")
            self.initialize_schema()
        self.conn.row_factory = sqlite3.Row

    def __enter__(self) -> "BitcoinDatabase":
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        if exc_type is not None and not self.readonly:
            try:
                self.conn.rollback()
            except Exception:
                pass
        self.close()

    def close(self) -> None:
        if getattr(self, "conn", None) is not None:
            try:
                self.conn.close()
            except Exception:
                pass

    def initialize_schema(self) -> None:
        self.conn.executescript(SCHEMA_SQL)
        self.conn.commit()

    def commit(self) -> None:
        self.conn.commit()

    def rollback(self) -> None:
        self.conn.rollback()

    def list_tables(self) -> Set[str]:
        rows = self.conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"
        ).fetchall()
        return {str(r["name"]) for r in rows}

    # ------------------------------------------------------------------
    # Blocks & Chain Reorganization Handling
    # ------------------------------------------------------------------
    def upsert_block(self, block_meta: Dict[str, Any], provider_used: Optional[str] = None, commit: bool = False) -> None:
        bhash = validate_block_hash(block_meta["id"])
        prev_raw = block_meta.get("previousblockhash")
        prev_hash = validate_block_hash(prev_raw) if isinstance(prev_raw, str) and prev_raw else None
        now_utc = utc_now_iso()

        self.conn.execute(
            """
            INSERT INTO blocks (
                block_hash, block_height, prev_block_hash, merkle_root,
                timestamp_unix, mediantime_unix, tx_count, size_bytes, weight_wu,
                version, bits, nonce, in_best_chain, reorg_detected,
                provider_used, collected_at_utc
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1, 0, ?, ?)
            ON CONFLICT(block_hash) DO UPDATE SET
                in_best_chain = 1,
                tx_count = excluded.tx_count,
                provider_used = COALESCE(excluded.provider_used, blocks.provider_used)
            """,
            (
                bhash,
                int(block_meta["height"]),
                prev_hash,
                block_meta.get("merkle_root"),
                int(block_meta["timestamp"]),
                _strict_optional_int(block_meta.get("mediantime")),
                int(block_meta["tx_count"]),
                _strict_optional_int(block_meta.get("size")),
                _strict_optional_int(block_meta.get("weight")),
                _strict_optional_int(block_meta.get("version")),
                _strict_optional_int(block_meta.get("bits")),
                _strict_optional_int(block_meta.get("nonce")),
                provider_used,
                now_utc,
            ),
        )
        if commit:
            self.conn.commit()

    def get_best_chain_blocks(self) -> List[Dict[str, Any]]:
        rows = self.conn.execute(
            "SELECT * FROM blocks WHERE in_best_chain = 1 ORDER BY block_height ASC"
        ).fetchall()
        return [dict(r) for r in rows]

    def mark_block_reorganized(
        self,
        orphaned_block_hash: str,
        replacement_block_hash: Optional[str],
        provider_used: Optional[str] = None,
    ) -> int:
        """Mark a reorganized block and transition its transactions without deleting history."""
        clean_orphan = validate_block_hash(orphaned_block_hash)
        now_utc = utc_now_iso()

        self.conn.execute(
            "UPDATE blocks SET in_best_chain = 0, reorg_detected = 1 WHERE block_hash = ?",
            (clean_orphan,),
        )
        affected_rows = self.conn.execute(
            "SELECT txid, confirmation_state, block_height FROM transactions WHERE block_hash = ?",
            (clean_orphan,),
        ).fetchall()

        note = (
            f"Chain reorganization detected: block {clean_orphan[:12]}... replaced by {replacement_block_hash[:12]}..."
            if replacement_block_hash
            else f"Chain reorganization detected: block {clean_orphan[:12]}... no longer in best chain"
        )
        for r in affected_rows:
            txid = str(r["txid"])
            old_st = str(r["confirmation_state"])
            self.conn.execute(
                """
                UPDATE transactions
                SET is_confirmed = 0,
                    confirmation_state = 'reorg_orphaned',
                    updated_at_utc = ?
                WHERE txid = ?
                """,
                (now_utc, txid),
            )
            self.conn.execute(
                "UPDATE utxo_edges SET target_is_confirmed = 0, target_block_height = NULL WHERE target_txid = ?",
                (txid,),
            )
            self.conn.execute(
                """
                INSERT INTO transaction_status_history (
                    txid, old_status, new_status, block_hash, block_height,
                    block_time_unix, observed_at_utc, provider_used, note
                ) VALUES (?, ?, 'reorg_orphaned', ?, ?, NULL, ?, ?, ?)
                """,
                (txid, old_st, clean_orphan, r["block_height"], now_utc, provider_used, note),
            )

        self.log_error(
            collector_name="reorg_detector",
            endpoint_or_txid=clean_orphan,
            error_type="CHAIN_REORG_DETECTED",
            http_status=None,
            error_message=note,
            commit=True,
        )
        return len(affected_rows)

    # ------------------------------------------------------------------
    # Transactions, Inputs, Outputs, UTXO Edges & Context Stubs
    # ------------------------------------------------------------------
    def count_target_transactions(self, confirmed_only: bool = True) -> int:
        if confirmed_only:
            row = self.conn.execute(
                """
                SELECT COUNT(*) AS cnt FROM transactions
                WHERE cohort_role = 'target' AND record_completeness = 'full'
                  AND is_confirmed = 1 AND confirmation_state = 'confirmed'
                """
            ).fetchone()
        else:
            row = self.conn.execute(
                "SELECT COUNT(*) AS cnt FROM transactions WHERE cohort_role = 'target' AND record_completeness = 'full'"
            ).fetchone()
        return int(row["cnt"]) if row else 0

    def count_context_nodes(self) -> int:
        row = self.conn.execute(
            "SELECT COUNT(*) AS cnt FROM transactions WHERE cohort_role = 'context_only'"
        ).fetchone()
        return int(row["cnt"]) if row else 0

    def has_full_transaction(self, txid: str) -> bool:
        clean_id = validate_txid(txid)
        row = self.conn.execute(
            "SELECT record_completeness FROM transactions WHERE txid = ?",
            (clean_id,),
        ).fetchone()
        return bool(row is not None and str(row["record_completeness"]) == "full")

    def ensure_context_stub_node(self, txid: str, max_context_nodes: Optional[int] = None) -> bool:
        """Ensure an upstream UTXO ancestor exists as at least a `stub_reference` node within context budget.

        Returns True if the node already exists in `transactions` or was newly inserted within budget;
        returns False if inserting it would exceed `max_context_nodes`.
        """
        clean_id = validate_txid(txid)
        existing = self.conn.execute(
            "SELECT txid FROM transactions WHERE txid = ?",
            (clean_id,),
        ).fetchone()
        if existing is not None:
            return True

        if max_context_nodes is not None:
            current_ctx = self.count_context_nodes()
            if current_ctx >= int(max_context_nodes):
                return False

        now_utc = utc_now_iso()
        self.conn.execute(
            """
            INSERT INTO transactions (
                txid, cohort_role, record_completeness, is_confirmed, confirmation_state,
                has_missing_data, missing_data_reasons, source_mode, ingested_at_utc, updated_at_utc
            ) VALUES (?, 'context_only', 'stub_reference', NULL, 'unknown_stub', 1, 'unfetched_context_ancestor', 'context_ancestor', ?, ?)
            """,
            (clean_id, now_utc, now_utc),
        )
        return True

    def upsert_parsed_transaction(
        self,
        parsed_tx: Dict[str, Any],
        cohort_role: str,
        source_mode: str,
        provider_used: Optional[str] = None,
        tx_index_in_block: Optional[int] = None,
        first_observed_mempool_unix: Optional[float] = None,
        max_context_nodes: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Insert or upgrade a parsed Bitcoin transaction, its inputs, outputs, and proven UTXO edges.

        Guarantees:
        - `cohort_role='target'` is preserved if an existing `context_only` node is later collected as target.
        - `first_observed_mempool_unix` is NEVER fabricated for historical block transactions.
        - Monetary values are strictly validated as integer satoshis (`None` when unknown).
        - Missing prevouts or skipped context ancestors are recorded honestly in `missing_data_reasons`.
        """
        if cohort_role not in ("target", "context_only"):
            raise ValueError(f"Invalid cohort_role: {cohort_role}")
        if source_mode not in ("historical_block", "live_mempool", "context_ancestor"):
            raise ValueError(f"Invalid source_mode: {source_mode}")

        txid = validate_txid(parsed_tx["txid"])
        now_utc = utc_now_iso()

        is_conf_bool = bool(parsed_tx.get("is_confirmed", False))
        is_confirmed = 1 if is_conf_bool else 0
        conf_state = "confirmed" if is_conf_bool else "unconfirmed"

        block_hash = parsed_tx.get("block_hash")
        if block_hash is not None:
            block_hash = validate_block_hash(block_hash)
        block_height = _strict_optional_int(parsed_tx.get("block_height"))
        block_time = _strict_optional_int(parsed_tx.get("block_time"))

        first_obs_unix = float(first_observed_mempool_unix) if first_observed_mempool_unix is not None else None
        first_obs_utc = (
            datetime.fromtimestamp(first_obs_unix, tz=timezone.utc).isoformat()
            if first_obs_unix is not None
            else None
        )

        is_coinbase = 1 if bool(parsed_tx.get("is_coinbase", False)) else 0
        input_refs: List[Dict[str, Any]] = list(parsed_tx.get("input_references") or [])
        output_refs: List[Dict[str, Any]] = list(parsed_tx.get("output_references") or [])

        has_segwit = 0
        if any(bool(inp.get("has_witness")) for inp in input_refs):
            has_segwit = 1
        elif (
            isinstance(parsed_tx.get("transaction_size"), int)
            and isinstance(parsed_tx.get("transaction_weight"), int)
            and int(parsed_tx["transaction_weight"]) < int(parsed_tx["transaction_size"]) * 4
        ):
            has_segwit = 1

        all_prevouts = 1 if bool(parsed_tx.get("all_prevouts_available", False)) else 0
        missing_reasons: List[str] = []
        if not is_coinbase and not all_prevouts:
            missing_reasons.append("missing_prevout_value")
        if not is_coinbase and parsed_tx.get("fee_sats") is None:
            missing_reasons.append("missing_fee_sats")
        if parsed_tx.get("total_output_sats") is None:
            missing_reasons.append("missing_output_value")
        if parsed_tx.get("transaction_size") is None or parsed_tx.get("transaction_weight") is None:
            missing_reasons.append("missing_size_or_weight")

        # Check existing row for status transition & target role preservation
        prev_row = self.conn.execute(
            "SELECT cohort_role, record_completeness, confirmation_state, first_observed_mempool_unix, first_observed_utc "
            "FROM transactions WHERE txid = ?",
            (txid,),
        ).fetchone()

        effective_role = cohort_role
        if prev_row is not None and str(prev_row["cohort_role"]) == "target":
            effective_role = "target"

        if first_obs_unix is None and prev_row is not None and prev_row["first_observed_mempool_unix"] is not None:
            first_obs_unix = float(prev_row["first_observed_mempool_unix"])
            first_obs_utc = str(prev_row["first_observed_utc"])

        # Pre-check context ancestor creation so we know if any edge was truncated by context budget
        skipped_ancestors = 0
        ready_ancestors: Set[str] = set()
        for inp in input_refs:
            if bool(inp.get("is_coinbase")):
                continue
            prev_txid = inp.get("prev_txid")
            if isinstance(prev_txid, str) and prev_txid:
                if self.ensure_context_stub_node(prev_txid, max_context_nodes=max_context_nodes):
                    ready_ancestors.add(prev_txid)
                else:
                    skipped_ancestors += 1

        if skipped_ancestors > 0:
            missing_reasons.append(f"context_budget_skipped_{skipped_ancestors}_ancestors")

        has_missing = 1 if len(missing_reasons) > 0 else 0
        missing_str = ",".join(missing_reasons) if missing_reasons else None

        total_in = _strict_optional_int(parsed_tx.get("total_input_sats"))
        total_out = _strict_optional_int(parsed_tx.get("total_output_sats"))
        fee_sats = _strict_optional_int(parsed_tx.get("fee_sats"))

        self.conn.execute(
            """
            INSERT INTO transactions (
                txid, cohort_role, record_completeness, is_confirmed, confirmation_state,
                block_hash, block_height, block_time_unix, tx_index_in_block,
                first_observed_mempool_unix, first_observed_utc,
                version, locktime, size_bytes, weight_wu, vsize_vb,
                input_count, output_count, total_input_sats, total_output_sats, fee_sats,
                is_coinbase, has_segwit, all_prevouts_available,
                has_missing_data, missing_data_reasons, source_mode, provider_used,
                ingested_at_utc, updated_at_utc
            ) VALUES (
                ?, ?, 'full', ?, ?,
                ?, ?, ?, ?,
                ?, ?,
                ?, ?, ?, ?, ?,
                ?, ?, ?, ?, ?,
                ?, ?, ?,
                ?, ?, ?, ?,
                ?, ?
            )
            ON CONFLICT(txid) DO UPDATE SET
                cohort_role = CASE WHEN transactions.cohort_role = 'target' THEN 'target' ELSE excluded.cohort_role END,
                record_completeness = 'full',
                is_confirmed = excluded.is_confirmed,
                confirmation_state = excluded.confirmation_state,
                block_hash = COALESCE(excluded.block_hash, transactions.block_hash),
                block_height = COALESCE(excluded.block_height, transactions.block_height),
                block_time_unix = COALESCE(excluded.block_time_unix, transactions.block_time_unix),
                tx_index_in_block = COALESCE(excluded.tx_index_in_block, transactions.tx_index_in_block),
                first_observed_mempool_unix = COALESCE(transactions.first_observed_mempool_unix, excluded.first_observed_mempool_unix),
                first_observed_utc = COALESCE(transactions.first_observed_utc, excluded.first_observed_utc),
                version = excluded.version,
                locktime = excluded.locktime,
                size_bytes = excluded.size_bytes,
                weight_wu = excluded.weight_wu,
                vsize_vb = excluded.vsize_vb,
                input_count = excluded.input_count,
                output_count = excluded.output_count,
                total_input_sats = excluded.total_input_sats,
                total_output_sats = excluded.total_output_sats,
                fee_sats = excluded.fee_sats,
                is_coinbase = excluded.is_coinbase,
                has_segwit = excluded.has_segwit,
                all_prevouts_available = excluded.all_prevouts_available,
                has_missing_data = excluded.has_missing_data,
                missing_data_reasons = excluded.missing_data_reasons,
                source_mode = CASE WHEN transactions.record_completeness = 'stub_reference' THEN excluded.source_mode ELSE transactions.source_mode END,
                provider_used = COALESCE(excluded.provider_used, transactions.provider_used),
                updated_at_utc = excluded.updated_at_utc
            """,
            (
                txid,
                effective_role,
                is_confirmed,
                conf_state,
                block_hash,
                block_height,
                block_time,
                _strict_optional_int(tx_index_in_block),
                first_obs_unix,
                first_obs_utc,
                _strict_optional_int(parsed_tx.get("transaction_version")),
                _strict_optional_int(parsed_tx.get("locktime")),
                _strict_optional_int(parsed_tx.get("transaction_size")),
                _strict_optional_int(parsed_tx.get("transaction_weight")),
                _strict_optional_int(parsed_tx.get("vsize")),
                int(parsed_tx.get("input_count", len(input_refs))),
                int(parsed_tx.get("output_count", len(output_refs))),
                total_in,
                total_out,
                fee_sats,
                is_coinbase,
                has_segwit,
                all_prevouts,
                has_missing,
                missing_str,
                source_mode,
                provider_used,
                now_utc,
                now_utc,
            ),
        )

        # Record status history if new or changed
        prev_status = str(prev_row["confirmation_state"]) if prev_row is not None else None
        if prev_status != conf_state:
            self.conn.execute(
                """
                INSERT INTO transaction_status_history (
                    txid, old_status, new_status, block_hash, block_height,
                    block_time_unix, observed_at_utc, provider_used, note
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    txid,
                    prev_status,
                    conf_state,
                    block_hash,
                    block_height,
                    block_time,
                    now_utc,
                    provider_used,
                    f"Ingested via {source_mode}",
                ),
            )

        # Insert inputs & proven UTXO consumption edges (source_txid -> target_txid)
        edges_inserted = 0
        for inp in input_refs:
            in_idx = int(inp["input_index"])
            in_cb = 1 if bool(inp.get("is_coinbase")) else 0
            prev_txid = inp.get("prev_txid")
            prev_vout = _strict_optional_int(inp.get("prev_vout_index"))
            prev_avail = 1 if bool(inp.get("prevout_available")) else 0
            val_sats = _strict_optional_int(inp.get("value_sats"))
            has_wit = 1 if bool(inp.get("has_witness")) else 0
            seq = _strict_optional_int(inp.get("sequence"))

            self.conn.execute(
                """
                INSERT INTO transaction_inputs (
                    txid, input_index, is_coinbase, prev_txid, prev_vout_index,
                    prevout_available, value_sats, script_type, has_witness, sequence
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(txid, input_index) DO UPDATE SET
                    prevout_available = excluded.prevout_available,
                    value_sats = COALESCE(excluded.value_sats, transaction_inputs.value_sats),
                    script_type = COALESCE(excluded.script_type, transaction_inputs.script_type)
                """,
                (
                    txid,
                    in_idx,
                    in_cb,
                    prev_txid,
                    prev_vout,
                    prev_avail,
                    val_sats,
                    inp.get("script_type"),
                    has_wit,
                    seq,
                ),
            )

            if (
                not in_cb
                and isinstance(prev_txid, str)
                and prev_txid in ready_ancestors
                and prev_vout is not None
            ):
                # Fallback to stored output value if prevout value was missing
                if val_sats is None:
                    out_row = self.conn.execute(
                        "SELECT value_sats FROM transaction_outputs WHERE txid = ? AND output_index = ?",
                        (prev_txid, prev_vout),
                    ).fetchone()
                    if out_row is not None and out_row["value_sats"] is not None:
                        val_sats = int(out_row["value_sats"])

                self.conn.execute(
                    """
                    INSERT INTO utxo_edges (
                        source_txid, source_vout_index, target_txid, target_vin_index,
                        value_sats, target_is_confirmed, target_block_height,
                        target_block_time_unix, target_first_observed_unix,
                        evidence_type, created_at_utc
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 'vin_utxo_spend', ?)
                    ON CONFLICT(source_txid, source_vout_index, target_txid, target_vin_index) DO UPDATE SET
                        value_sats = COALESCE(excluded.value_sats, utxo_edges.value_sats),
                        target_is_confirmed = excluded.target_is_confirmed,
                        target_block_height = COALESCE(excluded.target_block_height, utxo_edges.target_block_height),
                        target_block_time_unix = COALESCE(excluded.target_block_time_unix, utxo_edges.target_block_time_unix),
                        target_first_observed_unix = COALESCE(utxo_edges.target_first_observed_unix, excluded.target_first_observed_unix)
                    """,
                    (
                        prev_txid,
                        prev_vout,
                        txid,
                        in_idx,
                        val_sats,
                        is_confirmed,
                        block_height,
                        block_time,
                        first_obs_unix,
                        now_utc,
                    ),
                )
                edges_inserted += 1

        # Insert outputs
        for out in output_refs:
            out_idx = int(out["output_index"])
            out_val = _strict_optional_int(out.get("value_sats"))
            is_op_ret = 1 if bool(out.get("is_op_return")) else 0
            self.conn.execute(
                """
                INSERT INTO transaction_outputs (
                    txid, output_index, value_sats, script_type, is_op_return
                ) VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(txid, output_index) DO UPDATE SET
                    value_sats = COALESCE(excluded.value_sats, transaction_outputs.value_sats),
                    script_type = COALESCE(excluded.script_type, transaction_outputs.script_type)
                """,
                (txid, out_idx, out_val, out.get("script_type"), is_op_ret),
            )

        # Backfill missing edge value_sats for any already-stored child edge spending outputs of `txid`
        self.conn.execute(
            """
            UPDATE utxo_edges
            SET value_sats = (
                SELECT o.value_sats FROM transaction_outputs o
                WHERE o.txid = utxo_edges.source_txid AND o.output_index = utxo_edges.source_vout_index
            )
            WHERE source_txid = ? AND value_sats IS NULL
            """,
            (txid,),
        )

        return {
            "txid": txid,
            "effective_role": effective_role,
            "is_new_full": prev_row is None or str(prev_row["record_completeness"]) != "full",
            "edges_inserted": edges_inserted,
            "skipped_ancestors": skipped_ancestors,
            "has_missing_data": bool(has_missing),
        }

    # ------------------------------------------------------------------
    # Feature Snapshots, Checkpoints, Errors & Summary Queries
    # ------------------------------------------------------------------
    def upsert_feature_snapshot(
        self,
        txid: str,
        observation_mode: str,
        prediction_cutoff_unix: float,
        prediction_cutoff_block_height: Optional[int],
        schema_version: str,
        is_coinbase: bool,
        features: Dict[str, Any],
        missing_fields: List[str],
        immutable_if_exists: bool = False,
    ) -> None:
        clean_id = validate_txid(txid)
        if observation_mode not in ("confirmed_block", "mempool_first_seen"):
            raise ValueError(f"Invalid observation_mode: {observation_mode}")

        if immutable_if_exists:
            exists = self.conn.execute(
                "SELECT 1 FROM feature_snapshots WHERE txid = ? AND observation_mode = ?",
                (clean_id, observation_mode),
            ).fetchone()
            if exists is not None:
                return

        now_utc = utc_now_iso()
        self.conn.execute(
            """
            INSERT INTO feature_snapshots (
                txid, observation_mode, prediction_cutoff_unix, prediction_cutoff_block_height,
                schema_version, is_coinbase, has_missing_features, missing_feature_count,
                features_json, missing_fields_json, created_at_utc
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(txid, observation_mode) DO UPDATE SET
                prediction_cutoff_unix = excluded.prediction_cutoff_unix,
                prediction_cutoff_block_height = excluded.prediction_cutoff_block_height,
                schema_version = excluded.schema_version,
                is_coinbase = excluded.is_coinbase,
                has_missing_features = excluded.has_missing_features,
                missing_feature_count = excluded.missing_feature_count,
                features_json = excluded.features_json,
                missing_fields_json = excluded.missing_fields_json
            """,
            (
                clean_id,
                observation_mode,
                float(prediction_cutoff_unix),
                _strict_optional_int(prediction_cutoff_block_height),
                schema_version,
                1 if is_coinbase else 0,
                1 if len(missing_fields) > 0 else 0,
                len(missing_fields),
                json.dumps(features, ensure_ascii=False, sort_keys=True),
                json.dumps(missing_fields, ensure_ascii=False),
                now_utc,
            ),
        )

    def save_checkpoint(
        self,
        collector_name: str,
        cursor: Dict[str, Any],
        target_goal: Optional[int],
        target_collected: int,
        context_collected: int,
        requests_made: int,
        errors_count: int,
        status: str,
        resume_command: Optional[str] = None,
        started_at_utc: Optional[str] = None,
        commit: bool = True,
    ) -> None:
        now_utc = utc_now_iso()
        self.conn.execute(
            """
            INSERT INTO collector_checkpoints (
                collector_name, cursor_json, target_goal, target_collected, context_collected,
                requests_made, errors_count, status, started_at_utc, updated_at_utc, resume_command
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(collector_name) DO UPDATE SET
                cursor_json = excluded.cursor_json,
                target_goal = COALESCE(excluded.target_goal, collector_checkpoints.target_goal),
                target_collected = excluded.target_collected,
                context_collected = excluded.context_collected,
                requests_made = excluded.requests_made,
                errors_count = excluded.errors_count,
                status = excluded.status,
                started_at_utc = COALESCE(collector_checkpoints.started_at_utc, excluded.started_at_utc),
                updated_at_utc = excluded.updated_at_utc,
                resume_command = COALESCE(excluded.resume_command, collector_checkpoints.resume_command)
            """,
            (
                collector_name,
                json.dumps(cursor, ensure_ascii=False, sort_keys=True),
                target_goal,
                int(target_collected),
                int(context_collected),
                int(requests_made),
                int(errors_count),
                status,
                started_at_utc or now_utc,
                now_utc,
                resume_command,
            ),
        )
        if commit:
            self.conn.commit()

    def load_checkpoint(self, collector_name: str) -> Optional[Dict[str, Any]]:
        row = self.conn.execute(
            "SELECT * FROM collector_checkpoints WHERE collector_name = ?",
            (collector_name,),
        ).fetchone()
        if row is None:
            return None
        out = dict(row)
        out["cursor"] = json.loads(out["cursor_json"]) if out.get("cursor_json") else {}
        return out

    def log_error(
        self,
        collector_name: str,
        endpoint_or_txid: Optional[str],
        error_type: str,
        http_status: Optional[int],
        error_message: str,
        commit: bool = False,
    ) -> None:
        self.conn.execute(
            """
            INSERT INTO collection_errors (
                collector_name, endpoint_or_txid, error_type, http_status, error_message, occurred_at_utc
            ) VALUES (?, ?, ?, ?, ?, ?)
            """,
            (collector_name, endpoint_or_txid, error_type, http_status, str(error_message)[:1000], utc_now_iso()),
        )
        if commit:
            self.conn.commit()

    def get_database_summary(self) -> Dict[str, Any]:
        """Return comprehensive read-only summary metrics for CLI status and Streamlit monitoring."""
        db_size_bytes = self.db_path.stat().st_size if self.db_path.is_file() else 0

        tx_counts = dict(
            self.conn.execute(
                """
                SELECT
                    COUNT(*) AS total_nodes,
                    SUM(CASE WHEN record_completeness = 'full' THEN 1 ELSE 0 END) AS full_transactions,
                    SUM(CASE WHEN cohort_role = 'target' AND record_completeness = 'full' THEN 1 ELSE 0 END) AS target_transactions,
                    SUM(CASE WHEN cohort_role = 'context_only' THEN 1 ELSE 0 END) AS context_nodes,
                    SUM(CASE WHEN cohort_role = 'context_only' AND record_completeness = 'full' THEN 1 ELSE 0 END) AS context_full_nodes,
                    SUM(CASE WHEN record_completeness = 'stub_reference' THEN 1 ELSE 0 END) AS context_stub_nodes,
                    SUM(CASE WHEN is_confirmed = 1 AND confirmation_state = 'confirmed' THEN 1 ELSE 0 END) AS confirmed_count,
                    SUM(CASE WHEN is_confirmed = 0 AND confirmation_state = 'unconfirmed' THEN 1 ELSE 0 END) AS unconfirmed_count,
                    SUM(CASE WHEN confirmation_state = 'reorg_orphaned' THEN 1 ELSE 0 END) AS reorg_orphaned_count,
                    SUM(CASE WHEN is_coinbase = 1 THEN 1 ELSE 0 END) AS coinbase_count,
                    SUM(CASE WHEN record_completeness = 'full' AND has_missing_data = 1 THEN 1 ELSE 0 END) AS full_tx_with_missing_data,
                    MAX(updated_at_utc) AS last_collection_utc
                FROM transactions
                """
            ).fetchone()
        )
        for k, v in list(tx_counts.items()):
            if k != "last_collection_utc":
                tx_counts[k] = int(v or 0)

        block_row = dict(
            self.conn.execute(
                """
                SELECT
                    COUNT(*) AS total_blocks,
                    SUM(CASE WHEN in_best_chain = 1 THEN 1 ELSE 0 END) AS best_chain_blocks,
                    SUM(CASE WHEN reorg_detected = 1 THEN 1 ELSE 0 END) AS reorg_blocks,
                    MIN(CASE WHEN in_best_chain = 1 THEN block_height END) AS min_block_height,
                    MAX(CASE WHEN in_best_chain = 1 THEN block_height END) AS max_block_height
                FROM blocks
                """
            ).fetchone()
        )

        edge_count = int(self.conn.execute("SELECT COUNT(*) AS c FROM utxo_edges").fetchone()["c"])
        internal_edges = int(
            self.conn.execute(
                """
                SELECT COUNT(*) AS c FROM utxo_edges e
                JOIN transactions s ON s.txid = e.source_txid
                JOIN transactions t ON t.txid = e.target_txid
                WHERE s.record_completeness = 'full' AND t.record_completeness = 'full'
                """
            ).fetchone()["c"]
        )

        snap_rows = self.conn.execute(
            """
            SELECT observation_mode,
                   COUNT(*) AS snapshots,
                   SUM(CASE WHEN has_missing_features = 0 THEN 1 ELSE 0 END) AS complete_snapshots,
                   SUM(CASE WHEN is_coinbase = 0 AND has_missing_features = 0 THEN 1 ELSE 0 END) AS non_coinbase_complete,
                   SUM(CASE WHEN is_coinbase = 0 THEN 1 ELSE 0 END) AS non_coinbase_total
            FROM feature_snapshots
            GROUP BY observation_mode
            """
        ).fetchall()
        snapshots_by_mode = {
            str(r["observation_mode"]): {
                "snapshots": int(r["snapshots"] or 0),
                "complete_snapshots": int(r["complete_snapshots"] or 0),
                "non_coinbase_complete": int(r["non_coinbase_complete"] or 0),
                "non_coinbase_total": int(r["non_coinbase_total"] or 0),
                "non_coinbase_completeness_ratio": (
                    round(float(r["non_coinbase_complete"] or 0) / float(r["non_coinbase_total"]), 6)
                    if int(r["non_coinbase_total"] or 0) > 0
                    else 1.0
                ),
            }
            for r in snap_rows
        }

        err_count = int(self.conn.execute("SELECT COUNT(*) AS c FROM collection_errors").fetchone()["c"])
        checkpoints = [
            dict(r) for r in self.conn.execute("SELECT * FROM collector_checkpoints ORDER BY collector_name").fetchall()
        ]

        return {
            "db_path": str(self.db_path),
            "db_size_bytes": int(db_size_bytes),
            "transactions": tx_counts,
            "blocks": {
                "total_blocks": int(block_row["total_blocks"] or 0),
                "best_chain_blocks": int(block_row["best_chain_blocks"] or 0),
                "reorg_blocks": int(block_row["reorg_blocks"] or 0),
                "min_block_height": block_row["min_block_height"],
                "max_block_height": block_row["max_block_height"],
            },
            "edges": {
                "total_utxo_edges": edge_count,
                "internal_full_tx_edges": internal_edges,
                "internal_edge_ratio": round(internal_edges / edge_count, 6) if edge_count > 0 else 0.0,
            },
            "feature_snapshots": snapshots_by_mode,
            "collection_errors_count": err_count,
            "checkpoints": checkpoints,
        }
