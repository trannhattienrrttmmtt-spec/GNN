"""Dataset Exporter (`dataset_exporter.py`) for Unsupervised Graph Anomaly Detection.

Exports to `data/bitcoin_live/processed/` (Section B13):
- `transactions.parquet`
- `features.parquet`
- `edges.parquet`
- `node_mapping.parquet`
- `feature_schema.json`
- `dataset_manifest.json`
- `data_quality_report.md`

Guarantees:
- Uses `pyarrow` Parquet format natively.
- Preserves `NaN`/`None` missing values without zero-imputation.
- Contains ZERO supervised or synthetic AML (`Illicit`/`Licit`/`Normal`) labels.
- Includes SHA256 file checksums, missingness breakdown, graph rules, and known limitations.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from bitcoin_data.config import DEFAULT_PROCESSED_DIR
from bitcoin_data.database import BitcoinDatabase, utc_now_iso
from bitcoin_data.feature_pipeline import (
    FEATURE_DEFINITIONS,
    FEATURE_NAMES_ORDERED,
    FEATURE_SCHEMA_VERSION,
)
from bitcoin_data.graph_dataset_builder import (
    build_cutoff_utxo_graph,
    verify_zero_future_leakage,
)

DATASET_VERSION = "bitcoin-mainnet-utxo-gad-v2.0"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def export_processed_dataset(
    db: BitcoinDatabase,
    out_dir: Path = DEFAULT_PROCESSED_DIR,
    observation_mode: str = "confirmed_block",
    max_block_height: Optional[int] = None,
) -> Dict[str, Any]:
    """Export verified SQLite dataset to Parquet + JSON manifests + Data Quality Report."""
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    leakage_audit = verify_zero_future_leakage(db)
    if not leakage_audit["all_temporal_leakage_checks_pass"]:
        raise RuntimeError(f"Temporal leakage check failed before export: {leakage_audit}")

    _, nodes_df, edges_df, graph_stats = build_cutoff_utxo_graph(
        db=db,
        observation_mode=observation_mode,
        max_block_height=max_block_height,
    )

    # 1. Build node_mapping.parquet
    if len(nodes_df) > 0:
        node_mapping_df = nodes_df[
            [
                "node_id",
                "txid",
                "cohort_role",
                "record_completeness",
                "is_confirmed",
                "confirmation_state",
                "block_height",
                "source_mode",
            ]
        ].copy()
    else:
        node_mapping_df = pd.DataFrame(
            columns=[
                "node_id",
                "txid",
                "cohort_role",
                "record_completeness",
                "is_confirmed",
                "confirmation_state",
                "block_height",
                "source_mode",
            ]
        )

    # 2. Build transactions.parquet (full + context stub metadata, integer satoshis, zero fake labels)
    transactions_df = nodes_df.copy() if len(nodes_df) > 0 else pd.DataFrame(
        columns=[
            "node_id", "txid", "cohort_role", "record_completeness", "is_confirmed",
            "confirmation_state", "block_hash", "block_height", "block_time_unix",
            "tx_index_in_block", "first_observed_mempool_unix", "size_bytes", "weight_wu",
            "vsize_vb", "input_count", "output_count", "total_input_sats", "total_output_sats",
            "fee_sats", "is_coinbase", "has_segwit", "all_prevouts_available",
            "has_missing_data", "missing_data_reasons", "source_mode",
        ]
    )

    # 3. Build features.parquet strictly for `observation_mode`
    node_id_lookup = (
        dict(zip(node_mapping_df["txid"].astype(str), node_mapping_df["node_id"].astype(int)))
        if len(node_mapping_df) > 0
        else {}
    )
    snap_rows = db.conn.execute(
        """
        SELECT fs.txid, fs.observation_mode, fs.prediction_cutoff_unix,
               fs.prediction_cutoff_block_height, fs.is_coinbase,
               fs.has_missing_features, fs.missing_feature_count, fs.features_json,
               t.cohort_role
        FROM feature_snapshots fs
        JOIN transactions t ON t.txid = fs.txid
        WHERE fs.observation_mode = ?
        ORDER BY fs.prediction_cutoff_unix ASC, fs.txid ASC
        """,
        (observation_mode,),
    ).fetchall()

    feat_records: List[Dict[str, Any]] = []
    for r in snap_rows:
        txid = str(r["txid"])
        if txid not in node_id_lookup:
            continue
        f_dict = json.loads(str(r["features_json"]))
        rec: Dict[str, Any] = {
            "node_id": int(node_id_lookup[txid]),
            "txid": txid,
            "cohort_role": str(r["cohort_role"]),
            "observation_mode": str(r["observation_mode"]),
            "prediction_cutoff_unix": float(r["prediction_cutoff_unix"]),
            "prediction_cutoff_block_height": (
                int(r["prediction_cutoff_block_height"])
                if r["prediction_cutoff_block_height"] is not None
                else np.nan
            ),
            "has_missing_features": int(r["has_missing_features"]),
            "missing_feature_count": int(r["missing_feature_count"]),
        }
        for fname in FEATURE_NAMES_ORDERED:
            val = f_dict.get(fname)
            rec[fname] = np.nan if val is None else val
        feat_records.append(rec)

    if feat_records:
        features_df = pd.DataFrame(feat_records).sort_values("node_id").reset_index(drop=True)
    else:
        base_cols = [
            "node_id", "txid", "cohort_role", "observation_mode",
            "prediction_cutoff_unix", "prediction_cutoff_block_height",
            "has_missing_features", "missing_feature_count",
        ] + FEATURE_NAMES_ORDERED
        features_df = pd.DataFrame(columns=base_cols)

    # 4. Build edges.parquet
    edge_cols = [
        "source_node_id",
        "target_node_id",
        "source_txid",
        "source_vout_index",
        "target_txid",
        "target_vin_index",
        "value_sats",
        "target_is_confirmed",
        "target_block_height",
        "target_block_time_unix",
        "target_first_observed_unix",
        "evidence_type",
    ]
    if len(edges_df) > 0:
        edges_export_df = edges_df[edge_cols].copy()
    else:
        edges_export_df = pd.DataFrame(columns=edge_cols)

    # Write Parquet files via pyarrow
    tx_pq = out_path / "transactions.parquet"
    feat_pq = out_path / "features.parquet"
    edge_pq = out_path / "edges.parquet"
    map_pq = out_path / "node_mapping.parquet"

    transactions_df.to_parquet(tx_pq, engine="pyarrow", index=False)
    features_df.to_parquet(feat_pq, engine="pyarrow", index=False)
    edges_export_df.to_parquet(edge_pq, engine="pyarrow", index=False)
    node_mapping_df.to_parquet(map_pq, engine="pyarrow", index=False)

    # Compute per-feature missingness statistics (overall vs non-coinbase)
    missingness_stats: Dict[str, Dict[str, Any]] = {}
    n_feat_rows = len(features_df)
    non_cb_df = features_df[features_df["is_coinbase"] == 0] if n_feat_rows > 0 else features_df
    n_non_cb = len(non_cb_df)

    for fname in FEATURE_NAMES_ORDERED:
        miss_all = int(features_df[fname].isna().sum()) if n_feat_rows > 0 else 0
        miss_ncb = int(non_cb_df[fname].isna().sum()) if n_non_cb > 0 else 0
        missingness_stats[fname] = {
            "missing_count_all": miss_all,
            "missing_rate_all": round(miss_all / n_feat_rows, 6) if n_feat_rows > 0 else 0.0,
            "missing_count_non_coinbase": miss_ncb,
            "missing_rate_non_coinbase": round(miss_ncb / n_non_cb, 6) if n_non_cb > 0 else 0.0,
        }

    non_cb_fully_complete = (
        int((non_cb_df["has_missing_features"] == 0).sum()) if n_non_cb > 0 else 0
    )
    non_cb_completeness_pct = round(100.0 * non_cb_fully_complete / n_non_cb, 4) if n_non_cb > 0 else 100.0

    # 5. Write feature_schema.json
    schema_payload = {
        "schema_version": FEATURE_SCHEMA_VERSION,
        "dataset_version": DATASET_VERSION,
        "feature_count": len(FEATURE_DEFINITIONS),
        "elliptic_compatible": False,
        "supervised_labels_present": False,
        "zero_imputation_applied": False,
        "coinbase_handling_policy": (
            "Coinbase transactions keep is_coinbase=1 and output/size/weight features intact, while "
            "spendable input-value and fee features (fee_sats, fee_rate_sat_vb, total_input_sats, avg/std/min/max_input_sats, "
            "fee_to_input_ratio) remain explicitly None/NaN rather than zero-imputed."
        ),
        "features": FEATURE_DEFINITIONS,
    }
    schema_json_path = out_path / "feature_schema.json"
    schema_json_path.write_text(json.dumps(schema_payload, indent=2, ensure_ascii=False), encoding="utf-8")

    # Block range & collection timestamps
    db_summary = db.get_database_summary()
    ts_row = db.conn.execute(
        "SELECT MIN(ingested_at_utc) AS first_utc, MAX(updated_at_utc) AS last_utc FROM transactions"
    ).fetchone()

    # 6. Write data_quality_report.md
    coinbase_rows = int((features_df["is_coinbase"] == 1).sum()) if n_feat_rows > 0 else 0
    dq_lines = [
        "# Báo Cáo Chất Lượng Dữ Liệu Bitcoin Mainnet (`data_quality_report.md`)",
        "",
        f"- **Phiên bản Dataset**: `{DATASET_VERSION}` (`{FEATURE_SCHEMA_VERSION}`)",
        f"- **Chế độ quan sát xuất dữ liệu (`observation_mode`)**: `{observation_mode}`",
        "- **Định dạng lưu trữ**: Apache Parquet (`pyarrow`) — bảo toàn kiểu số nguyên/thực và `NaN` chuẩn xác.",
        "- **Nhãn giám sát (`Supervised AML Labels`)**: **KHÔNG CÓ** (Phục vụ *Unsupervised Graph Anomaly Detection*; tuyệt đối không gán nhãn `Normal`/`Licit`/`Illicit` giả).",
        "",
        "## 1. Quy Mô Tập Dữ Liệu & Phạm Vi Khối",
        "",
        f"- **Khoảng Block đã xác nhận (`in_best_chain = 1`)**: `{db_summary['blocks']['min_block_height']}` $\\rightarrow$ `{db_summary['blocks']['max_block_height']}` (`{db_summary['blocks']['best_chain_blocks']}` blocks).",
        f"- **Target transactions (`cohort_role = 'target'`)**: **`{graph_stats['target_nodes']:,}`**",
        f"- **Context-only nodes (`cohort_role = 'context_only'`)**: **`{graph_stats['context_nodes']:,}`** (`{graph_stats['context_full_nodes']:,}` giao dịch đầy đủ + `{graph_stats['context_stub_nodes']:,}` nút tham chiếu UTXO cha).",
        f"- **Tổng số nút trên đồ thị (`node_mapping.parquet`)**: **`{graph_stats['total_nodes']:,}`**",
        f"- **Tổng số cạnh tiêu thụ UTXO có hướng (`edges.parquet`)**: **`{graph_stats['total_edges']:,}`** (`previous_tx -> spending_tx`).",
        f"- **Tỷ lệ cạnh nội bộ giữa các giao dịch đã tải đầy đủ (`internal_edge_ratio`)**: `{graph_stats['internal_edge_ratio']:.4%}` (`{graph_stats['internal_full_tx_edges']:,} / {graph_stats['total_edges']:,}`).",
        f"- **Số thành phần liên thông yếu (`Weakly Connected Components`)**: `{graph_stats['weakly_connected_components']:,}` (thành phần lớn nhất: `{graph_stats['largest_connected_component_nodes']:,}` nút; nút target cô lập: `{graph_stats['isolated_target_nodes']:,}`).",
        f"- **Độ phủ cạnh đầu vào UTXO (`graph_input_edge_coverage_ratio`)**: `{graph_stats['graph_input_edge_coverage_ratio']:.4%}` (`{graph_stats['missing_ancestor_input_links']:,}` liên kết cha bị cắt theo ngân sách context).",
        "",
        "## 2. Độ Đầy Đủ Đặc Trưng (`27` Đặc Trưng Tái Tạo Được)",
        "",
        f"- **Tổng số bản ghi `features.parquet`**: `{n_feat_rows:,}` (`{n_non_cb:,}` giao dịch thường + `{coinbase_rows:,}` giao dịch `coinbase`).",
        f"- **Độ đầy đủ 27/27 đặc trưng trên giao dịch thường (`non-coinbase`)**: **`{non_cb_completeness_pct:.2f}%` (`{non_cb_fully_complete:,} / {n_non_cb:,}`)**.",
        "- **Chính sách dữ liệu khuyết**: Không ép giá trị khuyết về `0`. Riêng `coinbase` (`is_coinbase = 1`) để `NaN` có chủ đích tại 7 đặc trưng giá trị đầu vào & phí (`fee_sats`, `fee_rate_sat_vb`, `total_input_sats`, `avg/std/max/min_input_sats`, `fee_to_input_ratio` = 8 trường liên quan đầu vào/phí).",
        "",
        "## 3. Kiểm Chứng Chống Rò Rỉ Tương Lai (`Temporal Leakage Audit`)",
        "",
        f"- `future_block_utxo_edges`: `{leakage_audit['future_block_utxo_edges']}` (PASS)",
        f"- `historical_tx_with_fabricated_mempool_timestamp`: `{leakage_audit['historical_tx_with_fabricated_mempool_timestamp']}` (PASS)",
        f"- `mempool_snapshots_with_block_height_leak`: `{leakage_audit['mempool_snapshots_with_block_height_leak']}` (PASS)",
        f"- `forbidden_future_or_label_feature_hits`: `{leakage_audit['forbidden_future_or_label_feature_hits']}` (PASS)",
        "",
        "## 4. Giới Hạn Đã Biết (Known Limitations)",
        "",
        "1. Bậc đồ thị quan sát được (`observed_utxo_in_degree_at_cutoff`, `observed_ancestor_2hop_count_at_cutoff`) phản ánh đồ thị con đã thu thập đến `prediction_cutoff`, không đồng nhất với toàn bộ lịch sử chuỗi khối từ năm 2009.",
        "2. Không gom cụm địa chỉ chủ sở hữu (zero common-input-ownership / address-reuse heuristics) và không phân tách đâu là payment output hay change output.",
        "3. Điểm bất thường đồ thị không giám sát (ở giai đoạn huấn luyện sau này) chỉ phản ánh bất thường cấu trúc/kỹ thuật so với phân phối chuẩn, **không đồng nghĩa với hành vi rửa tiền hay giao dịch bất hợp pháp**.",
        "",
    ]
    dq_report_path = out_path / "data_quality_report.md"
    dq_report_path.write_text("\n".join(dq_lines), encoding="utf-8")

    # 7. Compute file hashes and write dataset_manifest.json
    exported_files = [
        tx_pq,
        feat_pq,
        edge_pq,
        map_pq,
        schema_json_path,
        dq_report_path,
    ]
    file_hashes = {
        p.name: {
            "sha256": _sha256_file(p),
            "size_bytes": p.stat().st_size,
        }
        for p in exported_files
    }

    manifest = {
        "dataset_version": DATASET_VERSION,
        "feature_schema_version": FEATURE_SCHEMA_VERSION,
        "exported_at_utc": utc_now_iso(),
        "parquet_engine": "pyarrow",
        "data_source": {
            "primary_api": "https://mempool.space/api",
            "fallback_api": "https://blockstream.info/api",
            "network": "Bitcoin Mainnet",
            "uses_elliptic_or_hbtbd_or_prebuilt_aml": False,
            "contains_supervised_labels": False,
        },
        "collection_timestamps": {
            "first_ingested_utc": ts_row["first_utc"] if ts_row else None,
            "last_updated_utc": ts_row["last_utc"] if ts_row else None,
        },
        "block_ranges": {
            "min_block_height": db_summary["blocks"]["min_block_height"],
            "max_block_height": db_summary["blocks"]["max_block_height"],
            "best_chain_blocks_count": db_summary["blocks"]["best_chain_blocks"],
            "reorg_blocks_detected": db_summary["blocks"]["reorg_blocks"],
        },
        "observation_mode": observation_mode,
        "counts": {
            "target_transactions": graph_stats["target_nodes"],
            "context_nodes": graph_stats["context_nodes"],
            "context_full_nodes": graph_stats["context_full_nodes"],
            "context_stub_nodes": graph_stats["context_stub_nodes"],
            "total_graph_nodes": graph_stats["total_nodes"],
            "feature_rows": n_feat_rows,
            "feature_count": len(FEATURE_NAMES_ORDERED),
            "edge_count": graph_stats["total_edges"],
            "internal_full_tx_edges": graph_stats["internal_full_tx_edges"],
            "coinbase_transactions_in_features": coinbase_rows,
        },
        "graph_statistics": graph_stats,
        "missingness_statistics": {
            "non_coinbase_full_completeness_pct": non_cb_completeness_pct,
            "per_feature": missingness_stats,
        },
        "temporal_leakage_audit": leakage_audit,
        "file_hashes": file_hashes,
        "graph_rules": [
            "Nodes represent unique 64-hex Bitcoin Mainnet transactions (TXIDs).",
            "Directed edges (source_txid -> target_txid) represent proven UTXO consumption (source_vout_index spent by target_vin_index) with integer value_sats.",
            "Zero heuristic address-clustering or shared-address edges are created.",
            "All edges and upstream graph features are strictly filtered at <= prediction_cutoff (zero future spending edges or future out-degree).",
        ],
        "known_limitations": [
            "Observed graph degrees reflect the bounded collected window and context-stub parents rather than full Genesis-to-tip blockchain history.",
            "Mempool observation timestamps in live mode reflect provider mempool arrival rather than true global peer broadcast time.",
            "No ground-truth Illicit/Licit labels exist on raw Mainnet data; downstream anomaly scores must not be interpreted as legal/AML guilt.",
        ],
    }
    manifest_path = out_path / "dataset_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")

    return {
        "processed_dir": str(out_path),
        "manifest_path": str(manifest_path),
        "observation_mode": observation_mode,
        "counts": manifest["counts"],
        "non_coinbase_completeness_pct": non_cb_completeness_pct,
        "leakage_audit": leakage_audit,
        "files_exported": list(file_hashes.keys()) + ["dataset_manifest.json"],
    }
