# -*- coding: utf-8 -*-
"""Section 16 — Calibrated Unsupervised Anomaly Alert Engine (`alert_engine.py`).

Loads frozen Validation thresholds (`P95`, `P99`, `P99.5`) strictly from `anomaly_calibration.json`.
Never recalibrates thresholds on live data and never applies illicit/AML labels to Mainnet transactions.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Dict, Optional

from bitcoin_data.database import utc_now_iso
from bitcoin_monitor.monitoring_database import MonitoringDatabase

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CALIBRATION_PATH = ROOT / "results" / "real_bitcoin_anomaly" / "models" / "anomaly_calibration.json"


class AnomalyAlertEngine:
    """Evaluates raw GraphSAGE anomaly scores against frozen Validation thresholds and persists alerts."""

    def __init__(self, calibration_path: Path = DEFAULT_CALIBRATION_PATH) -> None:
        self.calibration_path = Path(calibration_path)
        if not self.calibration_path.is_file():
            raise FileNotFoundError(f"Missing frozen calibration artifact: {self.calibration_path}")
        cal_doc = json.loads(self.calibration_path.read_text(encoding="utf-8"))
        sage_cal = cal_doc.get("models", {}).get("graphsage_autoencoder", {})

        self.p95: Optional[float] = self._valid_threshold(sage_cal.get("p95_broad_alert"))
        self.p99: Optional[float] = self._valid_threshold(sage_cal.get("p99_high_priority"))
        self.p99_5: Optional[float] = self._valid_threshold(sage_cal.get("p99_5_extreme_structural"))

    @staticmethod
    def _valid_threshold(val: Any) -> Optional[float]:
        if val is None:
            return None
        f = float(val)
        if f != f or f < 0.0:  # NaN or negative check
            return None
        return f

    def classify_score(self, raw_score: float) -> Dict[str, Any]:
        """Classify raw anomaly score into one of the 4 official relative-rarity levels."""
        s = float(raw_score)
        if self.p99_5 is not None and s >= self.p99_5:
            return {
                "alert_level": "Very high anomaly",
                "is_alert": True,
                "threshold_used": self.p99_5,
                "threshold_label": "Val P99.5",
            }
        if self.p99 is not None and s >= self.p99:
            return {
                "alert_level": "High anomaly",
                "is_alert": True,
                "threshold_used": self.p99,
                "threshold_label": "Val P99",
            }
        if self.p95 is not None and s >= self.p95:
            return {
                "alert_level": "Elevated anomaly",
                "is_alert": True,
                "threshold_used": self.p95,
                "threshold_label": "Val P95",
            }
        return {
            "alert_level": "Below threshold",
            "is_alert": False,
            "threshold_used": self.p95 if self.p95 is not None else 0.0,
            "threshold_label": "Val P95",
        }

    def evaluate_and_persist_alert(
        self,
        db: MonitoringDatabase,
        *,
        txid: str,
        prediction_key: str,
        raw_score: float,
        percentile: float,
        model_bundle_id: str,
        prediction_cutoff: str,
    ) -> Optional[Dict[str, Any]]:
        """Persist alert idempotently if score >= P95. Returns alert dict or None."""
        cls = self.classify_score(raw_score)
        if not cls["is_alert"]:
            return None

        alert_id = "ALT-" + hashlib.sha256(f"{prediction_key}|{cls['alert_level']}".encode("utf-8")).hexdigest()[:16].upper()
        now = utc_now_iso()
        exp_status = "QUEUED" if cls["alert_level"] in ("High anomaly", "Very high anomaly") else "NOT_GENERATED"

        db.conn.execute(
            """
            INSERT OR IGNORE INTO anomaly_alerts (
                alert_id, txid, prediction_key, created_at_utc,
                raw_score, percentile, threshold_value, severity,
                model_bundle_id, prediction_cutoff, explanation_status, review_status
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'UNREVIEWED')
            """,
            (
                alert_id,
                txid,
                prediction_key,
                now,
                float(raw_score),
                float(percentile),
                float(cls["threshold_used"]),
                str(cls["alert_level"]),
                str(model_bundle_id),
                str(prediction_cutoff),
                exp_status,
            ),
        )
        if exp_status == "QUEUED":
            db.conn.execute(
                """
                INSERT OR IGNORE INTO explanation_jobs (txid, model_bundle_id, status, requested_at_utc)
                VALUES (?, ?, 'QUEUED', ?)
                """,
                (txid, str(model_bundle_id), now),
            )
        return {
            "alert_id": alert_id,
            "txid": txid,
            "severity": cls["alert_level"],
            "raw_score": float(raw_score),
            "percentile": float(percentile),
            "threshold_value": float(cls["threshold_used"]),
            "explanation_status": exp_status,
        }

    @staticmethod
    def update_alert_review(
        db: MonitoringDatabase,
        alert_id: str,
        review_status: str,
        review_note: str = "",
    ) -> None:
        if review_status not in ("UNREVIEWED", "ACKNOWLEDGED", "DISMISSED"):
            raise ValueError(f"Unsupported review_status: {review_status}")
        db.conn.execute(
            """
            UPDATE anomaly_alerts
            SET review_status = ?, review_note = ?, reviewed_at_utc = ?
            WHERE alert_id = ?
            """,
            (review_status, review_note.strip(), utc_now_iso(), alert_id),
        )
        db.commit()
