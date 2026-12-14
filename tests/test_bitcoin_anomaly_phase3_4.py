# -*- coding: utf-8 -*-
"""Comprehensive Unit Tests for Phase 3 & Phase 4 Real Bitcoin Graph Anomaly Detection (`test_bitcoin_anomaly_phase3_4.py`).

Covers all 18 required test areas in Section 20:
1. Dataset integrity (v3_multiday + Phase 2 preservation)
2. Feature dimensions (27 raw -> 26 active -> 27 GNN input)
3. Missing-value handling (NaN -> obs_mask=0, no zero-imputation corruption)
4. Coinbase exclusion
5. Stub node masks
6. Whole-block chronological temporal split
7. Train-only preprocessing fit
8. Future feature exclusion
9. Future edge exclusion
10. Strictly causal message passing (child shock -> 0 parent diff; parent shock -> nonzero child diff)
11. Reconstruction loss masking
12. Anomaly score direction (higher = more anomalous)
13. Validation-only percentile threshold calibration (P95 < P99 < P99.5)
14. Model save/load & checksum verification
15. Prediction reproducibility against saved `anomaly_scores.parquet`
16. Zero training-serving skew (offline batch vs online 2-hop subgraph scorer equivalence)
17. New confirmed TXID inference & unconfirmed mempool / coinbase rejection guards
18. Preservation of frozen Elliptic bundles & Week 5/6 XAI artifacts
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import MagicMock

import joblib
import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bitcoin_data.config import CollectorHTTPClient
from bitcoin_anomaly.causal_graph import (
    ACTIVE_FEATURE_NAMES,
    BitcoinFeaturePreprocessor,
    build_causal_pyg_graph,
)
from bitcoin_anomaly.inference import (
    BitcoinConfirmedAnomalyScorer,
    CoinbaseCohortRejectedError,
    UnconfirmedMempoolTxRejectedError,
)
from bitcoin_anomaly.models_and_eval import (
    CausalGraphSAGEAutoencoder,
    MLPAutoencoder,
    masked_mse_per_node,
)

ANOMALY_DIR = ROOT / "results" / "real_bitcoin_anomaly"
V3_DIR = ANOMALY_DIR / "datasets" / "v3_multiday"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class TestBitcoinAnomalyPhase3And4(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.tx_df = pd.read_parquet(V3_DIR / "transactions.parquet")
        cls.ft_df = pd.read_parquet(V3_DIR / "features.parquet")
        cls.ed_df = pd.read_parquet(V3_DIR / "edges.parquet")
        cls.nm_df = pd.read_parquet(V3_DIR / "node_mapping.parquet")
        cls.split_man = json.loads((ANOMALY_DIR / "splits" / "temporal_split_manifest.json").read_text(encoding="utf-8"))
        cls.preproc: BitcoinFeaturePreprocessor = joblib.load(ANOMALY_DIR / "models" / "feature_preprocessor.joblib")
        cls.scores_df = pd.read_parquet(ANOMALY_DIR / "predictions" / "anomaly_scores.parquet")
        cls.cal_doc = json.loads((ANOMALY_DIR / "models" / "anomaly_calibration.json").read_text(encoding="utf-8"))
        cls.scorer = BitcoinConfirmedAnomalyScorer(bundle_root=ANOMALY_DIR, device="cpu", verify_checksums=True)

    def test_01_dataset_integrity_and_phase2_preservation(self) -> None:
        """Verify v3_multiday integrity (>=50k target txs) AND untouched Phase 2 dataset."""
        v3_man = json.loads((V3_DIR / "dataset_manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(v3_man["dataset_version"], "bitcoin-mainnet-utxo-gad-v3.0-multiday")
        self.assertGreaterEqual(v3_man["counts"]["target_transactions"], 50_000)
        self.assertEqual(len(self.tx_df), self.tx_df["txid"].nunique())
        self.assertTrue(np.array_equal(self.nm_df["node_id"].to_numpy(), np.arange(len(self.nm_df))))

        # Phase 2 original processed export must still have its exact v2.0 version & 10,000 target count
        p2_man = json.loads((ROOT / "data" / "bitcoin_live" / "processed" / "dataset_manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(p2_man["dataset_version"], "bitcoin-mainnet-utxo-gad-v2.0")
        self.assertEqual(p2_man["counts"]["target_transactions"], 10_000)

    def test_02_feature_dimensions_missing_mask_and_coinbase_exclusion(self) -> None:
        """Verify 26 active features, NaN -> obs_mask=0 handling, and strict coinbase exclusion."""
        self.assertEqual(len(ACTIVE_FEATURE_NAMES), 26)
        self.assertNotIn("is_coinbase", ACTIVE_FEATURE_NAMES)
        for bad in ("out_degree", "spending", "confirmation_latency", "AF_feature", "label", "illicit"):
            self.assertFalse(any(bad in f for f in ACTIVE_FEATURE_NAMES))

        # Test missingness mask behavior: NaN entries get obs_mask=0 and finite 0.0 in x_scaled
        sample = np.ones((3, 26), dtype=np.float64) * 10.0
        sample[1, [0, 5, 12]] = np.nan
        x_sc, m_obs = self.preproc.transform_array(sample)
        self.assertFalse(np.isnan(x_sc).any())
        self.assertEqual(float(m_obs[1, 0]), 0.0)
        self.assertEqual(float(m_obs[1, 5]), 0.0)
        self.assertEqual(float(m_obs[0, 0]), 1.0)
        self.assertEqual(float(x_sc[1, 0]), 0.0)

        # Fitting preprocessor on a DataFrame containing coinbase (is_coinbase=1) must raise ValueError
        cb_df = self.ft_df[self.ft_df["is_coinbase"] == 1].copy()
        self.assertGreater(len(cb_df), 0)
        with self.assertRaises(ValueError):
            BitcoinFeaturePreprocessor().fit(cb_df)

    def test_03_whole_block_temporal_split_and_train_only_preprocessing(self) -> None:
        """Verify strict whole-block chronological Train < Val < Test split & Train-only scaler fit."""
        sp = self.split_man["splits"]
        tr_b = set(sp["train"]["blocks"])
        va_b = set(sp["val"]["blocks"])
        te_b = set(sp["test"]["blocks"])

        self.assertEqual(len(tr_b & va_b), 0)
        self.assertEqual(len(tr_b & te_b), 0)
        self.assertEqual(len(va_b & te_b), 0)
        self.assertLess(max(tr_b), min(va_b))
        self.assertLess(max(va_b), min(te_b))
        self.assertFalse(self.split_man["mempool_unconfirmed_mixed_in"])

        # Preprocessor fit count must equal exact Train non-coinbase target count
        self.assertEqual(self.preproc.fit_row_count_, sp["train"]["target_non_coinbase_count"])

    def test_04_stub_masks_future_edge_cutoff_and_causal_message_passing(self) -> None:
        """Verify stub_reference obs_mask=0, cutoff future-edge exclusion, and strictly causal u->v message passing."""
        split_by_block = {int(r["block_height"]): str(r["split"]) for r in self.split_man["block_assignments"]}
        max_train_blk = max(self.split_man["splits"]["train"]["blocks"])
        b_cut = build_causal_pyg_graph(
            self.tx_df, self.ft_df, self.ed_df, self.preproc, split_by_block, max_cutoff_block=max_train_blk
        )
        # Cutoff graph must have ZERO Val or Test blocks!
        max_seen_blk = int(b_cut.node_df["block_height"].dropna().max())
        self.assertLessEqual(max_seen_blk, max_train_blk)

        # Stub nodes must have 0.0 across all 26 obs_mask columns and 0.0 in the 27th is_full_observed column
        stub_m = b_cut.pyg_data.stub_mask
        self.assertGreater(int(stub_m.sum()), 0)
        self.assertEqual(float(b_cut.pyg_data.obs_mask[stub_m].sum()), 0.0)
        self.assertEqual(float(b_cut.pyg_data.x[stub_m, 26].sum()), 0.0)

        # Direct mathematical causality proof on CausalGraphSAGEAutoencoder:
        # Graph: node 0 (parent) -> node 1 (spending child)
        model = CausalGraphSAGEAutoencoder(in_gnn_dim=27, out_attr_dim=26, disable_message_passing=False).eval()
        x_base = torch.randn(2, 27)
        ei = torch.tensor([[0], [1]], dtype=torch.long)  # 0 -> 1 ONLY

        # Shocking future spending child (node 1) by +1e5 MUST produce 0.0 diff on past parent (node 0)!
        x_shock_child = x_base.clone()
        x_shock_child[1, :26] += 1e5
        with torch.no_grad():
            out_clean = model(x_base, ei)
            out_child_shock = model(x_shock_child, ei)
        self.assertTrue(torch.equal(out_clean[0], out_child_shock[0]))

        # Shocking upstream parent (node 0) MUST change child (node 1) for A3, while No-MP A4 stays 0.0 invariant!
        x_shock_parent = x_base.clone()
        x_shock_parent[0, :26] += 50.0
        model_nomp = CausalGraphSAGEAutoencoder(in_gnn_dim=27, out_attr_dim=26, disable_message_passing=True).eval()
        with torch.no_grad():
            out_parent_shock = model(x_shock_parent, ei)
            nomp_a = model_nomp(x_base, ei)
            nomp_b = model_nomp(x_shock_parent, ei)
        self.assertGreater(float(torch.abs(out_clean[1] - out_parent_shock[1]).max()), 1e-3)
        self.assertTrue(torch.equal(nomp_a[1], nomp_b[1]))

    def test_05_masked_loss_score_direction_and_val_threshold_calibration(self) -> None:
        """Verify masked MSE ignores unobserved dims, outliers score higher, and thresholds match Val quantiles."""
        pred = torch.zeros((2, 4))
        target = torch.zeros((2, 4))
        mask = torch.tensor([[1.0, 1.0, 0.0, 0.0], [1.0, 1.0, 1.0, 1.0]])
        target[0, 2] = 1e6  # Huge difference on masked (unobserved) entry!
        target[0, 0] = 2.0  # Observed sq err = 4.0 over 2 observed features -> MSE = 2.0
        per_node, _ = masked_mse_per_node(pred, target, mask)
        self.assertAlmostEqual(float(per_node[0].item()), 2.0, places=6)

        # Score direction: extreme +8 SD vector must score strictly higher than neutral 0.0 vector
        x_norm = np.zeros((1, 26), dtype=np.float32)
        x_extr = np.full((1, 26), 8.0, dtype=np.float32)
        if_n = float(-self.scorer.iforest.score_samples(x_norm)[0])
        if_e = float(-self.scorer.iforest.score_samples(x_extr)[0])
        self.assertGreater(if_e, if_n)

        with torch.no_grad():
            m_ones = torch.ones((1, 26))
            mlp_n = float(masked_mse_per_node(self.scorer.mlp_model(torch.from_numpy(x_norm)), torch.from_numpy(x_norm), m_ones)[0])
            mlp_e = float(masked_mse_per_node(self.scorer.mlp_model(torch.from_numpy(x_extr)), torch.from_numpy(x_extr), m_ones)[0])
        self.assertGreater(mlp_e, mlp_n)

        # Calibration thresholds strictly ordered P95 < P99 < P99.5 and match Validation scores in anomaly_scores.parquet
        val_sage = self.scores_df.loc[self.scores_df["split"] == "val", "graphsage_ae_score"].to_numpy()
        c_sage = self.cal_doc["models"]["graphsage_autoencoder"]
        self.assertLess(c_sage["p95_broad_alert"], c_sage["p99_high_priority"])
        self.assertLess(c_sage["p99_high_priority"], c_sage["p99_5_extreme_structural"])
        self.assertAlmostEqual(c_sage["p99_high_priority"], float(np.percentile(val_sage, 99.0)), places=6)

    def test_06_reproducibility_offline_online_equivalence_and_live_guards(self) -> None:
        """Verify zero training-serving skew between batch and online 2-hop scorer, plus mempool/coinbase guards."""
        split_by_block = {int(r["block_height"]): str(r["split"]) for r in self.split_man["block_assignments"]}
        bundle = build_causal_pyg_graph(self.tx_df, self.ft_df, self.ed_df, self.preproc, split_by_block)

        test_rows = self.scores_df[self.scores_df["split"] == "test"].head(5)
        for _, r in test_rows.iterrows():
            txid = str(r["txid"])
            online_res = self.scorer.score_2hop_causal_subgraph(
                target_txid=txid,
                node_features_df=self.ft_df,
                node_meta_df=bundle.node_df,
                dedup_edges_df=bundle.dedup_edges_df,
            )
            self.assertAlmostEqual(
                online_res["scores"]["isolation_forest"]["raw_score"], float(r["iforest_score"]), places=6
            )
            self.assertAlmostEqual(
                online_res["scores"]["mlp_autoencoder"]["raw_score"], float(r["mlp_ae_score"]), places=5
            )
            self.assertAlmostEqual(
                online_res["scores"]["graphsage_autoencoder"]["raw_score"], float(r["graphsage_ae_score"]), places=5
            )

        # Guard 1: Unconfirmed mempool TXID must be rejected cleanly!
        sess_unconf = MagicMock()
        unconf_id = "a" * 64
        r_mock = MagicMock()
        r_mock.status_code = 200
        r_mock.json.return_value = {
            "txid": unconf_id,
            "version": 2,
            "locktime": 0,
            "size": 140,
            "weight": 560,
            "fee": 500,
            "vin": [{"txid": "b" * 64, "vout": 0, "is_coinbase": False, "prevout": {"value": 10000}, "sequence": 1}],
            "vout": [{"value": 9500, "scriptpubkey_type": "v0_p2wpkh"}],
            "status": {"confirmed": False},
        }
        sess_unconf.get.return_value = r_mock
        mock_client = CollectorHTTPClient(session=sess_unconf, min_request_interval_seconds=0.0, sleep_fn=lambda _: None)
        with self.assertRaises(UnconfirmedMempoolTxRejectedError):
            self.scorer.score_live_confirmed_txid(unconf_id, client=mock_client)

        # Guard 2: Coinbase TXID must be rejected cleanly!
        cb_id = str(self.tx_df.loc[self.tx_df["is_coinbase"] == 1, "txid"].iloc[0])
        with self.assertRaises(CoinbaseCohortRejectedError):
            self.scorer.score_2hop_causal_subgraph(cb_id, self.ft_df, bundle.node_df, bundle.dedup_edges_df)

    def test_07_elliptic_models_and_xai_artifacts_untouched(self) -> None:
        """Verify frozen Elliptic Tri-Fusion, RF+BiDir-GraphSAGE, and Week 5 XAI bundles remain 100% untouched."""
        reg = json.loads((ROOT / "results" / "final_model" / "manifests" / "final_model_registry.json").read_text(encoding="utf-8"))
        self.assertEqual(reg["official_final_model"]["family_bundle_id"], "final-tri_fusion-5seeds-8c6b4a519c6a")
        self.assertEqual(reg["comparison_model"]["family_bundle_id"], "final-rf_bidir_sage-5seeds-161bc1e2349f")
        w5_man = ROOT / "results" / "week5_xai" / "verified_models" / "model_bundle_manifest.json"
        self.assertEqual(_sha256(w5_man), reg["preserved_legacy_xai_bundle"]["manifest_sha256"])


if __name__ == "__main__":
    unittest.main()
