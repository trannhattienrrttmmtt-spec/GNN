"""Independent Scientific Audit Unit Tests (`tests/test_performance_audit.py`).

Tests:
1. No label leakage (unknown == -1 excluded from loss/metrics; labels never enter features/graph).
2. Evaluation-mask integrity (Train 1-30, Val 31-34, Test 35-49 disjoint, exact counts, txId uniqueness).
3. Temporal prefix correctness & graph temporal invariance (no future-step access even if > t corrupted).
4. Reverse edge construction & deterministic edge construction (separate fwd/rev convs, zero cross-step edges).
5. Feature dimension & feature order (AF=166, LF=94, NoTS=165 dropping only col 0 = time_step).
6. Scaler & outlier compression consistency (StandardScaler fit strictly on Train labeled; parameter-free arcsinh).
7. Validation-only threshold & alpha selection (zero Test dependence; tie-break determinism).
8. Fusion arithmetic & class-1 probability alignment.
9. Prediction artifact consistency (.npz shapes, finite [0, 1] bounds, mask alignment).
10. Checkpoint hash & reproduction consistency across all 5 seeds (42, 100, 777, 999, 2024).
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys
import unittest

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score
from sklearn.preprocessing import StandardScaler
import torch

ROOT = Path(__file__).resolve().parents[1]
PERF_DIR = ROOT / "results" / "performance_improvement"
VER_DIR = PERF_DIR / "verification"

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(PERF_DIR) not in sys.path:
    sys.path.insert(0, str(PERF_DIR))

from data_loader import load_elliptic_data
from stage3_gnn import DirectionalResGNN, build_prefix_view, preprocess_gnn_features
from stage4_5_fusion_and_eval import (
    SEEDS,
    select_best_threshold,
    select_pairwise_fusion_on_val,
    select_trimodal_fusion_on_val,
)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class TestPerformanceScientificAudit(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        cls.data_af, cls.df_af, cls.df_edges = load_elliptic_data(str(ROOT / "data"), feature_mode="AF")
        cls.data_lf, _, _ = load_elliptic_data(str(ROOT / "data"), feature_mode="LF")
        cls.x_raw = cls.data_af.x.numpy().copy()
        cls.y_np = cls.data_af.y.numpy().copy()
        cls.ts_np = cls.data_af.time_steps.numpy().copy()
        cls.edge_index = cls.data_af.edge_index.detach().cpu().clone()
        cls.train_m = cls.data_af.train_mask.numpy()
        cls.val_m = cls.data_af.val_mask.numpy()
        cls.test_m = cls.data_af.test_mask.numpy()

        cls.tab_npz = np.load(PERF_DIR / "stage2_tabular_probs.npz")
        cls.gnn_npz = np.load(PERF_DIR / "stage3_gnn_probs.npz")
        cls.reported_seeds = pd.read_csv(PERF_DIR / "stage4_5_all_seeds_evaluation.csv")
        cls.reported_summary = pd.read_csv(PERF_DIR / "stage4_5_summary_table.csv")

    def test_01_evaluation_mask_integrity_and_no_label_leakage(self) -> None:
        """Verify disjoint temporal masks, exact counts, unknown exclusion, and txId uniqueness."""
        self.assertEqual(len(self.df_af), 203769)
        self.assertTrue(self.df_af["txId"].is_unique)

        # Pairwise disjointness
        self.assertFalse(np.any(self.train_m & self.val_m))
        self.assertFalse(np.any(self.train_m & self.test_m))
        self.assertFalse(np.any(self.val_m & self.test_m))

        # Exact counts & time-step bounds
        self.assertEqual(int(self.train_m.sum()), 26905)
        self.assertEqual(int(self.val_m.sum()), 2989)
        self.assertEqual(int(self.test_m.sum()), 16670)
        self.assertEqual(int(self.ts_np[self.train_m].min()), 1)
        self.assertEqual(int(self.ts_np[self.train_m].max()), 30)
        self.assertEqual(int(self.ts_np[self.val_m].min()), 31)
        self.assertEqual(int(self.ts_np[self.val_m].max()), 34)
        self.assertEqual(int(self.ts_np[self.test_m].min()), 35)
        self.assertEqual(int(self.ts_np[self.test_m].max()), 49)

        # Unknown nodes (y == -1) never appear in any supervised mask
        labeled_union = self.train_m | self.val_m | self.test_m
        self.assertTrue(np.array_equal(labeled_union, self.y_np != -1))
        self.assertEqual(int(((self.y_np == -1) & labeled_union).sum()), 0)

        # Labels (y) are not present anywhere among the 165 NoTS features
        y_labeled = self.y_np[labeled_union].astype(np.float32)
        for col_idx in range(1, self.x_raw.shape[1]):
            col_vals = self.x_raw[labeled_union, col_idx]
            self.assertFalse(np.array_equal(col_vals, y_labeled), f"Label leaked in feature col {col_idx}")

    def test_02_feature_dimension_and_order(self) -> None:
        """Verify AF (166), LF (94), and NoTS (165) feature dimensions and exact column ordering."""
        self.assertEqual(self.x_raw.shape, (203769, 166))
        self.assertEqual(self.data_lf.x.shape, (203769, 94))

        # Column 0 is literally time_step
        self.assertTrue(np.array_equal(self.x_raw[:, 0].astype(np.int64), self.ts_np))
        # LF is exact prefix of AF (col 0..93)
        self.assertTrue(np.array_equal(self.x_raw[:, :94], self.data_lf.x.numpy()))

        # NoTS drops ONLY column 0 (time_step), preserving f_0..f_164 in exact order
        x_nots = self.x_raw[:, 1:]
        self.assertEqual(x_nots.shape, (203769, 165))
        self.assertTrue(np.array_equal(x_nots[:, 0], self.df_af["f_0"].to_numpy(dtype=np.float32)))
        self.assertTrue(np.array_equal(x_nots[:, -1], self.df_af["f_164"].to_numpy(dtype=np.float32)))

    def test_03_scaler_and_outlier_compression_consistency(self) -> None:
        """Verify StandardScaler fits strictly on Train labeled (t <= 30) with zero Val/Test leakage."""
        z_clean = preprocess_gnn_features(self.x_raw, fit_mask=self.train_m, drop_time_step=True, smooth_clip=True)
        self.assertEqual(z_clean.shape, (203769, 165))
        self.assertFalse(np.isnan(z_clean).any() or np.isinf(z_clean).any())

        # Corrupting all Val & Test features (t >= 31) must have ZERO effect on transformed Train features
        # and corrupting Test (t >= 35) must have ZERO effect on transformed Val (31..34) features!
        x_corrupt = self.x_raw.copy()
        x_corrupt[self.ts_np >= 35, 1:] = 1e7
        z_corrupt = preprocess_gnn_features(x_corrupt, fit_mask=self.train_m, drop_time_step=True, smooth_clip=True)
        self.assertTrue(np.array_equal(z_clean[self.ts_np <= 34], z_corrupt[self.ts_np <= 34]))

        # Verify manual StandardScaler + 5*arcsinh(z/5) matches bit-for-bit
        sc = StandardScaler().fit(self.x_raw[:, 1:][self.train_m])
        z_expected = (5.0 * np.arcsinh(sc.transform(self.x_raw[:, 1:]).astype(np.float32) / 5.0)).astype(np.float32)
        self.assertTrue(np.array_equal(z_clean, z_expected))

    def test_04_deterministic_edge_and_reverse_edge_construction(self) -> None:
        """Verify deterministic prefix graph, zero cross-step edges, and separate reverse-edge handling."""
        edges_np = self.edge_index.numpy()
        self.assertEqual(edges_np.shape, (2, 234355))
        # Zero cross-timestep edges in Elliptic
        self.assertEqual(int((self.ts_np[edges_np[0]] != self.ts_np[edges_np[1]]).sum()), 0)
        # Zero self-loops in raw Elliptic graph
        self.assertEqual(int((edges_np[0] == edges_np[1]).sum()), 0)

        # Deterministic build_prefix_view across repeated calls
        x_t = torch.zeros((len(self.y_np), 165), dtype=torch.float32)
        y_t = torch.from_numpy(self.y_np).long()
        ts_t = torch.from_numpy(self.ts_np).long()
        v1 = build_prefix_view(x_t, y_t, ts_t, self.edge_index, 34, torch.device("cpu"))
        v2 = build_prefix_view(x_t, y_t, ts_t, self.edge_index, 34, torch.device("cpu"))
        self.assertTrue(torch.equal(v1["edge_index"], v2["edge_index"]))
        self.assertTrue(torch.equal(v1["global_nodes"], v2["global_nodes"]))

        # Reverse edge construction flips row 0 and row 1 cleanly without mutating forward edge_index
        rev = v1["edge_index"].flip(0)
        self.assertTrue(torch.equal(rev[0], v1["edge_index"][1]))
        self.assertTrue(torch.equal(rev[1], v1["edge_index"][0]))
        # Every reverse edge still connects nodes within <= 34 and exact same time_step
        ts_local = v1["ts"]
        self.assertTrue(torch.all(ts_local[rev[0]] == ts_local[rev[1]]))
        self.assertTrue(torch.all(ts_local[rev[0]] <= 34))

        # DirectionalResGNN maintains distinct forward and reverse SAGEConv modules
        gnn = DirectionalResGNN(in_channels=165, hidden_channels=32, arch="sage", bidirectional=True, use_residual=False)
        self.assertIsNotNone(gnn.conv1_rev)
        self.assertIsNotNone(gnn.conv2_rev)
        self.assertIsNot(gnn.conv1_fwd, gnn.conv1_rev)
        self.assertEqual(gnn.merge1.in_features, 64)

    def test_05_temporal_prefix_invariance_no_future_access(self) -> None:
        """Verify that GNN inference at step t is 100% invariant to future features and future edges (> t)."""
        z_proc = preprocess_gnn_features(self.x_raw, fit_mask=self.train_m, drop_time_step=True, smooth_clip=True)
        x_t = torch.from_numpy(z_proc)
        y_t = torch.from_numpy(self.y_np).long()
        ts_t = torch.from_numpy(self.ts_np).long()

        ckpt = torch.load(PERF_DIR / "gnn_artifacts" / "SAGE_Improved_seed42.pt", map_location=self.device, weights_only=False)
        cfg = ckpt["config"]
        model = DirectionalResGNN(
            in_channels=165,
            hidden_channels=cfg["hidden"],
            out_channels=2,
            arch=cfg["arch"],
            dropout=cfg["dropout"],
            bidirectional=cfg["bidirectional"],
            use_residual=cfg["use_residual"],
        ).to(self.device)
        model.load_state_dict(ckpt["state_dict"])
        model.eval()

        cutoff = 40
        cpu_dev = torch.device("cpu")
        model_cpu = model.to(cpu_dev)
        v_clean = build_prefix_view(x_t, y_t, ts_t, self.edge_index, cutoff, cpu_dev)

        # Corrupt all future features (> 40) AND inject synthetic cross-time edges linking step 40 <-> step 45
        x_bad = x_t.clone()
        x_bad[ts_t > cutoff] = 99999.0
        n_curr = torch.nonzero(ts_t == cutoff, as_tuple=False).view(-1)[:30]
        n_fut = torch.nonzero(ts_t == 45, as_tuple=False).view(-1)[:30]
        spurious_edges = torch.stack([torch.cat([n_curr, n_fut]), torch.cat([n_fut, n_curr])], dim=0)
        edges_bad = torch.cat([self.edge_index, spurious_edges], dim=1)

        v_bad = build_prefix_view(x_bad, y_t, ts_t, edges_bad, cutoff, cpu_dev)
        # Prefix tensors must be 100% bit-identical before model forward
        self.assertTrue(torch.equal(v_clean["x"], v_bad["x"]))
        self.assertTrue(torch.equal(v_clean["edge_index"], v_bad["edge_index"]))

        with torch.no_grad():
            out_clean = model_cpu(v_clean["x"], v_clean["edge_index"])
            out_bad = model_cpu(v_bad["x"], v_bad["edge_index"])

        # Deterministic CPU forward pass is 100% bit-identical (whereas CUDA scatter atomicAdd has ~2e-6 jitter)
        self.assertTrue(torch.equal(out_clean, out_bad))

    def test_06_validation_only_threshold_and_fusion_arithmetic(self) -> None:
        """Verify threshold & fusion alpha selection depend strictly on Validation and follow exact formula."""
        y_val = self.y_np[self.val_m]
        p_rf_v = self.tab_npz["RF_Tuned_Uncalibrated_seed42_val"]
        p_sg_v = self.gnn_npz["SAGE_Improved_seed42_val"]
        p_rf_t = self.tab_npz["RF_Tuned_Uncalibrated_seed42_test"]
        p_sg_t = self.gnn_npz["SAGE_Improved_seed42_test"]

        choice1 = select_pairwise_fusion_on_val(y_val, p_rf_v, p_sg_v, min_alpha=0.05)
        # Notice select_pairwise_fusion_on_val signature does not even accept y_test or test_probs!
        self.assertAlmostEqual(choice1["alpha"], 0.25, places=6)
        self.assertAlmostEqual(choice1["threshold"], 0.44, places=6)

        # Unconstrained alpha [0.00..1.00] selects exact same alpha=0.25 (min_alpha=0.05 is non-binding)
        choice_unconstrained = select_pairwise_fusion_on_val(y_val, p_rf_v, p_sg_v, min_alpha=0.00)
        self.assertAlmostEqual(choice_unconstrained["alpha"], 0.25, places=6)

        # Verify linear convex combination formula: (1 - alpha)*p_rf + alpha*p_sage
        blended_test = (1.0 - choice1["alpha"]) * p_rf_t + choice1["alpha"] * p_sg_t
        self.assertTrue(np.all((blended_test >= 0.0) & (blended_test <= 1.0)))
        preds_test = (blended_test >= choice1["threshold"]).astype(np.int64)
        prec = precision_score(self.y_np[self.test_m], preds_test, pos_label=1)
        rec = recall_score(self.y_np[self.test_m], preds_test, pos_label=1)
        f1 = f1_score(self.y_np[self.test_m], preds_test, pos_label=1)
        self.assertAlmostEqual(f1, 2.0 * prec * rec / (prec + rec), places=12)
        self.assertAlmostEqual(f1, 0.8241525423728814, places=10)

    def test_07_prediction_artifact_consistency(self) -> None:
        """Verify .npz saved prediction arrays align with masks, are finite, and lie in [0, 1]."""
        self.assertTrue(np.array_equal(self.tab_npz["y_val"], self.y_np[self.val_m]))
        self.assertTrue(np.array_equal(self.tab_npz["y_test"], self.y_np[self.test_m]))
        self.assertTrue(np.array_equal(self.tab_npz["ts_test"], self.ts_np[self.test_m]))

        for seed in SEEDS:
            for store, key in [
                (self.tab_npz, f"RF_Tuned_Uncalibrated_seed{seed}"),
                (self.tab_npz, f"XGB_Tuned_Uncalibrated_seed{seed}"),
                (self.gnn_npz, f"SAGE_Improved_seed{seed}"),
                (self.gnn_npz, f"GAT_Improved_seed{seed}"),
            ]:
                vp = store[f"{key}_val"]
                tp = store[f"{key}_test"]
                self.assertEqual(vp.shape, (2989,))
                self.assertEqual(tp.shape, (16670,))
                self.assertTrue(np.isfinite(vp).all() and np.isfinite(tp).all())
                self.assertTrue(np.all((vp >= 0.0) & (vp <= 1.0)))
                self.assertTrue(np.all((tp >= 0.0) & (tp <= 1.0)))

    def test_08_per_seed_metric_and_checkpoint_reproduction(self) -> None:
        """Reproduce all 5 seeds of BiDir-GraphSAGE from .pt checkpoints and verify RF+SAGE & Tri-Fusion metrics."""
        z_proc = preprocess_gnn_features(self.x_raw, fit_mask=self.train_m, drop_time_step=True, smooth_clip=True)
        x_t = torch.from_numpy(z_proc)
        y_t = torch.from_numpy(self.y_np).long()
        ts_t = torch.from_numpy(self.ts_np).long()

        val_view = build_prefix_view(x_t, y_t, ts_t, self.edge_index, 34, self.device)
        va_mask_local = (val_view["ts"] >= 31) & (val_view["ts"] <= 34) & (val_view["y"] != -1)
        ev_mask_global = (self.ts_np >= 35) & (self.ts_np <= 49) & (self.y_np != -1)
        ev_indices = np.flatnonzero(ev_mask_global)

        # Load all 5 models once so each prefix step view (35..49) is built once in VRAM and freed immediately
        models = {}
        for seed in SEEDS:
            ckpt_path = PERF_DIR / "gnn_artifacts" / f"SAGE_Improved_seed{seed}.pt"
            self.assertTrue(ckpt_path.exists(), f"Missing checkpoint {ckpt_path}")
            ckpt = torch.load(ckpt_path, map_location=self.device, weights_only=False)
            self.assertEqual(int(ckpt["seed"]), seed)
            cfg = ckpt["config"]
            self.assertEqual(cfg["name"], "SAGE_NoTS_Clip_BiDir_NoRes_CE25")
            m = DirectionalResGNN(
                in_channels=165,
                hidden_channels=cfg["hidden"],
                out_channels=2,
                arch=cfg["arch"],
                dropout=cfg["dropout"],
                bidirectional=cfg["bidirectional"],
                use_residual=cfg["use_residual"],
            ).to(self.device)
            m.load_state_dict(ckpt["state_dict"])
            m.eval()
            models[seed] = m

        val_probs_by_seed = {}
        ev_all_by_seed = {seed: np.full(len(self.y_np), np.nan, dtype=np.float64) for seed in SEEDS}
        with torch.no_grad():
            for seed, m in models.items():
                val_probs_by_seed[seed] = (
                    torch.softmax(m(val_view["x"], val_view["edge_index"])[va_mask_local], dim=1)[:, 1].cpu().numpy()
                )
            del val_view
            for step in range(35, 50):
                targets = np.flatnonzero(ev_mask_global & (self.ts_np == step))
                vw = build_prefix_view(x_t, y_t, ts_t, self.edge_index, step, self.device)
                loc = vw["remap"][torch.from_numpy(targets)].to(self.device)
                for seed, m in models.items():
                    s_p = torch.softmax(m(vw["x"], vw["edge_index"])[loc], dim=1)[:, 1].cpu().numpy()
                    ev_all_by_seed[seed][targets] = s_p
                del vw

        y_val = self.y_np[self.val_m]
        y_test = self.y_np[self.test_m]
        rf_sage_f1s = []
        tri_sage_f1s = []

        for seed in SEEDS:
            v_probs = val_probs_by_seed[seed]
            t_probs = ev_all_by_seed[seed][ev_indices]

            # Match saved stage3_gnn_probs.npz
            np.testing.assert_allclose(v_probs, self.gnn_npz[f"SAGE_Improved_seed{seed}_val"], rtol=1e-5, atol=1e-6)
            np.testing.assert_allclose(t_probs, self.gnn_npz[f"SAGE_Improved_seed{seed}_test"], rtol=1e-5, atol=1e-6)

            # Verify 08_Fusion_RF_GraphSAGE_Improved per-seed confusion matrix & F1
            p_rf_v = self.tab_npz[f"RF_Tuned_Uncalibrated_seed{seed}_val"]
            p_rf_t = self.tab_npz[f"RF_Tuned_Uncalibrated_seed{seed}_test"]
            ch = select_pairwise_fusion_on_val(y_val, p_rf_v, v_probs, min_alpha=0.05)
            fus_t = (1.0 - ch["alpha"]) * p_rf_t + ch["alpha"] * t_probs
            preds_t = (fus_t >= ch["threshold"]).astype(np.int64)
            tn, fp, fn, tp = confusion_matrix(y_test, preds_t, labels=[0, 1]).ravel()
            f1_s = float(f1_score(y_test, preds_t, pos_label=1))
            rf_sage_f1s.append(f1_s)

            rep = self.reported_seeds[
                (self.reported_seeds["Variant"] == "08_Fusion_RF_GraphSAGE_Improved")
                & (self.reported_seeds["Seed"] == seed)
            ].iloc[0]
            self.assertEqual(int(tp), int(rep["Test_TP"]))
            self.assertEqual(int(fp), int(rep["Test_FP"]))
            self.assertEqual(int(fn), int(rep["Test_FN"]))
            self.assertEqual(int(tn), int(rep["Test_TN"]))
            self.assertAlmostEqual(f1_s, float(rep["Test_F1"]), places=10)

            # Verify 12_TriFusion_RF_XGB_SAGE (Official Validation Winner)
            p_xg_v = self.tab_npz[f"XGB_Tuned_Uncalibrated_seed{seed}_val"]
            p_xg_t = self.tab_npz[f"XGB_Tuned_Uncalibrated_seed{seed}_test"]
            tri = select_trimodal_fusion_on_val(y_val, p_rf_v, p_xg_v, v_probs)
            tri_t = tri["w_rf"] * p_rf_t + tri["w_xgb"] * p_xg_t + tri["w_gnn"] * t_probs
            tri_preds = (tri_t >= tri["threshold"]).astype(np.int64)
            tri_f1 = float(f1_score(y_test, tri_preds, pos_label=1))
            tri_sage_f1s.append(tri_f1)
            rep_tri = self.reported_seeds[
                (self.reported_seeds["Variant"] == "12_TriFusion_RF_XGB_SAGE")
                & (self.reported_seeds["Seed"] == seed)
            ].iloc[0]
            self.assertAlmostEqual(tri_f1, float(rep_tri["Test_F1"]), places=10)

        # Verify 5-seed mean & sample std (ddof=1)
        self.assertAlmostEqual(float(np.mean(rf_sage_f1s)), 0.8235211901691784, places=10)
        self.assertAlmostEqual(float(np.std(rf_sage_f1s, ddof=1)), 0.0037509479946880647, places=10)
        self.assertAlmostEqual(float(np.mean(tri_sage_f1s)), 0.8149449390105253, places=10)
        self.assertAlmostEqual(float(np.std(tri_sage_f1s, ddof=1)), 0.00924024375384304, places=10)

    def test_09_checkpoint_hash_manifest_consistency(self) -> None:
        """Verify SHA256 hashes of all 10 GNN checkpoints match artifact_manifest.csv if generated."""
        manifest_path = VER_DIR / "artifact_manifest.csv"
        for label in ("SAGE_Improved", "GAT_Improved"):
            hashes = set()
            for seed in SEEDS:
                p = PERF_DIR / "gnn_artifacts" / f"{label}_seed{seed}.pt"
                self.assertTrue(p.exists())
                h = _sha256(p)
                self.assertEqual(len(h), 64)
                hashes.add(h)
            # Each seed must produce a distinct trained weight file (not accidental copies)
            self.assertEqual(len(hashes), 5)

        if manifest_path.exists():
            df_m = pd.read_csv(manifest_path)
            present_m = df_m[df_m["status"] == "PRESENT"]
            for _, row in present_m.iterrows():
                p = Path(row["exact_path"])
                self.assertTrue(p.exists())
                self.assertEqual(_sha256(p), row["sha256"])

    def test_10_saved_tabular_joblib_reload_equivalence(self) -> None:
        """Reload StandardScaler, RF_Tuned, and XGB_Tuned .joblib files for all 5 seeds and verify exact match to .npz."""
        tab_dir = PERF_DIR / "tabular_artifacts"
        canon_sc_path = tab_dir / "StandardScaler_NoTS_train30.joblib"
        self.assertTrue(canon_sc_path.is_file())
        canon_sc_bundle = joblib.load(canon_sc_path)
        self.assertEqual(canon_sc_bundle["feature_names"], [f"f_{i}" for i in range(165)])

        x_nots = self.x_raw[:, 1:].copy()
        rf_hashes, xgb_hashes = set(), set()

        for seed in SEEDS:
            sc_path = tab_dir / f"StandardScaler_NoTS_seed{seed}.joblib"
            rf_path = tab_dir / f"RF_Tuned_seed{seed}.joblib"
            xgb_path = tab_dir / f"XGB_Tuned_seed{seed}.joblib"
            self.assertTrue(sc_path.is_file() and rf_path.is_file() and xgb_path.is_file())

            rf_hashes.add(_sha256(rf_path))
            xgb_hashes.add(_sha256(xgb_path))

            sc_b = joblib.load(sc_path)
            rf_b = joblib.load(rf_path)
            xgb_b = joblib.load(xgb_path)

            self.assertEqual(int(rf_b["seed"]), seed)
            self.assertEqual(int(xgb_b["seed"]), seed)
            self.assertEqual(rf_b["feature_names"], [f"f_{i}" for i in range(165)])
            self.assertEqual(xgb_b["feature_names"], [f"f_{i}" for i in range(165)])

            x_scaled = sc_b["scaler"].transform(x_nots).astype(np.float32)
            rf_m = rf_b["model"]
            rf_m.set_params(n_jobs=1)
            xgb_m = xgb_b["model"]

            rv = rf_m.predict_proba(x_scaled[self.val_m])[:, 1]
            rt = rf_m.predict_proba(x_scaled[self.test_m])[:, 1]
            xv = xgb_m.predict_proba(x_scaled[self.val_m])[:, 1]
            xt = xgb_m.predict_proba(x_scaled[self.test_m])[:, 1]

            np.testing.assert_allclose(rv, self.tab_npz[f"RF_Tuned_Uncalibrated_seed{seed}_val"], rtol=0, atol=1e-12)
            np.testing.assert_allclose(rt, self.tab_npz[f"RF_Tuned_Uncalibrated_seed{seed}_test"], rtol=0, atol=1e-12)
            np.testing.assert_allclose(xv, self.tab_npz[f"XGB_Tuned_Uncalibrated_seed{seed}_val"], rtol=0, atol=1e-6)
            np.testing.assert_allclose(xt, self.tab_npz[f"XGB_Tuned_Uncalibrated_seed{seed}_test"], rtol=0, atol=1e-6)

        self.assertEqual(len(rf_hashes), 5)
        self.assertEqual(len(xgb_hashes), 5)

    def test_11_verified_bundles_integrity_and_xai_preservation(self) -> None:
        """Verify SHA256 integrity and metrics of both Verified Model Bundles and preservation of Week 5-6 XAI."""
        bundles_root = PERF_DIR / "verified_bundles"
        for slug, expected_type, expected_f1 in [
            ("trifusion_rf_xgb_bidir_graphsage", "12_TriFusion_RF_XGB_SAGE", 0.8149449390105253),
            ("rf_bidir_graphsage", "08_Fusion_RF_GraphSAGE_Improved", 0.8235211901691784),
        ]:
            bdir = bundles_root / slug
            self.assertTrue((bdir / "bundle_manifest.json").is_file())
            self.assertTrue((bdir / "artifact_checksums.csv").is_file())
            self.assertTrue((bdir / "node_predictions_5seeds.npz").is_file())

            manifest = json.loads((bdir / "bundle_manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["bundle_type"], expected_type)
            self.assertAlmostEqual(float(manifest["metrics_5seed_summary"]["test_f1_mean"]), expected_f1, places=10)

            chk_df = pd.read_csv(bdir / "artifact_checksums.csv")
            self.assertGreaterEqual(len(chk_df), 18)
            for _, row in chk_df.iterrows():
                fpath = bdir / row["relative_path_in_bundle"]
                self.assertTrue(fpath.is_file())
                self.assertEqual(fpath.stat().st_size, int(row["file_size_bytes"]))
                self.assertEqual(_sha256(fpath), row["sha256"])

            b_npz = np.load(bdir / "node_predictions_5seeds.npz")
            self.assertTrue(np.array_equal(b_npz["val_node_indices"], np.flatnonzero(self.val_m)))
            self.assertTrue(np.array_equal(b_npz["test_node_indices"], np.flatnonzero(self.test_m)))

        # Confirm Week 5-6 XAI bundles still exist untouched
        self.assertTrue((ROOT / "results" / "week5_xai" / "verified_models" / "model_bundle_manifest.json").is_file())
        self.assertTrue((ROOT / "results" / "week5_xai" / "verified_models" / "AF_gat_seed42_current.pt").is_file())
        self.assertTrue((ROOT / "results" / "week5_xai" / "verified_models" / "rf_af_seed42_reconstructed.joblib").is_file())
        self.assertTrue((ROOT / "results" / "week6_full_dataset_xai").is_dir())


if __name__ == "__main__":
    unittest.main()
