"""Stage 1 Audit: Data splits, class mapping, feature distributions, graph homophily, and leakage checks."""
from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data_loader import load_elliptic_data


OUT_DIR = Path(__file__).resolve().parent


def main() -> None:
    data, df, df_edges = load_elliptic_data(str(ROOT / "data"), feature_mode="AF")
    x = data.x.numpy()
    y = data.y.numpy()
    ts = data.time_steps.numpy()
    edges = data.edge_index.numpy()

    train_m = data.train_mask.numpy()
    val_m = data.val_mask.numpy()
    test_m = data.test_mask.numpy()

    # 1. Check split disjointness & exact counts
    assert not np.any(train_m & val_m)
    assert not np.any(train_m & test_m)
    assert not np.any(val_m & test_m)
    assert ts[train_m].max() == 30 and ts[train_m].min() == 1
    assert ts[val_m].min() == 31 and ts[val_m].max() == 34
    assert ts[test_m].min() == 35 and ts[test_m].max() == 49

    def split_stats(mask: np.ndarray, all_ts_mask: np.ndarray) -> dict:
        y_sub = y[mask]
        n_ill = int((y_sub == 1).sum())
        n_lic = int((y_sub == 0).sum())
        n_unk = int((y[all_ts_mask] == -1).sum())
        return {
            "total_nodes": int(all_ts_mask.sum()),
            "labeled_nodes": int(mask.sum()),
            "illicit": n_ill,
            "licit": n_lic,
            "unknown": n_unk,
            "illicit_pct_of_labeled": round(100.0 * n_ill / max(n_ill + n_lic, 1), 3),
        }

    splits = {
        "train_1_30": split_stats(train_m, ts <= 30),
        "val_31_34": split_stats(val_m, (ts >= 31) & (ts <= 34)),
        "test_35_49": split_stats(test_m, ts >= 35),
        "test_pre_drift_35_42": split_stats(test_m & (ts <= 42), (ts >= 35) & (ts <= 42)),
        "test_post_drift_43_49": split_stats(test_m & (ts >= 43), ts >= 43),
    }

    # 2. Check cross-timestep edges (temporal leakage via graph edges)
    src, dst = edges[0], edges[1]
    cross_ts_edges = int((ts[src] != ts[dst]).sum())

    # 3. Check column 0 (time_step) & outlier explosion under StandardScaler fit on Train labeled
    scaler_labeled = StandardScaler().fit(x[train_m])
    scaler_all_train_nodes = StandardScaler().fit(x[ts <= 30])

    z_train = scaler_labeled.transform(x[train_m])
    z_val = scaler_labeled.transform(x[val_m])
    z_test = scaler_labeled.transform(x[test_m])

    # Check NaN / Inf
    has_nan = bool(np.isnan(x).any() or np.isinf(x).any())

    # Graph structure & homophily on Train+Val (t <= 34) ONLY (do not inspect Test labels for design!)
    train_val_edge_mask = (ts[src] <= 34) & (ts[dst] <= 34)
    tv_src, tv_dst = src[train_val_edge_mask], dst[train_val_edge_mask]
    both_labeled_tv = (y[tv_src] != -1) & (y[tv_dst] != -1)
    same_label_rate_tv = float((y[tv_src[both_labeled_tv]] == y[tv_dst[both_labeled_tv]]).mean())

    # Check how many labeled nodes in Train+Val have in-degree=0 vs out-degree=0
    in_deg = np.bincount(dst, minlength=len(y))
    out_deg = np.bincount(src, minlength=len(y))
    tv_labeled = train_m | val_m
    zero_in_pct = float((in_deg[tv_labeled] == 0).mean() * 100.0)
    zero_out_pct = float((out_deg[tv_labeled] == 0).mean() * 100.0)
    zero_both_pct = float(((in_deg[tv_labeled] == 0) & (out_deg[tv_labeled] == 0)).mean() * 100.0)

    # Per-timestep illicit counts across 1..34 (Train + Val)
    per_ts_tv = []
    for t in range(1, 35):
        m = (ts == t) & (y != -1)
        per_ts_tv.append({
            "time_step": t,
            "labeled": int(m.sum()),
            "illicit": int((y[m] == 1).sum()),
            "licit": int((y[m] == 0).sum()),
            "illicit_rate": round(float((y[m] == 1).mean()), 4),
        })

    audit_summary = {
        "has_nan_or_inf": has_nan,
        "feature_col_0_is_time_step": bool(np.array_equal(x[:, 0].astype(int), ts)),
        "cross_timestep_edges_count": cross_ts_edges,
        "splits": splits,
        "zscore_extremes_under_train_scaler": {
            "col0_time_step_train_range": [round(float(z_train[:, 0].min()), 3), round(float(z_train[:, 0].max()), 3)],
            "col0_time_step_val_range": [round(float(z_val[:, 0].min()), 3), round(float(z_val[:, 0].max()), 3)],
            "col0_time_step_test_range": [round(float(z_test[:, 0].min()), 3), round(float(z_test[:, 0].max()), 3)],
            "other_features_max_abs_z_train": round(float(np.abs(z_train[:, 1:]).max()), 2),
            "other_features_max_abs_z_val": round(float(np.abs(z_val[:, 1:]).max()), 2),
            "other_features_max_abs_z_test": round(float(np.abs(z_test[:, 1:]).max()), 2),
            "pct_val_nodes_with_any_z_gt_10": round(float((np.abs(z_val[:, 1:]).max(axis=1) > 10).mean() * 100), 2),
            "pct_test_nodes_with_any_z_gt_10": round(float((np.abs(z_test[:, 1:]).max(axis=1) > 10).mean() * 100), 2),
        },
        "graph_diagnostics_train_val_only": {
            "edge_homophily_both_labeled": round(same_label_rate_tv, 4),
            "pct_labeled_nodes_zero_in_degree_directed": round(zero_in_pct, 2),
            "pct_labeled_nodes_zero_out_degree_directed": round(zero_out_pct, 2),
            "pct_labeled_nodes_isolated_undirected": round(zero_both_pct, 2),
        },
        "train_val_per_timestep": per_ts_tv,
    }

    (OUT_DIR / "stage1_audit_summary.json").write_text(
        json.dumps(audit_summary, indent=2), encoding="utf-8"
    )
    print(json.dumps({k: v for k, v in audit_summary.items() if k != "train_val_per_timestep"}, indent=2))


if __name__ == "__main__":
    main()
