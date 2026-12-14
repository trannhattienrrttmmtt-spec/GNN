from __future__ import annotations

from pathlib import Path
import threading
from typing import Dict

import pandas as pd
import streamlit as st
from sklearn.preprocessing import StandardScaler

from data_loader import load_elliptic_data

_TELEMETRY_LOCK = threading.Lock()
_LOAD_COUNTERS: Dict[str, int] = {
    "elliptic_dataset": 0,
    "elliptic_runtime": 0,
    "elliptic_shap_explainers": 0,
    "btc_scorer": 0,
    "btc_online_explainer": 0,
    "legacy_xai_index": 0,
}


def increment_load_counter(name: str) -> int:
    with _TELEMETRY_LOCK:
        _LOAD_COUNTERS[name] = int(_LOAD_COUNTERS.get(name, 0)) + 1
        return _LOAD_COUNTERS[name]


def get_runtime_load_counters() -> Dict[str, int]:
    with _TELEMETRY_LOCK:
        return dict(_LOAD_COUNTERS)


def reset_runtime_load_counters() -> None:
    with _TELEMETRY_LOCK:
        for k in list(_LOAD_COUNTERS.keys()):
            _LOAD_COUNTERS[k] = 0


def load_dataset(data_dir="data", feature_mode="AF"):
    """Load the project's real dataset and attach explicit transaction mapping."""
    data, transactions, edges = load_elliptic_data(data_dir, feature_mode=feature_mode)
    transactions = transactions.reset_index(drop=True)
    transactions["node_index"] = range(len(transactions))
    tx_to_node = {int(tx_id): int(i) for i, tx_id in enumerate(transactions["txId"])}
    return data, transactions, edges, tx_to_node


@st.cache_resource(show_spinner=False)
def get_cached_elliptic_dataset(data_dir: str = "data", feature_mode: str = "AF"):
    """Single shared cached Elliptic dataset loader across all pages and services."""
    increment_load_counter("elliptic_dataset")
    return load_dataset(str(data_dir), feature_mode=feature_mode)


def standardize_for_gnn(data, mean=None, scale=None):
    """Match run_gnn.get_pyg_data: fit StandardScaler on Train nodes only."""
    import torch

    x_np = data.x.detach().cpu().numpy()
    if mean is not None and scale is not None:
        mean_np = mean.detach().cpu().numpy() if torch.is_tensor(mean) else mean
        scale_np = scale.detach().cpu().numpy() if torch.is_tensor(scale) else scale
        if len(mean_np) != x_np.shape[1] or len(scale_np) != x_np.shape[1]:
            raise ValueError("Scaler metadata không khớp số chiều feature.")
        scale_np = scale_np.copy()
        scale_np[scale_np == 0] = 1.0
        return torch.tensor((x_np - mean_np) / scale_np, dtype=torch.float32), None
    scaler = StandardScaler()
    train_mask = data.train_mask.detach().cpu().numpy()
    scaler.fit(x_np[train_mask])
    return torch.tensor(scaler.transform(x_np), dtype=torch.float32), scaler


def results_files(results_dir="results"):
    return sorted(Path(results_dir).glob("*.csv"))


@st.cache_data(show_spinner=False)
def load_comparison_results(results_dir="results"):
    """Read only recorded experiment CSV files; never synthesize model scores."""
    frames = []
    for path in results_files(results_dir):
        try:
            frame = pd.read_csv(path)
        except (OSError, UnicodeDecodeError, pd.errors.ParserError):
            continue
        if "Model" not in frame.columns:
            continue
        frame["Result_Source"] = path.name
        frames.append(frame)
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True, sort=False)


def label_name(label):
    return {1: "Illicit", 0: "Licit", -1: "Unknown"}.get(int(label), "Unknown")
