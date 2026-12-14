# -*- coding: utf-8 -*-
"""Unsupervised Real Bitcoin Mainnet Graph Anomaly Detection Package (`bitcoin_anomaly`).

Implements Phase 3 (Dataset Audit, Multi-Day Expansion, EDA, Temporal Split,
Train-Only Preprocessing, Causal UTXO PyG Graph) and Phase 4 (Isolation Forest,
MLP Autoencoder, GraphSAGE Attribute Autoencoder, Unsupervised Calibration,
Controlled GNN Ablation across 5 seeds, and Zero-Skew Live Inference).

Strictly separated from Elliptic dataset, supervised AML labels, and Elliptic models.
"""
from __future__ import annotations

__version__ = "1.0.0"
