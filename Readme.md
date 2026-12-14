# BlockGuard AI — Dual-Branch GNN & Explainable AI for Bitcoin Transaction Analysis

**BlockGuard AI** is a dual-branch Graph Neural Network (GNN) and Explainable AI (XAI) platform for Bitcoin transaction forensics and real-time structural anomaly monitoring.

## Architecture Overview

BlockGuard AI strictly separates two independent AI branches to prevent semantic conflation between labeled AML classification and unlabeled structural anomaly scoring:

1. **Branch A — Elliptic Research (Supervised Classification)**
   - **Dataset:** Elliptic Bitcoin Transaction Graph (`203,769` nodes, `234,355` directed edges, `49` time steps), using leak-resistant `NoTS-165` features and a strict 3-way temporal split (`Train: 1–30`, `Validation: 31–34`, `Historical Test: 35–49`) across 5 random seeds (`42, 100, 777, 999, 2024`).
   - **Official Model (`Tri-Fusion`):** Validation-selected probability fusion of `RF Tuned`, `XGBoost Tuned`, and `BiDir-GraphSAGE` (`Validation Illicit F1 = 0.9848 ± 0.0006`, `Historical Test Illicit F1 = 0.8149 ± 0.0092`, `Test Precision = 0.9290 ± 0.0278`).
   - **Comparison Model (`RF + BiDir-GraphSAGE`):** `Historical Test Illicit F1 = 0.8235 ± 0.0038`, `Test Precision = 0.9721 ± 0.0110` (cuts pre-drift false positives substantially at comparable recall).
   - **Audited XAI:** Probability-space RF/XGB `TreeSHAP`, `BiDir-GraphSAGE Feature IG` (`3.03×` random), and `Directional Edge IG` (`2.58×` random, `93.75%` win rate on `n = 32` validation nodes; `GNNExplainer` rejected at `0.43×`).

2. **Branch B — Real Bitcoin Intelligence (Unsupervised Graph Anomaly Detection)**
   - **Dataset:** Self-collected Bitcoin Mainnet causal UTXO graph (`63,832` confirmed target transactions across 16 blocks / 12.111 days, `117,370` nodes, `115,654` causal edges, `26` observable non-coinbase features) via Esplora API (`mempool.space` / `blockstream.info`).
   - **Model:** `Causal GraphSAGE Attribute Autoencoder` (`12,906` parameters, Masked MSE anomaly score calibrated on Validation `P95 / P99 / P99.5` percentiles), benchmarked alongside `Isolation Forest` and `MLP Autoencoder`.
   - **Audited XAI:** 26-feature reconstruction decomposition, `Integrated Gradients FixedRef` (`7.15×` random, `100%` win rate), `Isolation Forest PermutationSHAP` (`3.58×`), and `Causal Edge IG` *(reference-level)*.
   - **Live Monitoring:** Asynchronous Windows background daemon (`Collector → SQLite WAL → Inference Worker → Alert & XAI Worker → Streamlit UI`) with `Start / Pause / Resume / Stop` lifecycle controls.

## Repository Structure

```text
Elliptic-GNN/
├── app.py                        # Streamlit entry point (BlockGuard AI 7-page UI)
├── web/                          # Minimal Dark UI pages, theme, 2D/3D Plotly graph renderers
├── bitcoin_data/                 # Historical & live Mainnet collectors, SQLite WAL storage
├── bitcoin_anomaly/              # Causal UTXO graph, Causal GraphSAGE AE, inference pipeline
├── bitcoin_monitor/              # Independent live monitoring service & alert engine
├── phase5_xai/                   # Audited XAI pipelines (SHAP, IG, Directional/Causal Edge IG)
├── results/                      # Frozen model bundles (SHA256), ablation tables, XAI reports
├── paper_figures/                # High-resolution (300 DPI) paper figures
├── figures/                      # Exploratory & research figures
├── tests/                        # Automated unit & regression test suite
├── requirements.txt              # Core Python dependencies
└── requirements-web.txt          # Streamlit web UI dependencies
```

## Quick Start

### 1. Install Dependencies
```bash
pip install -r requirements.txt
pip install -r requirements-web.txt
```

### 2. Launch BlockGuard AI Web Dashboard
```bash
streamlit run app.py
```
Open `http://localhost:8501` in your browser. The sidebar provides 7 integrated modules:
1. **Tổng quan** — Real-time KPIs, time-range filters (`1h / 24h / 7d`), quick monitoring start, recent alerts.
2. **Phân tích giao dịch** — Live Bitcoin Mainnet TXID scoring + XAI & Elliptic Research inference + XAI.
3. **Giám sát trực tiếp** — Live monitoring daemon (`Start / Pause / Resume / Stop`), heartbeat, throughput & queue charts.
4. **Cảnh báo** — Alert triage table (`P95 / P99 / P99.5`) with review status and direct XAI drill-down.
5. **Mạng lưới giao dịch** — Interactive **2D & 3D (`Scatter3d`)** network explorer (local 2-hop, block/time-step overview, global anomaly map).
6. **Nghiên cứu mô hình** — Verified Elliptic metrics, Weber et al. comparison, ablation study, XAI fidelity audit, legacy archive.
7. **Cài đặt** — SHA256 model integrity check, API health, service status, and resource telemetry.

### 3. Run Regression Tests
```bash
python -m unittest discover -s tests -v
```
