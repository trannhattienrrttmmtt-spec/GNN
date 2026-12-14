# PHASE 7 — KNOWN LIMITATIONS & OPERATIONAL BOUNDARIES

1. **Unsupervised Bitcoin Mainnet Branch Has No Ground-Truth AML Labels**:
   - The `bitcoin-mainnet-utxo-gad-v3.0-multiday` model (`Causal GraphSAGE Autoencoder`) measures structural/statistical rarity relative to the frozen Validation distribution (`P95 = 0.1651`, `P99 = 0.3608`, `P99.5 = 0.5484`).
   - Validation percentiles and alert severities (`Bất thường`, `Bất thường cao`, `Bất thường rất cao`) are **technical anomaly indicators**, NOT AML/illicit probabilities and NOT False Positive Rates.
2. **Public Esplora API Rate Limits (`mempool.space` / `blockstream.info`)**:
   - Live collection enforces a safe `min_request_interval_seconds >= 0.25s` and bounded per-cycle page budgets (`max_mempool_txs_per_cycle=8`, `max_block_pages_per_cycle=2`).
   - Consequently, the monitor samples recent mempool transactions and paginated confirmed blocks rather than ingesting 100% of global Bitcoin throughput.
3. **Context Coverage Skew in Short Monitoring Windows**:
   - In the multi-day v3.0 training corpus, a larger fraction of 1-hop parent transactions exist as `full` records. In a fresh live monitoring session, parents from older historical blocks often appear as `stub_reference` unless fetched on demand, which can shift the empirical `>=P95` alert rate slightly above the nominal 5% Validation reference (observed `8.91%` at `n=1,055` scored transactions).
4. **Unconfirmed Mempool Transactions Are Deferred by Design**:
   - The frozen confirmed-block model intentionally rejects unconfirmed mempool transactions (`UnconfirmedMempoolTxRejectedError`) and coinbase transactions (`CoinbaseCohortRejectedError`) rather than producing invalid or synthetic scores.
5. **Cold-Load Latency When Entering Elliptic Research for the First Time**:
   - By design (Phase 6.2 lazy loading), the 203,769-node Elliptic CSV and frozen Seed 42 models (`RF`, `XGB`, `BiDir-GraphSAGE`) are NOT loaded at startup (`Tổng quan` cold start is `1.78s`, `0` model loads during navigation). The first time a user clicks **Phân tích** inside `Elliptic Research`, loading the cached dataset + 3 models takes ~10–20s once per server session; subsequent inferences average `37.05 ms`.
6. **Elliptic Dataset Feature Anonymization & Temporal Concept Drift**:
   - Elliptic features (`f_0..f_164`) are anonymized by the dataset authors, and Historical Test steps 43–49 exhibit known darknet market shutdown concept drift (documented in `stage5_regime_drift_summary.csv`).
7. **Single-Node SQLite WAL Architecture**:
   - SQLite in WAL mode supports concurrent dashboard reads alongside one independent monitoring writer cleanly (`0` lock errors in Phase 7 tests), suitable for research and thesis defense; high-volume production deployments would require a local Bitcoin Core node and client-server database.
