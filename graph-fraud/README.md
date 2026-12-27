# Graph-Based Fraud Detection (Separate Module — Elliptic Bitcoin Dataset)

> **Domain Isolation Notice:** This module is intentionally decoupled from BankShield's fiat banking XGBoost service (`ml-service/`) because the Elliptic dataset models pseudonymous **Bitcoin UTXO transaction flows**, whereas BankShield's core fraud engine monitors retail bank card/UPI/NEFT payments. Mixing Bitcoin graph topology or anonymized features directly into retail banking fraud scoring would corrupt domain calibration.

## Methodology
- **Dataset:** Public Elliptic Bitcoin graph (`203,769` nodes, `234,355` directed edges, `165` features across `49` discrete time steps).
- **Strict Temporal Split:**
  - Train: `time_step 1..31` (features standardized solely on `t <= 31` to avoid temporal scaling leakage)
  - Validation (threshold tuning & checkpoint selection): `time_step 32..34`
  - Test (future holdout): `time_step 35..49`
- **Models Compared on Identical Temporal Split:**
  1. `XGBoost (non-graph baseline)` — gradient-boosted trees on node features with `scale_pos_weight`.
  2. `TabularMLP (non-graph baseline)` — 2-layer PyTorch MLP with BatchNorm & weighted BCE loss.
  3. `PyG GraphSAGE (2-layer SAGEConv)` — inductive PyTorch Geometric message-passing GNN aggregating 2-hop neighborhood signals over payment flows.
- **Suspicious Cluster Discovery:** Uses `NetworkX` (`weakly_connected_components`) over test-window transactions (`t >= 35`) to visualize illicit transaction rings alongside high-risk unlabeled neighbors flagged by GraphSAGE.

## Run

```powershell
.\ml-service\venv\Scripts\python.exe graph-fraud/run_experiment.py
```

## Test

```powershell
.\ml-service\venv\Scripts\python.exe -m pytest graph-fraud/tests/ -v
```
