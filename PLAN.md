# BankShield AI — Phase 1 Technical Audit & Engineering Plan

> Audited commit baseline: `v0-original` (`e868922`)  
> Audit verification artifacts: [`ml-service/app/training/audit_paysim.py`](ml-service/app/training/audit_paysim.py), [`ml-service/trained_models/phase1_audit_metrics.json`](ml-service/trained_models/phase1_audit_metrics.json)

---

## 1. Codebase & Architecture Audit

### 1.1 Tech Stack (Verified Against Source Files)
- **Frontend (`client/`):** React `19.3.0`, Vite `8.3.0`, Tailwind CSS v4 (`@tailwindcss/vite`), React Router `7.18.4`, `react-hook-form` + `zod`, `recharts` (`ShapChart.jsx`). Implements 4 role views: `super_admin`, `branch_manager`, `fraud_analyst`, and `customer`.
- **Backend API (`server/`):** Node.js ESM (`"type": "module"`), Express `5.2.1`, PostgreSQL (`pg` `8.23.1`, raw SQL pool — no ORM), `jsonwebtoken`, `bcrypt` (12 salt rounds), `nodemailer` (2FA email OTP), `pdfkit` / `exceljs` (async PDF/CSV/Excel reporting). Core ledger execution (`server/src/services/transactionService.js`) uses `BEGIN`, `pg_advisory_xact_lock` in deterministic UUID order, `SELECT ... FOR UPDATE`, and pre-balance-movement fraud scoring.
- **ML Microservice (`ml-service/`):** Python `3.11.9`, FastAPI `0.142.2`, XGBoost `3.2.0`, SHAP `0.51.0` (`TreeExplainer`), scikit-learn `1.9.1`, Pydantic v2. Exposes `GET /health`, `POST /predict`, and `POST /explain`.
- **Node ↔ ML Integration (`server/src/services/mlClient.js`):** Axios HTTP client with `800 ms` timeout, a 3-failure / 30 s circuit breaker, and a rule-based fallback scorer (`fallbackScore`).

### 1.2 Documentation vs. Code Discrepancies
- Earlier presentation slides/papers referenced **Flower Federated Learning** and **Socket.IO**, neither of which exists in the current codebase. All communication uses REST/HTTP and synchronous Axios calls.
- `client/src/pages/admin/SystemSettings.jsx` reads live `/fraud/ml-status` and `/health`, but its toggle switches (`mlAutoUpdate`, `emailNotifications`, `twoFactorAuth`) only update local React state and do not persist to backend config.
- `client/src/pages/fraud/InvestigationList.jsx` still includes legacy role names (`admin`, `compliance_officer`) in `MANAGE_ROLES` after Migration `002_consolidate_roles.sql` consolidated roles to 4 (`super_admin`, `branch_manager`, `fraud_analyst`, `customer`).

---

## 2. Existing Data, XGBoost Model, Features & Metrics

### 2.1 Training Data & Feature Schema
- The serialized model (`ml-service/saved_models/xgboost_fraud_model.joblib`, `xgboost-v2.0`) was trained by `ml-service/notebooks/train.py` on **100,000 synthetic transactions** (`1,769` frauds = `1.769%`).
- **18 Engineered Features** (`ml-service/app/models/preprocessor.py::FeaturePreprocessor.feature_names`):
  - *Amount / Balance:* `amount_log`, `balance_ratio`, `amount_zscore`, `amount`
  - *Temporal:* `hour_of_day`, `day_of_week`, `is_weekend`, `is_night`
  - *Velocity:* `velocity_1h`, `velocity_24h`, `amount_sum_1h` (log1p), `distinct_merchants_24h`
  - *Context / Channel:* `merchant_category_risk`, `country_mismatch`, `is_new_device`, `is_new_beneficiary`, `card_type_encoded`, `channel_encoded`

### 2.2 Baseline Model Metrics (`ml-service/trained_models/training_metrics.json`)
Trained with `scale_pos_weight = 55.49`, early stopping (`best_iteration = 108`), and F1-selected threshold `0.9184`:

| Split | ROC-AUC | PR-AUC | Precision | Recall | F1 | Specificity |
|---|---:|---:|---:|---:|---:|---:|
| Train | 0.9699 | 0.5281 | 0.5743 | 0.4149 | 0.4817 | 0.9945 |
| Val | 0.9184 | 0.3722 | 0.5086 | 0.3358 | 0.4045 | 0.9942 |
| **Test** | **0.8862** | **0.3657** | **0.5395** | **0.3094** | **0.3933** | **0.9952** |

*5-Fold Stratified CV:* `ROC-AUC = 0.9019 ± 0.0057`, `PR-AUC = 0.3689 ± 0.0149`.

---

## 3. Bugs, Data Leakage & Class-Imbalance Findings

### 3.1 Code & Integration Bugs Found
1. **Unreachable `BLOCK` Decision (`ml-service/app/models/fraud_detector.py:89-90`):**
   - `self.flag_threshold = _load_threshold()` loads `0.9184` from `trained_models/threshold.json`.
   - Line 90 computes `self.block_threshold = max(self.flag_threshold + 0.20, _DEFAULT_BLOCK_THRESHOLD)` = **`1.1184` (> 1.0)**.
   - Verified at runtime: a high-risk transaction scoring `0.9928` probability returns `is_fraud=False` and `decision='REVIEW'` instead of `'BLOCK'`, contradicting `risk_level='CRITICAL'` (`>= 80`).
2. **`NoneType` Crash in Fallback Heuristic (`ml-service/app/models/fraud_detector.py:210`):**
   - When `model is None` (e.g., running outside `ml-service/venv` without `xgboost`), `TransactionFeatures.model_dump()` passes `hour_of_day: None`.
   - `int(data.get("hour_of_day", 12))` raises `TypeError` (`500 Internal Server Error`), causing 8/58 tests in `tests/test_predict.py` to fail in fallback mode.
3. **Node.js vs. Python `day_of_week` Convention Mismatch (`server/src/services/featureService.js:61` vs `ml-service/app/models/preprocessor.py:125-126`):**
   - Express sends JavaScript `Date.getUTCDay()` (`0 = Sunday .. 6 = Saturday`).
   - Python expects Python `weekday()` (`0 = Monday .. 6 = Sunday`) and computes `is_weekend = float(dow >= 5)`. Consequently, Sunday (`0`) is treated as Monday (weekday) and Friday (`5`) is treated as Saturday (weekend).
4. **Incompatible Secondary Training Script (`ml-service/app/training/train.py`):**
   - Trains a 5-feature classifier (`amount, hour_of_day, transaction_velocity_1h, is_new_destination, is_night`) to `saved_models/xgboost_fraud_model.joblib`, incompatible with `FeaturePreprocessor`'s 18-feature inference vector.
5. **Missing Test Dependencies in `ml-service/requirements.txt`:**
   - `pytest` and `httpx` were absent from `ml-service/requirements.txt` and `ml-service/venv` until added during audit setup.

### 3.2 Data Leakage & Class-Imbalance Mistakes
1. **Post-Label Amount Inflation (`ml-service/notebooks/train.py:235-245`):** After sampling binary `label` from the logistic risk score, `train.py` multiplies `amount[label == 1]` by `rng.lognormal(0.8, 0.5)` and recomputes `balance_ratio`, `amount_zscore`, and `amount_log`. That retroactively alters input distributions conditioned on the ground-truth label.
2. **Uncalibrated Probability + Aggressive Threshold (`0.9184`):** Setting `scale_pos_weight = 55.49` pushes raw XGBoost logits toward `1.0`; optimizing F1 on uncalibrated probabilities selects `0.9184`, resulting in only **30.94% recall** (69.06% of frauds missed on test).
3. **Train-to-Test Generalization Gap:** PR-AUC drops from `0.5281` (train) to `0.3657` (test), indicating mild tree overfitting on synthetic noise.

---

## 4. Dataset Selection & PaySim Leakage Audit

### 4.1 Dataset Choice: **PaySim** (Preferred Over Kaggle Credit Card & IEEE-CIS)
- **Why PaySim:** `paysim.csv` (`6,362,620` transactions, `8,213` frauds = `0.1291%`) contains interpretable banking fields (`step`, `type`, `amount`, `nameOrig`, `oldbalanceOrg`, `newbalanceOrig`, `nameDest`, `oldbalanceDest`, `newbalanceDest`), enabling plain-English SHAP fraud explanations for investigators — unlike the Kaggle European Credit Card dataset (`V1..V28` PCA components). It is also compact enough (`470.67 MB` CSV, fetched from public Hugging Face mirror `theman10/paysim` into gitignored `data/raw/paysim/paysim.csv`) for reproducible CPU iteration alongside IEEE-CIS-style engineering concepts.

### 4.2 Empirical PaySim Balance-Column Leakage Check (`audit_paysim.py`)
Evaluated on **chronological `step` splits** (Train `step <= 482`: `6,039,473` rows / `5,379` frauds; Val `483..594`: `199,567` rows / `1,180` frauds; Test `595..743`: `123,580` rows / `1,654` frauds; `scale_pos_weight = 1,121.79`):

- **Post-Transaction Balance Leakage (`newbalanceOrig`, `newbalanceDest`):**
  - `newbalanceOrig == 0` in `98.05%` of fraud vs `56.68%` of legitimate rows.
  - `errorBalanceOrig = newbalanceOrig + amount - oldbalanceOrg == 0` in `99.22%` of fraud.
  - In `TRANSFER` / `CASH_OUT` (the only PaySim types with fraud: `0.296%` combined fraud rate), transactions where `oldbalanceDest == 0 & newbalanceDest == 0 & amount > 0` have a **`70.46%` fraud rate** (`0.70464`) because PaySim cancels destination credits on flagged simulator transfers. **Verdict: `newbalanceOrig` and `newbalanceDest` directly leak post-hoc outcome/simulator behavior and MUST be excluded.**
- **Pre-Transaction Simulator Artifact (`oldbalanceOrg == amount`):**
  - Even pre-transaction `oldbalanceOrg` reveals PaySim's synthetic fraud rule: `8,091` transactions have `oldbalanceOrg > 0` and `amount ≈ oldbalanceOrg`, of which **`99.10%` (`0.99098`) are fraud** (`8,018 / 8,213` frauds), vs `0.00307%` (`195` frauds) across the remaining `6.35M` rows.

| Feature Regime (Chronological Test Split) | PR-AUC | Precision | Recall | F1 | ROC-AUC | Finding |
|---|---:|---:|---:|---:|---:|---|
| 1. Leaky (`newbalanceOrig`, `newbalanceDest`, `errorBalance*`) | 0.9994 | 1.0000 | 0.9994 | 0.9997 | 0.9998 | Leaks post-txn simulator cancellation |
| 2. Pre-Txn Only (`oldbalanceOrg`, `oldbalanceDest`, no `newbalance*`) | 0.9998 | 0.9988 | 0.9982 | 0.9985 | 1.0000 | Leak-free temporally, but PaySim exact-drain rule dominates (`84.69%` gain) |
| 3. Txn-Only (No balance shortcuts: `step, hour, type, amount`) | 0.3470 | 0.5417 | 0.3144 | 0.3979 | 0.9324 | Shows true difficulty & why `ROC-AUC = 0.9324` hides `PR-AUC = 0.3470` |

---

## 5. Execution Roadmap (Phases 2–8)

1. **Phase 2 — Fraud Investigation Agent & Core ML Bug Fixes:**
   - Load curated PaySim transactions (including pre-txn signals + SQLite schema) into SQLite (`data/bankshield_agent.db`), fix the `block_threshold > 1.0`, heuristic `NoneType`, and `day_of_week` bugs in `ml-service` / `server`, and build an investigation agent with read-only parameterized SQL (`query_transactions`), `get_fraud_score` (XGBoost), and `explain_score` (SHAP) exposed via FastAPI with strict grounding + prompt-injection tests.
2. **Phase 3 — LLM Evaluation Benchmark:**
   - Build ≥ 50 fraud-explanation test cases marked for manual review; benchmark an open-source local Hugging Face model + a hosted LLM (or reproducible dry-run/live adapter if key supplied) on factual accuracy, unsupported claims, tool-call success, median/p95 latency, and cost per 1k requests via one CLI command.
3. **Phase 4 — Fraud-Policy RAG App:**
   - Index public payment & fraud-prevention guides using Hugging Face embeddings + FAISS/Chroma, expose a FastAPI `/rag/ask` endpoint with source citations, and evaluate Recall@1, Recall@5, and MRR across ≥ 30 Q→passage pairs comparing two chunking/embedding configurations.
4. **Phase 5 — Fine-Tuning vs. Prompting:**
   - Fine-tune DistilBERT in PyTorch (with CPU subset/run + reproducible Colab notebook) on a public phishing/complaint text classification dataset and compare Accuracy, Macro F1, latency, and training/inference cost against a prompted LLM on the identical held-out test set.
5. **Phase 6 — Graph-Based Fraud Detection (Separate Module):**
   - Download Elliptic Bitcoin dataset, build a standalone `graph-fraud/` module using NetworkX + PyTorch/PyG-compatible GraphSAGE/GCN vs non-graph baseline on a strict chronological `time_step` split, and export cluster visualizations.
6. **Phase 7 — Small Transformer From Scratch:**
   - Implement multi-head scaled dot-product self-attention, positional encoding, encoder-decoder/decoder blocks from scratch in PyTorch following *Attention Is All You Need* on a verifiable toy sequence task, documenting exact math vs paper differences.
7. **Phase 8 — Final Portfolio Polish:**
   - Consolidated `README.md` with results tables, demo examples, and limitations; clean `requirements.txt`, `.env.example`, GitHub Actions CI, verified fresh-clone test run, and `INTERVIEW_NOTES.md` (trade-offs + 20 Q&As).
