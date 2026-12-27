# BankShield — AI Fraud Detection & Transaction Intelligence Platform

[![React](https://img.shields.io/badge/React-19.0-61DAFB?logo=react&logoColor=black)](https://react.dev/)
[![Express](https://img.shields.io/badge/Express-5.0-000000?logo=express&logoColor=white)](https://expressjs.com/)
[![PostgreSQL](https://img.shields.io/badge/PostgreSQL-15%2B-336791?logo=postgresql&logoColor=white)](https://www.postgresql.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.100%2B-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![XGBoost](https://img.shields.io/badge/XGBoost-1.7%2B-EB5424)](https://xgboost.readthedocs.io/)
[![SHAP](https://img.shields.io/badge/SHAP-Explainable_AI-blue)](https://shap.readthedocs.io/)

---

## 1. Executive Summary & Problem Statement

Financial fraud cost the global economy over $485 billion in recent years, with synthetic identity theft, unauthorized card-not-present transactions, account takeovers, and lightning-fast digital payment exploits proliferating. Traditional rule-based fraud detection systems face critical limitations:
1. **High False Positive Rates**: Rigid heuristics freeze legitimate accounts, driving customer churn and straining support centers.
2. **Detection Latency**: Offline batch analysis flags fraudulent activity hours or days after funds have already been settled and laundered.
3. **Ledger Inconsistencies**: Naive transaction handling frequently creates race conditions, double-spending, or balance discrepancies when blocked transactions partially mutate balances.
4. **Lack of Explainability**: Black-box ML models leave fraud analysts without actionable evidence, making regulatory compliance (such as RBI and GDPR mandates) difficult.

**BankShield** resolves these challenges by uniting an **ACID-safe, concurrency-controlled core banking ledger** with an **asynchronous real-time ML inference pipeline**. BankShield scores every transaction across 18 behavioral and velocity signals using **XGBoost** with **SHAP TreeExplainer** explanations, enforcing pre-settlement blocks for high-risk fraud while maintaining sub-millisecond response times for clean transactions.

---

## 2. System Architecture

```
┌──────────────────────────────────────────────────────────────────────────────┐
│                              CLIENT TIER                                     │
│  React 19 + Vite (Tailwind CSS, Lucide Icons, Recharts, React Hook Form)     │
│  Role-Based Portals: Customer, Teller, Branch Manager, Fraud Analyst, Admin │
└──────────────────────────────────────┬───────────────────────────────────────┘
                                       │ HTTP / REST (/api/*)
                                       ▼
┌──────────────────────────────────────────────────────────────────────────────┐
│                              API GATEWAY                                     │
│  Node.js (v22+) & Express 5 (ESM)                                            │
│  • JWT Auth (15m Access Token, 7d Rolling Refresh Token)                      │
│  • Fine-Grained RBAC (7 Roles, 34 Permissions)                              │
│  • Configurable Adaptive Rate Limiting                                      │
└───────┬──────────────────────────────┬───────────────────────────────┬───────┘
        │                              │                               │
        │ SQL Pool (node-postgres)     │ HTTP (POST /predict)          │ Events
        ▼                              ▼                               ▼
┌─────────────────────────┐  ┌─────────────────────────┐  ┌───────────────────┐
│   POSTGRESQL LEDGER     │  │   FASTAPI ML ENGINE     │  │  NOTIFICATIONS    │
│  • Advisory Locking     │  │  • XGBoost Classifier   │  │  • In-App Inbox   │
│  • Deterministic UUID   │  │  • SHAP TreeExplainer   │  │  • Email Alerts   │
│    Lock Ordering        │  │  • 18 Velocity Features │  │  • Audit Trail    │
│  • Idempotency Engine   │  │  • Fallback Heuristics  │  └───────────────────┘
│  • Compensating Ledger  │  │  • Circuit Breaker      │
│    Reversals            │  └─────────────────────────┘
└─────────────────────────┘
```

---

## 3. Key Capabilities & Technical Innovations

### A. ACID Ledger & Financial Safety
- **Advisory Locks & Row-Level Locking**: Concurrent operations on account balances use PostgreSQL transaction advisory locks combined with `SELECT ... FOR UPDATE`.
- **Deadlock-Free Transfers**: Peer-to-peer transfers deterministically sort account UUIDs lexicographically prior to acquiring row locks, eliminating lock-inversion deadlocks.
- **Pre-Settlement Fraud Interception**: When ML scores indicate a critical risk (`decision === 'BLOCK'`), the transaction is permanently recorded with status `blocked` and `is_fraud = true`, but balances are never touched.
- **Compensating Ledger Reversals**: Completed transactions can be audited and reversed via `POST /api/transactions/:id/reverse`. Reversals insert an explicit compensating ledger entry (`txn_type = 'reversal'`) and stamp the original record, maintaining complete immutable auditability.

### B. Machine Learning & Explainable AI
- **18-Signal Feature Engineering**: Features include 1-hour and 24-hour transaction velocities, 1-hour cumulative spend, unique merchant diversity, 90-day amount z-scores, device fingerprint novelty, and geolocation country mismatches.
- **Resilient Fallback Scoring**: A built-in circuit breaker catches network timeouts (>800ms) or microservice downtime, instantly evaluating transactions against calibrated rules without interrupting banking services.
- **SHAP Feature Contributions**: Every prediction provides the top 5 features driving the risk score, enabling fraud investigators to understand *why* an alert was generated.

### C. Multi-Channel Banking
- Supports `deposit`, `withdrawal`, `transfer`, `card-payment` (POS), `upi`, `atm`, and `online` channels.
- Enforces multi-tier card limits: single transaction, daily ATM, daily POS, daily online, and monthly spending caps.

### D. Administrative & Security Modules
- **Unified Customer Onboarding**: Support both linking existing users or creating new user profiles and customer records in a single step.
- **User Management**: Super Admin interface for managing staff users, changing roles, and toggling active status.
- **Live System Telemetry**: Real-time health monitoring of Express API, PostgreSQL connection pool, and FastAPI ML model status.

---

## 4. Role-Based Access Control (RBAC) Matrix

BankShield defines 7 hierarchical roles with strict permission boundaries:

| Role | Core Responsibilities | Key Permissions |
|---|---|---|
| `super_admin` | Platform oversight & system configuration | `*` (All permissions) |
| `branch_manager` | Branch accounts, customers, & operations | `customers:*`, `accounts:*`, `reports:read` |
| `fraud_analyst` | Alert investigations & account freeze | `fraud:investigate`, `fraud:freeze_account`, `fraud:notes` |
| `customer` | Self-service banking, cards, & transfers | `accounts:read_own`, `transactions:create_own` |

---

## 5. Directory Structure

```
BankShield/
├── client/                     # React 19 Frontend (Vite, Tailwind CSS)
│   ├── src/
│   │   ├── components/         # Shared UI, Layout, Modal, Forms
│   │   ├── context/            # AuthContext, ThemeContext
│   │   ├── pages/              # Portal, Dashboard, Admin, Fraud, Accounts, Cards
│   │   └── services/           # Axios API Client Modules
│   └── package.json
├── server/                     # Node.js Express 5 REST API
│   ├── src/
│   │   ├── controllers/        # HTTP Request Handlers
│   │   ├── db/                 # Connection Pool, Migrations, Seed Scripts
│   │   │   ├── queries/        # Raw SQL Query Modules
│   │   │   └── schema.sql      # Database Schema DDL
│   │   ├── middleware/         # Auth, RBAC, Rate Limiting, Error Handling
│   │   ├── routes/             # Express Routers
│   │   ├── services/           # Business Logic & Orchestration
│   │   └── validators/         # Express-Validator Chains
│   └── package.json
├── ml-service/                 # FastAPI ML Microservice
│   ├── app/
│   │   ├── api/routes/         # /predict, /health, /explain
│   │   ├── core/               # Configuration & Logging
│   │   ├── models/             # FraudDetector & Preprocessor
│   │   └── schemas/            # Pydantic Request/Response Models
│   ├── notebooks/              # Training & Evaluation Scripts
│   ├── saved_models/           # Serialized XGBoost Models (.joblib)
│   └── requirements.txt
├── docs/                       # Project Documentation & Architecture Guides
├── PROJECT_AUDIT_REPORT.md     # Engineering Audit & Resolution Report
└── README.md                   # Platform Documentation
```

---

## 6. Getting Started

### Prerequisites
- **Node.js**: v22+
- **Python**: v3.11+
- **PostgreSQL**: v15+ (Local or Neon Cloud)

### 1. Database Setup
1. Configure `server/.env` based on `server/.env.example`:
   ```bash
   cp server/.env.example server/.env
   ```
2. Run database migration and seed:
   ```bash
   cd server
   npm install
   npm run db:setup
   ```
   *This applies `schema.sql` and seeds default roles, permissions, and the default super-admin user.*

### 2. Machine Learning Microservice Setup
1. Create and activate a Python virtual environment:
   ```bash
   cd ml-service
   python -m venv venv
   # Windows:
   venv\Scripts\activate
   # Linux/macOS:
   source venv/bin/activate
   ```
2. Install Python dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Start the FastAPI microservice:
   ```bash
   uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
   ```

### 3. Backend Server Setup
1. Start the Express server:
   ```bash
   cd server
   npm run dev
   ```
   *The backend will be running at `http://localhost:5000`.*

### 4. Frontend Client Setup
1. Configure `client/.env` (optional, defaults to relative `/api` proxy):
   ```bash
   cp client/.env.example client/.env
   ```
2. Install dependencies and start the Vite development server:
   ```bash
   cd client
   npm install
   npm run dev
   ```
   *The frontend will be running at `http://localhost:5173`.*

---

## 7. Role-Based Portals & Authentication Workflow

BankShield features a unified **Two-Factor Authentication (2FA)** pipeline with single-use cryptographic email OTPs across all roles:

1. **Customer Self-Registration (`/register`):**
   - New customers register with strong password ($\ge 12$ characters with uppercase, lowercase, numbers, and special symbols).
   - Automatically provisions a verified retail customer profile, savings account with ₹25,000 initial balance, and 5-minute single-use OTP.
2. **Customer Fraud Intelligence (`/` and `/portal/*`):**
   - Pure fraud transaction monitoring (transfers/deposits revoked).
   - Real-time 0–100% risk scores, APPROVE/REVIEW/BLOCK badges, flag reasons, and "Report Suspicious Transaction" dispute modals.
3. **Super Administrator Passwordless OTP Access:**
   - Super Admin can log in using passwordless email verification dispatched to `superadmin@bankshield.internal`.
   - **Strict Data Privacy Boundary:** Super Admin is blocked by middleware from accessing individual customer profiles, accounts, balances, or transactions (`403 Forbidden`). Super Admin access is limited to system operational health, ML telemetry, staff provisioning, and audit logs.
4. **Bank Manager & Fraud Analyst Portals:**
   - Bank Manager oversees branch-scoped accounts, volume, fraud rate, and local branch alerts.
   - Fraud Analyst has full workbench access: ML predictions, SHAP feature importance charts, severity triaging, analyst notes, and account freeze actions.

### Demo & Test Credentials

| Role | Email | Password | Auth Method | Scoped Access |
|---|---|---|---|---|
| **Super Admin** | `superadmin@bankshield.internal` | *(Passwordless)* or `BankShield@Super2025!` | Email OTP (5m TTL) | Operational Health, Audit Logs, Staff (No Banking) |
| **Fraud Analyst** | `analyst@bankshield.in` | `Analyst@12345!` | Password + Email OTP | Fraud Workbench, SHAP Explanations, Alert Triage |
| **Customer** | `samdae@email.com` / Self-register | `BankShield@Sam2025!` | Password + Email OTP | Fraud Monitoring, Risk Scores, Alerts & Disputes |

*(Note: In development mode, dispatched OTPs are displayed in the server terminal and surfaced via an auto-fill helper chip on the login screen).*


---

## 8. Verification & Integration Smoke Tests

The repository includes automated end-to-end integration smoke test suites located in `server/`:

```powershell
cd server

# Verify authentication, RBAC, and core endpoints
node smoke_test.mjs

# Verify multi-channel transactions, limits, and concurrency
node smoke_transactions.mjs

# Verify accounts, debit cards, and spending limits
node smoke_accounts_cards.mjs

# Verify customer onboarding, KYC document review, and branches
node smoke_branches_customers.mjs

# Verify fraud alerts, investigations, analyst notes, and freeze workflows
node smoke_investigation.mjs

# Verify dashboard KPI analytics and aggregations
node smoke_dashboard.mjs

# Verify PDF and Excel report exports
node smoke_reports_notifications.mjs
```

---

## 9. Phase 0: Repository Hygiene & Baseline (`v0-original`)

- **Security & PII Scan:** Audited working tree, `.env` templates, and full git history for API keys (`AIza`, `sk-`, `hf_`, `ghp_`, `AKIA`), database URIs, credentials, and personal data prior to backup. No cloud API keys were present; `.env` files remain excluded locally.
- **Excluded via `.gitignore`:** `.env*` secrets (keeping `**/.env.example`), `node_modules/`, Python virtual environments (`venv/`, `.venv/`), caches (`__pycache__/`, `.pytest_cache/`), build outputs (`dist/`, `build/`), raw datasets (`data/raw/`, `datasets/`, `*.csv`, `*.parquet`), local DB/vector stores (`*.db`, `*.sqlite*`, `.chroma/`, `faiss_index/`), serialized model binaries (`*.joblib`, `*.pkl`, `*.pt`, `*.safetensors`), and local report/presentation scratch artifacts.
- **Baseline Tag:** Tagged `v0-original` before Phase 1 audit and ML/AI engineering work.

---

## 10. Phase 1: Codebase Audit, PaySim Leakage Analysis & Planning (`PLAN.md`)

A complete line-by-line audit of the application, ML inference pipeline, and PaySim (`6,362,620` transactions, `0.1291%` fraud rate) is documented in [`PLAN.md`](PLAN.md).

### Key Findings Summary
- **Baseline Synthetic XGBoost (`training_metrics.json`):** Test `ROC-AUC = 0.8862`, **`PR-AUC = 0.3657`**, `Precision = 0.5395`, `Recall = 0.3094`, `F1 = 0.3933` at threshold `0.9184` (`scale_pos_weight = 55.49`).
- **Identified Bugs:**
  1. `ml-service/app/models/fraud_detector.py:90`: `block_threshold = max(flag_threshold + 0.20, 0.80)` evaluates to `1.1184 > 1.0`, making `BLOCK` unreachable when `threshold.json` (`0.9184`) is loaded.
  2. `ml-service/app/models/fraud_detector.py:210`: heuristic fallback crashes (`TypeError`) when `hour_of_day` is `None`.
  3. `server/src/services/featureService.js:61` vs `ml-service/app/models/preprocessor.py:125`: JS `getUTCDay()` (`0=Sun`) mismatches Python `weekday()` (`0=Mon`).
- **PaySim Balance-Column Leakage Check (`ml-service/app/training/audit_paysim.py`):**
  - Chronological `step` split (Train `<=482`, Val `483..594`, Test `>594`) with `PR-AUC`, `Precision`, `Recall`, `F1`, and `ROC-AUC`.
  - Post-transaction balances (`newbalanceOrig`, `newbalanceDest`) leak simulator cancellation (`70.46%` fraud rate when `newbalanceDest == 0` on `TRANSFER`/`CASH_OUT`).
  - Even pre-transaction `oldbalanceOrg` reveals PaySim's exact-drain heuristic (`99.10%` of `8,091` rows where `amount ≈ oldbalanceOrg` are fraud). Without balance columns (`step, hour_of_day, type_enc, amount, amount_log` only), test `PR-AUC = 0.3470`, `F1 = 0.3979`, vs misleading `ROC-AUC = 0.9324`.

```powershell
# Reproduce Phase 1 PaySim audit (requires data/raw/paysim/paysim.csv) and run audit tests
cd ml-service
.\venv\Scripts\python.exe -m app.training.audit_paysim
.\venv\Scripts\python.exe -m pytest tests/test_phase1_audit.py -v
```

---

## 11. Phase 2: Tool-Grounded Fraud Investigation Agent & Bug Fixes

Implemented a tool-grounded investigation pipeline backed by PaySim transactions loaded into SQLite (`data/bankshield_transactions.db` — 5,000 stratified transactions with pre-transaction signals only) and exposed through FastAPI:

- **Bug Fixes Applied:**
  - Clamped `block_threshold` in `ml-service/app/models/fraud_detector.py` (`<= 0.95`) so `BLOCK` is reachable instead of `1.1184 > 1.0`.
  - Fixed `NoneType` crash in `FraudDetector._heuristic` when optional fields are `None`.
  - Fixed JS `Date.getUTCDay()` (`0=Sun`) vs Python `weekday()` (`0=Mon`) mismatch in `server/src/services/featureService.js`.
- **Agent Tools (`ml-service/app/agent/tools.py`):**
  1. `query_transactions`: strictly read-only SQLite URI (`?mode=ro`, `PRAGMA query_only = ON`) with parameterized `?` bindings and identifier allowlisting.
  2. `get_fraud_score`: executes XGBoost `FraudDetector.predict_risk()` and returns calibrated score, risk level, decision, and triggered rules.
  3. `explain_score`: runs SHAP `TreeExplainer` to return the top-5 feature attributions and model baseline.
- **Safety & Grounding (`ml-service/app/agent/investigator.py`):**
  - Blocks prompt-injection overrides in user questions (`400 PROMPT_INJECTION_BLOCKED`), neutralizes untrusted instruction strings inside SQL `memo` fields, and validates numeric grounding (`verify_grounded_narrative`) so every fact in the plain-English summary traces to tool outputs.
- **FastAPI Endpoints (`ml-service/app/api/routes/investigate.py`):** `POST /investigate` and `GET /investigate/transactions`.

```powershell
cd ml-service
.\venv\Scripts\python.exe -c "from app.agent.db import load_paysim_sample_to_sqlite; print(load_paysim_sample_to_sqlite())"
.\venv\Scripts\python.exe -m pytest tests/ -v
```

---

## 12. Phase 3: LLM Evaluation Benchmark

A 55-case fraud-explanation benchmark (`ml-service/app/eval/fraud_explanation_eval_cases.json`, every case tagged `needs_manual_review: true`) evaluates narrative grounding against expected transaction facts across deterministic, local Hugging Face CPU models, and an optional hosted LLM adapter (`GROQ_API_KEY`, `GEMINI_API_KEY`, or `OPENROUTER_API_KEY`).

### Re-run with One Command

```powershell
cd ml-service
.\venv\Scripts\python.exe -m app.eval.runner
```

### Measured Benchmark Results (55 Cases, CPU)

| Model | Status | Factual Accuracy | Unsupported Claim Rate | Tool-Call Success | Median Latency (ms) | p95 Latency (ms) | Cost / 1k Req (USD) |
|---|---|---:|---:|---:|---:|---:|---:|
| `deterministic-grounded-agent` | evaluated | 100.0% | 3.6% | 100.0% | 17.1 | 19.1 | $0.0000 |
| `HuggingFaceTB/SmolLM2-135M-Instruct (CPU)` | evaluated | 36.4% | 9.1% | 100.0% | 13582.6 | 17493.8 | $0.0000 |
| `google/flan-t5-small (CPU)` | evaluated | 18.2% | 0.0% | 100.0% | 538.5 | 1133.7 | $0.0000 |
| `hosted-llm (Groq / Gemini / OpenRouter)` | not run (no API key supplied) | — | — | — | — | — | — |

Full trade-off write-up: [BENCHMARK_TRADE_OFFS.md](ml-service/app/eval/BENCHMARK_TRADE_OFFS.md) and machine-readable output [benchmark_results.json](ml-service/app/eval/benchmark_results.json).

---

## 13. Phase 4: Payment & Fraud-Prevention RAG App

A Retrieval-Augmented Generation (RAG) compliance assistant indexes 8 public payment-security and AML guides (`ml-service/app/rag/docs/sources.json` records every title, publisher, and URL) using Hugging Face `SentenceTransformer` embeddings and a normalized `faiss.IndexFlatIP` cosine store.

### Endpoints & Evaluation Command

- `GET /rag/sources` — lists indexed public guides, publishers, source URLs, and chunk counts.
- `POST /rag/ask` — returns a grounded extractive answer with inline `[1]`–`[3]` citations and refuses off-topic queries below the `0.25` similarity floor.

```powershell
cd ml-service
.\venv\Scripts\python.exe -m app.rag.eval_rag
```

### Measured Retrieval Benchmark (34 Question-to-Passage Pairs, CPU)

| Setup | Chunks | Recall@1 | Recall@5 | MRR | Median Query Latency (ms) |
|---|---:|---:|---:|---:|---:|
| `all-MiniLM-L6-v2` + `fixed_80_overlap_20` | 25 | 85.29% | 100.0% | 0.9216 | 9.99 |
| `all-MiniLM-L6-v2` + `heading_aware` | 24 | 97.06% | 100.0% | 0.9853 | 11.61 |
| `BAAI/bge-small-en-v1.5` + `heading_aware` | 24 | 94.12% | 100.0% | 0.9706 | 59.73 |

Heading-aware chunking (`##` sections prefixed with document title) boosted Recall@1 by +11.77 percentage points over naive fixed 80-word windows while keeping median CPU query latency at ~11.6 ms. Results are saved in [rag_eval_results.json](ml-service/app/rag/rag_eval_results.json).

---

## 14. Phase 5: Fine-Tuning DistilBERT vs. Prompting

Compares a fine-tuned PyTorch classifier (`distilbert-base-uncased`, 3 epochs, `AdamW`, linear warmup) against zero-shot LLM prompting on the exact same **240 untouched test examples** across 6 fraud and card-security classes from `PolyAI/banking77` (`721` deduplicated train / `127` validation / `240` test).

### Reproduce / Run

```powershell
cd ml-service
.\venv\Scripts\python.exe -m app.finetune.compare_prompting
```

For full-77-class GPU training without a local GPU, open [phase5_distilbert_colab.ipynb](ml-service/notebooks/phase5_distilbert_colab.ipynb) in Google Colab.

### Measured Results (240 Untouched Test Complaints, CPU)

| Approach | Accuracy | Macro F1 | Median Latency (ms) | p95 Latency (ms) | Train Time & Cost |
|---|---:|---:|---:|---:|---:|
| `distilbert-base-uncased` (PyTorch fine-tuned) | **86.25%** | **85.90%** | **47.40** | **53.19** | 323.41 s on CPU (\$0.00) |
| `google/flan-t5-small` (zero-shot prompting) | 16.67% | 4.76% | 377.96 | 409.86 | 0 s (\$0.00) |
| `hosted-llm` (Groq / Gemini / OpenRouter) | not run | not run | — | — | not run (no API key supplied) |

Per-class test F1 of fine-tuned DistilBERT ranged from `0.7164` (`compromised_card`) to `0.9639` (`transfer_not_received_by_recipient`), whereas zero-shot `flan-t5-small` suffered severe label bias (`card_payment_not_recognised` only) while running ~8.0x slower per query. Full metrics & trade-offs: [comparison_results.json](ml-service/app/finetune/comparison_results.json) and [FINETUNE_TRADE_OFFS.md](ml-service/app/finetune/FINETUNE_TRADE_OFFS.md).

---

## 15. Phase 6: Graph-Based Fraud Detection (Separate Elliptic Module)

> **Domain Isolation:** Implemented in standalone [graph-fraud/](graph-fraud/README.md) rather than `ml-service/` because Elliptic contains pseudonymous Bitcoin transaction graphs (`203,769` nodes, `234,355` directed edges, `165` features across `49` discrete snapshots, `0` cross-step edges), whereas BankShield's production XGBoost pipeline serves fiat card/UPI/NEFT payments.

### Strict Temporal Split & Commands

- **Train:** `time_step 1..31` (`27,615` labeled; `3,060` illicit) — feature standardization computed solely on `t <= 31`
- **Validation:** `time_step 32..34` (`2,279` labeled; `402` illicit) — used for early stopping & decision-threshold tuning
- **Test (future holdout):** `time_step 35..49` (`16,670` labeled; `1,083` illicit)

```powershell
.\ml-service\venv\Scripts\python.exe graph-fraud/run_experiment.py
.\ml-service\venv\Scripts\python.exe -m pytest graph-fraud/tests/ -v
```

### Measured Future-Window Results (`time_step 35..49`)

| Model | PR-AUC | ROC-AUC | Illicit F1 | Precision | Recall | Train Time (s) |
|---|---:|---:|---:|---:|---:|---:|
| `XGBoost` (non-graph baseline) | **0.7865** | **0.9118** | **0.8134** | **0.9373** | **0.7184** | 3.25 |
| `TabularMLP` (non-graph neural baseline) | 0.2965 | 0.8500 | 0.4416 | 0.3245 | 0.6907 | 100.26 |
| `PyG GraphSAGE` (2-layer `SAGEConv` + skip) | 0.4915 | 0.8726 | 0.5171 | 0.4456 | 0.6159 | 280.10 |

- Adding 2-hop `SAGEConv` message passing boosted neural PR-AUC by **+19.50 percentage points** (`0.4915` vs `0.2965`) and Illicit F1 by **+7.55 pp** over `TabularMLP` on the exact same node features.
- Consistent with Weber et al. (2019), `XGBoost` outperforms deep neural models on Elliptic because the 165 features already include 72 engineered 1-hop graph aggregates and later Bitcoin steps (`t >= 43`) undergo darknet-market shutdown distribution shift (`val PR-AUC` dropped from `0.9560` to `0.4915` on `35..49`).
- NetworkX extracted top suspicious test components including a `15`-node cluster at `t=37` containing `11` confirmed illicit transactions (hub `txId 13735016`, degree `11`) and a `35`-node cluster at `t=40` (`6` confirmed illicit + `18` unknown nodes, hub `txId 98605556`):

![Elliptic Suspicious Clusters](graph-fraud/outputs/suspicious_clusters.png)

---

## 16. Phase 7: Transformer From Scratch ("Attention Is All You Need")

Implemented a complete Encoder-Decoder Transformer from primitive PyTorch operations (`nn.Linear`, `nn.Embedding`, `nn.LayerNorm`, `nn.Dropout` — zero calls to `nn.Transformer` or `nn.MultiheadAttention`) in [transformer-from-scratch/](transformer-from-scratch/PAPER_NOTES.md).

### What Was Reproduced & What Differs

- **Reproduced:** Scaled dot-product attention (`(Q K^T) / sqrt(d_k)` with padding and lower-triangular causal masks), multi-head query/key/value projections (`4` heads, `d_k = 16`), sinusoidal positional encodings, $\sqrt{d_{model}}$ embedding scaling, Post-LN residuals (`LayerNorm(x + Dropout(Sublayer(x)))`), cross-attention, and two-layer ReLU feed-forward networks.
- **Scaled for CPU study:** `d_model=64`, `d_ff=128`, `N=2` encoder/decoder layers (`171,863` parameters vs 65M in paper base), `AdamW` + linear warmup + cosine decay, greedy autoregressive decoding, trained on variable-length sequence reversal (`lengths 4..10`, `3,200` train / `400` test sequences).

### Run & Measured Results

```powershell
.\ml-service\venv\Scripts\python.exe transformer-from-scratch/train_toy.py
.\ml-service\venv\Scripts\python.exe -m pytest transformer-from-scratch/tests/ -v
```

- **Training time (24 epochs, CPU):** `68.01 s` (`epoch 1` loss `3.1555` -> `epoch 12` loss `0.4258`, test seq acc `78.75%` -> `epoch 24` loss `0.1946`)
- **Final untouched test accuracy (`400` sequences):** **99.00% exact sequence match**, **99.66% token accuracy** (results in [toy_results.json](transformer-from-scratch/toy_results.json)).

---

## 17. Unified Results Summary, Architecture, Demo & Limitations

### End-to-End Portfolio Architecture

```mermaid
flowchart LR
  UI["React Portal (Vite)"] -->|JWT + HTTPS| API["Node.js / Express API"]
  API -->|SQL Audit & RBAC| PG["PostgreSQL"]
  API -->|Real-Time Score| ML["FastAPI ml-service (/predict, /explain)"]
  ML -->|Top-5 SHAP + Thresholds| XGB["XGBoost Fraud Model"]

  ML -->|/investigate| AGT["Tool-Grounded Agent"]
  AGT -->|Read-only URI SQL| SQ["SQLite (PaySim Sample)"]
  AGT -->|Score & SHAP| XGB

  ML -->|/rag/ask, /rag/sources| RAG["FAISS Cosine RAG (all-MiniLM-L6-v2)"]
  RAG --> DOCS["8 Public Compliance Guides"]

  FT["Phase 5: PyTorch DistilBERT (banking77)"] -.->|Finetuned vs Zero-Shot| ML
  GNN["Phase 6: Standalone graph-fraud (Elliptic PyG SAGEConv + NetworkX)"]
  TF["Phase 7: transformer-from-scratch (PyTorch Seq2Seq)"]
```

### Fresh Clone Quickstart

```powershell
git clone https://github.com/WadtilePranali/Bank-Shield.git
cd Bank-Shield
python -m venv ml-service/venv
./ml-service/venv/Scripts/pip install --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.txt
pytest ml-service/tests/ graph-fraud/tests/ transformer-from-scratch/tests/ -v
```

> Copy `ml-service/.env.example`, `server/.env.example`, and `client/.env.example` to `.env` inside each folder when running the full web stack. Raw datasets (`data/raw/`) and `.joblib`/`.pt` weights are excluded from Git by design; `FraudDetector` runs safely with its rule-calibrated fallback when `.joblib` weights are absent.

### Master Benchmark Table (All Measured on Repo Code & Data)

| Phase | Task / Experiment | Metric Highlights (Verified Runs) | Code Location |
|---|---|---|---|
| **Phase 1** | PaySim Leakage Audit (`6.36M` rows) | Leaky `PR-AUC 0.9994` vs No-Balance `PR-AUC 0.3470` (`amount ≈ oldbalanceOrg` = `99.10%` fraud artifact) | [audit_paysim.py](ml-service/app/training/audit_paysim.py) |
| **Phase 2** | Investigation Agent + Hardening | Read-only SQLite + SHAP + hallucination verifier (`68` tests green at push) | [investigator.py](ml-service/app/agent/investigator.py) |
| **Phase 3** | 55-Case Fraud LLM Eval | Grounded agent `100%` acc (`17.1 ms`); `SmolLM2-135M` `36.4%` (`13.6 s`); `flan-t5-small` `18.2%` (`538.5 ms`); hosted `not run` | [runner.py](ml-service/app/eval/runner.py) |
| **Phase 4** | Payment Compliance RAG (`34` pairs) | `all-MiniLM-L6-v2 + heading_aware`: **97.06% R@1**, **100% R@5**, **0.9853 MRR** (`11.61 ms`) vs fixed window `85.29% R@1` | [eval_rag.py](ml-service/app/rag/eval_rag.py) |
| **Phase 5** | Fine-Tuning vs Prompting (`240` test rows) | Fine-tuned DistilBERT **86.25% acc / 85.90% F1** (`47.4 ms`) vs zero-shot `flan-t5-small` `16.67%` (`378.0 ms`) | [compare_prompting.py](ml-service/app/finetune/compare_prompting.py) |
| **Phase 6** | Elliptic GNN vs Baselines (`t=35..49`) | `XGBoost` **0.7865 PR-AUC** vs `PyG GraphSAGE` **0.4915 PR-AUC** (+19.50 pp vs `TabularMLP 0.2965`) | [run_experiment.py](graph-fraud/run_experiment.py) |
| **Phase 7** | Transformer From Scratch (CPU) | **99.00% exact sequence match** / **99.66% token acc** (`171,863` params, `68.01 s`) | [train_toy.py](transformer-from-scratch/train_toy.py) |

### Demo API Examples

**1. Real-time XGBoost + SHAP Scoring (`POST /predict`):**
```json
// Request
{"amount": 25000, "hour_of_day": 2, "transactions_1h": 6, "is_new_device": 1, "country_mismatch": 1}

// Response excerpt (exact fields verified by tests)
{"fraud_probability": 0.96, "risk_score": 96.0, "risk_level": "critical", "decision": "BLOCK"}
```

**2. Grounded Investigation Agent (`POST /investigate`):**
```json
// Request
{"transaction_id": "TXN-...", "question": "Why was this transaction flagged?"}

// Response returns structured tool evidence, top SHAP features, grounded narrative, and recommended action
```

**3. Cited Compliance RAG (`POST /rag/ask`):**
```json
// Request
{"question": "What does PSD2 Dynamic Linking require for electronic payments?", "top_k": 3}

// Response returns grounded "[1]" cited answer referencing European Banking Authority PSD2 RTS URL
```

### Known Limitations & Interview Reference

- **PaySim simulator realism:** Synthetic PaySim transfer/cash-out scripts create deterministic drain signatures (`amount ≈ oldbalanceOrg`), so fiat production deployment requires real customer behavioral baselines rather than raw PaySim weights.
- **Hosted LLM evaluations:** Live Groq/Gemini/OpenRouter comparison rows are marked `not run` because no API key is shipped in `.env`; supply any key and rerun `python -m app.eval.runner` or `python -m app.finetune.compare_prompting`.
- **CPU scaling:** DistilBERT was evaluated on the 6 fraud/security classes of `banking77` locally on CPU; full 77-class GPU training is provided in [phase5_distilbert_colab.ipynb](ml-service/notebooks/phase5_distilbert_colab.ipynb).
- **Bitcoin vs. banking boundary:** [graph-fraud/](graph-fraud/README.md) is intentionally isolated from fiat card scoring.
- **Deep-dive Q&A:** See [INTERVIEW_NOTES.md](INTERVIEW_NOTES.md) for 7 architecture trade-offs and 20 code-grounded interview questions and answers.

---

## 18. License

This project is licensed under the MIT License.
