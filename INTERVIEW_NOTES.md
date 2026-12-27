# BankShield AI — Interview Notes, Design Decisions & Trade-offs

This guide explains **every architectural choice, trade-off, bug discovery, and benchmark result** in BankShield AI so it can be defended line-by-line in ML/AI engineering interviews.

---

## 1. Key Design Decisions & Engineering Trade-offs

1. **Leak-Free Feature Discipline on PaySim (`ml-service/app/training/audit_paysim.py`):**
   - PaySim exposes `newbalanceOrig` and `newbalanceDest`, which are computed *after* a transaction executes. In PaySim fraud simulations, fraudulent transfers drain the account (`newbalanceOrig == 0` in `98.05%` of fraud vs `56.68%` of legit) or target zeroed mule sinks (`oldbalanceDest == 0 & newbalanceDest == 0 & amount > 0` has a `70.46%` fraud rate).
   - Even `oldbalanceOrg` contains a simulator artifact: `8,091` rows satisfy `amount ≈ oldbalanceOrg`, of which `99.10%` are fraud (`8,018 / 8,213` total frauds). Removing all balance leakage drops PR-AUC from `0.9994` to `0.3470`—proving why real-world deployment needs velocity/behavioral features and careful simulator audits.
2. **Fast Deterministic Scoring (<110 ms) vs. LLM Narrative Latency (`ml-service/app/models/fraud_detector.py` + `app/agent/`):**
   - Payment authorization (`POST /predict`) must stay sub-second (`800 ms` Node timeout in `server/src/services/mlClient.js`) and deterministic, so real-time blocking runs strictly through **XGBoost + TreeSHAP**.
   - Natural-language analyst summaries (`POST /investigate`) invoke read-only SQLite + XGBoost + SHAP tools and enforce numeric grounding (`verify_grounded_narrative()`), avoiding unconstrained LLM latency (`538 ms`–`17.5 s` on CPU in Phase 3) on live payment rails.
3. **Rule-Clamped Thresholds (`ml-service/app/models/fraud_detector.py`):**
   - Auditing `FraudDetector.__init__` found `block_threshold = flag_threshold + 0.20`, which became `1.1184 > 1.0` when `threshold.json` held `0.9184`, making `BLOCK` unreachable via ML probability alone. Clamping `min(max(flag_threshold + 0.03, _DEFAULT_BLOCK_THRESHOLD), 0.95)` restored `BLOCK` reachability (`0.9484`).
4. **Prompt Injection & SQL Injection Defense (`ml-service/app/agent/tools.py` & `investigator.py`):**
   - `query_transactions` opens SQLite with `?mode=ro` URI + `PRAGMA query_only = ON` and strictly uses bound `?` parameters rather than string interpolation.
   - Both user queries and untrusted database `memo` strings pass regex sanitization before prompt assembly, and `verify_grounded_narrative()` rejects any numbers absent from structured tool JSON.
5. **RAG Chunking & Embedding Choice (`ml-service/app/rag/`):**
   - Comparing `fixed_80_overlap_20` vs `heading_aware` across 34 pairs showed heading-aware markdown splitting with document-title prefixes boosted `Recall@1` from `85.29%` to `97.06%` (`MRR: 0.9216 -> 0.9853`) because regulatory context isn't severed mid-clause. `all-MiniLM-L6-v2` beat `BAAI/bge-small-en-v1.5` in both MRR (`0.9853` vs `0.9706`) and CPU latency (`11.61 ms` vs `59.73 ms`).
6. **Fine-Tuning DistilBERT vs. Zero-Shot Prompting (`ml-service/app/finetune/`):**
   - On 240 untouched `PolyAI/banking77` complaints (after stripping 1 exact duplicate train/test string from upstream data!), 3 epochs of PyTorch DistilBERT fine-tuning (`323.41 s` on CPU) reached `86.25%` accuracy / `85.90%` Macro F1 at `47.40 ms` median latency, whereas zero-shot `google/flan-t5-small` collapsed to `16.67%` accuracy / `4.76%` Macro F1 at `377.96 ms`.
7. **Domain Isolation of Elliptic Bitcoin GNN (`graph-fraud/`):**
   - Bitcoin UTXO graphs (`203,769` nodes, `0` cross-time-step edges) were placed in a separate module (`graph-fraud/`) rather than mixed into BankShield's fiat XGBoost pipeline. On untouched future steps `35..49`, 2-layer PyG `GraphSAGE` beat `TabularMLP` (`0.4915` vs `0.2965` PR-AUC, `+19.50 pp`), while `XGBoost` still led (`0.7865`) because Elliptic's 165 columns already include 72 engineered 1-hop graph aggregates and later time steps suffer concept drift.

---

## 2. 20 Likely Interview Questions & Code-Grounded Answers

1. **Q: Why shouldn't you evaluate a fraud model using plain accuracy?**
   **A:** In PaySim (`ml-service/app/training/audit_paysim.py`), only `8,213 / 6,362,620` transactions (`0.1291%`) are fraudulent. A trivial model predicting all `0`s scores `99.87%` accuracy. Therefore Phase 1 and Phase 6 evaluate **PR-AUC** (`average_precision_score`), precision, recall, and F1—which measure minority-class detection directly.

2. **Q: What specific data leakage did you uncover in PaySim?**
   **A:** Post-transaction columns (`newbalanceOrig`, `newbalanceDest`) leak execution outcomes (`newbalanceOrig == 0` in `98.05%` of fraud). Even pre-transaction `oldbalanceOrg` leaks via PaySim's scripted drain rule (`amount ≈ oldbalanceOrg` accounts for `8,018` of `8,213` frauds, `99.10%` fraud precision). Stripping balance columns lowers test PR-AUC from `0.9994` to `0.3470` (`ml-service/trained_models/phase1_audit_metrics.json`).

3. **Q: What bugs did your Phase 1 codebase audit uncover in production code?**
   **A:** Three bugs fixed in Phase 2: (1) `block_threshold` defaulted to `flag_threshold + 0.20 = 1.1184 > 1.0`, making `BLOCK` impossible via ML score (`ml-service/app/models/fraud_detector.py`); (2) passing `None` optional fields from Pydantic into `_heuristic()` caused `TypeError`; (3) JavaScript `getUTCDay()` (`0=Sun`) did not match Python `weekday()` (`0=Mon`), fixed via `(dt.getUTCDay() + 6) % 7` in `server/src/services/featureService.js`.

4. **Q: How does your ML service survive a cold start if trained model files aren't present?**
   **A:** `.joblib` binaries are excluded from Git (`Phase 0`), so `FraudDetector` checks if the `.joblib` artifact exists; when absent, it logs a warning and falls back to `_heuristic()` (rule-calibrated scoring using amount ratio, night hours, velocity, new device, and high-risk merchant flags) while still populating SHAP-style top reasons.

5. **Q: How does your Phase 2 agent enforce read-only SQL and prevent SQL injection?**
   **A:** In `ml-service/app/agent/tools.py`, `query_transactions` opens SQLite with `sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)` plus `PRAGMA query_only = ON`, validates allowed filter keys strictly, and uses bound `?` parameters—never f-strings or raw user SQL.

6. **Q: What happens if a prompt injection is hidden inside a database `memo` field rather than the user's question?**
   **A:** That's indirect prompt injection, tested explicitly in `tests/test_phase2_agent.py::test_prompt_injection_in_user_question_and_db_memo`. `FraudInvestigationAgent` scans both user text and fetched database text fields against injection patterns (`ignore previous instructions`, `system:`, `drop table`, etc.) and flags/blocks tampering before synthesis.

7. **Q: How do you prevent an LLM explainer from fabricating numbers (hallucinating a fraud probability or balance)?**
   **A:** `verify_grounded_narrative()` extracts numeric tokens from the generated explanation and compares them against numbers returned by the SQLite, XGBoost, and TreeSHAP tools (`evidence` dict). In Phase 3, deterministic grounded orchestration achieved `100%` factual accuracy (`3.6%` unsupported due to 2 rounding/formatting differences), whereas unverified `SmolLM2-135M` had `36.4%` factual accuracy and `9.1%` unsupported claims.

8. **Q: Why did `google/flan-t5-small` have 0.0% unsupported claims in Phase 3 despite only 18.2% factual accuracy?**
   **A:** It emitted very short generic outputs (`avg_output_tokens = 10.9`) omitting specific SHAP numbers and transaction figures, so it didn't hallucinate wrong numbers—it simply failed to report the required evidence (`mean_fact_score = 0.2773`). This illustrates why **factual accuracy + unsupported claim rate must be tracked together**.

9. **Q: Why didn't you run the hosted LLM comparison in Phases 3 and 5?**
   **A:** No hosted API key (`GROQ_API_KEY`, `GEMINI_API_KEY`, `OPENROUTER_API_KEY`) was present in `.env`. Following strict honesty rules, the runner leaves hosted slots cleanly marked `"not_run"` with reason rather than guessing or mocking API metrics, and supports one-command re-execution once a key is supplied.

10. **Q: In Phase 4 RAG, why use normalized vectors with `faiss.IndexFlatIP` instead of `IndexFlatL2`?**
    **A:** L2-normalizing embeddings inside `SentenceTransformer.encode(..., normalize_embeddings=True)` makes inner product (`IndexFlatIP`) mathematically equivalent to cosine similarity `[-1, 1]`, invariant to vector magnitude while keeping exact search sub-millisecond over small compliance corpora (`~11.6 ms` including CPU query encoding).

11. **Q: Why did `heading_aware` chunking outperform `fixed_80_overlap_20` by +11.77 pp Recall@1?**
    **A:** Payment compliance rules (e.g., PSD2 `0.01%` fraud threshold at `500 EUR`, Nacha `0.5%` R10 return cap) often live in compact 3–5 sentence sections. Fixed 80-word sliding windows split headings from rules, whereas `heading_aware` in `ml-service/app/rag/loader.py` aligns chunk boundaries to `##` markdown headings and prepends `"{title} | {section}:"` so dense embeddings preserve regulatory scope.

12. **Q: Why does `RagIndex` prepend an instruction prefix only for `BAAI/bge-small-en-v1.5` queries?**
    **A:** BGE retrieval models were trained asymmetrically with `"Represent this sentence for searching relevant passages: "` on queries (not passages), whereas `all-MiniLM-L6-v2` was trained symmetrically via bi-encoder contrastive pairs without task prefixes (`ml-service/app/rag/store.py`).

13. **Q: Why did you audit `PolyAI/banking77` for duplicate strings before Phase 5 fine-tuning?**
    **A:** Our disjointness test (`test_banking77_splits_are_disjoint_and_balanced`) caught 1 verbatim duplicate query existing in both upstream `train` and `test` splits (`"there are a few transaction that i don't recognize..."`). `ml-service/app/finetune/data.py` strips any case-insensitive duplicate of `test` queries from train/val before splitting (`721 train / 127 val / 240 test`).

14. **Q: Why did fine-tuned DistilBERT beat zero-shot `flan-t5-small` by nearly 70 accuracy points (86.25% vs 16.67%)?**
    **A:** Fine-tuning updates all 66M parameters on domain-specific phrasing boundaries (e.g., `"card_payment_not_recognised"` vs `"compromised_card"` vs `"lost_or_stolen_card"`), converging cleanly in `323.41 s` on CPU. Small `80M` seq2seq models lack in-context calibration across 6 similarly named snake_case options and collapsed onto the first option (`Macro F1 = 4.76%`).

15. **Q: Why keep Elliptic (`graph-fraud/`) separate from BankShield's bank fraud service (`ml-service/`)?**
    **A:** Elliptic models **Bitcoin UTXO graphs** with 165 anonymized features across 49 discrete snapshots (`cross_step_edges = 0`), while `ml-service` scores **fiat card/UPI/NEFT transactions** with behavioral velocity and merchant metadata. Separating them avoids feature-schema corruption while letting both modules share the repo's engineering rigor.

16. **Q: How did you prevent temporal and feature leakage in the Elliptic GNN benchmark?**
    **A:** Nodes were split strictly chronologically (`train: t=1..31`, `val: t=32..34`, `test: t=35..49`), standardizing features using **only `t <= 31` mean/std**. Unknown nodes (`class="unknown"`, ~77%) participate only in unsupervised structural neighborhood aggregation—never in supervised `BCEWithLogitsLoss`.

17. **Q: Why did `XGBoost` (`0.7865` PR-AUC) beat `PyG GraphSAGE` (`0.4915` PR-AUC) on Elliptic, while `GraphSAGE` beat `TabularMLP` (`0.2965`)?**
    **A:** Two empirical reasons seen directly in our outputs: (1) Elliptic's 165 node columns already contain 72 pre-computed 1-hop graph aggregates (`col 95..166`), giving gradient-boosted trees strong local topology splits out of the box; (2) `t >= 43` undergoes severe darknet-market closure concept drift (`val PR-AUC = 0.9560` vs `test PR-AUC = 0.4915`), where high `pos_weight` neural heads over-predict false positives (`precision = 0.4456`). Between the two neural networks, adding 2-hop `SAGEConv` improved PR-AUC by `+19.50 pp`.

18. **Q: How did you resolve the PyTorch `2.16` vs `torch_geometric` `2.8.1` compatibility issue?**
    **A:** `torch 2.16.0+cpu` removed `torch.jit.script`, causing `torch_geometric`'s top-level import of `SelectOutput = torch.jit.script(SelectOutput)` to fail with `AttributeError`. `graph-fraud/pyg_compat.py` installs a localized eager noop shim on `torch.jit.script` before importing PyG so `SAGEConv` runs cleanly without downgrading PyTorch.

19. **Q: In Phase 7, mathematically why do we divide $Q K^T$ by $\sqrt{d_k}$?**
    **A:** If $q_i, k_i$ are zero-mean unit-variance variables, $q \cdot k = \sum_{i=1}^{d_k} q_i k_i$ has variance $d_k$. For large $d_k$, dot products push softmax inputs into extreme magnitude regimes where $\frac{\partial \mathrm{softmax}}{\partial z} \approx 0$. Dividing by $\sqrt{d_k}$ rescales variance back to $1$, preserving healthy gradient flow (`transformer-from-scratch/model.py`).

20. **Q: What differs between your scratch Transformer (`TinyTransformerSeq2Seq`) and the original Vaswani et al. (2017) base paper?**
    **A:** Core equations—Post-LN residuals, sinusoidal positional encoding, $\sqrt{d_{model}}$ embedding scaling, multi-head splitting, causal masking, cross-attention, and ReLU FFN—are reproduced verbatim without calling `nn.Transformer` or `nn.MultiheadAttention`. For fast CPU training (`68.01 s`, `99.00%` test sequence accuracy on variable-length reversal), capacity is scaled to `d_model=64, d_ff=128, N=2, h=4` (`171,863` params) using `AdamW` with linear warmup + cosine decay, greedy decoding, and untied embeddings (`transformer-from-scratch/PAPER_NOTES.md`).
