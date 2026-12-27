# Phase 3 LLM Evaluation Benchmark & Trade-offs

- **Evaluation Cases:** `12` (`12` marked `needs_manual_review: true`)

| Model | Status | Factual Accuracy | Unsupported Claim Rate | Tool-Call Success | Median Latency (ms) | p95 Latency (ms) | Cost / 1k Req (USD) |
|---|---|---:|---:|---:|---:|---:|---:|
| deterministic-grounded-agent | evaluated | 100.0% | 0.0% | 100.0% | 20.1 | 20.7 | $0.0000 |
| hosted-llm (Groq / Gemini / OpenRouter) | not run (No hosted API key set (GROQ_API_KEY, GEMINI_API_KEY, or OPENROUTER_API_KEY).) | — | — | — | — | — | — |

## Engineering Trade-offs
1. **Grounded Deterministic Orchestrator vs. Small Local HF Models (`135M` / `80M`):** Small CPU models often drop exact decimals (e.g. rounding `0.9928` or omitting exact SHAP attribution numbers), raising unsupported-claim rates unless paired with the `verify_grounded_narrative()` check from Phase 2.
2. **Local CPU Inference Latency vs. Hosted API:** Local Transformers inference on CPU adds multi-hundred-millisecond latency per narrative (`>500 ms` p95), whereas real-time transaction blocking (`<110 ms`) must remain strictly driven by XGBoost + TreeSHAP, reserving LLM synthesis for asynchronous analyst briefs.
3. **Hosted LLM vs. Local Privacy:** Hosted APIs improve fluency and adherence on complex questions at low per-1k cost, but sending raw customer PII outside bank infrastructure introduces compliance constraints (DPDP Act / GDPR), motivating anonymized/aggregate evidence prompts or on-prem GPU hosting.
