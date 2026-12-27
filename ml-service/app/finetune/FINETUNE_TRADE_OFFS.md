# Phase 5: Fine-Tuning DistilBERT vs. Prompting Trade-offs

- **Dataset:** `PolyAI/banking77 (6 fraud & card-security classes)`
- **Splits:** train=`721`, val=`127`, untouched test=`240`

| Approach | Status | Accuracy | Macro F1 | Median Latency (ms) | p95 Latency (ms) | Train Time (s) | Train + Inference Cost |
|---|---|---:|---:|---:|---:|---:|---:|
| distilbert-base-uncased (fine-tuned PyTorch, cpu) | evaluated | 86.25% | 85.90% | 47.4 | 53.2 | 323.4 | $0.0000 train / $0.0000 per 1k |
| google/flan-t5-small (zero-shot prompting, CPU) | evaluated | 16.67% | 4.76% | 378.0 | 409.9 | 0.0 | $0.0000 train / $0.0000 per 1k |
| hosted-llm (zero-shot prompting) | not run (No hosted API key set (GROQ_API_KEY, GEMINI_API_KEY, or OPENROUTER_API_KEY).) | — | — | — | — | — | — |
