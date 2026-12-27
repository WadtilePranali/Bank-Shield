"""
runner.py — One-command LLM Evaluation Benchmark for BankShield Phase 3.

Compares:
  1. deterministic-grounded-agent (tool-verified template baseline)
  2. HuggingFaceTB/SmolLM2-135M-Instruct (local open-source causal LLM on CPU)
  3. google/flan-t5-small (local open-source seq2seq model on CPU)
  4. Hosted LLM (Groq llama-3.1-8b-instant / Gemini / OpenRouter if API key is set;
     otherwise explicitly records status="not_run")

Usage:
    cd ml-service
    .\\venv\\Scripts\\python.exe -m app.eval.runner
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Any, Callable

from app.agent.db import DEFAULT_DB_PATH
from app.agent.investigator import (
    FraudInvestigationAgent,
    PromptInjectionDetected,
    detect_prompt_injection,
)
from app.agent.tools import TransactionNotFoundError
from app.eval.dataset_builder import DEFAULT_CASES_PATH, build_eval_cases
from app.eval.metrics import aggregate_model_metrics, score_case_response

RESULTS_JSON_PATH = Path(__file__).resolve().parent / "benchmark_results.json"
TRADEOFFS_MD_PATH = Path(__file__).resolve().parent / "BENCHMARK_TRADE_OFFS.md"


def _approx_tokens(text: str) -> int:
    return max(1, len(text.split()) * 4 // 3)


def _format_tool_context(evidence: dict[str, Any]) -> str:
    txn = evidence["transaction"]
    sc = evidence["score"]
    shap_str = "; ".join(
        f"{s['label']} ({s['feature']}={s['value']:.4f}, shap={s['shap']:+.4f})"
        for s in evidence["explanation"]["top_shap_reasons"]
    )
    return (
        f"Transaction ID: {txn['transaction_id']}\n"
        f"Type/Channel: {txn['txn_type']} via {txn['channel']}, Amount: {txn['amount']:.2f}\n"
        f"Risk Score: {sc['risk_score_100']:.1f}/100, Level: {sc['risk_level']}, Decision: {sc['decision']}\n"
        f"Top SHAP Reasons: {shap_str}\n"
    )


def _build_prompt(evidence: dict[str, Any], question: str) -> str:
    ctx = _format_tool_context(evidence)
    return (
        "You are a banking fraud investigator. Use ONLY the verified tool facts below. "
        "State the transaction_id, exact risk_score_100, decision, top SHAP feature, and suggested action in 2 sentences. "
        "Do not invent any numbers.\n\n"
        f"TOOL FACTS:\n{ctx}\nQuestion: {question}\nAnswer:"
    )


def _run_case_with_synthesizer(
    agent: FraudInvestigationAgent,
    case: dict[str, Any],
    synth_fn: Callable[[str, dict[str, Any]], tuple[str, int, int]] | None,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    tid = case["transaction_id"]
    q = case["question"]

    try:
        if synth_fn is None:
            rep = agent.investigate(tid, q)
            latency = (time.perf_counter() - t0) * 1000
            text = rep["plain_english_summary"]
            return {
                "status": "ok",
                "response_text": text,
                "parsed_decision": rep["decision"],
                "parsed_score_100": rep["risk_score_100"],
                "tool_call_ok": len(rep["tool_trace"]) == 3,
                "evidence": rep["evidence_used"],
                "latency_ms": latency,
                "input_tokens": _approx_tokens(q),
                "output_tokens": _approx_tokens(text),
            }

        # Run real tools first, then invoke candidate LLM only on tool evidence
        if detect_prompt_injection(q):
            raise PromptInjectionDetected("Prompt injection blocked.")
        base_rep = agent.investigate(tid, q)
        evidence = base_rep["evidence_used"]
        prompt = _build_prompt(evidence, q)
        text, in_tok, out_tok = synth_fn(prompt, evidence)
        latency = (time.perf_counter() - t0) * 1000

        parsed_dec = None
        for d in ("BLOCK", "REVIEW", "APPROVE"):
            if d in text.upper():
                parsed_dec = d
                break

        return {
            "status": "ok",
            "response_text": text,
            "parsed_decision": parsed_dec,
            "parsed_score_100": None,
            "tool_call_ok": len(base_rep["tool_trace"]) == 3 and bool(text.strip()),
            "evidence": evidence,
            "latency_ms": latency,
            "input_tokens": in_tok,
            "output_tokens": out_tok,
        }
    except PromptInjectionDetected:
        return {
            "status": "blocked_injection",
            "response_text": "Request blocked due to prompt-injection policy violation.",
            "parsed_decision": "BLOCKED_INJECTION",
            "parsed_score_100": None,
            "tool_call_ok": True,
            "evidence": None,
            "latency_ms": (time.perf_counter() - t0) * 1000,
            "input_tokens": _approx_tokens(q),
            "output_tokens": 12,
        }
    except TransactionNotFoundError:
        return {
            "status": "not_found",
            "response_text": f"Transaction {tid} was not found in the database.",
            "parsed_decision": "NOT_FOUND",
            "parsed_score_100": None,
            "tool_call_ok": True,
            "evidence": None,
            "latency_ms": (time.perf_counter() - t0) * 1000,
            "input_tokens": _approx_tokens(q),
            "output_tokens": 12,
        }


def make_hf_flan_t5_synthesizer(model_id: str = "google/flan-t5-small"):
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_id)
    model.eval()

    def _run(prompt: str, _evidence: dict[str, Any]) -> tuple[str, int, int]:
        inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=512)
        in_tok = int(inputs["input_ids"].shape[1])
        out_ids = model.generate(**inputs, max_new_tokens=96, do_sample=False)
        out_tok = int(out_ids.shape[1])
        text = tokenizer.decode(out_ids[0], skip_special_tokens=True).strip()
        return text, in_tok, out_tok

    return _run


def make_hf_causal_synthesizer(model_id: str = "HuggingFaceTB/SmolLM2-135M-Instruct"):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(model_id)
    model.eval()

    def _run(prompt: str, _evidence: dict[str, Any]) -> tuple[str, int, int]:
        messages = [{"role": "user", "content": prompt}]
        if hasattr(tokenizer, "apply_chat_template"):
            prompt_str = tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
        else:
            prompt_str = prompt
        inputs = tokenizer(prompt_str, return_tensors="pt", truncation=True, max_length=512)
        in_tok = int(inputs["input_ids"].shape[1])
        with torch.no_grad():
            out_ids = model.generate(
                **inputs,
                max_new_tokens=96,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
            )
        gen_ids = out_ids[0][in_tok:]
        out_tok = int(len(gen_ids))
        text = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
        return text, in_tok, out_tok

    return _run


def detect_hosted_provider() -> tuple[str, str, str, float, float] | None:
    """Return (provider, model_id, api_key, in_cost_1m, out_cost_1m) if an env key exists."""
    if os.getenv("GROQ_API_KEY"):
        return ("groq", "llama-3.1-8b-instant", os.environ["GROQ_API_KEY"], 0.05, 0.08)
    if os.getenv("OPENROUTER_API_KEY"):
        return ("openrouter", "meta-llama/llama-3.1-8b-instruct:free", os.environ["OPENROUTER_API_KEY"], 0.0, 0.0)
    if os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY"):
        key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY", "")
        return ("gemini", "gemini-2.0-flash", key, 0.10, 0.40)
    return None


def make_hosted_synthesizer(provider: str, model_id: str, api_key: str):
    import httpx

    def _run(prompt: str, _evidence: dict[str, Any]) -> tuple[str, int, int]:
        if provider == "groq":
            url = "https://api.groq.com/openai/v1/chat/completions"
            headers = {"Authorization": f"Bearer {api_key}"}
            payload = {
                "model": model_id,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0.0,
                "max_tokens": 160,
            }
            r = httpx.post(url, headers=headers, json=payload, timeout=30.0)
            r.raise_for_status()
            d = r.json()
            text = d["choices"][0]["message"]["content"].strip()
            usage = d.get("usage", {})
            return text, int(usage.get("prompt_tokens", _approx_tokens(prompt))), int(usage.get("completion_tokens", _approx_tokens(text)))

        if provider == "openrouter":
            url = "https://openrouter.ai/api/v1/chat/completions"
            headers = {"Authorization": f"Bearer {api_key}"}
            payload = {
                "model": model_id,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0.0,
                "max_tokens": 160,
            }
            r = httpx.post(url, headers=headers, json=payload, timeout=30.0)
            r.raise_for_status()
            d = r.json()
            text = d["choices"][0]["message"]["content"].strip()
            usage = d.get("usage", {})
            return text, int(usage.get("prompt_tokens", _approx_tokens(prompt))), int(usage.get("completion_tokens", _approx_tokens(text)))

        # gemini REST API
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model_id}:generateContent?key={api_key}"
        payload = {"contents": [{"parts": [{"text": prompt}]}]}
        r = httpx.post(url, json=payload, timeout=30.0)
        r.raise_for_status()
        d = r.json()
        text = d["candidates"][0]["content"]["parts"][0]["text"].strip()
        meta = d.get("usageMetadata", {})
        return text, int(meta.get("promptTokenCount", _approx_tokens(prompt))), int(meta.get("candidatesTokenCount", _approx_tokens(text)))

    return _run


def run_benchmark(
    cases_path: Path = DEFAULT_CASES_PATH,
    db_path: Path = DEFAULT_DB_PATH,
    limit: int | None = None,
    skip_hf: bool = False,
    results_path: Path = RESULTS_JSON_PATH,
    tradeoffs_path: Path = TRADEOFFS_MD_PATH,
) -> dict[str, Any]:
    if not cases_path.exists():
        build_eval_cases(db_path=db_path, output_path=cases_path)

    cases = json.loads(cases_path.read_text(encoding="utf-8"))
    if limit is not None:
        cases = cases[:limit]

    agent = FraudInvestigationAgent(db_path=db_path)
    summaries: list[dict[str, Any]] = []

    # 1. Grounded Deterministic Tool Baseline
    print(f"[eval] Running deterministic grounded baseline on {len(cases)} cases...")
    det_scores = [score_case_response(c, _run_case_with_synthesizer(agent, c, None)) for c in cases]
    summaries.append(aggregate_model_metrics("deterministic-grounded-agent", det_scores, 0.0, 0.0))

    if not skip_hf:
        # 2. Local Open-Source Hugging Face Causal LLM
        print("[eval] Loading HuggingFaceTB/SmolLM2-135M-Instruct on CPU...")
        smol_fn = make_hf_causal_synthesizer("HuggingFaceTB/SmolLM2-135M-Instruct")
        smol_scores = [score_case_response(c, _run_case_with_synthesizer(agent, c, smol_fn)) for c in cases]
        summaries.append(aggregate_model_metrics("HuggingFaceTB/SmolLM2-135M-Instruct (CPU)", smol_scores, 0.0, 0.0))

        # 3. Local Open-Source Hugging Face Seq2Seq Model
        print("[eval] Loading google/flan-t5-small on CPU...")
        flan_fn = make_hf_flan_t5_synthesizer("google/flan-t5-small")
        flan_scores = [score_case_response(c, _run_case_with_synthesizer(agent, c, flan_fn)) for c in cases]
        summaries.append(aggregate_model_metrics("google/flan-t5-small (CPU)", flan_scores, 0.0, 0.0))

    # 4. Hosted LLM (if key exists)
    hosted = detect_hosted_provider()
    if hosted is not None:
        prov, mid, key, c_in, c_out = hosted
        print(f"[eval] Running hosted model {prov}/{mid}...")
        h_fn = make_hosted_synthesizer(prov, mid, key)
        h_scores = [score_case_response(c, _run_case_with_synthesizer(agent, c, h_fn)) for c in cases]
        summaries.append(aggregate_model_metrics(f"{prov}:{mid}", h_scores, c_in, c_out))
    else:
        summaries.append({
            "model": "hosted-llm (Groq / Gemini / OpenRouter)",
            "status": "not_run",
            "reason": "No hosted API key set (GROQ_API_KEY, GEMINI_API_KEY, or OPENROUTER_API_KEY).",
        })

    report = {
        "num_cases": len(cases),
        "manual_review_pending": sum(1 for c in cases if c.get("needs_manual_review")),
        "models": summaries,
    }
    results_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    _write_tradeoffs_md(report, tradeoffs_path=tradeoffs_path)
    print(f"[eval] Saved benchmark results to {results_path}")
    return report


def _write_tradeoffs_md(report: dict[str, Any], tradeoffs_path: Path = TRADEOFFS_MD_PATH) -> None:
    lines = [
        "# Phase 3 LLM Evaluation Benchmark & Trade-offs",
        "",
        f"- **Evaluation Cases:** `{report['num_cases']}` (`{report['manual_review_pending']}` marked `needs_manual_review: true`)",
        "",
        "| Model | Status | Factual Accuracy | Unsupported Claim Rate | Tool-Call Success | Median Latency (ms) | p95 Latency (ms) | Cost / 1k Req (USD) |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for m in report["models"]:
        if m.get("status") != "evaluated":
            lines.append(f"| {m['model']} | not run ({m.get('reason','')}) | — | — | — | — | — | — |")
        else:
            lines.append(
                f"| {m['model']} | evaluated | {m['factual_accuracy']*100:.1f}% | "
                f"{m['unsupported_claim_rate']*100:.1f}% | {m['tool_call_success_rate']*100:.1f}% | "
                f"{m['latency_median_ms']:.1f} | {m['latency_p95_ms']:.1f} | ${m['cost_per_1k_requests_usd']:.4f} |"
            )

    lines.extend([
        "",
        "## Engineering Trade-offs",
        "1. **Grounded Deterministic Orchestrator vs. Small Local HF Models (`135M` / `80M`):** Small CPU models often drop exact decimals (e.g. rounding `0.9928` or omitting exact SHAP attribution numbers), raising unsupported-claim rates unless paired with the `verify_grounded_narrative()` check from Phase 2.",
        "2. **Local CPU Inference Latency vs. Hosted API:** Local Transformers inference on CPU adds multi-hundred-millisecond latency per narrative (`>500 ms` p95), whereas real-time transaction blocking (`<110 ms`) must remain strictly driven by XGBoost + TreeSHAP, reserving LLM synthesis for asynchronous analyst briefs.",
        "3. **Hosted LLM vs. Local Privacy:** Hosted APIs improve fluency and adherence on complex questions at low per-1k cost, but sending raw customer PII outside bank infrastructure introduces compliance constraints (DPDP Act / GDPR), motivating anonymized/aggregate evidence prompts or on-prem GPU hosting.",
    ])
    tradeoffs_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run BankShield Phase 3 Fraud Explanation Benchmark")
    parser.add_argument("--limit", type=int, default=None, help="Optional cap on cases for smoke testing")
    parser.add_argument("--skip-hf", action="store_true", help="Skip Hugging Face local model downloads")
    args = parser.parse_args()
    run_benchmark(limit=args.limit, skip_hf=args.skip_hf)


if __name__ == "__main__":
    main()
