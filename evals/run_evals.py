"""
Eval suite runner for the RCA Assistant.

Runs a fixed set of test questions (evals/eval_questions.yaml) against the
LIVE pipeline -- real Ollama models, real FAISS index, real data -- and
checks:
  1. Routing accuracy: did classify_question() pick STRUCTURED vs SIMILARITY
     correctly?
  2. Answer quality: does the final answer contain what it should (e.g. a
     real deviation ID) and avoid known failure patterns (raw JSON, "NaN"
     leaking into a natural-language answer, etc.)?
  3. Latency: how long each question took, so you can track whether
     prompt/model changes make things faster or slower over time.

This requires Ollama running and the FAISS index already built (run
rca_ingest.py first). It is NOT a fast unit test -- it makes real LLM
calls, so expect it to take a few minutes for the full set.

Run from the project root:
    cd evals
    python run_evals.py

Results are printed to the console AND appended to evals/eval_history.jsonl
(one JSON line per run) so you can track pass-rate and latency trends over
time as you change prompts or swap models -- point of an eval suite in an
LLM-based system: it turns "I think this got better" into something you
can actually check.
"""
import json
import os
import sys
import time
from datetime import datetime, timezone

import yaml

SRC_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src")
sys.path.insert(0, SRC_DIR)

EVAL_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "eval_questions.yaml")
HISTORY_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "eval_history.jsonl")


def load_eval_cases():
    with open(EVAL_FILE, encoding="utf-8") as f:
        return yaml.safe_load(f)


def check_answer(answer: str, case: dict) -> tuple[bool, str]:
    """Returns (passed, reason)."""
    answer_lower = answer.lower()

    must_contain_any = case.get("must_contain_any") or []
    if must_contain_any and not any(term.lower() in answer_lower for term in must_contain_any):
        return False, f"missing all of expected terms {must_contain_any}"

    must_not_contain = case.get("must_not_contain") or []
    found_bad = [term for term in must_not_contain if term.lower() in answer_lower]
    if found_bad:
        return False, f"contains forbidden term(s) {found_bad}"

    return True, "ok"


def run_evals():
    from rca_chat import (
        load_resources, classify_question_and_dataset,
        answer_structured_question, answer_question,
    )

    print("Loading knowledge base, models, and data for all datasets...")
    vectorstores, llm, dfs, dataset_descriptions = load_resources()

    cases = load_eval_cases()
    results = []

    print(f"\nRunning {len(cases)} eval cases...\n")

    for case in cases:
        question = case["question"]
        expected_category = case["expected_category"]
        expected_dataset = case.get("expected_dataset")

        start = time.time()
        try:
            actual_category, actual_dataset = classify_question_and_dataset(question, llm, dataset_descriptions)
        except Exception as e:
            results.append({
                "id": case["id"], "passed": False, "reason": f"classify_question_and_dataset errored: {e}",
                "latency_sec": time.time() - start,
            })
            print(f"[FAIL] {case['id']}  -- routing errored: {e}\n")
            continue

        category_correct = actual_category == expected_category
        dataset_correct = (expected_dataset is None) or (actual_dataset == expected_dataset)
        routing_correct = category_correct and dataset_correct

        df = dfs.get(actual_dataset)
        vectorstore = vectorstores.get(actual_dataset)

        try:
            if actual_category == "STRUCTURED":
                answer = answer_structured_question(question, df, actual_dataset, llm)
            else:
                answer, _sources = answer_question(question, vectorstore, actual_dataset, llm)
        except Exception as e:
            results.append({
                "id": case["id"], "passed": False,
                "reason": f"answering errored: {e}", "routing_correct": routing_correct,
                "latency_sec": time.time() - start,
            })
            print(f"[FAIL] {case['id']}  -- answering errored: {e}\n")
            continue

        latency = time.time() - start
        answer_ok, reason = check_answer(answer, case)
        passed = routing_correct and answer_ok

        if not routing_correct:
            reason = (
                f"wrong routing: expected {expected_category}|{expected_dataset}, "
                f"got {actual_category}|{actual_dataset}"
            )

        results.append({
            "id": case["id"],
            "passed": passed,
            "reason": reason,
            "routing_correct": routing_correct,
            "actual_dataset": actual_dataset,
            "latency_sec": round(latency, 1),
            "answer_preview": answer[:150],
        })

        status = "PASS" if passed else "FAIL"
        print(f"[{status}] {case['id']}  ({latency:.1f}s)  dataset={actual_dataset}")
        if not passed:
            print(f"       reason: {reason}")
            print(f"       answer: {answer[:200]}")
        print()

    # Summary
    n_passed = sum(1 for r in results if r["passed"])
    n_total = len(results)
    avg_latency = sum(r["latency_sec"] for r in results) / n_total if n_total else 0

    print("=" * 50)
    print(f"Result: {n_passed}/{n_total} passed | avg latency {avg_latency:.1f}s")
    print("=" * 50)

    # Append this run to history for trend tracking over time
    run_record = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "n_passed": n_passed,
        "n_total": n_total,
        "avg_latency_sec": round(avg_latency, 1),
        "results": results,
    }
    with open(HISTORY_FILE, "a", encoding="utf-8") as f:
        f.write(json.dumps(run_record) + "\n")
    print(f"\nAppended to {HISTORY_FILE} for trend tracking.")

    return results


if __name__ == "__main__":
    run_evals()
