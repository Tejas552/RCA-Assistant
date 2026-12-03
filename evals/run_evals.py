"""
Eval suite runner for the RCA Assistant.

Runs a fixed set of test questions (evals/eval_questions.yaml) against the
LIVE pipeline -- real Ollama models, real FAISS index, real data -- via
route_question(), the same entry point rca_chat.py uses. That means every
case exercises the full routing stack (semantic cache -> keyword/rule
shortcuts -> LLM router), not just the LLM router in isolation, and checks:
  1. Routing accuracy: did route_question() pick the right category
     (STRUCTURED vs SIMILARITY) and dataset?
  2. Answer quality: does the final answer contain what it should (e.g. a
     real deviation ID) and avoid known failure patterns (raw JSON, "NaN"
     leaking into a natural-language answer, etc.)?
  3. Latency: how long each question took, so you can track whether
     prompt/model changes make things faster or slower over time.

A case is either a single question, or a "turns" list of questions sharing
one conversation history -- so a follow-up like "what about QA?" can be
checked for whether it correctly inherits the dataset from the previous
turn (see last_dataset_from_history() in rca_chat.py). A multi-turn case
only passes if every turn in it passes.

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


def normalize_turns(case: dict) -> list:
    """A case is either one question (back-compat) or a "turns" list sharing
    one conversation history -- later turns can rely on dataset/context
    carried over from earlier turns in the same case."""
    if "turns" in case:
        return case["turns"]
    return [{
        "question": case["question"],
        "expected_category": case["expected_category"],
        "expected_dataset": case.get("expected_dataset"),
        "must_contain_any": case.get("must_contain_any"),
        "must_not_contain": case.get("must_not_contain"),
    }]


def find_unconfigured_datasets(cases: list, dataset_descriptions: dict) -> dict:
    """Returns {case_id: [missing_dataset_names]} for any case (or turn
    within it) whose expected_dataset isn't in the currently loaded
    dataset_descriptions -- e.g. eval cases for "change_control" while that
    dataset is commented out of rca_config.yaml. Those cases can never
    pass under the current config; without this check they'd surface as a
    confusing "wrong routing: expected X, got Y" failure instead of what's
    actually true: the dataset isn't configured to begin with."""
    valid = set(dataset_descriptions)
    missing = {}
    for case in cases:
        wanted = {t.get("expected_dataset") for t in normalize_turns(case) if t.get("expected_dataset")}
        gap = sorted(wanted - valid)
        if gap:
            missing[case["id"]] = gap
    return missing


def check_answer(answer: str, turn: dict) -> tuple[bool, str]:
    """Returns (passed, reason)."""
    answer_lower = answer.lower()

    must_contain_any = turn.get("must_contain_any") or []
    if must_contain_any and not any(term.lower() in answer_lower for term in must_contain_any):
        return False, f"missing all of expected terms {must_contain_any}"

    must_not_contain = turn.get("must_not_contain") or []
    found_bad = [term for term in must_not_contain if term.lower() in answer_lower]
    if found_bad:
        return False, f"contains forbidden term(s) {found_bad}"

    return True, "ok"


def run_turn(turn: dict, llm, dfs: dict, dataset_descriptions: dict, vectorstores: dict,
             sql_connections: dict, history: list, route_question, answer_structured_question,
             answer_question, append_turn) -> dict:
    """Runs one question through the real routing + answering pipeline,
    mutating `history` in place so later turns in the same case see it --
    exactly how rca_chat.py's main loop behaves turn to turn."""
    question = turn["question"]
    expected_category = turn["expected_category"]
    expected_dataset = turn.get("expected_dataset")

    start = time.time()
    try:
        actual_category, actual_dataset, cached_sql = route_question(
            question, llm, dataset_descriptions, history)
    except Exception as e:
        return {
            "question": question, "passed": False,
            "reason": f"route_question errored: {e}",
            "latency_sec": round(time.time() - start, 1),
        }

    category_correct = actual_category == expected_category
    dataset_correct = (expected_dataset is None) or (actual_dataset == expected_dataset)
    routing_correct = category_correct and dataset_correct

    df = dfs.get(actual_dataset)
    vectorstore = vectorstores.get(actual_dataset)

    try:
        if actual_category == "STRUCTURED":
            answer, raw_data = answer_structured_question(
                question, df, actual_dataset, llm, sql_connections[actual_dataset],
                history=history, cached_sql=cached_sql)
        else:
            answer, sources = answer_question(question, vectorstore, actual_dataset, llm, history=history)
            raw_data = json.dumps(sources[0].metadata, default=str) if sources else "{}"
    except Exception as e:
        return {
            "question": question, "passed": False, "reason": f"answering errored: {e}",
            "routing_correct": routing_correct, "latency_sec": round(time.time() - start, 1),
        }

    append_turn(history, question, actual_dataset, actual_category, answer, raw_data=raw_data)

    latency = round(time.time() - start, 1)
    answer_ok, reason = check_answer(answer, turn)
    passed = routing_correct and answer_ok
    if not routing_correct:
        reason = (f"wrong routing: expected {expected_category}|{expected_dataset}, "
                  f"got {actual_category}|{actual_dataset}")

    return {
        "question": question, "passed": passed, "reason": reason,
        "routing_correct": routing_correct, "actual_dataset": actual_dataset,
        "latency_sec": latency, "answer_preview": answer[:150],
    }


def run_evals_with_resources(vectorstores: dict, llm, dfs: dict, dataset_descriptions: dict,
                             sql_connections: dict, history_file: str = HISTORY_FILE) -> list:
    """Runs every eval case against already-loaded resources and appends the
    run to `history_file`. Factored out of run_evals() so a caller that
    loads resources differently (e.g. synthetic local data instead of the
    live DB -- see evals/local_fixtures.py) can reuse the exact same
    evaluation logic without duplicating it, and record to its own history
    file instead of mixing synthetic runs into the real trend data."""
    from rca_chat import route_question, append_turn, answer_structured_question, answer_question

    cases = load_eval_cases()
    results = []

    unconfigured = find_unconfigured_datasets(cases, dataset_descriptions)
    if unconfigured:
        print("NOTE: these cases expect a dataset that isn't in the current config -- "
              "skipping them rather than running them against the wrong dataset:")
        for case_id, missing in unconfigured.items():
            print(f"  - {case_id}: expects {missing} (currently configured: {sorted(dataset_descriptions)})")
        print()

    print(f"\nRunning {len(cases)} eval cases...\n")

    for case in cases:
        if case["id"] in unconfigured:
            reason = f"dataset(s) {unconfigured[case['id']]} not in current config -- skipped, not failed"
            results.append({"id": case["id"], "passed": None, "skipped": True, "reason": reason, "latency_sec": 0})
            print(f"[SKIP] {case['id']}  -- {reason}\n")
            continue

        history: list = []  # fresh per case; turns within a case share it
        turn_results = []
        for turn in normalize_turns(case):
            tr = run_turn(turn, llm, dfs, dataset_descriptions, vectorstores, sql_connections,
                          history, route_question, answer_structured_question, answer_question, append_turn)
            turn_results.append(tr)

            status = "PASS" if tr["passed"] else "FAIL"
            print(f"[{status}] {case['id']}  ({tr['latency_sec']:.1f}s)  "
                  f"dataset={tr.get('actual_dataset')}  q={tr['question']!r}")
            if not tr["passed"]:
                print(f"       reason: {tr['reason']}")
                if "answer_preview" in tr:
                    print(f"       answer: {tr['answer_preview']}")
        print()

        results.append({
            "id": case["id"],
            "passed": all(t["passed"] for t in turn_results),
            "turns": turn_results,
            "latency_sec": round(sum(t["latency_sec"] for t in turn_results), 1),
        })

    # Summary (skipped cases -- unconfigured dataset -- are reported separately,
    # not counted as failures, since they could never have passed)
    ran = [r for r in results if not r.get("skipped")]
    n_passed = sum(1 for r in ran if r["passed"])
    n_total = len(ran)
    n_skipped = len(results) - n_total
    avg_latency = sum(r["latency_sec"] for r in ran) / n_total if n_total else 0

    print("=" * 50)
    skip_note = f" | {n_skipped} skipped (dataset not configured)" if n_skipped else ""
    print(f"Result: {n_passed}/{n_total} passed | avg latency {avg_latency:.1f}s{skip_note}")
    print("=" * 50)

    # Append this run to history for trend tracking over time
    run_record = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "n_passed": n_passed,
        "n_total": n_total,
        "n_skipped": n_skipped,
        "avg_latency_sec": round(avg_latency, 1),
        "results": results,
    }
    with open(history_file, "a", encoding="utf-8") as f:
        f.write(json.dumps(run_record) + "\n")
    print(f"\nAppended to {history_file} for trend tracking.")

    return results


def run_evals():
    from rca_chat import load_resources

    print("Loading knowledge base, models, and data for all datasets...")
    vectorstores, llm, dfs, dataset_descriptions, sql_connections = load_resources()
    return run_evals_with_resources(vectorstores, llm, dfs, dataset_descriptions, sql_connections)


if __name__ == "__main__":
    run_evals()
