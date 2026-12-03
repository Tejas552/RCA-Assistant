"""
Runs the real eval suite (evals/eval_questions.yaml) against SYNTHETIC data
(evals/local_fixtures.py) instead of the live SQL Server -- so the eval
pipeline can be checked end-to-end without company-network access. Only
local Ollama is required.

Results are NOT appended to eval_history.jsonl (that file tracks real-data
trend over time); they go to eval_history_local.jsonl instead, so synthetic
runs never get mixed into the real numbers.

This does not replace a real run against live data -- treat it as "does
the code work", not "is the app's behavior on real data good". Run it
freely while iterating; do one real run_evals.py pass on company network
as the final check before trusting the result.

Usage (from the evals/ directory):
    python run_evals_local.py
"""
import os

from run_evals import run_evals_with_resources
from local_fixtures import load_local_resources

INDEX_ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_local_index")
LOCAL_HISTORY_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "eval_history_local.jsonl")


def main():
    print("Building synthetic datasets and local FAISS indexes (no live DB, no company network)...")
    vectorstores, llm, dfs, dataset_descriptions, sql_connections = load_local_resources(INDEX_ROOT)
    print(f"Loaded synthetic datasets: {', '.join(f'{k} ({len(v)} rows)' for k, v in dfs.items())}\n")
    run_evals_with_resources(vectorstores, llm, dfs, dataset_descriptions, sql_connections,
                             history_file=LOCAL_HISTORY_FILE)


if __name__ == "__main__":
    main()
