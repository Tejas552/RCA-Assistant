"""
Regression check for config/sql_examples.json -- the few-shot/cache SQL
bank rca_chat.py serves back to users VERBATIM on an exact or
near-exact question match (see check_cache_exact_match() in rca_chat.py).
A stale or broken entry there -- e.g. a column that got renamed, or a typo
that slipped in during bootstrapping -- would silently poison every
matching question forever, with no error surfaced to a user. This just
runs every cached example's SQL and reports anything that fails to run.

Takes whatever {dataset_name: sqlite3.Connection} mapping it's given, so
it works against either the real live-DB connections
(rca_chat.load_resources(), needs company network) or the synthetic local
ones (local_fixtures.load_local_resources(), fully offline) -- no LLM
calls needed either way, so this is cheap to run often.

Usage (from the evals/ directory):
    python check_sql_examples.py            # synthetic local data (default)
    python check_sql_examples.py --live      # real live DB
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

import rca_chat


def check_examples(sql_connections: dict) -> list:
    """Returns a list of {dataset, question, sql, error} for every cached
    example that fails to execute. Empty list = every example still runs
    cleanly against the given connections' schema."""
    examples = rca_chat.get_sql_examples()
    failures = []
    for dataset_name, exs in examples.items():
        conn = sql_connections.get(dataset_name)
        if conn is None:
            failures.append({"dataset": dataset_name, "question": None, "sql": None,
                             "error": "no connection for this dataset in the current run"})
            continue
        for ex in exs:
            try:
                rca_chat.safe_eval_sql(ex["sql"], conn)
            except Exception as e:
                failures.append({"dataset": dataset_name, "question": ex["question"],
                                 "sql": ex["sql"], "error": str(e)})
    return failures


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true",
                       help="Check against the real live DB instead of synthetic local data (needs company network).")
    args = parser.parse_args()

    if args.live:
        print("Loading live resources (needs company network)...")
        _, _, _, _, sql_connections = rca_chat.load_resources()
    else:
        print("Building synthetic local data (no company network needed)...")
        from local_fixtures import load_local_resources
        index_root = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_local_index")
        _, _, _, _, sql_connections = load_local_resources(index_root)

    examples = rca_chat.get_sql_examples()
    total = sum(len(v) for v in examples.values())
    print(f"\nChecking {total} cached SQL example(s) across {len(examples)} dataset(s)...\n")

    failures = check_examples(sql_connections)
    if not failures:
        print("All cached examples ran cleanly.")
        return
    print(f"{len(failures)} issue(s) found:\n")
    for f in failures:
        print(f"  [{f['dataset']}] {f['question']!r}")
        print(f"      sql: {f['sql']}")
        print(f"      error: {f['error']}\n")


if __name__ == "__main__":
    main()
