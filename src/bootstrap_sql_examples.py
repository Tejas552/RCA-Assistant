"""
One-time (or occasional) cold-start seeding of config/sql_examples.json --
the few-shot example bank used by rca_chat.py's generate_sql_query().

Once the app has been used for a while, build_sql_examples.py should be
your normal way of growing this file (it mines real, already-answered
questions from logs/app.log). This script exists for BEFORE that history
exists -- a brand-new install, or a newly added dataset with zero usage
yet -- by asking the LLM to propose example questions per dataset, from
the schema alone.

Every proposed example is ACTUALLY RUN against the real data before being
kept (via rca_chat.safe_eval_sql on the same in-memory SQLite mirror the
app itself uses) -- anything that errors is discarded, so nothing goes
into the file unverified.

This ADDS to (does not overwrite) any dataset already covered by real
usage in sql_examples.json, and skips datasets that already have examples,
so it's safe to re-run after adding a new dataset later.

Usage:
    python bootstrap_sql_examples.py [--per-dataset 5] [--force]
"""
import argparse
import json
import os

import yaml

# Reuses rca_chat.py's own schema-description, SQL-safety, and SQLite-mirror
# logic rather than re-implementing any of it, so this script always stays
# consistent with however the main app actually runs SQL.
import rca_chat
from db_extract import load_all_dataframes, get_dataset_descriptions

QUERY_SHAPES = [
    "the single most recent record (by whatever date/timestamp column exists), "
    "returning several descriptive columns, not just one",
    "a total row count",
    "a count grouped by one key categorical column (e.g. department, status, classification)",
    "a count filtered to one specific value of a categorical column",
    "a comparison between two categories, e.g. counts of two different status/classification values side by side",
]


def propose_examples(dataset_name: str, description: str, df, llm, per_dataset: int) -> list:
    schema = rca_chat.generate_schema_description(df)
    shapes = "\n".join(f"{i+1}. {s}" for i, s in enumerate(QUERY_SHAPES[:per_dataset]))

    prompt = f"""You are seeding example (question, SQL) pairs for a QMS dataset called
"{dataset_name}" ({description}).

{schema}

Write {per_dataset} realistic questions a plant quality user might ask about THIS dataset,
each demonstrating a DIFFERENT one of these query shapes:
{shapes}

For each, write the exact SQLite SELECT statement (against a table named `data`) that answers
it, using ONLY columns that actually exist in the schema above.

Respond with ONLY a JSON array, nothing else -- no markdown, no commentary:
[
  {{"question": "...", "sql": "..."}},
  ...
]
"""
    response = llm.invoke(prompt)
    raw = response.content.strip()
    raw = raw.strip("`")
    if raw.lower().startswith("json"):
        raw = raw[4:].strip()
    try:
        proposed = json.loads(raw)
    except json.JSONDecodeError as e:
        print(f"  Could not parse LLM output as JSON for '{dataset_name}': {e}")
        return []

    verified = []
    for ex in proposed:
        question, sql = ex.get("question", "").strip(), ex.get("sql", "").strip()
        if not question or not sql:
            continue
        try:
            conn = rca_chat.sqlite3.connect(":memory:")
            rca_chat._harden_connection(conn)
            df.to_sql("data", conn, index=False, if_exists="replace")
            rca_chat.safe_eval_sql(sql, conn)  # actually run it -- discard anything that errors
            verified.append({"question": question, "sql": sql})
            print(f"  OK: \"{question}\"")
        except Exception as e:
            print(f"  Discarded (failed to run): \"{question}\" -> {e}")
    return verified


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--per-dataset", type=int, default=5)
    parser.add_argument("--force", action="store_true",
                         help="Regenerate examples even for datasets that already have some.")
    args = parser.parse_args()

    with open(rca_chat.CONFIG_PATH, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    ollama_cfg, paths = cfg["ollama"], cfg["paths"]

    from langchain_ollama import ChatOllama
    llm = ChatOllama(base_url=ollama_cfg["base_url"], model=ollama_cfg["chat_model"], temperature=0)

    print("Loading datasets...")
    dfs = load_all_dataframes(cfg, paths)
    descriptions = get_dataset_descriptions(cfg)

    existing = rca_chat.get_sql_examples()  # whatever's already in sql_examples.json, if anything
    all_examples = dict(existing)

    for dataset_name, df in dfs.items():
        if dataset_name in existing and existing[dataset_name] and not args.force:
            print(f"\n'{dataset_name}' already has {len(existing[dataset_name])} example(s) -- skipping (use --force to redo).")
            continue
        print(f"\nGenerating examples for '{dataset_name}'...")
        examples = propose_examples(dataset_name, descriptions.get(dataset_name, dataset_name), df, llm, args.per_dataset)
        if examples:
            all_examples[dataset_name] = examples

    if not all_examples:
        print("\nNo examples generated -- nothing written.")
        return

    output_dir = os.path.dirname(rca_chat.SQL_EXAMPLES_PATH)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
    with open(rca_chat.SQL_EXAMPLES_PATH, "w", encoding="utf-8") as f:
        json.dump(all_examples, f, indent=2, ensure_ascii=False)
    print(f"\nWrote {rca_chat.SQL_EXAMPLES_PATH}")


if __name__ == "__main__":
    main()