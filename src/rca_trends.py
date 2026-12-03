"""
Step 3: Trend analysis across ALL historical deviations.

Two layers:
 1. Fast, free structured stats (no LLM) using DEPT_NAME, CLASSIFICATION,
    DEV_SEV, REPEAT_DEV columns directly.
 2. LLM-based root cause bucketing — asks the local LLM (via Ollama) to
    categorize each case's root cause text into a small set of recurring
    themes, then counts them. (Batched to keep prompt size reasonable.)
"""
import os
import re
import yaml
import pandas as pd
from langchain_ollama import ChatOllama

# Resolves to <project_root>/config/rca_config.yaml regardless of the
# current working directory the script is launched from.
CONFIG_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "config", "rca_config.yaml"
)
BATCH_SIZE = 25  # cases per LLM call for categorization


def strip_html(text) -> str:
    if not isinstance(text, str):
        return ""
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"&nbsp;", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def structured_stats(df: pd.DataFrame):
    print("\n=== Structured stats (no LLM needed) ===\n")
    print("By department:")
    print(df["DEPT_NAME"].value_counts(), "\n")

    print("By classification:")
    print(df["CLASSIFICATION"].value_counts(), "\n")

    print("By severity:")
    print(df["DEV_SEV"].value_counts(), "\n")

    if "REPEAT_DEV" in df.columns:
        print("Repeat deviations:")
        print(df["REPEAT_DEV"].value_counts(dropna=False), "\n")


def llm_root_cause_themes(df: pd.DataFrame, llm):
    """Ask the LLM to bucket root causes into recurring themes, batch by batch."""
    cases = []
    for _, row in df.iterrows():
        rc = strip_html(row.get("ROOT_CAUSE_IDN"))
        if len(rc) < 15:
            continue
        cases.append(f"[{row.get('QMSREC')}] {rc}")

    if not cases:
        print("No populated ROOT_CAUSE_IDN text found — skipping LLM theme analysis.")
        return

    print(f"\n=== LLM root cause theme analysis ({len(cases)} cases with root cause text) ===\n")

    all_themes = []
    for i in range(0, len(cases), BATCH_SIZE):
        batch = cases[i : i + BATCH_SIZE]
        prompt = f"""You are analyzing root causes from GMP deviation records.

Below are {len(batch)} root cause statements, each prefixed with a record ID:

{chr(10).join(batch)}

Categorize each into ONE short theme (e.g. "Procedure gap", "Operator error",
"Equipment/calibration", "Documentation error", "Material/vendor issue",
"Training gap", "Software/data integrity", or another concise theme if needed).

Respond as a simple list: "record_id: theme" — one per line, nothing else.
"""
        response = llm.invoke(prompt)
        all_themes.append(response.content)
        print(f"Batch {i // BATCH_SIZE + 1} done.")

    full_output = "\n".join(all_themes)
    print("\n--- Raw theme assignments ---\n")
    print(full_output)

    # crude aggregation: count theme occurrences
    theme_counts = {}
    for line in full_output.splitlines():
        if ":" in line:
            theme = line.split(":", 1)[1].strip()
            theme_counts[theme] = theme_counts.get(theme, 0) + 1

    print("\n--- Theme frequency ---\n")
    for theme, count in sorted(theme_counts.items(), key=lambda x: -x[1]):
        print(f"{theme}: {count}")


def main():
    with open(CONFIG_PATH, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    ollama_cfg = cfg["ollama"]
    paths = cfg["paths"]

    # Resolve relative paths (e.g. "../data/x.xlsx") against the config
    # file's own folder, so this works regardless of current directory.
    config_dir = os.path.dirname(CONFIG_PATH)
    for key in ("deviation_excel", "index_root"):
        if key in paths and not os.path.isabs(paths[key]):
            paths[key] = os.path.normpath(os.path.join(config_dir, paths[key]))

    # Trend stats (department/severity/classification) are deviation-specific,
    # so this stays scoped to that one dataset even in multi-dataset setups.
    from db_extract import load_all_dataframes
    dfs = load_all_dataframes(cfg, paths)
    df = dfs.get("deviation")
    if df is None:
        print("No 'deviation' dataset configured -- trend analysis needs one.")
        return

    structured_stats(df)

    llm = ChatOllama(
        base_url=ollama_cfg["base_url"],
        model=ollama_cfg["chat_model"],
        temperature=0,
    )
    llm_root_cause_themes(df, llm)


if __name__ == "__main__":
    main()
