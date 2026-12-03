"""
Step 1: Build the RCA knowledge base -- for EVERY configured dataset
(deviation, CAPA, change control, ...), not just deviations.

For each dataset, this: pulls the data (SQL or Excel), auto-detects which
columns carry long free-text narrative vs. short categorical values,
combines the text columns into one "case" document per row, embeds them,
and saves a separate local FAISS index per dataset
(index_root/rca_index_<dataset_name>).

Run this once, and re-run whenever new records show up in the source data.
"""
import os
import re
import yaml
import pandas as pd
from langchain_ollama import OllamaEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document

# Resolves to <project_root>/config/rca_config.yaml regardless of the
# current working directory the script is launched from.
CONFIG_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "config", "rca_config.yaml"
)

# A column is treated as "narrative text" (included in the embedded case
# document) if its average string length across non-empty values is at
# least this many characters. Short categorical columns (IDs, department
# names, statuses) fall below this and go into metadata instead.
MIN_AVG_TEXT_LENGTH = 25

# Metadata columns are capped so FAISS metadata doesn't balloon -- these
# short/categorical columns are kept whole (not embedded) for filtering
# and display. If a dataset doesn't have these exact names, whatever
# columns DO match are used; nothing breaks if some are missing.
PREFERRED_METADATA_COLUMNS = [
    "QMSREC", "DEPT_NAME", "SUBDEPT", "DATE_OF_OCC", "CLASSIFICATION",
    "DEV_SEV", "REPEAT_DEV", "CAPA_RECNO", "PR_STATE", "PLANT",
]


def strip_html(text) -> str:
    """SAP text fields often come with HTML tags baked in. Strip them."""
    if not isinstance(text, str):
        return ""
    text = re.sub(r"<[^>]+>", " ", text)   # remove tags
    text = re.sub(r"&nbsp;", " ", text)
    text = re.sub(r"\s+", " ", text)       # collapse whitespace
    return text.strip()


def detect_text_columns(df: pd.DataFrame, min_avg_len: float = MIN_AVG_TEXT_LENGTH) -> list:
    """Auto-detect which columns carry long narrative text, so we don't
    have to hardcode column names per dataset (deviation vs CAPA vs change
    control all have different schemas)."""
    text_cols = []
    for col in df.columns:
        if not (pd.api.types.is_object_dtype(df[col]) or pd.api.types.is_string_dtype(df[col])):
            continue
        cleaned = df[col].dropna().astype(str).map(strip_html)
        cleaned = cleaned[cleaned.str.len() > 0]
        if len(cleaned) == 0:
            continue
        if cleaned.str.len().mean() >= min_avg_len:
            text_cols.append(col)
    return text_cols


def build_case_text(row: pd.Series, text_columns: list) -> str:
    """Combine this row's detected narrative-text columns into one
    document, labeled by column name so the LLM retains context."""
    parts = []
    for col in text_columns:
        val = strip_html(row.get(col))
        if val and val.strip().upper() not in ("", "NA", "NONE", "NAN"):
            parts.append(f"{col}: {val}")
    return "\n".join(parts)


def build_metadata(row: pd.Series, df_columns: list) -> dict:
    cols = [c for c in PREFERRED_METADATA_COLUMNS if c in df_columns]
    return {c: row.get(c) for c in cols}


def main():
    with open(CONFIG_PATH, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    ollama_cfg = cfg["ollama"]
    paths = cfg["paths"]

    # Resolve relative paths against the config file's own folder, so this
    # works regardless of current working directory.
    config_dir = os.path.dirname(CONFIG_PATH)
    for key in ("deviation_excel", "index_root"):
        if key in paths and not os.path.isabs(paths[key]):
            paths[key] = os.path.normpath(os.path.join(config_dir, paths[key]))

    from db_extract import load_all_dataframes
    dfs = load_all_dataframes(cfg, paths)

    embeddings = OllamaEmbeddings(
        base_url=ollama_cfg["base_url"],
        model=ollama_cfg["embedding_model"],
    )

    for dataset_name, df in dfs.items():
        print(f"\n--- Building index for dataset: {dataset_name} ({len(df)} rows) ---")
        text_columns = detect_text_columns(df)
        print(f"Detected {len(text_columns)} narrative-text columns: {text_columns}")

        docs = []
        for _, row in df.iterrows():
            case_text = build_case_text(row, text_columns)
            if len(case_text) < 30:
                continue  # skip near-empty rows
            metadata = build_metadata(row, df.columns.tolist())
            docs.append(Document(page_content=case_text, metadata=metadata))

        print(f"Built {len(docs)} usable case documents for '{dataset_name}'. Embedding...")
        if not docs:
            print(f"No usable documents for '{dataset_name}' -- skipping index build.")
            continue

        vectorstore = FAISS.from_documents(docs, embeddings)
        index_dir = os.path.join(paths["index_root"], f"rca_index_{dataset_name}")
        vectorstore.save_local(index_dir)
        print(f"Index saved to {index_dir}")


if __name__ == "__main__":
    main()
