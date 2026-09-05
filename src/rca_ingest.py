"""
Step 1: Build the RCA knowledge base.

Reads the ZQMS_DEVIATION Excel export, combines the relevant text fields
per deviation into one "case" document, embeds them, and saves a local
FAISS index. Run this once, and re-run whenever you pull fresh deviation data.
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


def strip_html(text) -> str:
    """Deviation text fields come out of SAP with HTML tags baked in. Strip them."""
    if not isinstance(text, str):
        return ""
    text = re.sub(r"<[^>]+>", " ", text)   # remove tags
    text = re.sub(r"&nbsp;", " ", text)
    text = re.sub(r"\s+", " ", text)       # collapse whitespace
    return text.strip()


def build_case_text(row: pd.Series) -> str:
    """Combine the fields that actually carry RCA-relevant narrative."""
    parts = [
        f"Event: {strip_html(row.get('SHORTDESC'))}",
        f"Classification: {row.get('CLASSIFICATION')}",
        f"Severity: {row.get('DEV_SEV')} | Detectability: {row.get('DEV_DET')} | QA Class: {row.get('QA_CLASS')}",
        f"Investigation summary: {strip_html(row.get('SUMM_INV'))}",
        f"Root cause: {strip_html(row.get('ROOT_CAUSE_IDN'))}",
        f"Justification (no root cause, if applicable): {strip_html(row.get('JUST_NO_RT_CAUSE'))}",
        f"Closure review comments: {strip_html(row.get('CLOSE_REV_COMM'))}",
        f"Repeat deviation: {row.get('REPEAT_DEV')}",
    ]
    return "\n".join(p for p in parts if p and not p.endswith("None"))


def main():
    with open(CONFIG_PATH, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    ollama_cfg = cfg["ollama"]
    paths = cfg["paths"]

    # Resolve relative paths (e.g. "../data/x.xlsx") against the config
    # file's own folder, so this works regardless of current directory.
    config_dir = os.path.dirname(CONFIG_PATH)
    for key in ("deviation_excel", "index_dir"):
        if key in paths and not os.path.isabs(paths[key]):
            paths[key] = os.path.normpath(os.path.join(config_dir, paths[key]))

    from db_extract import load_deviation_df
    df = load_deviation_df(cfg, paths)

    docs = []
    for _, row in df.iterrows():
        case_text = build_case_text(row)
        if len(case_text) < 30:
            continue  # skip near-empty rows
        metadata = {
            "QMSREC": row.get("QMSREC"),
            "DEPT_NAME": row.get("DEPT_NAME"),
            "SUBDEPT": row.get("SUBDEPT"),
            "DATE_OF_OCC": str(row.get("DATE_OF_OCC")),
            "CLASSIFICATION": row.get("CLASSIFICATION"),
            "DEV_SEV": row.get("DEV_SEV"),
            "REPEAT_DEV": row.get("REPEAT_DEV"),
            "CAPA_RECNO": row.get("CAPA_RECNO"),
        }
        docs.append(Document(page_content=case_text, metadata=metadata))

    print(f"Built {len(docs)} usable case documents. Embedding...")

    embeddings = OllamaEmbeddings(
        base_url=ollama_cfg["base_url"],
        model=ollama_cfg["embedding_model"],
    )

    vectorstore = FAISS.from_documents(docs, embeddings)
    vectorstore.save_local(paths["index_dir"])
    print(f"Index saved to {paths['index_dir']}")


if __name__ == "__main__":
    main()
