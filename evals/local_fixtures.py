"""
Local-only stand-in for rca_chat.load_resources() that never touches the
live SQL Server -- so the eval pipeline can be exercised fully offline
(no company-network dependency). Only local Ollama is required.

Builds small synthetic DataFrames using the real column names each dataset
actually has (taken from config/sql_examples.json's few-shot examples --
those were mined from real questions against the real data), then runs
them through the EXACT SAME logic the real app uses:
  - rca_chat.build_sql_connections()      (SQLite mirror)
  - rca_ingest.detect_text_columns() / build_case_text() / build_metadata()
    (FAISS indexing)
so every routing / SQL-generation / formatting / history code path gets a
real exercise -- just against fake rows instead of the real warehouse.

This is NOT a substitute for one real run against live data -- it can't
catch things like a wrong real column name or a real data quirk the
synthetic rows don't happen to have. It's for catching code bugs (crashes,
malformed SQL, bad formatting, broken multi-turn history) cheaply and
repeatedly, before spending the one expensive live-network check.
"""
import os
import random
import sys
from datetime import datetime, timedelta

import pandas as pd
import yaml

SRC_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src")
sys.path.insert(0, SRC_DIR)

import rca_chat
from rca_ingest import detect_text_columns, build_case_text, build_metadata
from db_extract import get_dataset_descriptions
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document

DEPARTMENTS = ["Production", "Quality Assurance", "Quality Control", "Bulk Drug(API)", "Warehouse"]


def _dates(n: int, start="20250101", end="20261130") -> list:
    start_dt = datetime.strptime(start, "%Y%m%d")
    end_dt = datetime.strptime(end, "%Y%m%d")
    span = (end_dt - start_dt).days
    return [(start_dt + timedelta(days=random.randint(0, span))).strftime("%Y%m%d") for _ in range(n)]


def build_deviation_df(n: int = 40) -> pd.DataFrame:
    descriptions = [
        "Temperature excursion observed during fermentation vessel batch review, log was not signed off within the required timeframe.",
        "Particle count exceeded limit in cleanroom during filling operation.",
        "Calibration overdue on pH meter used for in-process testing.",
        "Batch record missing initials for critical process step verification.",
        "Incorrect raw material weighed during granulation, caught before dispensing to line.",
    ]
    root_causes = [
        "Operator did not follow SOP step for logbook signature.",
        "Sensor calibration drift beyond tolerance.",
        "Inadequate training on updated batch record format.",
    ]
    rows = []
    for i in range(n):
        rows.append({
            "QMSREC": f"DV{1000+i}", "PRID": f"DV{1000+i}", "PLANT": "1114-API",
            "DEPT_NAME": random.choice(DEPARTMENTS), "SUBDEPT": random.choice(["Line A", "Line B", "QC Lab"]),
            "SHORTDESC": random.choice(descriptions),
            "CLASSIFICATION": random.choice(["Major", "Minor", "Critical"]),
            "DEV_SEV": random.choice(["High", "Medium", "Low"]),
            "DEV_DET": random.choice(["In-process check", "Batch review", "Audit"]),
            "QA_CLASS": random.choice(["Human Error", "Equipment", "Documentation"]),
            "SUMM_INV": "Investigation summary describing what was found during the root cause review of this deviation.",
            "ROOT_CAUSE_IDN": random.choice(root_causes),
            "JUST_NO_RT_CAUSE": "",
            "CLOSE_REV_COMM": "Closed after CAPA verification.",
            "REPEAT_DEV": random.choice(["Y", "N"]),
            "DATE_OF_OCC": _dates(1)[0], "DATE_CLOSED": _dates(1)[0],
            "CAPA_RECNO": f"CAPA{2000+i}" if i % 3 == 0 else None,
        })
    return pd.DataFrame(rows)


def build_capa_df(n: int = 25) -> pd.DataFrame:
    states = ["Closed - Done", "CAPA Work in Progress", "Open", "Pending Approval"]
    rows = []
    for i in range(n):
        rows.append({
            "QMSREC": f"CAPA{2000+i}", "DEPT_NAME": random.choice(DEPARTMENTS),
            "PR_STATE": random.choice(states), "INITIATOR": random.choice(["J. Shah", "P. Mehta", "R. Verma"]),
            "DATEOFINIT": _dates(1)[0],
            "SHORTDESC": "Corrective action to address recurring calibration overdue findings on pH meters used in in-process testing.",
        })
    return pd.DataFrame(rows)


def build_market_complaint_df(n: int = 10) -> pd.DataFrame:
    rows = []
    for i in range(n):
        rows.append({
            "PRID": f"MC{3000+i}", "PROJECT": random.choice(["Insulin Human", "Heparin", "Metformin"]),
            "DATEOFINIT": _dates(1)[0], "DATE_CLOSED": _dates(1)[0],
            "MC_CLASS": random.choice(["Minor", "Major"]),
            "NATURE_OF_COMPL": random.choice(["Packaging defect", "Labeling error", "Physical contamination"]),
            "SRC_OF_COMPL": random.choice(["Customer / Consumer", "Distributor"]),
        })
    return pd.DataFrame(rows)


def build_effectiveness_check_df(n: int = 15) -> pd.DataFrame:
    states = ["Closed - Effective", "Closed - Not Effective", "Open"]
    rows = []
    for i in range(n):
        rows.append({
            "PRID": f"EC{4000+i}", "PROJECT": "AB-Effectiveness Check",
            "PR_STATE": random.choice(states), "DATEOFINIT": _dates(1)[0],
            "EFF_BY": random.choice(["J. Shah", "P. Mehta"]), "EFF_ON": _dates(1)[0],
        })
    return pd.DataFrame(rows)


def build_extension_df(n: int = 20) -> pd.DataFrame:
    states = ["Closed - Done", "Closed - Cancelled", "Open"]
    rows = []
    for i in range(n):
        rows.append({
            "PRID": f"EX{5000+i}", "PROJECT": "AB-Extension", "PR_STATE": random.choice(states),
            "DATEOFINIT": _dates(1)[0], "DUEDATE": _dates(1)[0], "REVDUEDT": _dates(1)[0],
            "MOST_RECENT": random.choice(["Y", "N"]),
        })
    return pd.DataFrame(rows)


BUILDERS = {
    "deviation": build_deviation_df,
    "capa": build_capa_df,
    "market_complaint": build_market_complaint_df,
    "effectiveness_check": build_effectiveness_check_df,
    "extension": build_extension_df,
}


def build_synthetic_dfs(seed: int = 42) -> dict:
    random.seed(seed)
    return {name: builder() for name, builder in BUILDERS.items()}


def load_local_resources(index_root: str):
    """Same return shape as rca_chat.load_resources(): (vectorstores, llm,
    dfs, dataset_descriptions, sql_connections). Rebuilds small FAISS
    indexes fresh into `index_root` every call (fast at this size) instead
    of touching the real index/ folder."""
    with open(rca_chat.CONFIG_PATH, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    ollama_cfg = cfg["ollama"]

    dataset_descriptions = get_dataset_descriptions(cfg)
    dfs = build_synthetic_dfs()

    missing = set(dataset_descriptions) - set(dfs)
    if missing:
        print(f"[local_fixtures] no synthetic builder for {sorted(missing)} -- excluding from this run")
    dfs = {name: df for name, df in dfs.items() if name in dataset_descriptions}
    dataset_descriptions = {name: desc for name, desc in dataset_descriptions.items() if name in dfs}

    for name, df in dfs.items():
        if "DATE_OF_OCC" in df.columns:
            df["_PARSED_DATE"] = pd.to_datetime(df["DATE_OF_OCC"].astype(str), format="%Y%m%d", errors="coerce")

    embeddings = rca_chat.OllamaEmbeddings(base_url=ollama_cfg["base_url"], model=ollama_cfg["embedding_model"])

    os.makedirs(index_root, exist_ok=True)
    vectorstores = {}
    for name, df in dfs.items():
        text_columns = detect_text_columns(df)
        docs = []
        for _, row in df.iterrows():
            case_text = build_case_text(row, text_columns)
            if len(case_text) < 30:
                continue
            docs.append(Document(page_content=case_text, metadata=build_metadata(row, df.columns.tolist())))
        if not docs:
            print(f"[local_fixtures] no usable case documents for '{name}' -- no similarity index built")
            continue
        vs = FAISS.from_documents(docs, embeddings)
        vs.save_local(os.path.join(index_root, f"rca_index_{name}"))
        vectorstores[name] = vs

    llm = rca_chat.ChatOllama(base_url=ollama_cfg["base_url"], model=ollama_cfg["chat_model"],
                              temperature=0, num_predict=rca_chat.MAX_ANSWER_TOKENS)
    sql_connections = rca_chat.build_sql_connections(dfs)

    return vectorstores, llm, dfs, dataset_descriptions, sql_connections
