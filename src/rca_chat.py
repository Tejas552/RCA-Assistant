"""
Interactive RCA chatbot -- optimized for low latency and fuzzy matching.

Optimizations:
  1. Fast Dataset Routing: Keyword heuristics bypass the routing LLM call.
  2. Semantic Cache: Checks sql_examples.json for exact matches (0 LLM calls).
  3. Python Rendering: Formats SQL results directly into Markdown tables.
  4. Fuzzy Matching: Uses difflib to map typos/slang to exact SAP DB values.
"""
import json
import logging
import os
import re
import sqlite3
import sys
import time
import difflib
import yaml
import pandas as pd

pd.set_option("display.max_colwidth", None)
pd.set_option("display.width", None)
pd.set_option("display.max_rows", 50)

from langchain_ollama import OllamaEmbeddings, ChatOllama
from langchain_community.vectorstores import FAISS
from langchain_core.messages import HumanMessage, AIMessage, trim_messages

CONFIG_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "config", "rca_config.yaml"
)

LOG_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "logs")
os.makedirs(LOG_DIR, exist_ok=True)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.FileHandler(os.path.join(LOG_DIR, "app.log"), encoding="utf-8")],
)
logger = logging.getLogger("rca_chat")
TOP_K = 5
MAX_HISTORY_TURNS = 4
MAX_RAW_CHARS = 600   # cap on previous-result data pasted back into later prompts
MAX_CASE_CHARS = 700  # cap per retrieved record in the similarity prompt
MAX_ANSWER_TOKENS = 400  # hard cap on any single LLM reply (SQL and routing replies are far shorter)

PROMPT_VERSION = "2.7"

# --- Few-shot SQL example bank & Semantic Cache ------------------------------
SQL_EXAMPLES_PATH = os.path.join(os.path.dirname(CONFIG_PATH), "sql_examples.json")
_SQL_EXAMPLES_CACHE = None

def get_sql_examples() -> dict:
    global _SQL_EXAMPLES_CACHE
    if _SQL_EXAMPLES_CACHE is None:
        if os.path.exists(SQL_EXAMPLES_PATH):
            with open(SQL_EXAMPLES_PATH, encoding="utf-8") as f:
                _SQL_EXAMPLES_CACHE = json.load(f)
        else:
            _SQL_EXAMPLES_CACHE = {}
    return _SQL_EXAMPLES_CACHE

_FILLER_WORDS = {"a", "an", "the", "of", "me", "please", "give", "show", "tell", "display", "get",
                 "can", "you", "could", "i", "want", "see", "need"}

def _normalize_question(q: str) -> tuple:
    """Lowercase, drop filler words and a trailing plural 's', keep word order.
    'Give an example of market complaint' and 'example of market complaints'
    both become ('example', 'market', 'complaint')."""
    out = []
    for w in re.findall(r"[a-z0-9]+", q.lower()):
        if w in _FILLER_WORDS:
            continue
        if len(w) > 3 and w.endswith("s") and not w.endswith("ss"):
            w = w[:-1]
        out.append(w)
    return tuple(out)

def check_cache_exact_match(question: str, dataset_name: str) -> str:
    """Stored SQL for a known question: exact match first, then a match after
    ignoring filler words and plurals. Still no guessing -- every remaining
    word has to be the same, in the same order."""
    examples = get_sql_examples().get(dataset_name, [])
    clean_q = question.strip().lower().rstrip("?")
    for ex in examples:
        if clean_q == ex["question"].strip().lower().rstrip("?"):
            return ex["sql"]
    norm_q = _normalize_question(question)
    if norm_q:
        for ex in examples:
            if norm_q == _normalize_question(ex["question"]):
                return ex["sql"]
    return None

def find_cached_sql(question: str, candidate: str, dataset_names: list, scan_all: bool = False) -> tuple:
    """Returns (dataset, sql) for a stored question, else (None, None). Tries
    the likely dataset first; with scan_all it also checks every dataset and
    accepts only an unambiguous single match."""
    if candidate:
        sql = check_cache_exact_match(question, candidate)
        if sql:
            return candidate, sql
    if scan_all:
        hits = [(n, check_cache_exact_match(question, n)) for n in dataset_names]
        hits = [(n, s) for n, s in hits if s]
        if len(hits) == 1:
            return hits[0]
    return None, None

_WORD_RE = re.compile(r"[a-z0-9]+")

def _tokens(text: str) -> set:
    return {w for w in _WORD_RE.findall(text.lower()) if len(w) > 2}

def select_examples(question: str, dataset_name: str, k: int = 4) -> list:
    """Pick the k examples from sql_examples.json most similar to the question
    (word overlap, no LLM or embedding call), skipping examples whose SQL is a
    duplicate of one already chosen. These are shown to the LLM as few-shot
    examples when it has to write SQL itself."""
    examples = get_sql_examples().get(dataset_name, []) if dataset_name else []
    if not examples:
        return []
    q = _tokens(question)

    def score(ex):
        t = _tokens(ex["question"])
        return len(q & t) / (len(q | t) or 1)

    chosen, seen_sql = [], set()
    for ex in sorted(examples, key=score, reverse=True):
        if ex["sql"] in seen_sql:
            continue
        seen_sql.add(ex["sql"])
        chosen.append(ex)
        if len(chosen) == k:
            break
    return chosen

# --- Fast Dataset Routing ----------------------------------------------------
KEYWORD_DATASET_MAP = {
    "deviation": "deviation",
    "capa": "capa",
    "complaint": "market_complaint",
    "market complaint": "market_complaint",
    "effectiveness": "effectiveness_check",
    "extension": "extension"
}

def fast_detect_dataset(question: str) -> str:
    q_lower = question.lower()
    for kw, ds in KEYWORD_DATASET_MAP.items():
        if kw in q_lower:
            return ds
    return None

def _keyword_datasets(question: str) -> list:
    """All distinct datasets whose keyword appears in the question, in order."""
    q_lower = question.lower()
    found = []
    for kw, ds in KEYWORD_DATASET_MAP.items():
        if kw in q_lower and ds not in found:
            found.append(ds)
    return found

# --- Chit-chat short-circuit -------------------------------------------------
_GREETING_RE = re.compile(r"^\s*(hi|hello|hey|hiya|yo|good\s(morning|afternoon|evening))[\s!.,]*$", re.IGNORECASE)
_THANKS_RE = re.compile(r"^\s*(thanks|thank you|thx|ty)[\s!.,]*$", re.IGNORECASE)
_BYE_RE = re.compile(r"^\s*(bye|goodbye|see ya|see you|later)[\s!.,]*$", re.IGNORECASE)
_HELP_RE = re.compile(r"^\s*(help|what can you do\??|what do you do\??)[\s!.,]*$", re.IGNORECASE)

def detect_chitchat(question: str, dataset_descriptions: dict) -> str:
    names = ", ".join(dataset_descriptions.keys())
    if _GREETING_RE.match(question):
        return f"Hi! I can answer questions about {names} data or help with root-cause suggestions."
    if _THANKS_RE.match(question):
        return "You're welcome -- anything else you'd like to check?"
    if _BYE_RE.match(question):
        return "Goodbye!"
    if _HELP_RE.match(question):
        return f"I can answer factual questions and find precedents across these datasets: {names}."
    return None

# --- Conversation memory -----------------------------------------------------
def get_recent_history(history: list) -> list:
    if not history:
        return []
    return trim_messages(history, max_tokens=MAX_HISTORY_TURNS * 2, token_counter=len, strategy="last")

def last_dataset_from_history(history: list) -> str:
    for msg in reversed(get_recent_history(history)):
        dataset = msg.additional_kwargs.get("dataset")
        if dataset:
            return dataset
    return None

def format_history_for_prompt(history: list) -> str:
    messages = get_recent_history(history)
    if not messages:
        return ""
    lines = ["Recent conversation context:"]
    for msg in messages:
        if isinstance(msg, HumanMessage):
            lines.append(f'- Q: "{msg.content}"')
        elif isinstance(msg, AIMessage):
            raw = msg.additional_kwargs.get("raw_data")
            if raw:
                raw = str(raw)
                if len(raw) > MAX_RAW_CHARS:
                    raw = raw[:MAX_RAW_CHARS] + "... (truncated)"
                lines.append(f"  Raw data: {raw}")
    return "\n".join(lines)

def append_turn(history: list, question: str, dataset_name: str, category: str, answer: str, raw_data: str = None) -> None:
    history.append(HumanMessage(content=question, additional_kwargs={"dataset": dataset_name}))
    history.append(AIMessage(content=answer, additional_kwargs={"dataset": dataset_name, "category": category, "raw_data": raw_data}))

# --- Database Setup ----------------------------------------------------------
def build_sql_connections(dfs: dict) -> dict:
    connections = {}
    for name, df in dfs.items():
        conn = sqlite3.connect(":memory:", check_same_thread=False)
        try:
            conn.setconfig(sqlite3.SQLITE_DBCONFIG_DQS_DML, False)
            conn.setconfig(sqlite3.SQLITE_DBCONFIG_DQS_DDL, False)
        except AttributeError:
            pass
        df.to_sql("data", conn, index=False, if_exists="replace")
        connections[name] = conn
    return connections

def load_resources():
    with open(CONFIG_PATH, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    ollama_cfg = cfg["ollama"]
    paths = cfg["paths"]
    config_dir = os.path.dirname(CONFIG_PATH)
    
    for key in ("deviation_excel", "index_root"):
        if key in paths and not os.path.isabs(paths[key]):
            paths[key] = os.path.normpath(os.path.join(config_dir, paths[key]))

    from db_extract import load_all_dataframes, get_dataset_descriptions
    dfs = load_all_dataframes(cfg, paths)
    dataset_descriptions = get_dataset_descriptions(cfg)

    for name, df in dfs.items():
        if "DATE_OF_OCC" in df.columns:
            df["_PARSED_DATE"] = pd.to_datetime(df["DATE_OF_OCC"].astype(str), format="%Y%m%d", errors="coerce")

    embeddings = OllamaEmbeddings(base_url=ollama_cfg["base_url"], model=ollama_cfg["embedding_model"])
    vectorstores = {}
    for name in dfs:
        index_dir = os.path.join(paths["index_root"], f"rca_index_{name}")
        try:
            vectorstores[name] = FAISS.load_local(index_dir, embeddings, allow_dangerous_deserialization=True)
        except Exception:
            pass

    llm = ChatOllama(base_url=ollama_cfg["base_url"], model=ollama_cfg["chat_model"], temperature=0, num_predict=MAX_ANSWER_TOKENS)
    sql_connections = build_sql_connections(dfs)

    return vectorstores, llm, dfs, dataset_descriptions, sql_connections

# --- LLM Schema & Fuzzy Matching ---------------------------------------------
_SCHEMA_CACHE = {}
_YYYYMMDD_RE = re.compile(r"^\d{8}$")

def _looks_like_yyyymmdd(series: pd.Series) -> bool:
    vals = series.dropna().astype(str).str.replace(r"\.0$", "", regex=True)
    vals = vals[~vals.isin(["", "0", "00000000"])]
    if len(vals) == 0:
        return False
    return vals.str.match(_YYYYMMDD_RE).mean() >= 0.8

def generate_schema_description(df: pd.DataFrame, dataset_name: str = None,
                                max_categorical_cols: int = 20, max_values: int = 12) -> str:
    """Describe the SQLite table `data` to the LLM: ALL columns (not just the
    first 25), date formats, and the exact allowed values of low-cardinality
    text columns (so the LLM can use = with a real value instead of guessing).
    Cached per dataset -- the data doesn't change within a session."""
    key = (dataset_name, tuple(df.columns), len(df))
    if key in _SCHEMA_CACHE:
        return _SCHEMA_CACHE[key]

    col_parts, date_cols, cat_cols = [], [], []
    for col in df.columns:
        s = df[col]
        if pd.api.types.is_datetime64_any_dtype(s):
            col_parts.append(f"{col} (datetime)")
            continue
        if pd.api.types.is_integer_dtype(s):
            t = "integer"
        elif pd.api.types.is_float_dtype(s):
            t = "real"
        else:
            t = "text"
        if _looks_like_yyyymmdd(s):
            t = "date yyyymmdd"
            date_cols.append(col)
        col_parts.append(f"{col} ({t})")

        if t == "text":
            non_null = s.dropna().astype(str).str.strip()
            non_null = non_null[non_null != ""]
            n_unique = non_null.nunique()
            if 2 <= n_unique <= max_values and non_null.str.len().mean() <= 40:
                cat_cols.append((n_unique, col, non_null.value_counts().index.tolist()))

    lines = ["SQLite table `data` with these columns (name and type):", ", ".join(col_parts)]
    if date_cols:
        lines.append("")
        lines.append(
            f"Date columns stored as yyyymmdd ({', '.join(date_cols)}): 0 or 00000000 means empty. "
            "Compare as strings, e.g. COL >= '20260101'; for year or month use substr(COL,1,4) or substr(COL,5,2)."
        )
    if "_PARSED_DATE" in df.columns:
        lines.append(
            "`_PARSED_DATE` is a real date derived from DATE_OF_OCC (text 'YYYY-MM-DD HH:MM:SS'); "
            "for year or month of occurrence you can use strftime('%Y', _PARSED_DATE)."
        )
    if cat_cols:
        # columns with 3+ values first (more informative than Yes/No flags)
        cat_cols.sort(key=lambda x: (x[0] < 3, x[0]))
        lines.append("")
        lines.append("Columns with a fixed set of values (use these exact values with =):")
        for _, col, vals in cat_cols[:max_categorical_cols]:
            lines.append(f"- {col}: " + ", ".join(f"'{v[:40]}'" for v in vals))

    text = "\n".join(lines)
    _SCHEMA_CACHE[key] = text
    return text

def get_fuzzy_hints(question: str, df: pd.DataFrame, max_columns: int = 20) -> str:
    """Scans the question for typos/slang and maps them to exact database strings."""
    hints = []
    q_words = [w for w in re.findall(r'\b\w+\b', question.lower()) if len(w) > 3]
    if not q_words:
        return ""
    
    for col in list(df.columns)[:max_columns]:
        if df[col].dtype == 'object' or pd.api.types.is_string_dtype(df[col]):
            # Get unique values, filtering out long text blocks
            unique_vals = [str(x) for x in df[col].dropna().unique() if 0 < len(str(x)) < 60]
            matched_vals = set()
            
            for val in unique_vals:
                val_lower = val.lower()
                # 1. Direct substring match (e.g., 'insulin' in 'Insulin Human')
                if any(qw in val_lower for qw in q_words):
                    matched_vals.add(val)
                    continue
                # 2. Fuzzy difflib match for typos
                val_words = re.findall(r'\b\w+\b', val_lower)
                for qw in q_words:
                    if difflib.get_close_matches(qw, val_words, n=1, cutoff=0.75):
                        matched_vals.add(val)
                        break
                        
            if matched_vals:
                hints.append(f"- In column '{col}', user likely means: {list(matched_vals)[:3]}")
                
    if hints:
        return "DATABASE EXACT MATCH HINTS (Use these in WHERE clauses):\n" + "\n".join(hints) + "\n"
    return ""

def log_trace(trace: dict) -> None:
    """One JSON line per question in logs/app.log (prefix TRACE): route, SQL,
    cache hit, retry, errors, timings -- the raw material for evaluation."""
    logger.info("TRACE %s", json.dumps(trace, default=str, ensure_ascii=False))

_SIMILARITY_CUES = ("similar", "precedent", "seen before", "happened before", "occurred before", "done before",
                    "ever happened", "ever had", "have we had", "have we seen", "has this happened")
# A lookup is recognised by how the text STARTS ("how many...", "show...", "example of...", "latest...")
# or, for looser cue words, only when it is phrased as a question ("...?"). Narrative event
# descriptions ("the particle count was high in the last batch.") therefore don't match.
_LOOKUP_START_RE = re.compile(
    r"^\s*(please\s+)?(how many|how much|number of|count|list|show|give|display|examples?|latest|most recent|top \d+|compare)\b",
    re.IGNORECASE)
_LOOKUP_ANYWHERE_RE = re.compile(
    r"\b(how many|how much|number of|count|total|averag\w*|latest|most recent|newest|oldest|per|each|versus|vs|examples?)\b",
    re.IGNORECASE)

def rule_based_category(question: str):
    """High-precision wording rules. Returns STRUCTURED, SIMILARITY or None
    (None = wording is unclear, ask the LLM)."""
    q = question.strip().lower()
    if any(cue in q for cue in _SIMILARITY_CUES):
        return "SIMILARITY"
    if _LOOKUP_START_RE.search(q):
        return "STRUCTURED"
    if q.endswith("?") and _LOOKUP_ANYWHERE_RE.search(q):
        return "STRUCTURED"
    return None

def parse_router_output(raw: str, valid_names: list) -> tuple:
    """Tolerant parse of the router's reply. Returns (category or None,
    dataset or None) -- each found anywhere in the text, so a malformed
    reply like 'MARKET_COMPLAINT|market_complaint' still yields the dataset."""
    up = raw.upper().replace(" ", "_")
    category = "STRUCTURED" if "STRUCTURED" in up else ("SIMILARITY" if "SIMILARITY" in up else None)
    dataset = next((n for n in valid_names if n.upper() in up), None)
    return category, dataset

def classify_question_and_dataset(question: str, llm, dataset_descriptions: dict, history: list = None, trace: dict = None) -> tuple:
    valid_names = list(dataset_descriptions.keys())
    dataset_list = "\n".join(f"- {name}: {desc}" for name, desc in dataset_descriptions.items())
    ex1 = valid_names[0]
    ex2 = valid_names[1] if len(valid_names) > 1 else valid_names[0]
    label = lambda n: n.replace("_", " ")

    prompt = f"""Reply with exactly one line in this format: CATEGORY|DATASET
CATEGORY must be exactly STRUCTURED or SIMILARITY (never a dataset name).
- STRUCTURED: the user wants data looked up: counts, lists, examples, latest, filters, comparisons.
- SIMILARITY: the user describes an event, or asks whether something happened before or what is similar.
DATASET must be exactly one of these names:
{dataset_list}

Examples:
"example of {label(ex1)}" -> STRUCTURED|{ex1}
"how many {label(ex2)} records are open" -> STRUCTURED|{ex2}
"have we seen this kind of problem before" -> SIMILARITY|{ex1}
"the log was not signed within the required time" -> SIMILARITY|{ex1}

Question: "{question}"
Answer:"""
    response = llm.invoke(prompt)
    raw = response.content.strip()
    parsed_cat, parsed_ds = parse_router_output(raw, valid_names)
    dataset_name = parsed_ds or last_dataset_from_history(history) or valid_names[0]
    category = parsed_cat or rule_based_category(question) or "SIMILARITY"
    if trace is not None:
        trace["router_raw"] = raw
        trace["router_parse"] = ("ok" if parsed_cat and parsed_ds else
                                 "category_missing" if parsed_ds else
                                 "dataset_missing" if parsed_cat else "unparsed")
    return category, dataset_name

def route_question(question: str, llm, dataset_descriptions: dict, history: list = None, trace: dict = None) -> tuple:
    """Decide how to answer, using the cheapest reliable signal first:
    1. a stored question (cache)        -> no LLM call
    2. clear wording + one dataset named -> no LLM call
    3. otherwise ask the LLM (tolerant parse; clear wording still overrides its category)
    Returns (category, dataset_name, cached_sql) and records the decision in trace."""
    trace = trace if trace is not None else {}
    names = list(dataset_descriptions.keys())
    mentioned = _keyword_datasets(question)
    history_ds = last_dataset_from_history(history)
    if len(mentioned) == 1:
        candidate = mentioned[0]
    elif not mentioned:
        candidate = history_ds
    else:
        candidate = None          # several datasets named: let the LLM decide
    trace["keyword_datasets"] = mentioned

    ds_hit, sql = find_cached_sql(question, candidate, names, scan_all=not mentioned)
    if sql:
        trace.update(route_source="cache", category="STRUCTURED", dataset=ds_hit)
        return "STRUCTURED", ds_hit, sql

    rule_cat = rule_based_category(question)
    if rule_cat and candidate:
        trace.update(route_source="rules", category=rule_cat, dataset=candidate, history_dataset=history_ds)
        return rule_cat, candidate, None

    category, dataset_name = classify_question_and_dataset(question, llm, dataset_descriptions, history, trace)
    trace["llm_dataset"] = dataset_name
    if rule_cat:
        category = rule_cat
    if len(mentioned) == 1:       # a dataset named in the question beats the model's guess
        dataset_name = mentioned[0]
    trace.update(route_source="llm", category=category, dataset=dataset_name, history_dataset=history_ds,
                 keyword_llm_disagree=bool(trace["llm_dataset"] != dataset_name))
    return category, dataset_name, None

def generate_sql_query(question: str, df: pd.DataFrame, llm, dataset_name: str = None, history: list = None,
                       previous_error: str = None, trace: dict = None) -> str:
    schema = generate_schema_description(df, dataset_name)
    fuzzy_hints = get_fuzzy_hints(question, df)
    history_block = format_history_for_prompt(history)

    examples = select_examples(question, dataset_name)
    examples_block = ""
    if examples:
        parts = ["Examples of questions and the SQL that answered them correctly:"]
        for ex in examples:
            parts.append(f'Q: "{ex["question"]}"\nSQL: {ex["sql"]}')
        examples_block = "\n".join(parts) + "\n"

    retry_note = f"\nYour previous attempt failed: {previous_error}\n" if previous_error else ""

    # Static parts (instruction, schema, rules) come first; per-question parts last.
    prompt = f"""You write a single SQLite SQL query to answer a question about a table called `data`.

{schema}

Rules:
- Output ONLY one line: a valid SQLite SELECT statement against the table `data`. No markdown, no explanation.
- Use only the column names listed above, spelled exactly.
- For a column listed with a fixed set of values, filter with = and the exact value (for example PR_STATE = 'Closed - Done'). Use case-insensitive LIKE '%word%' only for free-text columns such as descriptions.
- For "latest", "example" or "show me" questions, select only a few identifying columns (ID, department, description, a date) and add LIMIT 20. Never SELECT *. Count questions need no LIMIT.
- Always include every column you filter in a WHERE clause in the SELECT list too (for example, filtering WHERE DEPT_NAME = 'Production' means DEPT_NAME must also be selected) -- otherwise the answer can't say which value it actually matched.

{examples_block}
{fuzzy_hints}
{history_block}
{retry_note}
Question: "{question}"
SQL query:"""
    if trace is not None:
        trace["fuzzy_hints"] = fuzzy_hints.strip() or None
        trace["examples_used"] = [ex["question"] for ex in examples]
        trace["sql_prompt_chars"] = len(prompt)
    response = llm.invoke(prompt)
    sql = response.content.strip().strip("`").replace("sql\n", "").strip()
    if sql.lower().startswith("sql"):
        sql = sql[3:].strip()
    return " ".join(sql.splitlines()).rstrip(";").strip()

_DISALLOWED_SQL_KEYWORDS = re.compile(r"\b(INSERT|UPDATE|DELETE|DROP|ALTER|CREATE|REPLACE|ATTACH|DETACH|PRAGMA|VACUUM|TRIGGER)\b", re.IGNORECASE)

def safe_eval_sql(sql: str, conn: sqlite3.Connection) -> pd.DataFrame:
    if _DISALLOWED_SQL_KEYWORDS.search(sql):
        raise ValueError("Query contains a disallowed keyword (only SELECT is permitted).")
    return pd.read_sql_query(sql, conn)

def format_result_as_markdown(result: pd.DataFrame) -> str:
    if result.empty:
        return "No matching records found."
    if result.shape == (1, 1):
        return f"**Result:** {result.iloc[0, 0]}"
    if len(result) == 1:
        lines = ["**Record Details:**"]
        for k, v in result.iloc[0].to_dict().items():
            if pd.notna(v) and str(v).strip():
                lines.append(f"- **{str(k).title()}**: {v}")
        return "\n".join(lines)
    try:
        table = result.head(10).to_markdown(index=False)
    except ImportError:
        table = "```text\n" + result.head(10).to_string(index=False) + "\n```"
    if len(result) > 10:
        table += f"\n\n_Showing the first 10 of {len(result)} rows._"
    return table

def answer_structured_question(question: str, df: pd.DataFrame, dataset_name: str, llm, sql_conn: sqlite3.Connection,
                               history: list = None, cached_sql: str = None, trace: dict = None) -> tuple:
    trace = trace if trace is not None else {}
    if cached_sql:
        expr = cached_sql
        trace["sql_source"] = "cache"
    else:
        expr = generate_sql_query(question, df, llm, dataset_name, history, trace=trace)
        trace["sql_source"] = "llm"
    trace["sql"] = expr
    try:
        result = safe_eval_sql(expr, sql_conn)
    except Exception as e:
        logger.warning("SQL failed, retrying | sql=%r | error=%s", expr, e)
        trace["first_sql"], trace["first_error"] = expr, str(e)
        expr = generate_sql_query(question, df, llm, dataset_name, history, previous_error=str(e), trace=trace)
        trace["sql_source"], trace["sql"] = "llm_retry", expr
        try:
            result = safe_eval_sql(expr, sql_conn)
        except Exception as e2:
            logger.error("SQL failed twice | sql=%r | error=%s", expr, e2)
            trace["final_error"] = str(e2)
            return f"I tried twice but couldn't compute this. Error: {e2}", None

    trace["rows"] = len(result)
    # Only the first rows are kept as conversation context for follow-up questions.
    head = result.head(5)
    records = head.where(pd.notna(head), None).to_dict(orient="records")
    return format_result_as_markdown(result), json.dumps(records, default=str)

def answer_question(question: str, vectorstore, dataset_name: str, llm, history: list = None, trace: dict = None):
    """Find the most similar records and answer from them only (no investigation framing)."""
    similar_docs = vectorstore.similarity_search(question, k=TOP_K)
    label = dataset_name.replace("_", " ")
    blocks = []
    for i, doc in enumerate(similar_docs, 1):
        meta = {k: v for k, v in doc.metadata.items() if pd.notna(v) and v not in ("", "nan", "NaT")}
        text = doc.page_content
        if len(text) > MAX_CASE_CHARS:
            text = text[:MAX_CASE_CHARS] + "..."
        blocks.append(f"--- Record {i} ({meta}) ---\n{text}")
    context = "\n\n".join(blocks)
    if trace is not None:
        trace["retrieved"] = [d.metadata.get("QMSREC") or d.metadata.get("PRID") for d in similar_docs]
        trace["context_chars"] = len(context)

    prompt = f"""You answer a question about "{label}" records using ONLY the records below.

Question: "{question}"

Records:
{context}

Rules:
- Use only these records. Do not add general advice or anything that is not in them.
- Refer to a record by its ID (QMSREC or PRID) when you mention it.
- If the records do not answer the question, say so in one sentence.
- Be brief: at most 6 short bullet points or sentences."""
    response = llm.invoke(prompt)
    return response.content, similar_docs

def main():
    try:
        vectorstores, llm, dfs, dataset_descriptions, sql_connections = load_resources()
    except Exception as e:
        print(f"\nFailed to load resources: {e}")
        sys.exit(1)

    print("Type 'exit' to stop.  (set RCA_DEBUG=1 to print how each answer was produced)\n")
    history = []
    debug = os.environ.get("RCA_DEBUG") == "1"

    while True:
        question = input("You: ").strip()
        if not question: continue
        if question.lower() in ("exit", "quit"): break

        if chitchat_reply := detect_chitchat(question, dataset_descriptions):
            print(f"\nAssistant:\n{chitchat_reply}\n")
            continue

        print("\nThinking...\n")
        start_time = time.time()
        trace = {"question": question, "prompt_version": PROMPT_VERSION, "via": "terminal"}
        try:
            category, dataset_name, cached_sql = route_question(question, llm, dataset_descriptions, history, trace)
            trace["route_seconds"] = round(time.time() - start_time, 2)
            df = dfs.get(dataset_name)
            if category == "STRUCTURED":
                answer, result_json = answer_structured_question(
                    question, df, dataset_name, llm, sql_connections[dataset_name], history, cached_sql, trace=trace)
                append_turn(history, question, dataset_name, category, answer, raw_data=result_json)
            else:
                vectorstore = vectorstores.get(dataset_name)
                if vectorstore is None:
                    answer = f"No similarity index built for '{dataset_name}' -- run rca_ingest.py first."
                else:
                    answer, sources = answer_question(question, vectorstore, dataset_name, llm, history, trace=trace)
                    append_turn(history, question, dataset_name, category, answer,
                                raw_data=json.dumps(sources[0].metadata, default=str) if sources else "{}")
        except Exception as e:
            logger.exception("Question failed | %r", question)
            trace["error"] = repr(e)
            trace["total_seconds"] = round(time.time() - start_time, 2)
            log_trace(trace)
            print(f"Error: {e}\n")
            continue

        elapsed = time.time() - start_time
        trace["total_seconds"] = round(elapsed, 2)
        trace["answer_preview"] = answer[:200]
        log_trace(trace)
        print(f"Thought for {elapsed:.2f}s\nAssistant:\n{answer}\n")
        if debug:
            print("[debug]", json.dumps(trace, default=str, ensure_ascii=False), "\n")

if __name__ == "__main__":
    main()