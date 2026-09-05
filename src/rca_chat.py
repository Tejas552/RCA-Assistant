"""
Interactive RCA chatbot.

Handles TWO kinds of questions:
  1. Structured/factual questions ("latest deviation", "how many deviations
     in Bulk Drug last year", "count by classification", "top 3 departments
     by repeat deviations") -- the LLM writes a pandas query against the
     deviation dataframe, which is then executed in a restricted sandbox
     and the real result is returned. Exact, not guessed.
  2. Similarity / root-cause questions ("what's the likely root cause of
     X", "have we seen something like this before") -- answered using the
     FAISS index + LLM (retrieval-augmented generation), same as
     rca_query.py.

Routing: one quick LLM call classifies each question as STRUCTURED or
SIMILARITY. This is invisible to the user -- they only type one message,
the classify+answer steps happen behind the scenes in the same turn.

No separate database is required -- pandas reading the same Excel file
used by rca_ingest.py acts as the "structured" side; FAISS remains the
"similarity" side.

SAFETY NOTE: the LLM-generated pandas query is executed with eval(), not
exec() -- eval only accepts a single expression, so statements like
imports, assignments, or file/network access are not valid syntax there
to begin with. The execution namespace is further restricted to just
`df` and `pd`, with builtins disabled, as a second layer of defence.

Run:
    python rca_chat.py

Type 'exit' or 'quit' to stop.
"""
import logging
import json
import os
import sys
import time
import yaml
import pandas as pd

# Don't truncate long text fields (e.g. SHORTDESC) when formatting query
# results for display -- default pandas behavior cuts strings to ~50 chars.
pd.set_option("display.max_colwidth", None)
pd.set_option("display.width", None)
pd.set_option("display.max_rows", 50)
from langchain_ollama import OllamaEmbeddings, ChatOllama
from langchain_community.vectorstores import FAISS

# Resolves to <project_root>/config/rca_config.yaml regardless of the
# current working directory the script is launched from.
CONFIG_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "config", "rca_config.yaml"
)

# Log every question, classification, generated query, and error to a file
# so there's a record of what the assistant did -- useful for a QMS tool
# where you may want to review what was asked/answered later.
LOG_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "logs")
os.makedirs(LOG_DIR, exist_ok=True)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler(os.path.join(LOG_DIR, "app.log"), encoding="utf-8"),
    ],
)
logger = logging.getLogger("rca_chat")
TOP_K = 5

# Bump this whenever a prompt in this file changes meaningfully (wording,
# rules, worked examples). Logged with each answer so logs/app.log and
# evals/eval_history.jsonl can be correlated with "which prompt version
# produced this result" -- see CHANGELOG.md for what changed at each version.
PROMPT_VERSION = "1.3"

DF_SCHEMA_DESCRIPTION = """
The dataframe `df` has one row per deviation, with these relevant columns:
- QMSREC (text): deviation record ID, e.g. "DV/AB-BD/2019-039"
- DEPT_NAME (text): department name, e.g. "Bulk Drug(API)", "Quality Assurance", "Quality Control"
- SUBDEPT (text): sub-department
- SHORTDESC (text): short description of the deviation
- CLASSIFICATION (text): deviation classification
- DEV_SEV (text): severity, e.g. "Minor", "Major", "Critical"
- DEV_DET (text): detectability rating
- QA_CLASS (text): QA classification
- REPEAT_DEV (text): whether it's a repeat/systemic deviation, e.g. "Yes"/"No"/NaN
- CAPA_RECNO (text): linked CAPA record number, if any
- _PARSED_DATE (datetime, may be NaT): parsed occurrence date, derived from DATE_OF_OCC (YYYYMMDD format).
  Always use _PARSED_DATE for any date/latest/recent/time-range questions, not DATE_OF_OCC directly.
"""


def load_resources():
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

    print("Loading knowledge base, models, and deviation data... (happens once, at startup)")

    embeddings = OllamaEmbeddings(
        base_url=ollama_cfg["base_url"],
        model=ollama_cfg["embedding_model"],
    )

    vectorstore = FAISS.load_local(
        paths["index_dir"], embeddings, allow_dangerous_deserialization=True
    )

    llm = ChatOllama(
        base_url=ollama_cfg["base_url"],
        model=ollama_cfg["chat_model"],
        temperature=0,
    )

    from db_extract import load_deviation_df
    df = load_deviation_df(cfg, paths)
    # DATE_OF_OCC comes in as an int/string like 20191015 (YYYYMMDD).
    # Parse it once here so date-related questions can sort/filter on a real date.
    df["_PARSED_DATE"] = pd.to_datetime(
        df["DATE_OF_OCC"].astype(str), format="%Y%m%d", errors="coerce"
    )

    print("Ready.\n")
    return vectorstore, llm, df


def classify_question(question: str, llm) -> str:
    """Ask the LLM whether this is a structured/factual lookup on the
    dataset, or a similarity/root-cause question about a new deviation.
    Returns 'STRUCTURED' or 'SIMILARITY'."""
    prompt = f"""Classify the following user question into exactly one category.
Respond with ONLY one word: STRUCTURED or SIMILARITY. No explanation.

STRUCTURED = a factual lookup on a dataset of deviation records -- counts,
sorting, filtering, "latest", "how many", "which department", "top N",
date ranges, averages, etc.

SIMILARITY = the user is describing a new/hypothetical deviation and wants
root cause suggestions based on similar past cases, or is asking a general
open-ended question about patterns/root causes.

Question: "{question}"

Answer with one word only:"""
    response = llm.invoke(prompt)
    label = response.content.strip().upper()
    category = "STRUCTURED" if "STRUCTURED" in label else "SIMILARITY"
    logger.info("Question classified | question=%r | category=%s", question, category)
    return category


def generate_pandas_query(question: str, llm, previous_error: str = None) -> str:
    """Ask the LLM to write a single pandas expression (using `df`) that
    answers the question. Returns the raw expression string."""
    retry_note = ""
    if previous_error:
        retry_note = f"""
Your previous attempt failed with this error: "{previous_error}"
Fix the expression so it actually runs. Common mistakes to avoid: calling
pd.to_datetime() on a boolean result, referencing columns that don't
exist, forgetting .dropna(subset=['_PARSED_DATE']) before sorting by date.
"""

    prompt = f"""You write a single pandas expression to answer a question about a dataframe called `df`.

{DF_SCHEMA_DESCRIPTION}

Rules:
- Output ONLY one line: a single valid Python expression using `df` and/or `pd`.
- Do NOT use assignment (no `=`), imports, print, or any statement -- expression only.
- Do NOT use any function/module other than pandas operations on `df` (no file, os, sys, network access).
- The expression should evaluate to the final answer (a scalar, Series, or small DataFrame).
- No markdown, no backticks, no comments -- just the raw expression.
- DEFAULT COLUMNS: unless the user asks for "all fields", "everything", or a specific column,
  any expression that returns full row(s) should select only these readable columns:
  ['QMSREC','DEPT_NAME','SHORTDESC','CLASSIFICATION','DEV_SEV','REPEAT_DEV','_PARSED_DATE']
  Never dump all ~90 raw columns -- that's unreadable. Use .head(n) for single/small examples too.
- If the user's question clearly asks for one specific detail (e.g. just the ID), it's fine to
  select just that column -- but for open-ended questions ("what is X", "give an example of X",
  "tell me about the latest X"), prefer the fuller readable column set above so the answer is
  self-contained and doesn't need a follow-up question to be useful.
- NEVER return a raw boolean Series/mask (a column of True/False values) as the final answer --
  that is never useful on its own. If you filter or compare on a condition, always finish with an
  aggregation like .shape[0], .sum(), .value_counts(), or select the actual matching rows -- the
  expression must resolve to a count, a value, or real row data, not a True/False mask.
- For "compare X vs Y" or "X vs Y" questions (e.g. two months, two departments, two years),
  compute each side as its own count and combine them into one readable result -- see example below.
- For questions ABOUT the dataset itself ("what data do you have", "what can you tell me about
  this data", "what columns exist", "describe this dataset") -- these are NOT requests for sample
  rows. Answer with a compact overview: total row count, date range, and the key categorical
  columns' unique values (department names, classifications, severities) -- see example below.

Worked examples:
Q: "what data do u have" / "what can you tell me about this dataset"
A: pd.Series({{'total_deviations': len(df), 'date_range': f"{{df['_PARSED_DATE'].min().date()}} to {{df['_PARSED_DATE'].max().date()}}", 'departments': df['DEPT_NAME'].unique().tolist(), 'classifications': df['CLASSIFICATION'].unique().tolist(), 'severities': df['DEV_SEV'].unique().tolist()}})

Q: "what is the latest deviation and when did it emerge"
A: df.dropna(subset=['_PARSED_DATE']).sort_values('_PARSED_DATE', ascending=False)[['QMSREC','DEPT_NAME','SHORTDESC','CLASSIFICATION','_PARSED_DATE']].head(1)

Q: "give an example of any one deviation"
A: df[['QMSREC','DEPT_NAME','SHORTDESC','CLASSIFICATION','DEV_SEV','REPEAT_DEV','_PARSED_DATE']].head(1)

Q: "how many deviations happened in Quality Assurance"
A: df[df['DEPT_NAME'] == 'Quality Assurance'].shape[0]

Q: "top 3 departments by deviation count"
A: df['DEPT_NAME'].value_counts().head(3)

Q: "how many repeat deviations are there"
A: df[df['REPEAT_DEV'].astype(str).str.lower() == 'yes'].shape[0]

Q: "how many deviations were raised in January vs May 2026"
A: pd.Series({{'January 2026': df[(df['_PARSED_DATE'].dt.year==2026)&(df['_PARSED_DATE'].dt.month==1)].shape[0], 'May 2026': df[(df['_PARSED_DATE'].dt.year==2026)&(df['_PARSED_DATE'].dt.month==5)].shape[0]}})
{retry_note}
Question: "{question}"

Pandas expression:"""
    response = llm.invoke(prompt)
    expr = response.content.strip()
    # Strip accidental markdown fencing if the model adds it anyway
    expr = expr.strip("`").replace("python\n", "").strip()
    if expr.lower().startswith("python"):
        expr = expr[6:].strip()
    expr = expr.splitlines()[0].strip()  # safety: only ever take the first line
    logger.info(
        "Pandas query generated | question=%r | expr=%r | retry=%s",
        question, expr, bool(previous_error),
    )
    return expr


# Names the generated expression is allowed to reference. Nothing else --
# builtins are disabled entirely, so things like open(), __import__(),
# exec(), eval() are not reachable from inside the evaluated expression.
def safe_eval_pandas(expr: str, df: pd.DataFrame):
    allowed_globals = {"__builtins__": {}}
    allowed_locals = {"df": df, "pd": pd}
    return eval(expr, allowed_globals, allowed_locals)  # noqa: S307 -- restricted namespace, expression-only


def result_to_clean_json(result) -> str:
    """Convert a pandas query result into clean, compact JSON -- no column
    alignment padding, no row index numbers, no NaN literals cluttering the
    text. This is much easier for a small LLM to read and rephrase than a
    raw pandas .to_string() dump, which tends to just get echoed back."""
    if isinstance(result, pd.DataFrame):
        records = result.where(pd.notna(result), None).to_dict(orient="records")
        return json.dumps(records, default=str, indent=2)
    elif isinstance(result, pd.Series):
        cleaned = {k: (None if pd.isna(v) else v) for k, v in result.items()}
        return json.dumps(cleaned, default=str, indent=2)
    else:
        return json.dumps(result, default=str)


def phrase_structured_answer(question: str, result_json: str, llm) -> str:
    """Turn a cleaned JSON query result into a natural-language answer.
    The LLM is told to use ONLY the data given -- it's not allowed to add
    facts beyond what's in result_json, just phrase it in plain English."""
    prompt = f"""A database query already ran and returned the JSON data below, answering
a user's question about a deviation dataset. Write the answer as 1-2 plain English sentences.

STRICT RULES:
- Do NOT print the JSON, a table, column names, or field names like "DEPT_NAME" -- translate
  them into plain words instead (e.g. DEPT_NAME becomes "department").
- Do NOT mention null/None/NaN values at all -- just omit whatever isn't present.
- Do NOT add, guess, or infer anything not present in the JSON.
- If an ID like "DV/AB-PD/2026-049" is present, include it, since that's how deviations
  are referenced.
- Output ONLY the final sentence(s) -- no preamble, no "Based on the data...".

Example:
JSON: {{"QMSREC": "DV/AB-PD/2026-049", "DEPT_NAME": "Production", "SHORTDESC": "Batch discontinued due to low weight.", "_PARSED_DATE": "2026-08-25"}}
Answer: The latest deviation from Production is DV/AB-PD/2026-049, raised on 2026-08-25: the batch was discontinued due to low weight.

User's question: "{question}"

JSON data:
{result_json}

Answer:"""
    response = llm.invoke(prompt)
    return response.content.strip()


def answer_structured_question(question: str, df: pd.DataFrame, llm) -> str:
    expr = generate_pandas_query(question, llm)
    try:
        result = safe_eval_pandas(expr, df)
    except Exception as e:
        logger.warning("Query failed, retrying | expr=%r | error=%s", expr, e)
        # One retry: feed the error back to the LLM and let it self-correct
        try:
            expr2 = generate_pandas_query(question, llm, previous_error=str(e))
            result = safe_eval_pandas(expr2, df)
            expr = expr2
        except Exception as e2:
            logger.error(
                "Query failed twice | first_expr=%r first_error=%s | second_expr=%r second_error=%s",
                expr, e, expr2, e2,
            )
            return (
                f"I tried twice but couldn't compute this.\n"
                f"First attempt: `{expr}` -> {e}\n"
                f"Second attempt: `{expr2}` -> {e2}\n"
                f"Could you rephrase the question?"
            )

    result_json = result_to_clean_json(result)
    natural_answer = phrase_structured_answer(question, result_json, llm)
    logger.info("Structured answer phrased | raw_result=%r | natural_answer=%r", result_json, natural_answer)
    return natural_answer


def answer_question(question: str, vectorstore, llm):
    similar_docs = vectorstore.similarity_search(question, k=TOP_K)
    logger.info(
        "RAG similarity search | question=%r | matched_cases=%s",
        question, [doc.metadata.get("QMSREC") for doc in similar_docs],
    )

    context_blocks = []
    for i, doc in enumerate(similar_docs, 1):
        meta = doc.metadata
        context_blocks.append(
            f"--- Similar Case {i} (Dept: {meta.get('DEPT_NAME')}, "
            f"Classification: {meta.get('CLASSIFICATION')}, "
            f"Repeat: {meta.get('REPEAT_DEV')}) ---\n{doc.page_content}"
        )
    context = "\n\n".join(context_blocks)

    prompt = f"""You are a QMS root cause analysis assistant for a GMP biologics manufacturing plant.
You answer questions using ONLY the historical deviation cases provided below as context.
If the context doesn't contain enough relevant information to answer confidently, say so plainly
instead of guessing.

User question / new deviation description:
\"\"\"{question}\"\"\"

Below are the {len(similar_docs)} most similar historical deviations from this plant, with their
investigation summaries and identified root causes (where available):

{context}

Answer the user's question. If it looks like a request for root cause analysis of a new deviation:
1. Suggest the most likely root cause(s), citing which historical case(s) support each suggestion.
2. Note if this looks like a repeat/systemic issue rather than an isolated event.
3. Rate your confidence (High/Medium/Low) and explain why.
4. If none of the historical cases are genuinely similar, say so plainly instead of forcing a match.

If it's a general question about the historical cases instead, just answer it directly using the
context above.
"""

    response = llm.invoke(prompt)
    return response.content, similar_docs


def main():
    try:
        vectorstore, llm, df = load_resources()
    except Exception as e:
        print(f"\nFailed to load knowledge base, models, or data: {e}")
        print("Check that rca_ingest.py has been run successfully, and that rca_config.yaml paths are correct.")
        sys.exit(1)

    print("=== RCA Chatbot ===")
    print("Ask about a new deviation (root cause suggestions), or ask factual")
    print("questions like 'what is the latest deviation' or 'count by department'.")
    print("Type 'exit' or 'quit' to stop.\n")

    while True:
        question = input("You: ").strip()
        if not question:
            continue
        if question.lower() in ("exit", "quit"):
            print("Goodbye.")
            break

        print("\nThinking...\n")
        start_time = time.time()

        try:
            category = classify_question(question, llm)
        except Exception as e:
            print(f"Error while classifying question: {e}\n")
            continue

        if category == "STRUCTURED":
            try:
                structured_answer = answer_structured_question(question, df, llm)
            except Exception as e:
                print(f"Error while answering structured question: {e}\n")
                continue
            elapsed = time.time() - start_time
            logger.info("Question answered | category=STRUCTURED | total_latency_sec=%.1f | prompt_version=%s | question=%r", elapsed, PROMPT_VERSION, question)
            print(f"Thought for {elapsed:.0f} seconds\n")
            print("Assistant:")
            print(structured_answer)
            print()
            continue

        try:
            answer, sources = answer_question(question, vectorstore, llm)
        except Exception as e:
            print(f"Error while answering: {e}\n")
            continue

        elapsed = time.time() - start_time
        logger.info("Question answered | category=SIMILARITY | total_latency_sec=%.1f | prompt_version=%s | question=%r", elapsed, PROMPT_VERSION, question)
        print(f"Thought for {elapsed:.0f} seconds\n")
        print("Assistant:")
        print(answer)
        print("\n--- Based on these historical cases ---")
        for i, doc in enumerate(sources, 1):
            meta = doc.metadata
            print(f"  {i}. {meta.get('QMSREC')} (Dept: {meta.get('DEPT_NAME')}, Repeat: {meta.get('REPEAT_DEV')})")
        print()


if __name__ == "__main__":
    main()