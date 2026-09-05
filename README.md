# RCA Assistant

A fully local, offline chatbot for Root Cause Analysis (RCA) on GMP deviation
records. Runs entirely on local infrastructure via [Ollama](https://ollama.com) —
no API keys, no data leaving the machine.

## What it does

Given a plant's historical deviation records (exported to Excel from a QMS
like SAP/ZQMS), this tool lets you:

- **Ask root-cause questions about a new deviation** — retrieves the most
  similar historical cases and asks a local LLM to suggest likely root
  cause(s), grounded in those precedents (RAG — Retrieval-Augmented Generation).
- **Ask factual/structured questions** — "what's the latest deviation",
  "count by department", "repeat deviations this year" — answered with real
  pandas queries generated on the fly by the LLM and run in a sandboxed
  environment, not guessed.
- **Run trend analysis** — department/severity/classification breakdowns,
  plus LLM-based root-cause theme bucketing across all records.
- **Use it via a browser** — a Streamlit web app wraps the same logic so
  people on the same network can use it without touching Python.

## Architecture

```
Excel export (deviations)
        │
        ▼
  rca_ingest.py  ──►  embeds each case (Ollama) ──► FAISS index
        │
        ▼
┌───────────────────────────────────────────────────────────┐
│                      rca_chat.py                           │
│                                                              │
│   User question                                             │
│        │                                                     │
│        ▼                                                     │
│   classify_question()  (LLM call: STRUCTURED vs SIMILARITY) │
│        │                                                     │
│   ┌────┴─────┐                                               │
│   ▼          ▼                                               │
│ STRUCTURED   SIMILARITY                                      │
│   │             │                                             │
│   ▼             ▼                                             │
│ LLM writes    FAISS similarity search (top-K similar cases)   │
│ pandas query      │                                           │
│   │               ▼                                           │
│   ▼           LLM answers using retrieved cases as context    │
│ sandboxed                                                     │
│ eval() on df                                                  │
└───────────────────────────────────────────────────────────┘
        ▲
        │  (same functions, reused)
  rca_webapp.py  ──►  Streamlit browser UI
```

This is a hybrid **RAG + Text-to-Pandas chatbot with LLM-based query
routing** — the LLM decides *how* to answer (retrieve similar cases, or
write and run a data query) before answering.

## Project structure

```
rca-assistant/
├── README.md
├── requirements.txt
├── .gitignore
├── config/
│   └── rca_config.yaml      # Ollama models + data paths (edit this)
├── data/
│   └── (put your deviation Excel export here — not committed to git)
├── index/
│   └── (FAISS index gets saved here by rca_ingest.py — not committed)
├── logs/
│   └── app.log               # generated at runtime — questions asked,
│                              # classifications, generated queries, errors
├── tests/
│   └── test_core.py          # unit tests for HTML stripping, case-text
│                              # building, and the eval() sandbox's safety
└── src/
    ├── main.py               # single entry point — run this first
    ├── rca_ingest.py          # Step 1: build the FAISS knowledge base
    ├── rca_query.py           # Step 2: one-shot root cause query (CLI)
    ├── rca_trends.py          # Step 3: trend / theme analysis across all records
    ├── rca_chat.py            # Interactive terminal chatbot (structured + RAG)
    └── rca_webapp.py          # Browser-based chat UI (Streamlit), reuses rca_chat.py
```

## Setup

**1. Install [Ollama](https://ollama.com) and pull the required models:**
```bash
ollama pull llama3.1:8b
ollama pull nomic-embed-text
```

**2. Install Python dependencies:**
```bash
pip install -r requirements.txt
```

**3. Configure paths:**

Edit `config/rca_config.yaml` — point `deviation_excel` at your Excel export
(or drop the file into `data/` and use the default relative path already
in the template). Use forward slashes in paths, even on Windows.

**4. Place your data:**

Put your deviation Excel export in `data/`. Expected columns: `QMSREC`,
`DEPT_NAME`, `SUBDEPT`, `SHORTDESC`, `CLASSIFICATION`, `DEV_SEV`, `DEV_DET`,
`QA_CLASS`, `SUMM_INV`, `ROOT_CAUSE_IDN`, `JUST_NO_RT_CAUSE`,
`CLOSE_REV_COMM`, `REPEAT_DEV`, `DATE_OF_OCC`, `CAPA_RECNO`. If your export
uses different headers, adjust `build_case_text()` in `rca_ingest.py`
and `DF_SCHEMA_DESCRIPTION` in `rca_chat.py` accordingly.

## Usage

**Easiest: run the menu-driven entry point:**
```bash
cd src
python main.py
```
Lets you build the index, run the chatbot, run a one-shot query, run trend
analysis, or get the exact command to launch the web app — no need to
remember which of the five scripts to call.

**Or run each script directly:**

**Build the knowledge base (run once, re-run when new deviations come in):**
```bash
cd src
python rca_ingest.py
```

**Interactive terminal chatbot:**
```bash
python rca_chat.py
```

**Browser-based chatbot (accessible to others on your network):**
```bash
streamlit run rca_webapp.py --server.address 0.0.0.0 --server.port 8501
```
- You: `http://localhost:8501`
- Others on the same network: `http://<this-machine's-IP>:8501` (find your
  IP with `ipconfig` on Windows)

Keep this terminal running and this machine on for others to access it.

**One-shot root cause query (edit the example text inside the file first):**
```bash
python rca_query.py
```

**Trend analysis across all records:**
```bash
python rca_trends.py
```

**Run the test suite:**
```bash
cd ..    # project root
pytest tests/
```
Covers HTML stripping, case-text building, and — importantly — confirms
the `eval()` sandbox actually blocks dangerous patterns (imports, file
access, assignment statements) rather than just claiming to.

## Logs

Every question asked through `rca_chat.py` (or `rca_webapp.py`, which
shares the same code) is logged to `logs/app.log`, including which path it
was routed to (structured vs. similarity), the generated pandas query (if
any), matched historical case IDs (if any), and any errors. Useful for
reviewing what the assistant was asked and how it answered.

## Safety notes on the LLM-generated pandas queries

Structured questions are answered by having the LLM write a single pandas
expression, which is then executed with Python's `eval()` — not `exec()` —
inside a restricted namespace exposing only `df` and `pd`, with builtins
disabled. `eval()` only accepts expressions, so statements like imports,
assignments, or file/network access are not valid syntax to pass in to
begin with; the restricted namespace is a second layer of defence on top
of that. This is appropriate for a single-user or small-team local tool
reading its own data — it is not a hardened multi-tenant sandbox.

## Known limitations

- Everyone sharing the web app uses one machine's Ollama instance —
  concurrent usage will queue and slow down. Fine for a small team.
- The 8B chat model can occasionally write an incorrect pandas query;
  `rca_chat.py` retries once with the error fed back before giving up.
- Column names are currently specific to this deviation schema. Extending
  to other QMS record types (CAPA, change control, complaints) would
  require generalizing the schema description and ingest logic to be
  dataset-driven rather than hardcoded.
