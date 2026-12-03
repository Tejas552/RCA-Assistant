# Prompt Changelog

Tracks meaningful changes to the prompts in `src/rca_chat.py`. Every answer
is logged with the `PROMPT_VERSION` active when it was generated (see
`logs/app.log` and `evals/eval_history.jsonl`), so a regression can be
traced back to the exact prompt version that caused it.

Bump `PROMPT_VERSION` in `rca_chat.py` whenever you change prompt wording,
rules, or worked examples -- not for unrelated code changes.

## 2.7 (current)
- `generate_sql_query()`'s rules now require that any column used in a
  WHERE filter also appear in the SELECT list. Found via the eval suite's
  `latest_deviation_by_department` case: the LLM wrote
  `SELECT PLANT, DATE_OF_OCC FROM data WHERE DEPT_NAME = 'Production' ...`
  -- filtering was correct, but DEPT_NAME wasn't selected, so the final
  answer showed Plant/Date and never said "Production" at all.

## 2.2-2.6
- Not documented here -- `PROMPT_VERSION` moved from 2.1 to 2.6 in the
  working tree without changelog entries. Backfill if the specific changes
  are still known; otherwise treat eval_history.jsonl / logs/app.log as
  the record of what prompt version produced which answers in that range.

## 2.1
- First real eval run against the multi-dataset router (12 cases) surfaced
  3 issues, all fixed here:
  1. `root_cause_similarity` and `change_control_similarity` misrouted to
     STRUCTURED/wrong dataset -- added worked examples distinguishing a
     narrative event description (SIMILARITY) from a factual lookup, and
     an explicit rule that a dataset name literally mentioned in the
     question wins over topical similarity to another dataset.
  2. `change_control_count` misrouted to `capa` -- added a worked example
     using the exact "change controls ... by department" phrasing.
  3. `capa_latest` crashed with "truth value of a DataFrame is ambiguous"
     -- `result_to_clean_json()`'s `pd.isna(v)` check could raise on a
     non-scalar value from an unusual query result; added `_safe_isna()`
     guard, and wrapped the whole JSON-formatting + phrasing step in
     `answer_structured_question()` in try/except so a formatting edge
     case degrades to a message instead of crashing the answer entirely.

## 2.0
- Generalized from a single deviation-only dataset to multiple datasets
  (deviation, CAPA, change control, ...): `classify_question_and_dataset()`
  now returns both the answer type AND which dataset a question is about;
  schema descriptions are auto-generated per dataset instead of hardcoded
  deviation columns, so the same prompt logic works across any configured
  table.
- Added `result_to_clean_json()`: query results are converted to compact
  JSON (no row-index numbers, no column-alignment padding, `NaN` becomes
  `null`/omitted) before being handed to the phrasing step. Previously the
  raw `pandas.to_string()` output was fed directly to the LLM, which caused
  it to echo the raw table back (including literal "NaN" values and column
  headers) instead of writing a real sentence.
- Tightened `phrase_structured_answer()`'s prompt with explicit "do NOT"
  rules (no raw field names, no mentioning nulls, no JSON in the output)
  and a worked input->output example.

## 1.2
- Added `phrase_structured_answer()`: a new LLM call that converts the raw
  pandas query result into a natural-language sentence, instead of showing
  the user raw query output directly.

## 1.1
- Added a dataset-overview worked example and rule, so questions like
  "what data do you have" return a compact summary (row count, date range,
  department/classification/severity lists) instead of defaulting to
  `df.head(n)` and dumping sample rows.
- Added a rule against returning raw boolean masks (True/False columns) as
  a final answer -- caught by the "January vs May 2026" comparison
  question, which previously returned an unreduced boolean Series.
- Added a worked example for "compare X vs Y" style questions (two time
  periods, counted and combined into one labeled result).

## 1.0
- Initial structured/similarity routing: `classify_question()` decides
  STRUCTURED vs SIMILARITY, `generate_pandas_query()` writes a pandas
  expression for structured questions, executed via a sandboxed `eval()`.
- Added a retry: if the generated query fails, the error is fed back to
  the LLM for one self-correction attempt before giving up.
- Added default readable-column rules and worked examples for "latest
  deviation" and "give an example of any one deviation" style questions,
  after early testing showed the model either dumping all ~90 raw columns
  or returning a single bare ID with no context.