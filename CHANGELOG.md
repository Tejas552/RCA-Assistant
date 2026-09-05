# Prompt Changelog

Tracks meaningful changes to the prompts in `src/rca_chat.py`. Every answer
is logged with the `PROMPT_VERSION` active when it was generated (see
`logs/app.log` and `evals/eval_history.jsonl`), so a regression can be
traced back to the exact prompt version that caused it.

Bump `PROMPT_VERSION` in `rca_chat.py` whenever you change prompt wording,
rules, or worked examples -- not for unrelated code changes.

## 1.3 (current)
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