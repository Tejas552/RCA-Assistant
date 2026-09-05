"""
Basic unit tests for RCA Assistant core logic.

Run from the project root:
    pip install pytest
    pytest tests/

These tests focus on the parts that are cheap to test without Ollama
running (pure functions, and the sandbox safety of safe_eval_pandas) --
they do NOT require a live LLM or FAISS index.
"""
import os
import sys
import pandas as pd
import pytest

SRC_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src")
sys.path.insert(0, SRC_DIR)

from rca_ingest import strip_html, build_case_text
from rca_chat import safe_eval_pandas


# ---------- strip_html ----------

def test_strip_html_removes_tags():
    assert strip_html("<p>Hello <b>world</b></p>") == "Hello world"


def test_strip_html_removes_nbsp_and_collapses_whitespace():
    assert strip_html("Hello&nbsp;&nbsp;world   foo") == "Hello world foo"


def test_strip_html_handles_non_string_input():
    assert strip_html(None) == ""
    assert strip_html(float("nan")) == ""


# ---------- build_case_text ----------

def test_build_case_text_combines_expected_fields():
    row = pd.Series({
        "SHORTDESC": "Temperature excursion in fermentation vessel",
        "CLASSIFICATION": "Major",
        "DEV_SEV": "Major",
        "DEV_DET": "Medium",
        "QA_CLASS": "Class A",
        "SUMM_INV": "<p>Investigation found sensor drift.</p>",
        "ROOT_CAUSE_IDN": "Calibration overdue",
        "JUST_NO_RT_CAUSE": None,
        "CLOSE_REV_COMM": "Closed after CAPA",
        "REPEAT_DEV": "No",
    })
    text = build_case_text(row)
    assert "Temperature excursion" in text
    assert "Calibration overdue" in text
    assert "Investigation found sensor drift." in text  # HTML stripped
    assert "<p>" not in text


# ---------- safe_eval_pandas sandbox ----------

@pytest.fixture
def sample_df():
    return pd.DataFrame({
        "QMSREC": ["DV-001", "DV-002", "DV-003"],
        "DEPT_NAME": ["QA", "QC", "QA"],
        "DEV_SEV": ["Major", "Minor", "Major"],
    })


def test_safe_eval_allows_normal_pandas_query(sample_df):
    result = safe_eval_pandas("df[df['DEPT_NAME'] == 'QA'].shape[0]", sample_df)
    assert result == 2


def test_safe_eval_allows_value_counts(sample_df):
    result = safe_eval_pandas("df['DEV_SEV'].value_counts()", sample_df)
    assert result["Major"] == 2
    assert result["Minor"] == 1


def test_safe_eval_blocks_builtins(sample_df):
    # __builtins__ is disabled -- open(), __import__(), etc. must not be reachable
    with pytest.raises(Exception):
        safe_eval_pandas("open('/etc/passwd').read()", sample_df)


def test_safe_eval_blocks_import(sample_df):
    # eval() only accepts expressions -- "import" is a statement and is a
    # syntax error when passed to eval(), which is exactly the point.
    with pytest.raises(Exception):
        safe_eval_pandas("__import__('os').system('echo hi')", sample_df)


def test_safe_eval_blocks_assignment_statements(sample_df):
    # Assignment is a statement, not an expression -- invalid syntax for eval()
    with pytest.raises(SyntaxError):
        safe_eval_pandas("x = 1", sample_df)
