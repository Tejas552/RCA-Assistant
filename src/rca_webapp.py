"""
RCA Chatbot -- Web App (with debug details for testing)

Each answer can show a "Debug details" panel: how the question was routed
(cache / keyword / LLM), the SQL that ran, whether a retry was needed,
row count, timings. Toggle it from the sidebar; every question is also
written to logs/app.log as a TRACE line.
"""
import json
import time
import streamlit as st

from rca_chat import (
    load_resources,
    detect_chitchat,
    route_question,
    answer_structured_question,
    answer_question,
    append_turn,
    log_trace,
    logger,
    PROMPT_VERSION,
)

st.set_page_config(page_title="RCA Assistant", page_icon="🧪", layout="centered")


@st.cache_resource(show_spinner="Loading knowledge base and models (first load only)...")
def get_resources():
    return load_resources()


def render_debug(trace: dict) -> None:
    with st.expander("Debug details"):
        sql = trace.get("sql")
        if sql:
            st.code(sql, language="sql")
        st.json({k: v for k, v in trace.items() if k != "sql"})


def main():
    st.title("🧪 RCA Assistant")

    show_debug = st.sidebar.checkbox(
        "Show debug details", value=True,
        help="Shows the route, SQL and timings under each answer. Switch off for normal users.",
    )
    st.sidebar.caption(f"Prompt version {PROMPT_VERSION}")

    try:
        vectorstores, llm, dfs, dataset_descriptions, sql_connections = get_resources()
    except Exception as e:
        st.error(f"Failed to load resources: {e}")
        st.stop()

    dataset_names = ", ".join(dataset_descriptions.keys())
    st.caption(f"Datasets available: **{dataset_names}**.")

    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "qa_history" not in st.session_state:
        st.session_state.qa_history = []

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            if msg.get("caption"):
                st.caption(msg["caption"])
            st.markdown(msg["content"])
            if show_debug and msg.get("trace"):
                render_debug(msg["trace"])

    question = st.chat_input("Ask a question...")
    if not question:
        return

    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    chitchat_reply = detect_chitchat(question, dataset_descriptions)
    if chitchat_reply is not None:
        with st.chat_message("assistant"):
            st.markdown(chitchat_reply)
        st.session_state.messages.append({"role": "assistant", "content": chitchat_reply})
        return

    with st.chat_message("assistant"):
        start_time = time.time()
        history = st.session_state.qa_history
        trace = {"question": question, "prompt_version": PROMPT_VERSION, "via": "webapp"}
        answer, sources = None, []

        with st.spinner("Thinking..."):
            try:
                category, dataset_name, cached_sql = route_question(
                    question, llm, dataset_descriptions, history, trace)
                trace["route_seconds"] = round(time.time() - start_time, 2)
                df = dfs.get(dataset_name)
                if df is None:
                    answer = f"No data loaded for dataset '{dataset_name}'."
                elif category == "STRUCTURED":
                    answer, result_json = answer_structured_question(
                        question, df, dataset_name, llm, sql_connections[dataset_name],
                        history, cached_sql, trace=trace)
                    if result_json is not None:
                        append_turn(history, question, dataset_name, category, answer, raw_data=result_json)
                else:
                    vectorstore = vectorstores.get(dataset_name)
                    if not vectorstore:
                        answer = f"No index built for '{dataset_name}'."
                    else:
                        answer, sources = answer_question(
                            question, vectorstore, dataset_name, llm, history, trace=trace)
                        top_meta = sources[0].metadata if sources else {}
                        append_turn(history, question, dataset_name, category, answer,
                                    raw_data=json.dumps(top_meta, default=str))
            except Exception as e:
                logger.exception("Question failed | %r", question)
                trace["error"] = repr(e)
                answer = f"Error: {e}"

        elapsed = time.time() - start_time
        trace["total_seconds"] = round(elapsed, 2)
        trace["answer_preview"] = (answer or "")[:200]
        log_trace(trace)

        caption = (f"Thought for {elapsed:.2f} seconds  ·  dataset: {trace.get('dataset', '?')}"
                   f"  ·  route: {trace.get('route_source', '?')}")
        if trace.get("sql_source"):
            caption += f"  ·  SQL: {trace['sql_source']}"
        st.caption(caption)
        st.markdown(answer)
        if sources:
            with st.expander(f"Based on these historical '{trace.get('dataset')}' cases"):
                for i, doc in enumerate(sources, 1):
                    st.markdown(f"**{i}.** {doc.metadata}")
        if show_debug:
            render_debug(trace)

    st.session_state.messages.append(
        {"role": "assistant", "content": answer, "caption": caption, "trace": trace})


if __name__ == "__main__":
    main()