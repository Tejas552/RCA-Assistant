"""
RCA Chatbot -- Web App

A browser-based version of rca_chat.py, so people on the office network
can use the assistant without running any Python themselves. Reuses the
exact same classification / query-generation / RAG logic from
rca_chat.py -- this file is just the web UI wrapper.

SETUP (one-time):
    pip install streamlit

RUN (on the machine that has Ollama + the FAISS index):
    streamlit run rca_webapp.py --server.address 0.0.0.0 --server.port 8501

WHO CAN ACCESS IT:
    - You, on this machine:      http://localhost:8501
    - Others on the same office network: http://<this-machine's-IP>:8501
      (find your IP with `ipconfig` on Windows -- look for "IPv4 Address")

NOTES:
    - This machine must stay on and this command must keep running for
      others to access it. Closing the terminal stops the app for everyone.
    - Everyone shares this one machine's Ollama instance -- if many people
      ask questions at the same time, answers will queue up and get slower.
      Fine for a small team; for heavier use, this would need a proper
      server setup later.
    - Windows Firewall may prompt to allow the connection the first time --
      allow it for the app to be reachable from other PCs.
"""
import time

import streamlit as st

from rca_chat import (
    load_resources,
    classify_question,
    answer_structured_question,
    answer_question,
    logger,
    PROMPT_VERSION,
)

st.set_page_config(page_title="RCA Assistant", page_icon="🧪", layout="centered")


@st.cache_resource(show_spinner="Loading knowledge base and models (first load only)...")
def get_resources():
    return load_resources()


def main():
    st.title("🧪 RCA Assistant")
    st.caption(
        "Ask about a new deviation for root-cause suggestions, or ask factual "
        "questions like *'what is the latest deviation'* or *'count by department'*."
    )

    try:
        vectorstore, llm, df = get_resources()
    except Exception as e:
        st.error(
            f"Failed to load knowledge base, models, or data: {e}\n\n"
            "Check that rca_ingest.py has been run successfully, and that "
            "rca_config.yaml paths are correct on this machine."
        )
        st.stop()

    if "messages" not in st.session_state:
        st.session_state.messages = []

    # Replay chat history
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    question = st.chat_input("Ask a question about deviations...")
    if not question:
        return

    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        start_time = time.time()
        with st.spinner("Thinking..."):
            try:
                category = classify_question(question, llm)
            except Exception as e:
                answer = f"Error while classifying question: {e}"
                st.error(answer)
                st.session_state.messages.append({"role": "assistant", "content": answer})
                return

            if category == "STRUCTURED":
                try:
                    answer = answer_structured_question(question, df, llm)
                except Exception as e:
                    answer = f"Error while answering structured question: {e}"
                elapsed = time.time() - start_time
                logger.info("Question answered | category=STRUCTURED | total_latency_sec=%.1f | prompt_version=%s | question=%r | via=webapp", elapsed, PROMPT_VERSION, question)
                st.caption(f"Thought for {elapsed:.0f} seconds")
                st.markdown(answer)
            else:
                try:
                    answer_text, sources = answer_question(question, vectorstore, llm)
                except Exception as e:
                    answer_text = f"Error while answering: {e}"
                    sources = []

                elapsed = time.time() - start_time
                logger.info("Question answered | category=SIMILARITY | total_latency_sec=%.1f | prompt_version=%s | question=%r | via=webapp", elapsed, PROMPT_VERSION, question)
                st.caption(f"Thought for {elapsed:.0f} seconds")
                st.markdown(answer_text)
                if sources:
                    with st.expander("Based on these historical cases"):
                        for i, doc in enumerate(sources, 1):
                            meta = doc.metadata
                            st.markdown(
                                f"**{i}. {meta.get('QMSREC')}** "
                                f"(Dept: {meta.get('DEPT_NAME')}, Repeat: {meta.get('REPEAT_DEV')})"
                            )
                answer = answer_text

        st.session_state.messages.append({"role": "assistant", "content": answer})


if __name__ == "__main__":
    main()