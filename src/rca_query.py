"""
Step 2: Ask the assistant to suggest a root cause for a NEW deviation,
grounded in similar past cases from the FAISS index built by rca_ingest.py.
"""
import os
import yaml
from langchain_ollama import OllamaEmbeddings, ChatOllama
from langchain_community.vectorstores import FAISS

# Resolves to <project_root>/config/rca_config.yaml regardless of the
# current working directory the script is launched from.
CONFIG_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "config", "rca_config.yaml"
)
TOP_K = 5


def suggest_root_cause(new_deviation_text: str):
    with open(CONFIG_PATH, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    ollama_cfg = cfg["ollama"]
    paths = cfg["paths"]

    # Resolve relative paths (e.g. "../data/x.xlsx") against the config
    # file's own folder, so this works regardless of current directory.
    config_dir = os.path.dirname(CONFIG_PATH)
    for key in ("deviation_excel", "index_root"):
        if key in paths and not os.path.isabs(paths[key]):
            paths[key] = os.path.normpath(os.path.join(config_dir, paths[key]))

    embeddings = OllamaEmbeddings(
        base_url=ollama_cfg["base_url"],
        model=ollama_cfg["embedding_model"],
    )

    # This script's original purpose is deviation root-cause suggestions
    # specifically -- for other datasets (CAPA, change control) or
    # multi-dataset routing, use rca_chat.py / rca_webapp.py instead.
    index_dir = os.path.join(paths["index_root"], "rca_index_deviation")
    vectorstore = FAISS.load_local(
        index_dir, embeddings, allow_dangerous_deserialization=True
    )

    similar_docs = vectorstore.similarity_search(new_deviation_text, k=TOP_K)

    context_blocks = []
    for i, doc in enumerate(similar_docs, 1):
        meta = doc.metadata
        context_blocks.append(
            f"--- Similar Case {i} (Dept: {meta.get('DEPT_NAME')}, "
            f"Classification: {meta.get('CLASSIFICATION')}, "
            f"Repeat: {meta.get('REPEAT_DEV')}) ---\n{doc.page_content}"
        )
    context = "\n\n".join(context_blocks)

    llm = ChatOllama(
        base_url=ollama_cfg["base_url"],
        model=ollama_cfg["chat_model"],
        temperature=0,
    )

    prompt = f"""You are a QMS root cause analysis assistant for a GMP biologics manufacturing plant.

A new deviation has occurred:
\"\"\"{new_deviation_text}\"\"\"

Below are the {len(similar_docs)} most similar historical deviations from this plant, with their
investigation summaries and identified root causes (where available):

{context}

Based on the new deviation and these historical precedents:
1. Suggest the most likely root cause(s), citing which historical case(s) support each suggestion.
2. Note if this looks like a repeat/systemic issue rather than an isolated event.
3. Rate your confidence (High/Medium/Low) and explain why.
4. If none of the historical cases are genuinely similar, say so plainly instead of forcing a match.
"""

    response = llm.invoke(prompt)
    return response.content, similar_docs


if __name__ == "__main__":
    # Example usage — replace with a real new deviation description
    new_dev = (
        "During batch review, it was observed that the temperature excursion log "
        "for the fermentation vessel was not signed off within the required timeframe."
    )
    suggestion, sources = suggest_root_cause(new_dev)
    print("=== SUGGESTED ROOT CAUSE ANALYSIS ===\n")
    print(suggestion)
