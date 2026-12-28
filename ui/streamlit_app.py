"""Streamlit chat UI.

If API_URL is set the UI calls the FastAPI service; otherwise it runs the pipeline in-process.
"""
import os
import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

API_URL = os.getenv("API_URL")

EXAMPLES = [
    "Who is eligible for this scheme?",
    "What documents are required to apply?",
    "योजना के लिए कौन पात्र है?",
    "आवेदन कैसे करें?",
]


@st.cache_resource(show_spinner="Loading models...")
def _pipeline():
    from app.ingest import ingest
    from app.rag import RAGPipeline

    pipeline = RAGPipeline()
    if pipeline.store.count() == 0:
        with st.spinner("Indexing scheme documents for the first time..."):
            ingest(settings=pipeline.settings, embedder=pipeline.embedder, store=pipeline.store)
    return pipeline


def ask_backend(question: str, top_k: int) -> dict:
    if API_URL:
        import requests

        resp = requests.post(f"{API_URL.rstrip('/')}/ask", json={"question": question, "top_k": top_k}, timeout=120)
        resp.raise_for_status()
        return resp.json()
    return _pipeline().ask_dict(question, top_k)


st.set_page_config(page_title="Government Scheme Finder", page_icon="🏛️", layout="centered")
st.title("🏛️ Government Scheme Finder")
st.caption("Ask about government schemes in Hindi or English. Answers come only from the indexed official documents, with sources.")

with st.sidebar:
    st.header("Settings")
    top_k = st.slider("Passages to retrieve", 1, 8, 4)
    st.subheader("Try asking")
    for example in EXAMPLES:
        if st.button(example, use_container_width=True):
            st.session_state["pending"] = example
    st.info("General information only. Always confirm details on the scheme's official website.")

if "history" not in st.session_state:
    st.session_state["history"] = []


def render_answer(result: dict) -> None:
    st.markdown(result["answer"])
    if result["sources"]:
        with st.expander(f"Sources ({len(result['sources'])})"):
            for i, src in enumerate(result["sources"], start=1):
                st.markdown(f"**[{i}] {src['scheme']}** - page {src['page']} - relevance {src['score']}")
                st.caption(src["snippet"])


for turn in st.session_state["history"]:
    with st.chat_message("user"):
        st.markdown(turn["question"])
    with st.chat_message("assistant"):
        render_answer(turn["result"])

question = st.chat_input("Ask about a scheme... / योजना के बारे में पूछें...")
if not question:
    question = st.session_state.pop("pending", None)

if question:
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        try:
            with st.spinner("Searching documents..."):
                result = ask_backend(question, top_k)
            render_answer(result)
            st.session_state["history"].append({"question": question, "result": result})
        except Exception as exc:
            st.error(f"Something went wrong: {exc}")
