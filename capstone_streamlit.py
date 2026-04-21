"""Research Paper Q&A Assistant Streamlit UI."""

import tempfile
import uuid
from pathlib import Path

import streamlit as st

from agent import ResearchPaperQAAgent


st.set_page_config(page_title="Research Paper Q&A Assistant", page_icon="📄", layout="centered")
st.title("📄 Research Paper Q&A Assistant")
st.caption("Upload a research paper PDF, then ask methodology/results/questions with grounded answers.")


@st.cache_resource
def load_agent():
    return ResearchPaperQAAgent()


agent = load_agent()

if "thread_id" not in st.session_state:
    st.session_state.thread_id = str(uuid.uuid4())[:8]
if "messages" not in st.session_state:
    st.session_state.messages = []
if "uploaded_pdf_path" not in st.session_state:
    st.session_state.uploaded_pdf_path = ""
if "paper_name" not in st.session_state:
    st.session_state.paper_name = ""


with st.sidebar:
    st.header("Paper Tools")
    uploaded_file = st.file_uploader(
        "Upload Research Paper (PDF)",
        type=["pdf"],
        help="The file is parsed and indexed before answering questions.",
    )

    if uploaded_file is not None:
        suffix = Path(uploaded_file.name).suffix or ".pdf"
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp_file:
            tmp_file.write(uploaded_file.read())
            temp_path = tmp_file.name

        st.session_state.uploaded_pdf_path = temp_path
        st.session_state.paper_name = Path(uploaded_file.name).stem

        st.write("### Paper Info")
        st.write(f"File: {uploaded_file.name}")
        st.write(f"Size: {uploaded_file.size / (1024 * 1024):.2f} MB")

        if st.button("Parse and Index PDF", type="primary"):
            with st.spinner("Extracting text and indexing sections..."):
                result = agent.ask(
                    question="Parse and index this uploaded research paper.",
                    thread_id=st.session_state.thread_id,
                    pdf_path=st.session_state.uploaded_pdf_path,
                    paper_name=st.session_state.paper_name,
                )

            extracted = result.get("extracted_text", "")
            if extracted.startswith("ERROR:"):
                st.error(extracted)
            else:
                st.success("PDF parsed and indexed successfully.")
                st.caption(f"Indexed paper: {st.session_state.paper_name}")

    st.divider()
    st.write("### Session")
    st.write(f"Thread: {st.session_state.thread_id}")
    if st.button("New Conversation"):
        st.session_state.thread_id = str(uuid.uuid4())[:8]
        st.session_state.messages = []
        st.rerun()


for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.write(msg["content"])


prompt = st.chat_input("Ask a paper-specific question...")
if prompt:
    with st.chat_message("user"):
        st.write(prompt)
    st.session_state.messages.append({"role": "user", "content": prompt})

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            result = agent.ask(
                question=prompt,
                thread_id=st.session_state.thread_id,
                pdf_path=st.session_state.uploaded_pdf_path or None,
                paper_name=st.session_state.paper_name or None,
            )

            answer = result.get("answer", "This finding is not discussed in the paper.")
            st.write(answer)

            faithfulness = result.get("faithfulness", 0.0)
            route = result.get("route", "retrieve")
            sources = result.get("sources", [])
            st.caption(f"Route: {route} | Faithfulness: {faithfulness:.2f}")
            if sources:
                st.caption(f"Sources: {sources}")

    st.session_state.messages.append({"role": "assistant", "content": answer})
