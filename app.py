import streamlit as st
import re
import time

from pathlib import Path
from git import Repo

from ingestion import (
    load_documents,
    split_documents,
    create_embeddings
)

from retrieval import create_llm, generate_answer
from langchain_community.vectorstores import FAISS


st.set_page_config(
    page_title="GitHub RAG Assistant",
    page_icon="🤖",
    layout="wide"
)

st.title("🤖 GitHub Repository Assistant")


# Cache embedding model
@st.cache_resource
def get_embeddings():
    return create_embeddings()


# Cache LLM
@st.cache_resource
def get_llm():
    return create_llm()


# Process and cache repository
@st.cache_resource(show_spinner=False, max_entries=3)
def process_repository(repo_url):

    owner, repo_name = repo_url.split("/")[-2:]

    repo_path = Path("repos") / owner / repo_name

    # index_path = Path("faiss_index") / owner / repo_name

    index_path = (
    Path("faiss_index")
    / owner
    / repo_name
    / "1500_300"
)

    embeddings = get_embeddings()

    # Reuse previously saved index
    if (
        (index_path / "index.faiss").exists()
        and (index_path / "index.pkl").exists()
    ):

        vector_store = FAISS.load_local(
            str(index_path),
            embeddings,
            allow_dangerous_deserialization=True
        )

        return vector_store

    # Clone repository
    if not repo_path.exists():

        repo_path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        Repo.clone_from(
            repo_url,
            repo_path,
            depth=1
        )

    # Load and split documents
    documents = load_documents(repo_path)

    chunks = split_documents(documents)

    if not chunks:
        raise ValueError("No supported documents found.")

    # Generate embeddings
    vector_store = FAISS.from_documents(
        chunks,
        embeddings
    )

    # Save for future use
    vector_store.save_local(str(index_path))

    return vector_store


# Initialize session state
if "messages" not in st.session_state:
    st.session_state.messages = []

if "vector_store" not in st.session_state:
    st.session_state.vector_store = None


# Sidebar
with st.sidebar:

    st.header("Repository Settings")

    repo_url = st.text_input(
        "GitHub Repository URL",
        placeholder="https://github.com/pallets/flask"
    ).strip().rstrip("/").removesuffix(".git")

    if st.button("Process Repository"):

        if not re.fullmatch(
            r"https://github\.com/[A-Za-z0-9_-]+/"
            r"[A-Za-z0-9_-][A-Za-z0-9_.-]*",
            repo_url
        ):
            st.warning("Enter a valid GitHub URL.")

        else:

            try:

                start = time.perf_counter()

                with st.spinner("Processing repository..."):

                    store = process_repository(repo_url)

                    st.session_state.vector_store = store
                    st.session_state.messages = []
                    st.session_state.repo = repo_url

                elapsed = time.perf_counter() - start

                st.success(
                    f"Repository ready in {elapsed:.2f} seconds"
                )

            except Exception as e:
                st.error(str(e))


    if st.session_state.vector_store is not None:

        st.divider()

        st.write(st.session_state.repo)

        st.metric(
            "Total Vectors",
            st.session_state.vector_store.index.ntotal
        )


    if st.button("Clear Chat"):

        st.session_state.messages = []
        st.rerun()


# Display chat history
for message in st.session_state.messages:

    with st.chat_message(message["role"]):
        st.markdown(message["content"])


# Chat interface
if st.session_state.vector_store is not None:

    query = st.chat_input("Ask about the repository...")

    if query:

        with st.chat_message("user"):
            st.markdown(query)

        st.session_state.messages.append({
            "role": "user",
            "content": query
        })

        with st.chat_message("assistant"):

            try:

                start = time.perf_counter()

                llm = get_llm()

                response, docs = generate_answer(
                    query,
                    st.session_state.vector_store,
                    llm
                )

                # Stream answer
                answer = st.write_stream(
                    chunk.content
                    for chunk in response
                    if chunk.content
                )

                elapsed = time.perf_counter() - start

                sources = sorted({
                    doc.metadata["source"]
                    for doc in docs
                })

                source_text = "\n\n**Retrieved Sources**\n"

                for source in sources:
                    source_text += f"\n- `{source}`"

                st.markdown(source_text)

                st.caption(
                    f"Response time: {elapsed:.2f} seconds"
                )

                st.session_state.messages.append({
                    "role": "assistant",
                    "content": answer + source_text
                })

            except Exception as e:
                st.error(str(e))

else:

    st.info("Enter a GitHub repository URL to begin.")