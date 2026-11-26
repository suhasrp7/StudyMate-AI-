import os
import io
from datetime import datetime
from typing import List, Dict

import streamlit as st
from dotenv import load_dotenv

from studymate.pdf_loader import extract_text_from_pdf_bytes
from studymate.text_processing import chunk_pages
from studymate.embeddings import EmbeddingModel
from studymate.vectorstore import FAISSIndex
from studymate.llm import LLMClient


load_dotenv()

DATA_DIR = os.path.join("data")
UPLOADS_DIR = os.path.join(DATA_DIR, "uploads")
INDEXES_DIR = os.path.join(DATA_DIR, "indexes")
os.makedirs(UPLOADS_DIR, exist_ok=True)
os.makedirs(INDEXES_DIR, exist_ok=True)


def init_state():
    if "index" not in st.session_state:
        st.session_state.index = None
    if "corpus_name" not in st.session_state:
        st.session_state.corpus_name = None
    if "embedding_model" not in st.session_state:
        st.session_state.embedding_model = None
    if "llm_client" not in st.session_state:
        st.session_state.llm_client = None


def get_embedding_model() -> EmbeddingModel:
    if st.session_state.embedding_model is None:
        model_id = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
        st.session_state.embedding_model = EmbeddingModel(model_id=model_id)
    return st.session_state.embedding_model


def get_llm_client() -> LLMClient:
    if st.session_state.llm_client is None:
        provider = os.getenv("PROVIDER", "huggingface").strip().lower()
        st.session_state.llm_client = LLMClient(provider=provider)
    return st.session_state.llm_client


def save_uploaded_files(uploaded_files: List[io.BytesIO], corpus_name: str) -> List[str]:
    saved_paths: List[str] = []
    corpus_dir = os.path.join(UPLOADS_DIR, corpus_name)
    os.makedirs(corpus_dir, exist_ok=True)
    for uf in uploaded_files:
        if not uf.name.lower().endswith(".pdf"):
            continue
        dest_path = os.path.join(corpus_dir, uf.name)
        with open(dest_path, "wb") as f:
            f.write(uf.getbuffer())
        saved_paths.append(dest_path)
    return saved_paths


def build_index_from_pdfs(pdf_paths: List[str], corpus_name: str) -> FAISSIndex:
    pages: List[Dict] = []
    with st.spinner("Extracting text from PDFs..."):
        for path in pdf_paths:
            with open(path, "rb") as f:
                pages.extend(extract_text_from_pdf_bytes(f.read(), source_name=os.path.basename(path)))

    if len(pages) == 0:
        st.warning("No extractable text found in the uploaded PDFs.")
        return None

    with st.spinner("Chunking and embedding text..."):
        chunks = chunk_pages(pages, chunk_size=800, chunk_overlap=200)
        texts = [c["text"] for c in chunks]
        metadata = [
            {"source": c["source"], "page": c["page"], "chunk_id": i}
            for i, c in enumerate(chunks)
        ]
        emb_model = get_embedding_model()
        embeddings = emb_model.encode_texts(texts)

    corpus_dir = os.path.join(INDEXES_DIR, corpus_name)
    os.makedirs(corpus_dir, exist_ok=True)
    index_path = os.path.join(corpus_dir, "index.faiss")
    meta_path = os.path.join(corpus_dir, "metadata.json")

    with st.spinner("Building FAISS index..."):
        vs = FAISSIndex(dimension=embeddings.shape[1])
        vs.build(embeddings, metadata, texts)
        vs.save(index_path, meta_path)
    return vs


def load_index(corpus_name: str) -> FAISSIndex:
    corpus_dir = os.path.join(INDEXES_DIR, corpus_name)
    index_path = os.path.join(corpus_dir, "index.faiss")
    meta_path = os.path.join(corpus_dir, "metadata.json")
    if not (os.path.exists(index_path) and os.path.exists(meta_path)):
        return None
    vs = FAISSIndex.load(index_path, meta_path)
    return vs


def list_existing_corpora() -> List[str]:
    if not os.path.exists(INDEXES_DIR):
        return []
    return [d for d in os.listdir(INDEXES_DIR) if os.path.isdir(os.path.join(INDEXES_DIR, d))]


# Streamlit UI
st.set_page_config(page_title="StudyMate", page_icon="📘", layout="wide")
init_state()
st.title("📘 StudyMate — Ask Questions About Your PDFs")

with st.sidebar:
    st.header("Settings")
    provider = os.getenv("PROVIDER", "huggingface")
    st.caption(f"Provider: {provider}")
    if provider.strip().lower() == "transformers":
        model_id = os.getenv("TRANSFORMERS_MODEL_ID", "ibm-granite/granite-3.1-2b-instruct")
        st.caption(f"Transformers model: {model_id}")

    existing = list_existing_corpora()
    selected_corpus = st.selectbox("Load existing index", ["<None>"] + existing)
    col1, col2 = st.columns([1,1])
    with col1:
        if st.button("Load Index", use_container_width=True, disabled=(selected_corpus == "<None>")):
            vs = load_index(selected_corpus)
            if vs is not None:
                st.session_state.index = vs
                st.session_state.corpus_name = selected_corpus
                st.success(f"Loaded index: {selected_corpus}")
            else:
                st.error("Index files not found.")
    with col2:
        if st.button("Clear Session", use_container_width=True):
            for key in ["index", "corpus_name"]:
                st.session_state[key] = None
            st.experimental_rerun()

st.markdown("---")

uploaded_files = st.file_uploader("Upload one or more PDF files", type=["pdf"], accept_multiple_files=True)
corpus_name_default = datetime.now().strftime("session_%Y%m%d_%H%M%S")
corpus_name = st.text_input("Index name", value=st.session_state.corpus_name or corpus_name_default)

build_disabled = (uploaded_files is None or len(uploaded_files) == 0)
if st.button("Build Index", disabled=build_disabled):
    if build_disabled:
        st.warning("Please upload at least one PDF.")
    else:
        saved = save_uploaded_files(uploaded_files, corpus_name)
        if len(saved) == 0:
            st.error("No valid PDF files were uploaded.")
        else:
            vs = build_index_from_pdfs(saved, corpus_name)
            if vs is not None:
                st.session_state.index = vs
                st.session_state.corpus_name = corpus_name
                st.success(f"Index built and saved as '{corpus_name}'.")

st.markdown("---")

question = st.text_input("Ask a question about your documents")
colA, colB = st.columns([1,1])
with colA:
    top_k = st.slider("Number of context chunks", 3, 10, 5)
with colB:
    max_tokens = st.slider("Max answer tokens", 128, 1024, 512, step=64)

if st.button("Answer"):
    if not question.strip():
        st.warning("Please enter a question.")
    elif st.session_state.index is None:
        st.warning("Please build or load an index first.")
    else:
        with st.spinner("Retrieving context and generating answer..."):
            vs: FAISSIndex = st.session_state.index
            results = vs.search(question, get_embedding_model(), top_k=top_k)
            contexts = []
            for r in results:
                contexts.append({
                    "text": r["text"],
                    "source": r["metadata"].get("source"),
                    "page": r["metadata"].get("page")
                })
            llm = get_llm_client()
            answer = llm.answer(question, contexts, max_new_tokens=max_tokens)

        st.subheader("Answer")
        st.write(answer)

        st.subheader("Matched Context")
        for i, c in enumerate(contexts, start=1):
            with st.expander(f"Context {i}: {c['source']} p.{c['page']}"):
                st.write(c["text"])

st.markdown("\n\n")
st.caption("Built with ❤️ for students. StudyMate uses local embeddings + FAISS for retrieval and Mixtral for answers. Your documents stay local.")
