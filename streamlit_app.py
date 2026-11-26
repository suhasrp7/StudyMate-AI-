import os
import base64
from typing import Dict

import streamlit as st

from src.config import BOOKS_DIR, PAPERS_DIR, INDEX_DIR, DEFAULT_MODEL_NAME
from src.data import get_registered_students, get_suggested_books
from src.auth import (
	perform_ocr_on_upload,
	extract_student_fields,
	verify_student_credentials,
)
from src.search_index import (
	get_or_create_embedder,
	FaissIndexManager,
)
from src.pdf_utils import extract_references_from_pdf


st.set_page_config(page_title="E-Library", page_icon="📚", layout="wide")


def ensure_folders() -> None:
	os.makedirs(BOOKS_DIR, exist_ok=True)
	os.makedirs(PAPERS_DIR, exist_ok=True)
	os.makedirs(INDEX_DIR, exist_ok=True)


ensure_folders()


def require_auth() -> bool:
	return st.session_state.get("is_authenticated", False)


def login_view() -> None:
	st.title("E-Library Login")
	st.write("Please login and verify your student identity.")

	col1, col2 = st.columns(2)
	with col1:
		username = st.text_input("Username")
		password = st.text_input("Password", type="password")
	with col2:
		uploaded_id = st.file_uploader("Upload Student ID (image or PDF)", type=["png", "jpg", "jpeg", "pdf"])

	ocr_name = None
	ocr_id = None
	if uploaded_id is not None:
		try:
			ocr_text = perform_ocr_on_upload(uploaded_id)
			fields = extract_student_fields(ocr_text)
			ocr_name = fields.get("name")
			ocr_id = fields.get("id")
			if ocr_name or ocr_id:
				st.success(f"OCR extracted — Name: {ocr_name or 'N/A'} | ID: {ocr_id or 'N/A'}")
			else:
				st.warning("OCR could not confidently extract Name/ID. You can still attempt login if your credentials are correct.")
		except Exception as e:
			st.error(f"OCR failed: {e}")

	if st.button("Login"):
		students = get_registered_students()
		ok, student = verify_student_credentials(username, password, ocr_name, ocr_id, students)
		if ok and student is not None:
			st.session_state["is_authenticated"] = True
			st.session_state["student"] = student
			st.experimental_rerun()
		else:
			st.error("Login or verification failed. Please check credentials and ID upload.")


def sidebar_controls(index_manager: FaissIndexManager) -> None:
	st.sidebar.header("Controls")
	if st.sidebar.button("Rebuild Search Index"):
		with st.spinner("Rebuilding FAISS index..."):
			index_manager.build_index_from_directories([BOOKS_DIR, PAPERS_DIR])
			st.sidebar.success("Index rebuilt.")

	st.sidebar.markdown("---")
	st.sidebar.caption(f"Embedding model: `{DEFAULT_MODEL_NAME}`")


def render_dashboard() -> None:
	student = st.session_state.get("student", {})
	name = student.get("name", "Student")
	stream = student.get("stream", "General")
	st.title(f"Welcome, {name} 👋")
	st.caption(f"Study Stream: {stream}")

	suggested = get_suggested_books(stream)
	st.subheader("Suggested Books 📘")
	if not suggested:
		st.info("No suggestions yet. Add PDFs to the `data/books` folder.")
	else:
		cols = st.columns(3)
		for i, book in enumerate(suggested):
			with cols[i % 3]:
				st.markdown(f"**{book['title']}**")
				st.caption(", ".join(book.get("tags", [])))
				pdf_path = book.get("path")
				if pdf_path and os.path.isfile(pdf_path):
					with open(pdf_path, "rb") as f:
						pdf_bytes = f.read()
					st.download_button("Download", data=pdf_bytes, file_name=os.path.basename(pdf_path))
				else:
					st.button("View (PDF missing)", disabled=True)

	st.markdown("---")
	st.subheader("Search Library 🔍")
	query = st.text_input("Search for topics, titles or concepts")
	search_scope = st.multiselect(
		"Search scope",
		options=["Books", "Papers"],
		default=["Books", "Papers"],
	)
	top_k = st.slider("Results", min_value=3, max_value=20, value=8)

	index_manager = st.session_state.get("index_manager")
	if index_manager is None:
		embedder = get_or_create_embedder()
		index_manager = FaissIndexManager(embedder=embedder)
		st.session_state["index_manager"] = index_manager

	if query:
		def scope_filter(meta: Dict) -> bool:
			kind = meta.get("kind")
			if kind == "book" and "Books" in search_scope:
				return True
			if kind == "paper" and "Papers" in search_scope:
				return True
			return False

		with st.spinner("Searching..."):
			results = index_manager.search(query=query, top_k=top_k, metadata_filter=scope_filter)

		for i, r in enumerate(results):
			meta = r["metadata"]
			st.markdown(f"**{i+1}. {os.path.basename(meta.get('source_path',''))} — p.{meta.get('page', '?')}**")
			st.write(r["text"]) 
			pdf_path = meta.get("source_path")
			if pdf_path and os.path.isfile(pdf_path):
				with open(pdf_path, "rb") as f:
					pdf_bytes = f.read()
				b64 = base64.b64encode(pdf_bytes).decode("utf-8")
				st.markdown(f"<iframe src='data:application/pdf;base64,{b64}' width='100%' height='400px'></iframe>", unsafe_allow_html=True)
			st.markdown("---")

	st.subheader("References 📄")
	refs_files = []
	for root, _, files in os.walk(BOOKS_DIR):
		for fn in files:
			if fn.lower().endswith(".pdf"):
				refs_files.append(os.path.join(root, fn))

	selected_pdf = st.selectbox("Select a PDF to extract references", options=["-"] + refs_files)
	if selected_pdf and selected_pdf != "-":
		with st.spinner("Extracting references..."):
			references = extract_references_from_pdf(selected_pdf)
		if not references:
			st.info("No obvious references found.")
		else:
			for ref in references:
				st.markdown(f"- {ref}")

	st.markdown("---")
	st.subheader("Previous Year Papers 📝")
	# Build subject/year options based on folder structure
	subjects = []
	years_by_subject = {}
	for subj in sorted([d for d in os.listdir(PAPERS_DIR) if os.path.isdir(os.path.join(PAPERS_DIR, d))]):
		subjects.append(subj)
		years = []
		subj_path = os.path.join(PAPERS_DIR, subj)
		for yr in sorted([d for d in os.listdir(subj_path) if os.path.isdir(os.path.join(subj_path, d))]):
			years.append(yr)
		years_by_subject[subj] = years

	selected_subject = st.selectbox("Subject", options=["-"] + subjects)
	selected_year = None
	if selected_subject and selected_subject != "-":
		years = years_by_subject.get(selected_subject, [])
		selected_year = st.selectbox("Year", options=["-"] + years)

	if selected_subject and selected_subject != "-" and selected_year and selected_year != "-":
		paper_dir = os.path.join(PAPERS_DIR, selected_subject, selected_year)
		pdfs = [os.path.join(paper_dir, f) for f in os.listdir(paper_dir) if f.lower().endswith(".pdf")]
		if not pdfs:
			st.info("No papers in this category yet.")
		else:
			for p in pdfs:
				st.markdown(f"- {os.path.basename(p)}")
				with open(p, "rb") as f:
					pdf_bytes = f.read()
				st.download_button("Download", data=pdf_bytes, file_name=os.path.basename(p), key=f"dl-{p}")

		st.markdown("#### Search within Papers")
		papers_query = st.text_input("Search papers by topic or question text", key="papers_q")
		if papers_query:
			def paper_filter(meta: Dict) -> bool:
				return meta.get("kind") == "paper" and selected_subject in meta.get("source_path", "") and selected_year in meta.get("source_path", "")
			with st.spinner("Searching papers..."):
				results = st.session_state["index_manager"].search(papers_query, top_k=10, metadata_filter=paper_filter)
			for r in results:
				meta = r["metadata"]
				st.markdown(f"- {os.path.basename(meta.get('source_path',''))} — p.{meta.get('page','?')}\n\n{r['text']}")


def main() -> None:
	ensure_folders()
	# Initialize index manager (cached in session)
	if st.session_state.get("index_manager") is None:
		embedder = get_or_create_embedder()
		st.session_state["index_manager"] = FaissIndexManager(embedder)
		# Lazy build: if no index files present, build once
		if not st.session_state["index_manager"].has_index():
			with st.spinner("Building initial search index..."):
				st.session_state["index_manager"].build_index_from_directories([BOOKS_DIR, PAPERS_DIR])

	# Sidebar controls
	sidebar_controls(st.session_state["index_manager"]) 

	# Auth gate
	if not require_auth():
		login_view()
		return

	render_dashboard()


if __name__ == "__main__":
	main()
