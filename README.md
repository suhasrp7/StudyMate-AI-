## StudyMate

An AI-powered academic assistant that lets students upload PDFs (textbooks, notes, papers), ask natural-language questions, and receive grounded answers with citations to the source documents.

### Features
- Upload multiple PDFs
- Clean text extraction using PyMuPDF (optional OCR fallback with Tesseract)
- Chunking and semantic search using SentenceTransformers + FAISS
- Answer generation using Mixtral-8x7B-Instruct via Hugging Face Inference API or IBM watsonx.ai
- Streamlit UI with cited context snippets

### Project Structure
```
C:/Hackthon/
  app.py
  requirements.txt
  README.md
  .env.example
  studymate/
    __init__.py
    pdf_loader.py
    text_processing.py
    embeddings.py
    vectorstore.py
    llm.py
  scripts/
    embed_pdfs.py
  data/
    indexes/   # created at runtime
    uploads/   # created at runtime
```

### Prerequisites
- Python 3.10+
- For OCR (optional): Install Tesseract on your system and ensure `tesseract` is on PATH
- API access for at least one provider:
  - Hugging Face Inference API: HF API token
  - IBM watsonx.ai: URL, API key, Project ID, Model ID

### Setup
1. Create and activate a virtual environment
```powershell
python -m venv .venv
. .\.venv\Scripts\Activate.ps1
```

2. Install dependencies
```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

3. Configure environment variables
- Copy `.env.example` to `.env` and set values:
```
# Choose provider: huggingface or watsonx
PROVIDER=huggingface

# Hugging Face
HF_API_TOKEN=YOUR_TOKEN
HF_MODEL_ID=mistralai/Mixtral-8x7B-Instruct-v0.1

# IBM watsonx
WATSONX_URL=
WATSONX_API_KEY=
WATSONX_PROJECT_ID=
WATSONX_MODEL_ID=mistralai/mixtral-8x7b-instruct-v01

# Embeddings model (SentenceTransformers)
EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2
```

4. Run the app
```powershell
streamlit run app.py
```

### Usage
- Upload one or more PDFs
- Click "Build Index" to process, chunk, and embed
- Ask a question; StudyMate will retrieve top matches and generate a grounded answer with source citations
- You can save and reload indexes between sessions

### CLI: Pre-embed PDFs
```powershell
python scripts/embed_pdfs.py --pdf_dir path\to\pdfs --index_name my_course
```
This creates a FAISS index and metadata under `data/indexes/my_course/` that the UI can load.

### Notes
- For very large PDFs, first run the CLI to embed and reuse the index in the app.
- If a page has no extractable text, and OCR is enabled, the app will attempt OCR for that page.
- On Windows, if FAISS installation fails, try installing a prebuilt wheel or use `pip install faiss-cpu` inside a fresh virtual environment.

### License
MIT
