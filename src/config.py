import os

BASE_DIR = os.path.abspath(os.path.dirname(__file__))
DATA_DIR = os.path.join(BASE_DIR, "..", "data")
BOOKS_DIR = os.path.abspath(os.path.join(DATA_DIR, "books"))
PAPERS_DIR = os.path.abspath(os.path.join(DATA_DIR, "papers"))
INDEX_DIR = os.path.abspath(os.path.join(BASE_DIR, "..", "indexes"))

DEFAULT_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

TESSERACT_PATH = os.environ.get("TESSERACT_PATH") or r"C:\\Program Files\\Tesseract-OCR\\tesseract.exe"


