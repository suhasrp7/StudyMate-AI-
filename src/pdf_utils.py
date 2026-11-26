import os
from typing import List, Dict, Iterable
import fitz  # PyMuPDF


def read_pdf_bytes(path: str) -> bytes:
	with open(path, "rb") as f:
		return f.read()


def extract_text_chunks(path: str, max_chars: int = 1200, overlap: int = 150) -> Iterable[Dict]:
	"""Yield chunks of text with metadata from a PDF file.
	Each chunk is at most max_chars, with overlap between chunks.
	"""
	doc = fitz.open(path)
	for page_index, page in enumerate(doc):
		text = page.get_text()
		if not text:
			continue
		start = 0
		while start < len(text):
			end = min(start + max_chars, len(text))
			chunk_text = text[start:end]
			yield {
				"text": chunk_text,
				"metadata": {
					"source_path": path,
					"page": page_index + 1,
				}
			}
			start = end - overlap
			if start < 0:
				start = 0
	doc.close()


def extract_references_from_pdf(path: str) -> List[str]:
	"""Simple heuristic to pull references/bibliography sections from PDF.
	Looks for lines after headings containing 'References' or 'Bibliography'.
	"""
	doc = fitz.open(path)
	references: List[str] = []
	for page in doc:
		text = page.get_text()
		if not text:
			continue
		lines = [l.strip() for l in text.splitlines()]
		capture = False
		for line in lines:
			if capture:
				if line and len(line) > 5:
					references.append(line)
			elif line.lower().strip() in {"references", "bibliography", "reference", "works cited"} or "references" in line.lower() or "bibliography" in line.lower():
				capture = True
	doc.close()
	# Deduplicate and trim
	seen = set()
	uniq = []
	for r in references:
		if r not in seen:
			uniq.append(r)
			seen.add(r)
	return uniq[:200]


