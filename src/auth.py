import io
import os
import re
from typing import Dict, Tuple, Optional

import pytesseract
from PIL import Image
import fitz  # PyMuPDF

from .config import TESSERACT_PATH


if os.path.isfile(TESSERACT_PATH):
	pytesseract.pytesseract.tesseract_cmd = TESSERACT_PATH


def _ocr_image(image: Image.Image) -> str:
	return pytesseract.image_to_string(image)


def _pdf_to_image_bytes(pdf_bytes: bytes) -> bytes:
	doc = fitz.open(stream=pdf_bytes, filetype="pdf")
	text = []
	for page in doc:
		text.append(page.get_text())
	doc.close()
	return "\n".join(text).encode("utf-8", errors="ignore")


def perform_ocr_on_upload(uploaded_file) -> str:
	"""Accepts a Streamlit UploadedFile (image or PDF). Returns extracted text."""
	name = uploaded_file.name.lower()
	data = uploaded_file.read()
	if name.endswith((".png", ".jpg", ".jpeg")):
		image = Image.open(io.BytesIO(data))
		return _ocr_image(image)
	elif name.endswith(".pdf"):
		# Use PyMuPDF text extraction first; fallback: render first page to image then OCR
		try:
			doc = fitz.open(stream=data, filetype="pdf")
			text = []
			for page in doc:
				page_text = page.get_text()
				if page_text:
					text.append(page_text)
			doc.close()
			if text:
				return "\n".join(text)
		except Exception:
			pass
		# Fallback: render first page to image and OCR
		doc = fitz.open(stream=data, filetype="pdf")
		page = doc.load_page(0)
		pix = page.get_pixmap(dpi=200)
		img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
		ocr_text = _ocr_image(img)
		doc.close()
		return ocr_text
	else:
		raise ValueError("Unsupported file type. Upload PNG, JPG, JPEG, or PDF")


def extract_student_fields(text: str) -> Dict[str, Optional[str]]:
	"""Heuristics to extract name and ID from OCR text."""
	if not text:
		return {"name": None, "id": None}

	# Try ID patterns
	id_match = re.search(r"\bS?\d{4,}\b", text, re.IGNORECASE)
	std_id = id_match.group(0).upper() if id_match else None

	# Try Name patterns (simple heuristic: line with 'Name' or first capitalized words)
	name_match = re.search(r"Name\s*[:\-]\s*(.+)", text, re.IGNORECASE)
	if name_match:
		candidate = name_match.group(1).strip()
		candidate = re.sub(r"[^A-Za-z\s]", "", candidate)
		student_name = " ".join(w.capitalize() for w in candidate.split())
	else:
		# Fallback: take first 2-3 capitalized words
		lines = [l.strip() for l in text.splitlines() if l.strip()]
		student_name = None
		for line in lines[:5]:
			words = re.findall(r"[A-Z][a-z]+", line)
			if len(words) >= 2:
				student_name = " ".join(words[:3])
				break

	return {"name": student_name, "id": std_id}


def verify_student_credentials(
	username: str,
	password: str,
	ocr_name: Optional[str],
	ocr_id: Optional[str],
	students: Dict[str, Dict],
) -> Tuple[bool, Optional[Dict]]:
	"""Very basic authentication + OCR cross-check against registry."""
	if not username or not password:
		return False, None
	record = students.get(username)
	if not record:
		return False, None
	if password != record.get("password"):
		return False, None

	# OCR check: if we got an ID or name, require match; otherwise allow but warn (handled in UI)
	if ocr_id and record.get("id"):
		if ocr_id.upper() != record["id"].upper():
			return False, None
	if ocr_name and record.get("name"):
		# Compare case-insensitive, loose
		if ocr_name.lower() not in record["name"].lower() and record["name"].lower() not in ocr_name.lower():
			return False, None

	return True, record


