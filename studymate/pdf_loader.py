from __future__ import annotations

import io
from typing import List, Dict

import fitz  # PyMuPDF

try:
    from PIL import Image
    HAS_PILLOW = True
except Exception:
    HAS_PILLOW = False

try:
    import pytesseract
    HAS_TESSERACT = True
except Exception:
    HAS_TESSERACT = False


def extract_text_from_pdf_bytes(pdf_bytes: bytes, source_name: str, use_ocr_if_needed: bool = True) -> List[Dict]:
    """
    Extract text from a PDF byte buffer.
    Returns a list of dicts with keys: text, page (1-based), source.
    If a page has no extractable text and OCR is enabled and available, attempts OCR.
    """
    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    pages: List[Dict] = []
    try:
        for page_index in range(len(doc)):
            page = doc.load_page(page_index)
            text = page.get_text("text").strip()
            if not text and use_ocr_if_needed and HAS_PILLOW and HAS_TESSERACT:
                pix = page.get_pixmap(dpi=200)
                img_bytes = pix.tobytes("png")
                image = Image.open(io.BytesIO(img_bytes))
                try:
                    text = pytesseract.image_to_string(image)
                except Exception:
                    text = ""
            pages.append({
                "text": text or "",
                "page": page_index + 1,
                "source": source_name,
            })
    finally:
        doc.close()
    return pages


