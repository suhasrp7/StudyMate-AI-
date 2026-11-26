from __future__ import annotations

from typing import List, Dict


def _split_text_by_sentences(text: str) -> List[str]:
    # Simple sentence splitter; avoids heavy deps. Fallback to period-based.
    if not text:
        return []
    parts = []
    buf = []
    end_marks = {".", "?", "!"}
    for ch in text:
        buf.append(ch)
        if ch in end_marks and len(buf) > 0:
            parts.append("".join(buf).strip())
            buf = []
    if buf:
        parts.append("".join(buf).strip())
    # Remove empty
    return [p for p in parts if p]


def chunk_pages(pages: List[Dict], chunk_size: int = 800, chunk_overlap: int = 200) -> List[Dict]:
    """
    Convert page dicts into overlapping chunks preserving source and page.
    Each chunk has keys: text, source, page, start_idx.
    """
    chunks: List[Dict] = []
    for page in pages:
        text = page.get("text", "") or ""
        source = page.get("source")
        page_no = page.get("page")
        if not text.strip():
            continue
        sentences = _split_text_by_sentences(text)
        current = []
        current_len = 0
        for sent in sentences:
            if current_len + len(sent) <= chunk_size:
                current.append(sent)
                current_len += len(sent)
            else:
                if current:
                    chunk_text = " ".join(current).strip()
                    chunks.append({
                        "text": chunk_text,
                        "source": source,
                        "page": page_no,
                    })
                # overlap
                overlap_text = " ".join(current)[-chunk_overlap:].strip() if chunk_overlap > 0 else ""
                if overlap_text:
                    current = [overlap_text, sent]
                    current_len = len(overlap_text) + len(sent)
                else:
                    current = [sent]
                    current_len = len(sent)
        if current:
            chunk_text = " ".join(current).strip()
            if chunk_text:
                chunks.append({
                    "text": chunk_text,
                    "source": source,
                    "page": page_no,
                })
    return chunks


