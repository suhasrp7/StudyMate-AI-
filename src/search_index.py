import os
import json
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import faiss
from sentence_transformers import SentenceTransformer

from .config import BOOKS_DIR, PAPERS_DIR, INDEX_DIR, DEFAULT_MODEL_NAME
from .pdf_utils import extract_text_chunks


class SentenceEmbedder:
	def __init__(self, model_name: str = DEFAULT_MODEL_NAME) -> None:
		self.model_name = model_name
		self.model = SentenceTransformer(model_name)

	def embed(self, texts: List[str]) -> np.ndarray:
		embeddings = self.model.encode(texts, batch_size=16, convert_to_numpy=True, show_progress_bar=False, normalize_embeddings=True)
		return embeddings.astype("float32")


_embedder_cache: Optional[SentenceEmbedder] = None


def get_or_create_embedder() -> SentenceEmbedder:
	global _embedder_cache
	if _embedder_cache is None:
		_embedder_cache = SentenceEmbedder(DEFAULT_MODEL_NAME)
	return _embedder_cache


class FaissIndexManager:
	def __init__(self, embedder: SentenceEmbedder) -> None:
		self.embedder = embedder
		self.index_path = os.path.join(INDEX_DIR, "corpus.index")
		self.meta_path = os.path.join(INDEX_DIR, "corpus_meta.jsonl")
		self.index: Optional[faiss.IndexFlatIP] = None
		self.metadatas: List[Dict] = []
		self.texts: List[str] = []
		self._load_if_exists()

	def has_index(self) -> bool:
		return os.path.isfile(self.index_path) and os.path.isfile(self.meta_path)

	def _load_if_exists(self) -> None:
		if self.has_index():
			self.index = faiss.read_index(self.index_path)
			self.metadatas = []
			self.texts = []
			with open(self.meta_path, "r", encoding="utf-8") as f:
				for line in f:
					obj = json.loads(line)
					self.texts.append(obj["text"])
					self.metadatas.append(obj["metadata"])

	def _save(self, embeddings: np.ndarray) -> None:
		os.makedirs(INDEX_DIR, exist_ok=True)
		faiss.write_index(self.index, self.index_path)
		with open(self.meta_path, "w", encoding="utf-8") as f:
			for text, meta in zip(self.texts, self.metadatas):
				f.write(json.dumps({"text": text, "metadata": meta}, ensure_ascii=False) + "\n")

	def _scan_directories(self, paths: List[str]) -> List[Tuple[str, str, Dict]]:
		items: List[Tuple[str, str, Dict]] = []
		for base in paths:
			for root, _, files in os.walk(base):
				for fn in files:
					if not fn.lower().endswith(".pdf"):
						continue
					full = os.path.join(root, fn)
					kind = "paper" if PAPERS_DIR in full else "book"
					for ch in extract_text_chunks(full):
						meta = ch["metadata"]
						meta["kind"] = kind
						items.append((ch["text"], full, meta))
		return items

	def build_index_from_directories(self, directories: List[str]) -> None:
		items = self._scan_directories(directories)
		self.texts = [t for t, _, _ in items]
		self.metadatas = [m for _, _, m in items]
		if not self.texts:
			# Build empty index with dimension of model
			dummy = self.embedder.embed([" "])
			dim = dummy.shape[1]
			self.index = faiss.IndexFlatIP(dim)
			self._save(dummy[:0])
			return
		embeddings = self.embedder.embed(self.texts)
		dim = embeddings.shape[1]
		self.index = faiss.IndexFlatIP(dim)
		self.index.add(embeddings)
		self._save(embeddings)

	def search(self, query: str, top_k: int = 8, metadata_filter: Optional[Callable[[Dict], bool]] = None) -> List[Dict]:
		if self.index is None or not self.texts:
			return []
		q_emb = self.embedder.embed([query])
		scores, idxs = self.index.search(q_emb, top_k)
		results: List[Dict] = []
		for score, idx in zip(scores[0], idxs[0]):
			if idx == -1:
				continue
			meta = self.metadatas[idx]
			if metadata_filter and not metadata_filter(meta):
				continue
			results.append({
				"text": self.texts[idx],
				"score": float(score),
				"metadata": meta,
			})
		return results


