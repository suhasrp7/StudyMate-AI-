from __future__ import annotations

import json
from typing import List, Dict, Any

import faiss
import numpy as np

from .embeddings import EmbeddingModel


class FAISSIndex:
    def __init__(self, dimension: int) -> None:
        self.dimension = dimension
        self.index = faiss.IndexFlatIP(dimension)
        self._texts: List[str] = []
        self._metadata: List[Dict[str, Any]] = []

    def build(self, embeddings: np.ndarray, metadata: List[Dict[str, Any]], texts: List[str]) -> None:
        if embeddings.dtype != np.float32:
            embeddings = embeddings.astype(np.float32)
        self.index.add(embeddings)
        self._metadata = metadata
        self._texts = texts

    def save(self, index_path: str, meta_path: str) -> None:
        faiss.write_index(self.index, index_path)
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump({
                "dimension": self.dimension,
                "metadata": self._metadata,
                "texts": self._texts,
            }, f, ensure_ascii=False)

    @classmethod
    def load(cls, index_path: str, meta_path: str) -> "FAISSIndex":
        with open(meta_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        dimension = int(data["dimension"])
        obj = cls(dimension)
        obj.index = faiss.read_index(index_path)
        obj._metadata = data["metadata"]
        obj._texts = data["texts"]
        return obj

    def search(self, query: str, emb_model: EmbeddingModel, top_k: int = 5) -> List[Dict[str, Any]]:
        if self.index.ntotal == 0:
            return []
        query_vec = emb_model.encode_query(query)
        query_vec = query_vec.reshape(1, -1).astype(np.float32)
        scores, idxs = self.index.search(query_vec, top_k)
        results: List[Dict[str, Any]] = []
        for i in range(len(idxs[0])):
            idx = int(idxs[0][i])
            if idx < 0 or idx >= len(self._metadata):
                continue
            item = {
                "score": float(scores[0][i]),
                "metadata": self._metadata[idx],
                "text": self._texts[idx],
            }
            results.append(item)
        return results


