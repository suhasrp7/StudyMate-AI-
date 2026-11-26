from __future__ import annotations

from typing import List

import numpy as np
from sentence_transformers import SentenceTransformer


class EmbeddingModel:
    def __init__(self, model_id: str = "sentence-transformers/all-MiniLM-L6-v2") -> None:
        self.model_id = model_id
        self.model = SentenceTransformer(model_id, device=None)

    def encode_texts(self, texts: List[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.get_dimension()), dtype=np.float32)
        embeddings = self.model.encode(
            texts,
            show_progress_bar=False,
            convert_to_numpy=True,
            normalize_embeddings=True,
        )
        return embeddings.astype(np.float32)

    def encode_query(self, query: str) -> np.ndarray:
        return self.encode_texts([query])[0]

    def get_dimension(self) -> int:
        # Trigger a tiny encode to infer dimension if needed
        if not hasattr(self, "_dim"):
            vec = self.encode_texts(["test"])
            self._dim = int(vec.shape[1])
        return self._dim


