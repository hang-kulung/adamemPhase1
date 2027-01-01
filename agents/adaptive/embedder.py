"""Sentence embedder shared by the Read, Write and Importance gates."""
from __future__ import annotations

import numpy as np


class BGEEmbedder:
    """BAAI/bge-small-en-v1.5, normalised outputs, one cache keyed by text.

    embed() returns float64 rows (Read and Write features). embed32() returns float32 rows
    (Importance input).
    """

    def __init__(self, model_name: str, device: str = "cpu", dim: int = 384,
                 max_tokens: int = 512, batch_size: int = 32):
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(model_name, device=device)
        if self.model.max_seq_length != max_tokens or self.model.get_sentence_embedding_dimension() != dim:
            raise ValueError("embedding model does not match the adaptive config")
        self.dim = dim
        self.batch_size = batch_size
        self.tokenizer = self.model.tokenizer
        self._vec: dict[str, np.ndarray] = {}

    def _fill(self, texts):
        missing = sorted({t for t in texts if t not in self._vec})
        if missing:
            vecs = self.model.encode(missing, normalize_embeddings=True, batch_size=self.batch_size,
                                     show_progress_bar=False, convert_to_numpy=True)
            for t, v in zip(missing, np.asarray(vecs, dtype=np.float32)):
                self._vec[t] = v

    def embed32(self, texts) -> np.ndarray:
        self._fill(texts)
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        return np.stack([self._vec[t] for t in texts])

    def embed(self, texts) -> np.ndarray:
        return self.embed32(texts).astype(np.float64)

    def n_tokens(self, text: str) -> int:
        return len(self.tokenizer(text, add_special_tokens=False, truncation=False,
                                  verbose=False)["input_ids"])
