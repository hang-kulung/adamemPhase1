"""
Flat RAG agent: embed every prior turn, FAISS top-k cosine retrieval,
unconditional write-back of every turn (Phase 1 has no write-gating — that's
a Phase 2 / AdaMem component, per plan Fixed Decisions).
"""
from __future__ import annotations

import hashlib
import time
import uuid
from typing import Any

from jaraco import text
import numpy as np

from agents.base import GenerationRecord, MemoryAgent, RetrievalRecord, WriteRecord
from llm.qwen_wrapper import LLMBackend
from schema.task_session import Turn


_BGE_CACHE = {}

class BGEEmbedder:
    def __init__(self, model_name="BAAI/bge-small-en-v1.5"):
        from sentence_transformers import SentenceTransformer
        if model_name not in _BGE_CACHE:
            _BGE_CACHE[model_name] = SentenceTransformer(model_name, device="cpu")
        self.model = _BGE_CACHE[model_name]
        self.dim = self.model.get_sentence_embedding_dimension()

    def encode(self, text):
        return self.model.encode(text, normalize_embeddings=True).astype(np.float32)


def build_embedder(embedding_cfg):
    if embedding_cfg.get("model") == "hash":
        return SimpleEmbedder(dim=embedding_cfg.get("dim", 384))
    return BGEEmbedder(embedding_cfg["model"])

class SimpleEmbedder:
    """Deterministic hash-based embedder stand-in, same interface a real
    sentence-transformers model would expose (`.encode(text) -> np.ndarray`).
    Swap for BAAI/bge-small-en-v1.5 (per config) when running for real —
    this exists so the RAG agent is testable without network/model access.
    """

    def __init__(self, dim: int = 384):
        self.dim = dim

    def encode(self, text: str) -> np.ndarray:
        seed = int(hashlib.sha256(text.encode()).hexdigest()[:8], 16)
        # seed = abs(hash(text)) % (2**32)
        rng = np.random.default_rng(seed)
        v = rng.normal(size=(self.dim,)).astype(np.float32)
        return v / (np.linalg.norm(v) + 1e-8)


class _FlatIndex:
    """Minimal cosine-similarity flat index. Uses faiss if available,
    otherwise falls back to a pure-numpy implementation so this module
    doesn't hard-fail in environments without faiss installed."""

    def __init__(self, dim: int):
        self.dim = dim
        self._vectors: list[np.ndarray] = []
        self._ids: list[str] = []
        self._use_faiss = False
        try:
            import faiss  # noqa: F401
            self._use_faiss = True
            self._faiss = faiss
            self._index = faiss.IndexFlatIP(dim)
        except ImportError:
            self._index = None

    def add(self, memory_id: str, vector: np.ndarray) -> None:
        self._ids.append(memory_id)
        self._vectors.append(vector)
        if self._use_faiss:
            self._index.add(vector.reshape(1, -1).astype(np.float32))

    def search(self, query_vector: np.ndarray, top_k: int) -> list[tuple[str, float]]:
        if not self._vectors:
            return []
        top_k = min(top_k, len(self._vectors))
        if self._use_faiss:
            scores, idxs = self._index.search(query_vector.reshape(1, -1).astype(np.float32), top_k)
            return [(self._ids[i], float(scores[0][rank])) for rank, i in enumerate(idxs[0]) if i != -1]
        mat = np.stack(self._vectors)
        sims = mat @ query_vector
        top_idx = np.argsort(-sims)[:top_k]
        return [(self._ids[i], float(sims[i])) for i in top_idx]


class RAGAgent(MemoryAgent):
    strategy_name = "rag"

    def __init__(self, llm: LLMBackend, embedder, embed_dim: int = 384, top_k: int = 5, max_new_tokens: int = 512, temperature: float = 0.0):
        self.llm = llm
        self.embedder = embedder
        self.top_k = top_k
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self._index: _FlatIndex
        self._store: dict[str, str] = {}
        self.reset()

    def reset(self) -> None:
        self._index = _FlatIndex(self.embedder.dim)
        self._store = {}

    def retrieve(self, turn: Turn) -> tuple[str, RetrievalRecord]:
        t0 = time.perf_counter()
        query = turn.observation
        qvec = self.embedder.encode(query)
        hits = self._index.search(qvec, self.top_k)
        retrieved_items = [
            {"memory_id": mid, "score": score, "rank": rank + 1, "content": self._store[mid]}
            for rank, (mid, score) in enumerate(hits)
        ]
        latency_ms = (time.perf_counter() - t0) * 1000
        context = "\n".join(item["content"] for item in retrieved_items)
        record = RetrievalRecord(
            turn_id=turn.turn_id,
            query=query,
            retrieved_items=retrieved_items,
            retrieval_latency_ms=latency_ms,
            strategy_specific={"embedding_model": "configured_embedder", "similarity": "cosine"},
        )
        return context, record

    def generate(self, turn: Turn, retrieved_context: str) -> GenerationRecord:
        prompt = f"Context:\n{retrieved_context}\n\nObservation:\n{turn.observation}\n\nResponse:"
        gen = self.llm.generate(prompt, self.max_new_tokens, self.temperature)
        return GenerationRecord(
            turn_id=turn.turn_id,
            prompt=prompt,
            response=gen.response,
            generation_latency_ms=gen.generation_latency_ms,
        )

    def write(self, turn: Turn, generation: GenerationRecord) -> list[WriteRecord]:
        # Phase 1: unconditional write of every turn's content (no importance
        # gating yet — that's Phase 2 / AdaMem).
        t0 = time.perf_counter()
        memory_id = f"rag_{uuid.uuid4().hex[:8]}"
        content = f"{turn.observation}\n{generation.response}"
        vec = self.embedder.encode(content)
        self._index.add(memory_id, vec)
        self._store[memory_id] = content
        latency_ms = (time.perf_counter() - t0) * 1000
        return [
            WriteRecord(
                turn_id=turn.turn_id,
                memory_id=memory_id,
                content=content,
                destination="rag",
                write_time_ms=latency_ms,
            )
        ]

    def get_state_snapshot(self) -> dict[str, Any]:
        return {
            "num_memories": len(self._store),
            "memory_ids": list(self._store.keys()),
            "index_backend": "faiss" if self._index._use_faiss else "numpy_fallback",
        }
