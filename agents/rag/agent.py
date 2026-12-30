"""Flat RAG: embed every stored turn, FAISS (or numpy fallback) top-k cosine retrieval.
Memory ids are deterministic (rag_<turn_id>) and every item carries source_turn_ids so
retrieval can be checked against gold evidence.

Answers come from the plain base Qwen2.5-7B with the RAG system prompt
(agents/rag/prompts/system.md) in the tagged format of agents/prompting.py."""
from __future__ import annotations

import hashlib
import time
from pathlib import Path
from typing import Any, Optional

import threading

import numpy as np

from agents import prompting
from agents.base import GenerationRecord, MemoryAgent, RetrievalRecord, WriteRecord
from llm.qwen_wrapper import LLMBackend
from schema.task_session import Turn


class SimpleEmbedder:
    """Stable hash embedder for --mock / plumbing tests only (no semantics)."""
    def __init__(self, dim: int = 384):
        self.dim = dim

    def encode(self, text: str) -> np.ndarray:
        seed = int(hashlib.sha256(text.encode()).hexdigest()[:8], 16)
        v = np.random.default_rng(seed).normal(size=(self.dim,)).astype(np.float32)
        return v / (np.linalg.norm(v) + 1e-8)


_BGE_CACHE: dict = {}


class BGEEmbedder:
    def __init__(self, model_name="BAAI/bge-small-en-v1.5"):
        from sentence_transformers import SentenceTransformer
        if model_name not in _BGE_CACHE:
            _BGE_CACHE[model_name] = SentenceTransformer(model_name, device="cpu")
        self.model = _BGE_CACHE[model_name]
        self.dim = self.model.get_sentence_embedding_dimension()

    def encode(self, text):
        return self.model.encode(text, normalize_embeddings=True).astype(np.float32)


class _LazyEmbedder:
    """Builds the real embedder on first use. Benchmark scripts build the embedder up front, but
    MEM1 never embeds; a MEM1-only session (vLLM on Kaggle) has no embedding server to connect to."""

    def __init__(self, factory):
        self._factory, self._impl = factory, None
        self._lock = threading.Lock()

    def _get(self):
        with self._lock:
            if self._impl is None:
                self._impl = self._factory()
            return self._impl

    @property
    def dim(self) -> int:
        return self._get().dim

    def encode(self, text: str) -> np.ndarray:
        return self._get().encode(text)

    def __getattr__(self, name):
        return getattr(self._get(), name)


def build_embedder(embedding_cfg):
    if embedding_cfg.get("model") == "hash":
        return SimpleEmbedder(dim=embedding_cfg.get("dim", 384))
    if embedding_cfg.get("backend") == "remote":
        def remote():
            from llm.remote_backend import RemoteEmbedder
            return RemoteEmbedder(embedding_cfg["model"])
        return _LazyEmbedder(remote)
    return _LazyEmbedder(lambda: BGEEmbedder(embedding_cfg["model"]))


class _FlatIndex:
    def __init__(self, dim: int):
        self.dim = dim
        self._vectors: list[np.ndarray] = []
        self._ids: list[str] = []
        self._use_faiss = False
        try:
            import faiss
            self._faiss = faiss
            self._index = faiss.IndexFlatIP(dim)
            self._use_faiss = True
        except ImportError:
            self._index = None

    def add(self, memory_id: str, vector: np.ndarray) -> None:
        self._ids.append(memory_id)
        self._vectors.append(vector)
        if self._use_faiss:
            self._index.add(vector.reshape(1, -1).astype(np.float32))

    def search(self, qv: np.ndarray, top_k: int) -> list[tuple[str, float]]:
        if not self._vectors:
            return []
        top_k = min(top_k, len(self._vectors))
        if self._use_faiss:
            scores, idxs = self._index.search(qv.reshape(1, -1).astype(np.float32), top_k)
            return [(self._ids[i], float(scores[0][r])) for r, i in enumerate(idxs[0]) if i != -1]
        sims = np.stack(self._vectors) @ qv
        return [(self._ids[i], float(sims[i])) for i in np.argsort(-sims)[:top_k]]


SYSTEM_PROMPT_FILE = Path(__file__).resolve().parent / "prompts" / "system.md"
TIME_ORDER_PROMPT_FILE = SYSTEM_PROMPT_FILE.with_name("system_time.md")
NO_MEMORIES = "(no memories found)"


def format_memory_lines(items: list[dict[str, Any]]) -> str:
    """One numbered line per retrieved memory: "1. [rag_D1_3 | turn D1_3] text"."""
    if not items:
        return NO_MEMORIES
    return "\n".join(f"{i['rank']}. [{i['memory_id']} | turn {', '.join(i['source_turn_ids'])}] {i['content']}"
                     for i in items)


class RAGAgent(MemoryAgent):
    strategy_name = "rag"

    def __init__(self, llm: LLMBackend, embedder, top_k: int = 5,
                 max_new_tokens: int = 128, temperature: float = 0.0,
                 system_prompt_file: Optional[str | Path] = None, memory_order: str = "rank"):
        self.llm = llm
        self.embedder = embedder
        self.top_k = top_k
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        # "time" lists the same retrieved messages oldest first, with a system prompt that says so.
        self.memory_order = prompting.check_memory_order(memory_order)
        self.system_prompt = prompting.load_prompt(system_prompt_file or (
            TIME_ORDER_PROMPT_FILE if memory_order == "time" else SYSTEM_PROMPT_FILE))
        self.reset()

    def reset(self) -> None:
        self._index = _FlatIndex(self.embedder.dim)
        self._store: dict[str, str] = {}
        self._source: dict[str, str] = {}

    def retrieve(self, turn: Turn) -> tuple[str, RetrievalRecord]:
        t0 = time.perf_counter()
        hits = self._index.search(self.embedder.encode(turn.observation), self.top_k)
        items = [{"memory_id": mid, "score": s, "rank": r + 1, "content": self._store[mid],
                  "source_turn_ids": [self._source[mid]]} for r, (mid, s) in enumerate(hits)]
        record = RetrievalRecord(turn.turn_id, turn.observation, items,
                                 (time.perf_counter() - t0) * 1000,
                                 {"similarity": "cosine", "index_backend": "faiss" if self._index._use_faiss else "numpy"})
        if self.memory_order == "rank":
            return format_memory_lines(items), record
        listed = prompting.oldest_first(items, self._index._ids)
        record.strategy_specific.update(memory_order="time", prompt_order=[i["memory_id"] for i in listed])
        return format_memory_lines(listed), record

    def generate(self, turn: Turn, retrieved_context: str) -> GenerationRecord:
        system = prompting.system_with_rule(self.system_prompt, turn.metadata.get(prompting.BENCHMARK_RULE_KEY))
        prompt = prompting.render(system, [
            ("user", turn.observation.strip()),
            ("memories", retrieved_context.strip() or NO_MEMORIES)])
        g, response, diagnostics = prompting.generate_answer(
            self.llm, prompt, self.max_new_tokens, self.temperature)
        return GenerationRecord(turn.turn_id, prompt, response, g.generation_latency_ms,
                                strategy_specific=diagnostics)

    def _store_memory(self, turn: Turn, content: str) -> WriteRecord:
        t0 = time.perf_counter()
        memory_id = f"rag_{turn.turn_id}"
        self._index.add(memory_id, self.embedder.encode(content))
        self._store[memory_id] = content
        self._source[memory_id] = turn.turn_id
        return WriteRecord(turn.turn_id, memory_id, content, "rag", (time.perf_counter() - t0) * 1000,
                           {"source_turn_id": turn.turn_id})

    def observe(self, turn: Turn) -> tuple[list[WriteRecord], Optional[GenerationRecord]]:
        return [self._store_memory(turn, turn.observation)], None

    def write(self, turn: Turn, generation: GenerationRecord) -> list[WriteRecord]:
        return [self._store_memory(turn, f"{turn.observation}\n{generation.response}")]

    def get_state_snapshot(self) -> dict[str, Any]:
        return {"num_memories": len(self._store), "memory_ids": list(self._store.keys()),
                "index_backend": "faiss" if self._index._use_faiss else "numpy_fallback"}

    def export_state(self, out_dir) -> None:
        import json
        from pathlib import Path
        out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
        ids = self._index._ids
        vecs = np.stack(self._index._vectors) if ids else np.zeros((0, self.embedder.dim), np.float32)
        np.save(out / "vectors.npy", vecs)
        with open(out / "store.json", "w") as f:
            json.dump({"ids": ids, "store": self._store, "source": self._source}, f, indent=2)
        if self._index._use_faiss:
            self._index._faiss.write_index(self._index._index, str(out / "index.faiss"))

    def restore_state(self, in_dir) -> None:
        import json
        from pathlib import Path
        source = Path(in_dir)
        payload = json.loads((source / "store.json").read_text(encoding="utf-8"))
        vectors = np.load(source / "vectors.npy")
        self.reset()
        for memory_id, vector in zip(payload["ids"], vectors):
            self._index.add(memory_id, vector.astype(np.float32))
        self._store = payload["store"]
        self._source = payload["source"]
