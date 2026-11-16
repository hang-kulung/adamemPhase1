"""
Episodic Memory with Reflection agent (SQLite-backed episode stream +
periodic reflection synthesis). Retrieval scores each entry on
recency + relevance + importance (weights from config).
"""
from __future__ import annotations

import sqlite3
import time
import uuid
from typing import Any

import numpy as np

from agents.base import GenerationRecord, MemoryAgent, RetrievalRecord, WriteRecord
from agents.rag.agent import SimpleEmbedder
from llm.qwen_wrapper import LLMBackend
from schema.task_session import Turn


class EpisodicAgent(MemoryAgent):
    strategy_name = "episodic"

    def __init__(
        self,
        llm: LLMBackend,
        embedder,
        reflection_interval_turns: int = 5,
        retrieval_weights: dict[str, float] | None = None,
        top_k: int = 5,
        max_new_tokens: int = 512,
        temperature: float = 0.0,
    ):
        self.llm = llm
        self.reflection_interval_turns = reflection_interval_turns
        self.retrieval_weights = retrieval_weights or {"recency": 0.34, "relevance": 0.33, "importance": 0.33}
        self.top_k = top_k
        self.embedder = embedder
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self._conn: sqlite3.Connection
        self._turn_counter: int = 0
        self.reset()

    def reset(self) -> None:
        self._conn = sqlite3.connect(":memory:")
        self._conn.execute(
            """
            CREATE TABLE episodes (
                episode_id TEXT PRIMARY KEY,
                turn_index INTEGER,
                content TEXT,
                importance REAL,
                embedding BLOB,
                is_reflection INTEGER,
                source_episode_ids TEXT
            )
            """
        )
        self._turn_counter = 0

    def _embed_to_blob(self, vec: np.ndarray) -> bytes:
        return vec.astype(np.float32).tobytes()

    def _blob_to_embed(self, blob: bytes) -> np.ndarray:
        return np.frombuffer(blob, dtype=np.float32)

    def retrieve(self, turn: Turn) -> tuple[str, RetrievalRecord]:
        t0 = time.perf_counter()
        query = turn.observation
        qvec = self.embedder.encode(query)

        rows = self._conn.execute(
            "SELECT episode_id, turn_index, content, importance, embedding, is_reflection FROM episodes"
        ).fetchall()

        scored = []
        max_turn_index = max((r[1] for r in rows), default=0)
        w = self.retrieval_weights
        for episode_id, turn_index, content, importance, emb_blob, is_reflection in rows:
            emb = self._blob_to_embed(emb_blob)
            relevance = float(np.dot(qvec, emb))
            recency = 1.0 - (max_turn_index - turn_index) / (max_turn_index + 1)
            score = w["recency"] * recency + w["relevance"] * relevance + w["importance"] * (importance / 10.0)
            scored.append((episode_id, content, score, recency, relevance, importance, bool(is_reflection)))

        scored.sort(key=lambda x: -x[2])
        top = scored[: self.top_k]

        retrieved_items = [
            {
                "memory_id": eid,
                "content": content,
                "score": score,
                "rank": rank + 1,
                "recency_score": recency,
                "relevance_score": relevance,
                "importance_score": importance,
                "is_reflection": is_reflection,
            }
            for rank, (eid, content, score, recency, relevance, importance, is_reflection) in enumerate(top)
        ]
        latency_ms = (time.perf_counter() - t0) * 1000
        context = "\n".join(item["content"] for item in retrieved_items)
        record = RetrievalRecord(
            turn_id=turn.turn_id,
            query=query,
            retrieved_items=retrieved_items,
            retrieval_latency_ms=latency_ms,
            strategy_specific={"weights": self.retrieval_weights},
        )
        return context, record

    def generate(self, turn: Turn, retrieved_context: str) -> GenerationRecord:
        prompt = f"Episodic memory:\n{retrieved_context}\n\nObservation:\n{turn.observation}\n\nResponse:"
        gen = self.llm.generate(prompt, self.max_new_tokens, self.temperature)
        return GenerationRecord(
            turn_id=turn.turn_id,
            prompt=prompt,
            response=gen.response,
            generation_latency_ms=gen.generation_latency_ms,
        )

    def _write_episode(self, content: str, importance: float, is_reflection: bool, source_ids: list[str]) -> str:
        episode_id = f"epi_{uuid.uuid4().hex[:8]}"
        vec = self.embedder.encode(content)
        self._conn.execute(
            "INSERT INTO episodes VALUES (?, ?, ?, ?, ?, ?, ?)",
            (
                episode_id,
                self._turn_counter,
                content,
                importance,
                self._embed_to_blob(vec),
                int(is_reflection),
                ",".join(source_ids),
            ),
        )
        self._conn.commit()
        return episode_id

    def write(self, turn: Turn, generation: GenerationRecord) -> list[WriteRecord]:
        t0 = time.perf_counter()
        content = f"{turn.observation}\n{generation.response}"
        # Phase 1: unconditional write, fixed placeholder importance (no
        # Importance Scorer yet — that's Phase 2).
        episode_id = self._write_episode(content, importance=5.0, is_reflection=False, source_ids=[])
        self._turn_counter += 1

        writes = [
            WriteRecord(
                turn_id=turn.turn_id,
                memory_id=episode_id,
                content=content,
                destination="episodic",
                write_time_ms=(time.perf_counter() - t0) * 1000,
            )
        ]

        if self._turn_counter % self.reflection_interval_turns == 0:
            writes.append(self._synthesize_reflection(turn))

        return writes

    def _synthesize_reflection(self, turn: Turn) -> WriteRecord:
        t0 = time.perf_counter()
        rows = self._conn.execute(
            "SELECT episode_id, content FROM episodes WHERE is_reflection = 0 "
            "ORDER BY turn_index DESC LIMIT ?",
            (self.reflection_interval_turns,),
        ).fetchall()
        source_ids = [r[0] for r in rows]
        raw_texts = "\n".join(r[1] for r in rows)
        reflection_prompt = f"Summarize the key facts/decisions from:\n{raw_texts}\n\nReflection:"
        gen = self.llm.generate(reflection_prompt, max_new_tokens=200, temperature=self.temperature)
        reflection_id = self._write_episode(
            gen.response, importance=6.0, is_reflection=True, source_ids=source_ids
        )
        return WriteRecord(
            turn_id=turn.turn_id,
            memory_id=reflection_id,
            content=gen.response,
            destination="episodic",
            write_time_ms=(time.perf_counter() - t0) * 1000,
            strategy_specific={"reflection_id": reflection_id, "source_episode_ids": source_ids},
        )

    def get_state_snapshot(self) -> dict[str, Any]:
        count = self._conn.execute("SELECT COUNT(*) FROM episodes").fetchone()[0]
        reflections = self._conn.execute("SELECT COUNT(*) FROM episodes WHERE is_reflection=1").fetchone()[0]
        return {"num_episodes": count, "num_reflections": reflections}
