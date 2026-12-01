"""Episodic memory with reflection (SQLite episode stream, recency+relevance+importance
retrieval, interval-triggered reflection). Ingest turns become episodes; reflections are
synthesized every N stored turns and are retrievable like any episode.

Answers and reflections come from the plain base Qwen2.5-7B with this agent's own prompts
(agents/episodic/prompts/) in the tagged format of agents/prompting.py."""
from __future__ import annotations

import sqlite3
import time
from pathlib import Path
from typing import Any, Optional

import numpy as np

from agents import prompting
from agents.base import GenerationRecord, MemoryAgent, RetrievalRecord, WriteRecord
from llm.qwen_wrapper import LLMBackend
from schema.task_session import Turn
from agents.episodic.importance import (derive_obs_kind,
                                         load_rule,
                                         reflection_importance,
                                         score)


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float32).reshape(-1)
    b = np.asarray(b, dtype=np.float32).reshape(-1)
    denominator = float(np.linalg.norm(a) * np.linalg.norm(b))
    return float(np.dot(a, b) / denominator) if denominator else 0.0


PROMPTS_DIR = Path(__file__).resolve().parent / "prompts"
NO_MEMORIES = "(no memories found)"


def format_memory_lines(items: list[dict[str, Any]]) -> str:
    """"1. [epi_D1_3 | episode | turn D1_3] text" / "2. [refl_D1_5 | reflection | turns ...] text"."""
    if not items:
        return NO_MEMORIES
    lines = []
    for i in items:
        kind = "reflection" if i["is_reflection"] else "episode"
        turns = ", ".join(i["source_turn_ids"])
        label = "turns" if len(i["source_turn_ids"]) > 1 else "turn"
        lines.append(f"{i['rank']}. [{i['memory_id']} | {kind} | {label} {turns}] {i['content']}")
    return "\n".join(lines)


class EpisodicAgent(MemoryAgent):
    strategy_name = "episodic"

    def __init__(self, llm: LLMBackend, embedder, reflection_interval_turns: int = 5,
                 retrieval_weights: Optional[dict] = None, top_k: int = 5,
                 max_new_tokens: int = 128, temperature: float = 0.0,
                 reflection_max_new_tokens: int = 200,
                 importance_config: Optional[dict] = None,
                 system_prompt_file: str | Path = PROMPTS_DIR / "system.md",
                 reflection_prompt_file: str | Path = PROMPTS_DIR / "reflection_system.md",
                 benchmark: Optional[str] = None):
        self.system_prompt = prompting.load_prompt(system_prompt_file)
        self.reflection_prompt = prompting.load_prompt(reflection_prompt_file)
        self.llm = llm
        self.embedder = embedder
        self.benchmark = benchmark
        self.reflection_interval_turns = reflection_interval_turns
        self.retrieval_weights = retrieval_weights or {"recency": 0.34, "relevance": 0.33, "importance": 0.33}
        self.top_k = top_k
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self.reflection_max_new_tokens = reflection_max_new_tokens

        importance_config = importance_config or {}
        self.importance_mode = importance_config.get("mode", "heuristic")
        if self.importance_mode not in {"constant", "none", "heuristic"}:
            raise ValueError(f"unsupported Episodic importance mode {self.importance_mode!r}")
        self.reflection_aggregation = importance_config.get("reflection", "mean_of_sources")
        if self.reflection_aggregation not in {"mean_of_sources", "max_of_sources"}:
            raise ValueError("reflection aggregation must be mean_of_sources or max_of_sources")
        self.importance_rule = None
        if self.importance_mode == "heuristic":
            rule_path = importance_config.get("rule_file")
            self.importance_rule = load_rule(rule_path) if rule_path else load_rule()

        self.retrieval_weights = dict(self.retrieval_weights)
        if self.importance_mode == "none":
            recency = float(self.retrieval_weights.get("recency", 0.34))
            relevance = float(self.retrieval_weights.get("relevance", 0.33))
            denominator = recency + relevance
            if denominator:
                recency = recency / denominator
                relevance = relevance / denominator
            self.retrieval_weights = {"recency": recency, "relevance": relevance, "importance": 0.0}

        self._importance_by_id: dict[str, float] = {}
        self.reset()

    def reset(self) -> None:
        self._conn = sqlite3.connect(":memory:")
        self._conn.execute(
            """CREATE TABLE episodes (episode_id TEXT PRIMARY KEY, turn_index INTEGER, content TEXT,
               importance REAL, embedding BLOB, is_reflection INTEGER, source_episode_ids TEXT,
               source_turn_id TEXT)""")
        self._turn_counter = 0
        self._importance_by_id = {}

    def _turns_of(self, episode_ids: list[str]) -> list[str]:
        if not episode_ids:
            return []
        q = ",".join("?" * len(episode_ids))
        rows = self._conn.execute(
            f"SELECT episode_id, source_turn_id FROM episodes WHERE episode_id IN ({q})", episode_ids).fetchall()
        by_id = dict(rows)
        return [by_id[e] for e in episode_ids if by_id.get(e)]   # keep the input (chronological) order

    def retrieve(self, turn: Turn) -> tuple[str, RetrievalRecord]:
        t0 = time.perf_counter()
        qvec = self.embedder.encode(turn.observation)
        rows = self._conn.execute(
            "SELECT episode_id, turn_index, content, importance, embedding, is_reflection, "
            "source_episode_ids, source_turn_id FROM episodes").fetchall()
        max_idx = max((r[1] for r in rows), default=0)
        w = self.retrieval_weights
        candidates = []
        for eid, tidx, content, imp, blob, is_ref, src_eps, src_turn in rows:
            rel = float(np.dot(qvec, np.frombuffer(blob, dtype=np.float32)))
            rec = 1.0 - (max_idx - tidx) / (max_idx + 1)
            sources = self._turns_of(src_eps.split(",")) if is_ref else [src_turn]
            candidates.append((eid, content, rec, rel, imp / 10.0, bool(is_ref), sources))

        def minmax(values: list[float]) -> list[float]:
            lo, hi = min(values), max(values)
            if hi == lo:
                return [0.0] * len(values)
            return [(value - lo) / (hi - lo) for value in values]

        if candidates:
            rec_norm = minmax([c[2] for c in candidates])
            rel_norm = minmax([c[3] for c in candidates])
            imp_norm = minmax([c[4] for c in candidates])
        else:
            rec_norm = rel_norm = imp_norm = []

        scored = []
        for candidate, rn, ln, inn in zip(candidates, rec_norm, rel_norm, imp_norm):
            eid, content, rec, rel, imp, is_ref, sources = candidate
            score = w["recency"] * rn + w["relevance"] * ln + w["importance"] * inn
            scored.append((score, eid, content, rec, rel, imp * 10.0, rn, ln, inn, is_ref, sources))
        scored.sort(key=lambda x: -x[0])
        items = [{"memory_id": eid, "content": content, "score": s, "rank": r + 1,
                  "recency_score": rec, "relevance_score": rel, "importance_score": imp,
                  "normalized_recency_score": rn, "normalized_relevance_score": ln,
                  "normalized_importance_score": inn,
                  "is_reflection": is_ref, "source_turn_ids": sources}
                 for r, (s, eid, content, rec, rel, imp, rn, ln, inn, is_ref, sources)
                 in enumerate(scored[: self.top_k])]
        record = RetrievalRecord(turn.turn_id, turn.observation, items,
                                 (time.perf_counter() - t0) * 1000, {"weights": self.retrieval_weights})
        return format_memory_lines(items), record

    def generate(self, turn: Turn, retrieved_context: str) -> GenerationRecord:
        system = prompting.system_with_rule(self.system_prompt, turn.metadata.get(prompting.BENCHMARK_RULE_KEY))
        prompt = prompting.render(system, [
            ("user", turn.observation.strip()),
            ("memories", retrieved_context.strip() or NO_MEMORIES)])
        g, response, diagnostics = prompting.generate_answer(
            self.llm, prompt, self.max_new_tokens, self.temperature)
        return GenerationRecord(turn.turn_id, prompt, response, g.generation_latency_ms,
                                strategy_specific=diagnostics)

    def _earlier_maxcos(self, embedding: np.ndarray) -> Optional[float]:
        if self.importance_mode != "heuristic":
            return None
        rows = self._conn.execute(
            "SELECT embedding FROM episodes").fetchall()
        if not rows:
            return None

        embedder_name = getattr(self.embedder, "model_name", None)
        if embedder_name == "hash":
            return None
        similarities = []
        for (blob,) in rows:
            prior = np.frombuffer(blob, dtype=np.float32)
            similarities.append(_cosine(embedding, prior))
        return max(similarities) if similarities else None

    def _write_importance(self, turn: Optional[Turn], content: str,
                          embedding: np.ndarray, is_reflection: bool,
                          source_importances: Optional[list[float]] = None,
                          source_ids: Optional[list[str]] = None,
                          benchmark: Optional[str] = None) -> tuple[float, dict[str, Any]]:
        if self.importance_mode == "constant":
            return (6.0 if is_reflection else 5.0,
                    {"importance_rule": "constant", "mode": "constant"})

        if is_reflection:
            values = source_importances or []
            if not values:
                return (6.0, {"importance_rule": "constant",
                              "mode": self.importance_mode,
                              "aggregation": self.reflection_aggregation,
                              "source_ids": source_ids or []})
            value = reflection_importance(values, self.reflection_aggregation,
                                          self.importance_rule)
            return (value, {"importance_rule": "heuristic_v1",
                            "mode": self.importance_mode,
                            "aggregation": self.reflection_aggregation,
                            "source_ids": source_ids or [],
                            "source_importances": values,
                            "importance": value})

        obs_kind = derive_obs_kind(content, turn, benchmark)
        if getattr(self.embedder, "dim", None) == 384 and hasattr(self.embedder, "model"):
            mock_embeddings = False
        else:
            mock_embeddings = type(self.embedder).__name__ in {"SimpleEmbedder", "MockEmbedder"}

        maxcos = self._earlier_maxcos(embedding)
        if mock_embeddings:
            maxcos = None
        result = score(content, obs_kind, maxcos=maxcos, rule=self.importance_rule)
        result["mode"] = self.importance_mode
        result["mock_embeddings"] = mock_embeddings
        return float(result["importance"]), result

    def _insert(self, episode_id, content, importance, is_reflection,
                source_ids, source_turn_id) -> np.ndarray:
        embedding = self.embedder.encode(content).astype(np.float32)
        self._conn.execute(
            "INSERT INTO episodes VALUES (?,?,?,?,?,?,?,?)",
            (episode_id, self._turn_counter, content, importance,
             embedding.tobytes(), int(is_reflection),
             ",".join(source_ids), source_turn_id))
        self._conn.commit()
        return embedding

    def _store_turn(self, turn: Turn, content: str) -> tuple[list[WriteRecord], Optional[GenerationRecord]]:
        t0 = time.perf_counter()
        episode_id = f"epi_{turn.turn_id}"

        if self.importance_mode == "constant":
            importance = 5.0
            importance_details = {"source_turn_id": turn.turn_id}
        elif self.importance_mode == "none":
            importance = 5.0
            importance_details = {
                "source_turn_id": turn.turn_id,
                "importance_rule": "none",
                "mode": "none",
            }
        else:
            # Embedding is computed here so the heuristic receives it immediately.
            embedding = self.embedder.encode(content).astype(np.float32)
            importance, details = self._write_importance(
                turn, content, embedding, False, benchmark=self.benchmark)
            importance_details = {"source_turn_id": turn.turn_id, **details}
            # Store directly with the already-computed embedding.
            self._conn.execute(
                "INSERT INTO episodes VALUES (?,?,?,?,?,?,?,?)",
                (episode_id, self._turn_counter, content, importance,
                 embedding.tobytes(), 0, "", turn.turn_id))
            self._conn.commit()
            # Skip the normal _insert to avoid encoding the same text twice.
            embedding = None

        if self.importance_mode != "heuristic":
            embedding = self._insert(episode_id, content, importance, False, [], turn.turn_id)

        self._importance_by_id[episode_id] = float(importance)
        self._turn_counter += 1
        writes = [WriteRecord(turn.turn_id, episode_id, content, "episodic",
                              (time.perf_counter() - t0) * 1000,
                              importance_details)]
        gen = None
        if self._turn_counter % self.reflection_interval_turns == 0:
            w, gen = self._reflect(turn)
            if w is not None:
                writes.append(w)
        return writes, gen

    def observe(self, turn: Turn) -> tuple[list[WriteRecord], Optional[GenerationRecord]]:
        return self._store_turn(turn, turn.observation)

    def write(self, turn: Turn, generation: GenerationRecord) -> list[WriteRecord]:
        return self._store_turn(turn, f"{turn.observation}\n{generation.response}")[0]

    def _reflect(self, turn: Turn) -> tuple[Optional[WriteRecord], GenerationRecord]:
        """Summarize the last N episodes. The reflection is stored only when the model closed
        its <output> tag with non-empty text; otherwise nothing is stored and the failure is
        visible in the generation's strategy_specific (format_ok=False)."""
        t0 = time.perf_counter()
        rows = self._conn.execute(
            "SELECT episode_id, content FROM episodes WHERE is_reflection=0 "
            "ORDER BY turn_index DESC LIMIT ?", (self.reflection_interval_turns,)).fetchall()
        rows = rows[::-1]
        source_ids = [r[0] for r in rows]
        prompt = prompting.render(self.reflection_prompt, [("episodes", "\n".join(r[1] for r in rows))])
        g, response, diagnostics = prompting.generate_answer(
            self.llm, prompt, self.reflection_max_new_tokens, self.temperature)
        reflection_id = f"refl_{turn.turn_id}"
        diagnostics.update({"is_reflection_call": True, "reflection_id": reflection_id,
                            "reflection_stored": diagnostics["format_ok"],
                            "source_episode_ids": source_ids})
        generation = GenerationRecord(turn.turn_id, prompt, response, g.generation_latency_ms,
                                      strategy_specific=diagnostics)
        if not diagnostics["format_ok"]:
            return None, generation
        text = diagnostics["parsed_output"]
        source_importances = [self._importance_by_id.get(source_id, 5.0)
                              for source_id in source_ids]
        if self.importance_mode == "constant":
            reflection_importance_value = 6.0
            importance_details = {}
        elif self.importance_mode == "none":
            reflection_importance_value = 5.0
            importance_details = {"mode": "none", "importance_rule": "none"}
        else:
            reflection_importance_value, importance_details = self._write_importance(
                turn, text, np.zeros(1, dtype=np.float32), True,
                source_importances=source_importances, source_ids=source_ids,
                benchmark=self.benchmark)

        self._insert(reflection_id, text, reflection_importance_value,
                     True, source_ids, None)
        self._importance_by_id[reflection_id] = float(reflection_importance_value)
        src_turns = self._turns_of(source_ids)
        write = WriteRecord(turn.turn_id, reflection_id, text, "episodic",
                            (time.perf_counter() - t0) * 1000,
                            {"is_reflection": True, "reflection_id": reflection_id,
                             "source_episode_ids": source_ids, "source_turn_ids": src_turns,
                             **importance_details})
        return write, generation

    def get_state_snapshot(self) -> dict[str, Any]:
        n = self._conn.execute("SELECT COUNT(*) FROM episodes").fetchone()[0]
        r = self._conn.execute("SELECT COUNT(*) FROM episodes WHERE is_reflection=1").fetchone()[0]
        return {"num_episodes": n, "num_reflections": r}

    def export_state(self, out_dir) -> None:
        from pathlib import Path
        out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
        disk = sqlite3.connect(out / "episodes.sqlite")
        self._conn.backup(disk)
        disk.close()

    def restore_state(self, in_dir) -> None:
        from pathlib import Path
        source = Path(in_dir) / "episodes.sqlite"
        self._conn.close()
        self._conn = sqlite3.connect(str(source))
        self._turn_counter = self._conn.execute(
            "SELECT COUNT(*) FROM episodes WHERE is_reflection=0").fetchone()[0]
        self._importance_by_id = {
            episode_id: float(importance)
            for episode_id, importance in self._conn.execute(
                "SELECT episode_id, importance FROM episodes"
            ).fetchall()
        }
