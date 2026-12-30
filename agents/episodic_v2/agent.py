"""Episodic v2: memory with importance-triggered summaries, based on Generative Agents (Park et al. 2023,
arXiv 2304.03442) and the authors' released code (github.com/joonspk-research/generative_agents).

This is the version every runner uses. The previous one is kept unchanged in agents/episodic/.

Write      : one message = one episode. The LLM rates its importance 1-10.
Reflection : when the ratings since the last reflection add up to the threshold, one LLM call
             summarizes those messages; the summary is stored as a memory like any other.
Retrieval  : weighted sum of recency, relevance, and importance, each min-max scaled per query.

Differences from the paper, on purpose: the rating prompt asks about importance with examples that
fit our data, not poignancy; a reflection is one summary, not questions plus insights;
its importance is the mean of its sources (no extra call); the threshold is lower than the paper's
150 because our sessions are shorter; recency counts stored memories instead of game hours since
last access, so queries never change the memory. The weights and decay are those of the released
code, but newer memories score higher, as the paper describes (the code ranks them the other way).

Prompts: the model is the plain base Qwen2.5-7B, so answers and reflections use the tagged,
prefilled-<output> format of agents/prompting.py. Answers use the same system prompt and memory lines
as the previous version (agents/episodic/prompts/system.md); reflections use prompts/reflection_system.md
and are stored only when the model closes its <output> tag. Ratings are a plain completion.

Optional settings, off by default so that earlier v2 runs stay reproducible:
  rating_prompt: v2      worked examples (prompts/rating_v2.txt) instead of the instruction alone
  rating_prompt: v3      v2 corrected: rates the information, not the tone (prompts/rating_v3.txt)
  reflection_prompt: v2  tells message dates from event dates, and new values from replaced ones
  reflection_slots: N    reflections stop competing with messages: the top_k best messages are
                         retrieved, ranked as if no reflection existed, plus the N best reflections
  memory_order: time     lists the retrieved memories oldest first in the answer prompt, with a system
                         prompt that says so (prompts/system_time.md); a reflection sits right after
                         its last source message. What is retrieved, and its logged rank, is unchanged
"""
from __future__ import annotations

import hashlib
import json
import re
import sqlite3
import time
from pathlib import Path
from typing import Any, Optional

import numpy as np

from agents import prompting
from agents.base import GenerationRecord, MemoryAgent, RetrievalRecord, WriteRecord
from agents.episodic.agent import NO_MEMORIES, PROMPTS_DIR as ANSWER_PROMPTS_DIR, format_memory_lines
from agents.episodic_v2.llm_cache import LLMCallCache
from llm.qwen_wrapper import LLMBackend
from schema.task_session import Turn

VERSION = "episodic_v2"
WEIGHTS = {"recency": 0.5, "relevance": 3.0, "importance": 2.0}
FALLBACK_IMPORTANCE = 5.0        # used, and logged as rating_ok=False, when a rating is unreadable
RATING_MAX_NEW_TOKENS = 8

# The paper's wording and scale, with "poignancy" and its life-event examples replaced to suit chats,
# work conversations, agent logs, and fact lists. One prompt serves all benchmarks, and the examples
# are invented: never put real benchmark messages, questions, or answers here.
RATING_PROMPT = (
    "On the scale of 1 to 10, where 1 is purely mundane (e.g., a greeting, a thank-you, \"let me check "
    "that\", a step that returned nothing useful) and 10 is extremely important (e.g., a major life "
    "event, a final decision, a changed deadline or budget, a correction to an earlier fact, the key "
    "result of a task), rate how important the following piece of memory is to remember for later. "
    "Return only a number between 1 and 10.\n"
    "Memory: {memory}\n"
    "Rating:")
SYSTEM_PROMPT_FILE = ANSWER_PROMPTS_DIR / "system.md"
PROMPTS_DIR = Path(__file__).resolve().parent / "prompts"
TIME_ORDER_PROMPT_FILE = PROMPTS_DIR / "system_time.md"
REFLECTION_PROMPT_FILES = {"v1": PROMPTS_DIR / "reflection_system.md",
                           "v2": PROMPTS_DIR / "reflection_system_v2.md"}
RATING_PROMPT_VERSIONS = ("v1", "v2", "v3")

_CONFIG_KEYS = {"reflection_importance_threshold", "reflection_max_new_tokens", "retrieval_weights",
                "recency_decay", "top_k", "rating_prompt", "reflection_prompt", "reflection_slots",
                "memory_order"}
_RATING_RX = re.compile(r"(?<![\d.])(10|[1-9])(?!\d|\.\d)")
_SCALE_RX = re.compile(r"\b1\s*(?:to|and|-|–)\s*10\b", re.IGNORECASE)


def load_rating_prompt(version: str = "v1") -> str:
    if version not in RATING_PROMPT_VERSIONS:
        raise ValueError(f"rating_prompt must be one of {RATING_PROMPT_VERSIONS}, got {version!r}")
    return RATING_PROMPT if version == "v1" else prompting.load_prompt(PROMPTS_DIR / f"rating_{version}.txt")


def load_reflection_prompt(version: str = "v1") -> str:
    if version not in REFLECTION_PROMPT_FILES:
        raise ValueError(f"reflection_prompt must be one of {tuple(REFLECTION_PROMPT_FILES)}, got {version!r}")
    return prompting.load_prompt(REFLECTION_PROMPT_FILES[version])


def importance_rule(rating_prompt: str = "v1") -> str:
    return f"llm_rating_{rating_prompt}"


def parse_rating(response: str) -> Optional[float]:
    """First whole number from 1 to 10, ignoring an echoed '1 to 10' or '1 and 10' scale."""
    match = _RATING_RX.search(_SCALE_RX.sub(" ", response))
    return float(match.group(1)) if match else None


def _minmax(values: np.ndarray) -> np.ndarray:
    span = values.max() - values.min()
    return (values - values.min()) / span if span else np.zeros_like(values)


class EpisodicV2Agent(MemoryAgent):
    strategy_name = "episodic"

    def __init__(self, llm: LLMBackend, embedder, reflection_importance_threshold: float = 75,
                 retrieval_weights: Optional[dict] = None, top_k: int = 5,
                 max_new_tokens: int = 512, temperature: float = 0.0,
                 reflection_max_new_tokens: int = 200, recency_decay: float = 0.99,
                 cache: Optional[LLMCallCache] = None, rating_prompt: str = "v1",
                 reflection_prompt: str = "v1", reflection_slots: Optional[int] = None,
                 memory_order: str = "rank"):
        weights = dict(retrieval_weights or WEIGHTS)
        if set(weights) != set(WEIGHTS):
            raise ValueError(f"retrieval_weights needs exactly {sorted(WEIGHTS)}, got {sorted(weights)}")
        if reflection_importance_threshold <= 0:
            raise ValueError("reflection_importance_threshold must be positive")
        if not 0.0 < recency_decay <= 1.0:
            raise ValueError("recency_decay must be in (0, 1]")
        if reflection_slots is not None and (type(reflection_slots) is not int or reflection_slots < 0):
            raise ValueError("reflection_slots must be a whole number, or absent")
        self.memory_order = prompting.check_memory_order(memory_order)
        self.system_prompt = prompting.load_prompt(
            TIME_ORDER_PROMPT_FILE if memory_order == "time" else SYSTEM_PROMPT_FILE)
        self.rating_prompt = load_rating_prompt(rating_prompt)
        self.importance_rule = importance_rule(rating_prompt)
        self.reflection_prompt = load_reflection_prompt(reflection_prompt)
        self.reflection_slots = reflection_slots
        self.llm = llm
        self.embedder = embedder
        self.reflection_importance_threshold = float(reflection_importance_threshold)
        self.retrieval_weights = weights
        self.top_k = top_k
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self.reflection_max_new_tokens = reflection_max_new_tokens
        self.recency_decay = recency_decay
        self.cache = cache if cache is not None else LLMCallCache()
        self.reset()

    def reset(self) -> None:
        self._conn = sqlite3.connect(":memory:")
        self._conn.execute(
            """CREATE TABLE episodes (seq INTEGER PRIMARY KEY, episode_id TEXT UNIQUE, content TEXT,
               importance REAL, embedding BLOB, is_reflection INTEGER, source_episode_ids TEXT,
               source_turn_ids TEXT, reflected INTEGER)""")

    # ---- writing -------------------------------------------------------------------------------

    def _insert(self, episode_id: str, content: str, importance: float, is_reflection: bool,
                source_ids: list[str], source_turn_ids: list[str]) -> None:
        embedding = np.asarray(self.embedder.encode(content), dtype=np.float32)
        # `reflected` marks messages already covered by a reflection; it is what a resumed run
        # needs to continue the running importance total.
        self._conn.execute(
            "INSERT INTO episodes (episode_id, content, importance, embedding, is_reflection, "
            "source_episode_ids, source_turn_ids, reflected) VALUES (?,?,?,?,?,?,?,?)",
            (episode_id, content, importance, embedding.tobytes(), int(is_reflection),
             json.dumps(source_ids), json.dumps(source_turn_ids), int(is_reflection)))
        self._conn.commit()

    def _pending(self) -> list[tuple[str, str, float, str]]:
        """Messages not yet covered by a reflection, oldest first."""
        return self._conn.execute(
            "SELECT episode_id, content, importance, source_turn_ids FROM episodes "
            "WHERE reflected=0 ORDER BY seq").fetchall()

    def _store_turn(self, turn: Turn, content: str) -> tuple[list[WriteRecord], Optional[GenerationRecord]]:
        t0 = time.perf_counter()
        result = self.cache.generate(
            self.llm, "rating", self.rating_prompt.replace("{memory}", content), RATING_MAX_NEW_TOKENS)
        rating = parse_rating(result.response)
        importance = FALLBACK_IMPORTANCE if rating is None else rating
        episode_id = f"epi_{turn.turn_id}"
        self._insert(episode_id, content, importance, False, [], [turn.turn_id])
        writes = [WriteRecord(turn.turn_id, episode_id, content, "episodic",
                              (time.perf_counter() - t0) * 1000,
                              {"source_turn_id": turn.turn_id, "importance": importance,
                               "importance_rule": self.importance_rule, "rating_ok": rating is not None,
                               "rating_response": result.response, "rating_cached": result.cache_hit,
                               "rating_latency_ms": result.generation_latency_ms})]
        pending = self._pending()
        if sum(p[2] for p in pending) < self.reflection_importance_threshold:
            return writes, None
        write, generation = self._reflect(turn, pending)
        return writes + ([write] if write else []), generation

    def _reflect(self, turn: Turn, pending: list[tuple[str, str, float, str]]
                 ) -> tuple[Optional[WriteRecord], GenerationRecord]:
        t0 = time.perf_counter()
        source_ids = [p[0] for p in pending]
        prompt = prompting.render(self.reflection_prompt, [("records", "\n".join(p[1] for p in pending))])
        result, response, diagnostics = prompting.generate_answer(
            self.cache.backend(self.llm, "reflection"), prompt, self.reflection_max_new_tokens, 0.0)
        reflection_id = f"refl_{turn.turn_id}"
        diagnostics.update({"is_reflection_call": True, "reflection_id": reflection_id,
                            "reflection_stored": diagnostics["format_ok"],
                            "reflection_cached": result.cache_hit, "source_episode_ids": source_ids})
        generation = GenerationRecord(turn.turn_id, prompt, response, result.generation_latency_ms,
                                      strategy_specific=diagnostics)
        self._conn.execute("UPDATE episodes SET reflected=1")
        self._conn.commit()
        if not diagnostics["format_ok"]:     # empty or cut off: never repaired, but visible in the log
            return None, generation
        summary = diagnostics["parsed_output"]
        source_turns = [t for p in pending for t in json.loads(p[3])]
        importance = float(np.mean([p[2] for p in pending]))
        self._insert(reflection_id, summary, importance, True, source_ids, source_turns)
        return WriteRecord(turn.turn_id, reflection_id, summary, "episodic",
                           (time.perf_counter() - t0) * 1000,
                           {"is_reflection": True, "reflection_id": reflection_id,
                            "source_episode_ids": source_ids, "source_turn_ids": source_turns,
                            "importance": importance, "importance_rule": "mean_of_sources",
                            "source_importance_sum": sum(p[2] for p in pending),
                            "reflection_cached": result.cache_hit}), generation

    def observe(self, turn: Turn) -> tuple[list[WriteRecord], Optional[GenerationRecord]]:
        return self._store_turn(turn, turn.observation)

    def write(self, turn: Turn, generation: GenerationRecord) -> list[WriteRecord]:
        return self._store_turn(turn, f"{turn.observation}\n{generation.response}")[0]

    # ---- reading -------------------------------------------------------------------------------

    def _best(self, rows: list[tuple], query: np.ndarray, limit: int) -> list[dict[str, Any]]:
        """The `limit` best-scoring rows (oldest first on input), each score scaled over `rows`."""
        if not rows:
            return []
        raw = {"recency": self.recency_decay ** np.arange(len(rows) - 1, -1, -1, dtype=float),
               "relevance": np.array([float(np.dot(query, np.frombuffer(r[3], dtype=np.float32)))
                                      for r in rows]),
               "importance": np.array([r[2] for r in rows], dtype=float)}
        norm = {name: _minmax(values) for name, values in raw.items()}
        scores = sum(self.retrieval_weights[name] * norm[name] for name in raw)
        return [{"memory_id": rows[i][0], "content": rows[i][1], "score": float(scores[i]), "rank": rank,
                 **{f"{name}_score": float(raw[name][i]) for name in raw},
                 **{f"normalized_{name}_score": float(norm[name][i]) for name in raw},
                 "is_reflection": bool(rows[i][4]), "source_turn_ids": json.loads(rows[i][5])}
                for rank, i in enumerate(np.argsort(-scores, kind="stable")[:limit], 1)]

    def retrieve(self, turn: Turn) -> tuple[str, RetrievalRecord]:
        t0 = time.perf_counter()
        rows = self._conn.execute(
            "SELECT episode_id, content, importance, embedding, is_reflection, source_turn_ids "
            "FROM episodes ORDER BY seq").fetchall()
        items: list[dict[str, Any]] = []
        details: dict[str, Any] = {"weights": self.retrieval_weights, "recency_decay": self.recency_decay}
        if rows:
            query = np.asarray(self.embedder.encode(turn.observation), dtype=np.float32)
            if self.reflection_slots is None:
                items = self._best(rows, query, self.top_k)
            else:
                # Scored apart, so a reflection changes neither which messages are found nor their
                # scores. Reflections follow the messages; their scores are not comparable.
                items = self._best([r for r in rows if not r[4]], query, self.top_k)
                for item in self._best([r for r in rows if r[4]], query, self.reflection_slots):
                    items.append({**item, "rank": len(items) + 1})
        if self.reflection_slots is not None:
            details["reflection_slots"] = self.reflection_slots
        record = RetrievalRecord(turn.turn_id, turn.observation, items, (time.perf_counter() - t0) * 1000,
                                 details)
        if self.memory_order == "rank":
            return format_memory_lines(items), record
        listed = prompting.oldest_first(items, [r[0] for r in rows])
        details.update(memory_order="time", prompt_order=[i["memory_id"] for i in listed])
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

    # ---- state ---------------------------------------------------------------------------------

    def get_state_snapshot(self) -> dict[str, Any]:
        total, reflections = self._conn.execute(
            "SELECT COUNT(*), COALESCE(SUM(is_reflection), 0) FROM episodes").fetchone()
        return {"num_episodes": total, "num_reflections": reflections,
                "importance_since_reflection": sum(p[2] for p in self._pending())}

    def export_state(self, out_dir) -> None:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        disk = sqlite3.connect(out / "episodes.sqlite")
        self._conn.backup(disk)
        disk.close()

    def restore_state(self, in_dir) -> None:
        """Load a copy, so continuing a run never writes into the checkpoint it resumed from."""
        source = Path(in_dir) / "episodes.sqlite"
        if not source.is_file():
            raise FileNotFoundError(source)
        disk = sqlite3.connect(source)
        self._conn.close()
        self._conn = sqlite3.connect(":memory:")
        disk.backup(self._conn)
        disk.close()


def episodic_settings(agent_block: dict[str, Any]) -> dict[str, Any]:
    """The v2 `episodic` settings in an agent entry of configs/agent_models.yaml."""
    return {key: agent_block[key] for key in sorted(_CONFIG_KEYS) if key in agent_block}


def prepare_episodic_config(config: dict[str, Any]) -> None:
    """Validate the `episodic` block and record the version and rating rule, before the config is
    hashed. Results keep the strategy name `episodic`, so this is what tells the versions apart."""
    if "episodic" not in config.get("strategies", ()):
        return
    block = config["episodic"]
    unknown = sorted(set(block) - _CONFIG_KEYS)
    if unknown or "reflection_importance_threshold" not in block:
        raise ValueError(
            f"this config is for the previous Episodic version, which the runners no longer use (unsupported keys: {unknown or 'none'}; "
            "reflection_importance_threshold is required). Use a configs/phase5_* or configs/phase1_*_agents* "
            "config, or check out commit 0535eb3 to reproduce old Episodic runs.")
    rating_version = block.get("rating_prompt", "v1")
    prompts = json.dumps([load_rating_prompt(rating_version), RATING_MAX_NEW_TOKENS,
                          load_reflection_prompt(block.get("reflection_prompt", "v1"))])
    config["_episodic_version"] = VERSION
    config["_episodic_importance"] = {"rule_name": importance_rule(rating_version),
                                      "rule_sha256": hashlib.sha256(prompts.encode()).hexdigest()}


def build_episodic_v2_agent(llm: LLMBackend, embedder, params: dict[str, Any], cache: LLMCallCache,
                         max_new_tokens: int = 512, temperature: float = 0.0) -> EpisodicV2Agent:
    return EpisodicV2Agent(llm, embedder, max_new_tokens=max_new_tokens, temperature=temperature,
                         cache=cache, **params)
