"""AMA-Bench real-world open-ended episodes -> canonical AdaMem sessions.

The recorded action/observation trajectory is preserved as ingest turns. Queries
are appended after all ingest turns and never write back into agent memory.
"""
from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path
from typing import Any, Optional, Sequence

from schema.task_session import TaskSession, Turn

_TOKENIZER_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
_QUESTION_TYPES = {"A", "B", "C", "D"}
_COMPETENCIES = {
    "A": "tool_output_recall",
    "B": "input_output_association",
    "C": "historical_tool_output_tracking",
    "D": "structured_tool_io_consolidation",
}
_CATEGORIES = {
    "A": "recall",
    "B": "causal",
    "C": "state_updating",
    "D": "state_abstraction",
}
# Benchmark rule: set on every turn (ingest and query) as metadata["benchmark_rule"]; each agent
# appends it to its system prompt (agents/prompting.py).
AMA_RULE = (
    "For AMA-Bench, answer directly and concisely, but include every key fact, step, or requested item. "
    "Do not omit list items or needed details just to keep the answer to a few words."
)


def _read_rows(path: Path) -> list[dict[str, Any]]:
    rows = []
    with Path(path).open(encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid AMA JSONL at line {line_no}: {exc}") from exc
            if not isinstance(row, dict):
                raise ValueError(f"AMA JSONL line {line_no} must contain an object")
            rows.append(row)
    return rows


def _load_tokenizer():
    try:
        from transformers import AutoTokenizer
    except ImportError as exc:
        raise RuntimeError(
            "AMA episode selection needs Transformers to measure the Qwen token cap; "
            "install it in the benchmark environment or run without max_total_tokens"
        ) from exc
    try:
        return AutoTokenizer.from_pretrained(_TOKENIZER_MODEL, local_files_only=True)
    except Exception as exc:
        raise RuntimeError(
            f"Qwen tokenizer {_TOKENIZER_MODEL} is not cached locally. Load it with the "
            "benchmark environment before using max_total_tokens."
        ) from exc


def _serialize_step(step: dict[str, Any]) -> str:
    """Match AMA-Bench's upstream MemoryQAInterface._trajectory_to_text."""
    turn_idx = step.get("turn_idx", 0)
    action = step.get("action", "")
    observation = step.get("observation", "")
    return f"Step {turn_idx}:\nAction: {action}\nObservation: {observation}\n"


def _count_trajectory_tokens(trajectory: Sequence[dict[str, Any]], tokenizer: Any,
                             task: str = "") -> int:
    text = "\n\n".join(_serialize_step(step).rstrip("\n") for step in trajectory) + "\n"
    if task:
        text = f"Task: {task}\n\n{text}"
    return len(tokenizer.encode(text, add_special_tokens=False))


def _episode_id(row: dict[str, Any]) -> int | str:
    value = row.get("episode_id")
    if value is None or isinstance(value, (dict, list, bool)):
        raise ValueError("AMA episode is missing a scalar episode_id")
    return value


def _session_id(row: dict[str, Any]) -> str:
    domain = str(row.get("domain", "")).strip().lower().replace(" ", "_")
    if not domain or any(c in domain for c in ":/\\"):
        raise ValueError(f"Invalid AMA domain {row.get('domain')!r}")
    return f"ama_{domain}_{_episode_id(row)}"


def _build_session(row: dict[str, Any], token_count: int, question_types: set[str],
                   source_sha256: str, token_basis: str = _TOKENIZER_MODEL) -> TaskSession:
    trajectory = row.get("trajectory")
    qa_pairs = row.get("qa_pairs")
    if not isinstance(trajectory, list) or not trajectory:
        raise ValueError(f"AMA episode {_episode_id(row)} has no trajectory")
    if row.get("num_turns") is not None and int(row["num_turns"]) != len(trajectory):
        raise ValueError(f"AMA episode {_episode_id(row)} num_turns does not match trajectory length")
    if not isinstance(qa_pairs, list):
        raise ValueError(f"AMA episode {_episode_id(row)} has no qa_pairs list")

    domain = str(row.get("domain", ""))
    task_type = str(row.get("task_type", ""))
    episode_id = _episode_id(row)
    session_id = _session_id(row)
    task = row.get("task", "")
    if not isinstance(task, str):
        raise ValueError(f"AMA episode {episode_id} task must be a string")

    turns: list[Turn] = []
    for idx, step in enumerate(trajectory):
        if not isinstance(step, dict):
            raise ValueError(f"AMA episode {episode_id} trajectory step {idx} must be an object")
        turn_idx = step.get("turn_idx", idx)
        turn_text = _serialize_step({**step, "turn_idx": turn_idx})
        if idx == 0 and task:
            # Task is context, not a replacement for any source observation.
            turn_text = f"Task: {task}\n\n{turn_text}"
        turns.append(Turn(
            turn_id=f"T{int(turn_idx):04d}", task_id=None, observation=turn_text,
            ground_truth_evidence_turn_ids=[], role="ingest",
            metadata={"turn_idx": turn_idx, "domain": domain, "task_type": task_type,
                      "episode_id": episode_id, "source": "observation", "benchmark_rule": AMA_RULE}))

    query_idx = 0
    for qa in qa_pairs:
        if not isinstance(qa, dict):
            raise ValueError(f"AMA episode {episode_id} has a non-object QA pair")
        qa_type = str(qa.get("type", ""))
        if qa_type not in _QUESTION_TYPES:
            raise ValueError(f"AMA episode {episode_id} has unknown QA type {qa_type!r}")
        if qa_type not in question_types:
            continue
        question, answer = qa.get("question"), qa.get("answer")
        question_uuid = qa.get("question_uuid")
        if not isinstance(question, str) or answer is None or question_uuid is None:
            raise ValueError(f"AMA episode {episode_id} has incomplete QA pair")
        qid = f"q{query_idx:02d}_{str(question_uuid)[:8]}"
        turns.append(Turn(
            turn_id=qid, task_id=f"{session_id}_{qid}", observation=question,
            expected_answer=str(answer), ground_truth_evidence_turn_ids=[], role="query",
            category=_CATEGORIES[qa_type],
            metadata={"metric": "ama_match", "ama_type": qa_type,
                      "tool_use_competency": _COMPETENCIES[qa_type],
                      "question_uuid": str(question_uuid), "domain": domain,
                      "task_type": task_type, "episode_id": episode_id,
                      "benchmark_rule": AMA_RULE}))
        query_idx += 1
    if query_idx == 0:
        raise ValueError(f"AMA episode {episode_id} has no questions of the requested types")

    session = TaskSession(
        session_id=session_id, benchmark="ama_bench", task_type="tool_use", reward_type="dense",
        turns=turns, evidence=[],
        metadata={"conv_id": session_id, "episode_id": episode_id, "domain": domain,
                  "task_type": task_type, "task": task, "success": row.get("success"),
                  "num_ingest": len(trajectory), "num_queries": query_idx,
                  "serialized_token_count": token_count, "tokenizer": token_basis,
                  "source_sha256": source_sha256})
    session.validate()
    return session


def _sample_balanced(rows: list[dict[str, Any]], count: int, seed: int) -> list[dict[str, Any]]:
    """Seeded round-robin domain sample, retaining source order in the result."""
    by_domain: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        by_domain.setdefault(str(row["domain"]), []).append(row)
    domains = sorted(by_domain)
    rng = random.Random(seed)
    pools = {domain: rng.sample(group, len(group)) for domain, group in by_domain.items()}
    chosen: list[dict[str, Any]] = []
    while len(chosen) < count:
        progressed = False
        for domain in domains:
            if pools[domain] and len(chosen) < count:
                chosen.append(pools[domain].pop())
                progressed = True
        if not progressed:
            break
    selected_ids = {_session_id(row) for row in chosen}
    return [row for row in rows if _session_id(row) in selected_ids]


def load_ama(path: Path, domains: Sequence[str] = ("TEXT2SQL", "WEB"),
             max_total_tokens: Optional[int] = 32768, num_episodes: Optional[int] = None,
             seed: int = 1337, session_ids: Optional[Sequence[str]] = None,
             question_types: Sequence[str] = ("A", "B", "C", "D")) -> list[TaskSession]:
    """Load deterministic, token-bounded AMA real-world sessions.

    Token limits count the upstream serialized action/observation trajectory plus
    the task header placed on the first ingest turn, using the cached Qwen2.5-0.5B
    tokenizer. Task text is also kept in session metadata.
    Explicit ``session_ids`` take precedence over ``num_episodes``.
    """
    path = Path(path)
    if max_total_tokens is not None and max_total_tokens <= 0:
        raise ValueError("max_total_tokens must be a positive integer or None")
    if num_episodes is not None and num_episodes < 0:
        raise ValueError("num_episodes cannot be negative")
    wanted_domains = {str(domain).casefold() for domain in domains}
    wanted_types = set(question_types)
    if not wanted_domains:
        raise ValueError("domains cannot be empty")
    if not wanted_types or not wanted_types <= _QUESTION_TYPES:
        raise ValueError(f"question_types must be a non-empty subset of {_QUESTION_TYPES}")

    rows = _read_rows(path)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    candidates = [row for row in rows if str(row.get("domain", "")).casefold() in wanted_domains]
    if max_total_tokens is not None:
        tokenizer = _load_tokenizer()
        candidates = [(row, _count_trajectory_tokens(row.get("trajectory", []), tokenizer,
                                                     str(row.get("task", ""))))
                      for row in candidates]
        candidates = [(row, count) for row, count in candidates if count < max_total_tokens]
        token_basis = _TOKENIZER_MODEL
    else:
        candidates = [(row, int(row.get("total_tokens", 0))) for row in candidates]
        token_basis = "dataset:total_tokens"

    # Resolve requested IDs after domain/length filtering, and fail rather than
    # silently returning a smaller or different frozen selection.
    if session_ids is not None:
        wanted_ids = set(session_ids)
        by_id = {_session_id(row): (row, count) for row, count in candidates}
        missing = wanted_ids - by_id.keys()
        if missing:
            raise ValueError(f"Unknown or over-limit AMA session_ids: {sorted(missing)}")
        chosen = [item for item in candidates if _session_id(item[0]) in wanted_ids]
    else:
        if num_episodes is not None and num_episodes < len(candidates):
            selected_rows = _sample_balanced([row for row, _ in candidates], num_episodes, seed)
            selected_ids = {_session_id(row) for row in selected_rows}
            candidates = [(row, count) for row, count in candidates if _session_id(row) in selected_ids]
        chosen = candidates

    sessions = []
    for row, token_count in chosen:
        session = _build_session(row, token_count, wanted_types, digest, token_basis)
        if max_total_tokens is not None and token_count >= max_total_tokens:
            raise AssertionError("Selected AMA episode violates max_total_tokens")
        sessions.append(session)
    return sessions


def write_ama_manifest(sessions: Sequence[TaskSession], path: Path, params: dict[str, Any]) -> None:
    """Persist a frozen episode selection and source/token metadata."""
    manifest = {
        "params": params,
        "num_sessions": len(sessions),
        "sessions": [{"session_id": s.session_id, "conv_id": s.metadata["conv_id"],
                      "episode_id": s.metadata["episode_id"], "domain": s.metadata["domain"],
                      "task_type": s.metadata["task_type"],
                      "serialized_token_count": s.metadata["serialized_token_count"],
                      "num_ingest": s.metadata["num_ingest"],
                      "num_queries": s.metadata["num_queries"],
                      "source_sha256": s.metadata["source_sha256"]} for s in sessions],
    }
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
