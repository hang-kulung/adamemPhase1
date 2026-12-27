"""MemoryAgentBench FactConsolidation loader for AdaMem's ingest/query protocol.

FactConsolidation contexts are tokenized with the upstream GPT-4o-mini tiktoken
encoding and split into sentence-aware chunks. Each chunk is an ingest-only turn;
all questions for the context follow the ingest turns and are query-only.
"""
from __future__ import annotations

import hashlib
import json
import random
import re
from pathlib import Path
from typing import Any, Callable, Optional, Sequence

from schema.task_session import TaskSession, Turn

_SOURCE = re.compile(r"^factconsolidation_(sh|mh)_(\d+)(k)$", re.IGNORECASE)
_TOKENIZER_MODEL = "gpt-4o-mini"
# Benchmark rule: set on every turn (ingest and query) as metadata["benchmark_rule"]; each agent
# appends it to its system prompt (agents/prompting.py).
_FC_RULE = (
    "FactConsolidation rule: If facts conflict, use the fact with the largest serial number; "
    "larger serial numbers are newer."
)
# Other answer-prompt texts, chosen by config (benchmark.prompt_variant). A variant replaces the rule
# on QUERY turns only; ingest turns keep _FC_RULE, so what MEM1 stores does not depend on it. There is
# one file per strategy, because the examples use that strategy's own input and answer format.
PROMPTS_DIR = Path(__file__).resolve().parent / "prompts"
PROMPT_VARIANTS = ("serial_rule_v1",)


def query_rule(prompt_variant: Optional[str] = None, strategy: Optional[str] = None) -> str:
    """The rule text for query turns: _FC_RULE by default, else the variant's text for `strategy`."""
    if prompt_variant is None:
        return _FC_RULE
    if prompt_variant not in PROMPT_VARIANTS:
        raise ValueError(f"Unknown MAB prompt_variant {prompt_variant!r}; expected one of {PROMPT_VARIANTS}")
    if strategy is None:
        raise ValueError("a MAB prompt_variant is written per strategy: run one strategy at a time (--strategy)")
    return (PROMPTS_DIR / f"mab_{prompt_variant}" / f"{strategy}.md").read_text(encoding="utf-8").strip()


def _read_rows(path: Path) -> list[dict[str, Any]]:
    path = Path(path)
    if path.is_dir():
        json_candidates = (path / "Conflict_Resolution.json", path / "conflict_resolution.json")
        parquet_candidates = (path / "Conflict_Resolution.parquet", path / "conflict_resolution.parquet")
        path = next((p for p in json_candidates if p.is_file()), None) or next(
            (p for p in parquet_candidates if p.is_file()), None)
        if path is None:
            raise FileNotFoundError(
                "MAB data directory must contain Conflict_Resolution.json or Conflict_Resolution.parquet")

    if path.suffix.lower() == ".json":
        with path.open(encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, dict) and "data" in data:
            data = data["data"]
        if not isinstance(data, list):
            raise ValueError(f"Expected a JSON list of MAB rows in {path}")
        return data
    if path.suffix.lower() == ".parquet":
        try:
            import pyarrow.parquet as pq
        except ImportError as exc:
            raise RuntimeError("Reading MAB Parquet requires pyarrow; use the JSON export instead") from exc
        return pq.read_table(path).to_pylist()
    raise ValueError(f"Unsupported MAB data file: {path}")


def _encoding():
    try:
        import tiktoken
    except ImportError as exc:
        raise RuntimeError("MAB chunking requires tiktoken (upstream encoding: gpt-4o-mini)") from exc
    return tiktoken.encoding_for_model(_TOKENIZER_MODEL)


def _sentence_split(text: str) -> list[str]:
    import nltk

    try:
        nltk.data.find("tokenizers/punkt_tab/english/")
    except LookupError:
        # Upstream downloads punkt during chunking. NLTK 3.9+ also needs punkt_tab.
        nltk.download("punkt", quiet=True)
        nltk.download("punkt_tab", quiet=True)
    return nltk.sent_tokenize(text)


def _chunk_context(text: str, chunk_tokens: int,
                   encoding: Any = None,
                   sentence_splitter: Optional[Callable[[str], list[str]]] = None) -> list[str]:
    """Mirror upstream's sentence packing with a configurable token budget.

    As upstream does, sentence token counts exclude the spaces used to join
    sentences. An individual sentence longer than the budget remains intact.
    """
    if chunk_tokens <= 0:
        raise ValueError("chunk_tokens must be a positive integer")
    encoding = encoding or _encoding()
    split = sentence_splitter or _sentence_split
    sentences = [s.strip() for s in split(text) if s.strip()]
    chunks: list[str] = []
    current: list[str] = []
    current_tokens = 0
    for sentence in sentences:
        n_tokens = len(encoding.encode(sentence, allowed_special={"<|endoftext|>"}))
        if current and current_tokens + n_tokens > chunk_tokens:
            chunks.append(" ".join(current))
            current = [sentence]
            current_tokens = n_tokens
        else:
            current.append(sentence)
            current_tokens += n_tokens
    if current:
        chunks.append(" ".join(current))
    return chunks


def _context_length(source: str) -> tuple[str, int]:
    match = _SOURCE.fullmatch(source)
    if not match:
        raise ValueError(f"Unrecognized MAB FactConsolidation source {source!r}")
    subset, number, _ = match.groups()
    return subset.lower(), int(number) * 1000


def _normalize_subset(value: str) -> str:
    normalized = value.strip().lower().replace("-", "_")
    if normalized in {"fc_sh", "sh", "factconsolidation_sh"}:
        return "sh"
    if normalized in {"fc_mh", "mh", "factconsolidation_mh"}:
        return "mh"
    raise ValueError(f"Unsupported MAB subset {value!r}; expected fc_sh or fc_mh")


def _normalize_context_length(value: int | str) -> int:
    if isinstance(value, int):
        return value
    match = re.fullmatch(r"\s*(\d+)\s*[kK]?\s*", str(value))
    if not match:
        raise ValueError(f"Invalid MAB context length {value!r}")
    number = int(match.group(1))
    return number * 1000 if number < 1000 else number


def _build_session(row: dict[str, Any], row_index: int, source: str,
                   subset: str, context_len: int, chunk_tokens: int,
                   max_questions: Optional[int], encoding: Any,
                   sentence_splitter: Optional[Callable[[str], list[str]]],
                   prompt_variant: Optional[str] = None, strategy: Optional[str] = None) -> TaskSession:
    context = row.get("context")
    questions = row.get("questions")
    answers = row.get("answers")
    metadata = row.get("metadata") or {}
    if not isinstance(context, str) or not context.strip():
        raise ValueError(f"MAB row {row_index} has no non-empty context")
    if not isinstance(questions, list) or not isinstance(answers, list) or len(questions) != len(answers):
        raise ValueError(f"MAB row {row_index} has mismatched questions and answers")
    if max_questions is not None:
        questions, answers = questions[:max_questions], answers[:max_questions]
    pair_ids = metadata.get("qa_pair_ids") or []
    if pair_ids and len(pair_ids) < len(questions):
        raise ValueError(f"MAB row {row_index} has fewer qa_pair_ids than questions")

    chunks = _chunk_context(context, chunk_tokens, encoding, sentence_splitter)
    if not chunks:
        raise ValueError(f"MAB row {row_index} produced no ingest chunks")

    context_hash = hashlib.sha256(context.encode("utf-8")).hexdigest()
    conv_id = f"mab_context_{context_hash[:16]}"
    subset_name = "fc_sh" if subset == "sh" else "fc_mh"
    session_id = f"mab_{subset_name}_{context_len // 1000}k_r{row_index}"
    turns = [Turn(turn_id=f"C{i:04d}", task_id=None, observation=chunk,
                  role="ingest", metadata={"chunk_index": i, "context_group_id": conv_id,
                                            "source_row_index": row_index, "benchmark_rule": _FC_RULE})
             for i, chunk in enumerate(chunks)]

    answer_rule = query_rule(prompt_variant, strategy)
    variant_info = {"prompt_variant": prompt_variant} if prompt_variant else {}
    for qi, (question, aliases) in enumerate(zip(questions, answers)):
        if not isinstance(aliases, list):
            aliases = [aliases]
        aliases = [str(a) for a in aliases if a is not None]
        if not aliases:
            raise ValueError(f"MAB row {row_index} question {qi} has no gold answer")
        qid = f"q{qi:04d}"
        qa_id = pair_ids[qi] if qi < len(pair_ids) else None
        turns.append(Turn(
            turn_id=qid,
            task_id=f"{session_id}_{qid}",
            observation=str(question),
            expected_answer=aliases[0],
            ground_truth_evidence_turn_ids=[],
            role="query",
            category="FC-single-hop" if subset == "sh" else "FC-multi-hop",
            metadata={"metric": "mab_match", "competency": "selective_forgetting",
                      "subset": subset_name, "context_len": context_len,
                      "qa_index": qi, "answers": aliases, "qa_pair_id": qa_id,
                      "source": source, "source_row_index": row_index,
                      "context_group_id": conv_id,
                      "benchmark_rule": answer_rule, **variant_info}))

    session = TaskSession(
        session_id=session_id, benchmark="memoryagentbench", task_type="factual_recall",
        reward_type="dense", turns=turns, evidence=[],
        metadata={"conv_id": conv_id, "source": source, "source_row_index": row_index,
                  "subset": subset_name, "context_len": context_len,
                  "context_sha256": context_hash, "num_ingest": len(chunks),
                  "num_queries": len(questions), "chunk_tokens": chunk_tokens,
                  "chunk_tokenizer": "tiktoken:gpt-4o-mini", **variant_info})
    session.validate()
    return session


def load_mab(path: Path, subsets: Sequence[str] = ("fc_sh", "fc_mh"),
             context_lengths: Sequence[int | str] = (6000, 32000),
             chunk_tokens: int = 4096, num_contexts: Optional[int] = None,
             max_questions: Optional[int] = None, seed: int = 1337,
             session_ids: Optional[Sequence[str]] = None,
             prompt_variant: Optional[str] = None, strategy: Optional[str] = None) -> list[TaskSession]:
    """Load selected FactConsolidation rows as AdaMem TaskSessions.

    `num_contexts` samples unique context bodies, so identical SH/MH rows are
    selected together when both subsets are requested. Explicit `session_ids`
    select individual rows and take precedence over `num_contexts`. `prompt_variant` selects another
    answer rule for the query turns (see `query_rule`); it needs the `strategy` being run.
    """
    if chunk_tokens <= 0:
        raise ValueError("chunk_tokens must be positive")
    if num_contexts is not None and num_contexts < 0:
        raise ValueError("num_contexts cannot be negative")
    if max_questions is not None and max_questions <= 0:
        raise ValueError("max_questions must be positive")

    wanted_subsets = {_normalize_subset(x) for x in subsets}
    wanted_lengths = {_normalize_context_length(x) for x in context_lengths}
    rows = _read_rows(Path(path))
    selected: list[TaskSession] = []
    # Lazily initialized after a row passes the task filters.
    encoding = None
    for row_index, row in enumerate(rows):
        meta = row.get("metadata") or {}
        source = meta.get("source")
        if not isinstance(source, str):
            continue
        try:
            subset, context_len = _context_length(source)
        except ValueError:
            continue
        if subset not in wanted_subsets or context_len not in wanted_lengths:
            continue
        if encoding is None:
            encoding = _encoding()
        selected.append(_build_session(row, row_index, source, subset, context_len,
                                       chunk_tokens, max_questions, encoding, None,
                                       prompt_variant, strategy))

    if session_ids is not None:
        wanted_ids = set(session_ids)
        by_id = {s.session_id: s for s in selected}
        missing = wanted_ids - by_id.keys()
        if missing:
            raise ValueError(f"Unknown MAB session_ids: {sorted(missing)}")
        return [s for s in selected if s.session_id in wanted_ids]

    if num_contexts is not None:
        groups = sorted({s.metadata["conv_id"] for s in selected})
        if num_contexts < len(groups):
            picked = set(random.Random(seed).sample(groups, num_contexts))
            selected = [s for s in selected if s.metadata["conv_id"] in picked]
    return selected


def write_mab_manifest(sessions: Sequence[TaskSession], path: Path, params: dict[str, Any]) -> None:
    """Freeze context selection and the SH/MH grouping for later runs."""
    manifest = {
        "params": params,
        "num_sessions": len(sessions),
        "num_contexts": len({s.metadata["conv_id"] for s in sessions}),
        "sessions": [{"session_id": s.session_id, "conv_id": s.metadata["conv_id"],
                      "source": s.metadata["source"], "subset": s.metadata["subset"],
                      "context_len": s.metadata["context_len"],
                      "num_ingest": s.metadata["num_ingest"],
                      "num_queries": s.metadata["num_queries"]} for s in sessions],
    }
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
