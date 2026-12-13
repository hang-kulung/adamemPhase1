"""Deterministic MemoryAgentBench fact-conflict diagnostics (no model, no network).

The MAB counterpart of LoCoMo's date-resolution check and AdaMem's stale-memory check.
It parses the serial-numbered facts in the ingest chunks, derives the current/outdated
values for single-hop questions, and reports retrieval/answer diagnostics beside the judge.

Approved design choices (Phase 0/2):
  * the corpus is parsed from the concatenation of all ingest chunks, because a fact can
    be split across a chunk boundary (serial at the end of one chunk, text at the start of
    the next);
  * the gold alias can occur in many facts, so the target gold fact is the one with the
    highest question-content overlap, tie-broken by the largest serial number;
  * ``gold_fact_retrieved`` follows the literal spec (any fact containing the alias);
    ``target_fact_retrieved`` and ``stale_in_context`` use the question-relevant/current
    gold fact, which is the meaningful conflict check.
"""
from __future__ import annotations

import json
import re
import statistics
from itertools import combinations
from pathlib import Path
from typing import Any, Iterable, Optional

from evaluator.locomo_metrics import is_abstention
from evaluator.mab_metrics import _string_values, normalize_mab_answer

FACT_RX = re.compile(r"(?<![\w.])(\d{1,5})\.\s+")
_CHUNK_RX = re.compile(r"C(\d{4})")
_MIN_TEMPLATE = 8

_STOP = frozenset("""
a an the is are was were of in on at to for by with who what which when where why how
did does do and or as that this from has have had be been being it its their his her he
she they them we you i not no than then there here into over under about after before
between during through up down out off again further once more most some any all both
each few other such only own same so too very can will just should now
""".split())


def _as_dict(value: Any) -> dict:
    if isinstance(value, dict):
        return value
    if isinstance(value, str):
        try:
            parsed = json.loads(value)
        except (ValueError, TypeError):
            try:
                import ast
                parsed = ast.literal_eval(value)
            except (ValueError, SyntaxError):
                return {}
        return parsed if isinstance(parsed, dict) else {}
    return {}


def parse_facts(text: str) -> tuple[list[dict], dict]:
    """Parse ``N. fact`` markers in order and return (facts, report).

    The continuity scan accepts a marker only when its number is the next expected serial.
    This skips false candidates such as ``MI5.``, ``U2.`` and ``Channel 4.``. A fact's span
    runs from its marker to the next accepted marker, so a fact split across two ingest
    chunks is reconstructed when the chunks are joined with a single space.
    """
    candidates = list(FACT_RX.finditer(text or ""))
    accepted: list[tuple[int, int, int]] = []
    expected = 0
    for match in candidates:
        serial = int(match.group(1))
        if serial == expected:
            accepted.append((serial, match.start(), match.end()))
            expected += 1

    facts = []
    for index, (serial, start, end_of_marker) in enumerate(accepted):
        end = accepted[index + 1][1] if index + 1 < len(accepted) else len(text)
        facts.append({"serial": serial, "text": text[end_of_marker:end].strip(),
                      "start": start, "end": end})

    accepted_starts = {start for _, start, _ in accepted}
    skipped = [{"serial": int(match.group(1)),
                "context": text[max(0, match.start() - 40):match.end() + 40]}
               for match in candidates if match.start() not in accepted_starts]
    report = {
        "candidates": len(candidates),
        "accepted": len(facts),
        "first_serial": facts[0]["serial"] if facts else None,
        "last_serial": facts[-1]["serial"] if facts else None,
        "continuity": all(fact["serial"] == index for index, fact in enumerate(facts)),
        "empty_facts": sum(1 for fact in facts if not fact["text"]),
        "skipped_candidates": skipped,
    }
    return facts, report


def _content_tokens(text: str) -> list[str]:
    """Deterministic question/fact overlap tokens (six-character prefix stemming)."""
    tokens = re.findall(r"[a-z0-9]+", normalize_mab_answer(text))
    return [token[:6] if len(token) >= 6 else token
            for token in tokens if len(token) >= 3 and token not in _STOP]


def _overlap(question: str, fact_text: str) -> int:
    return len(set(_content_tokens(question)) & set(_content_tokens(fact_text)))


def _chunks_for_span(start: int, end: int, spans: list[tuple[int, int]]) -> list[int]:
    return [index for index, (chunk_start, chunk_end) in enumerate(spans)
            if start < chunk_end and end > chunk_start]


def _retrieved_chunks(retrieved_items: list[dict]) -> tuple[list[int], dict[int, int]]:
    """Chunk indices reached by each retrieved item, plus the best (smallest) rank per chunk."""
    chunks: list[int] = []
    ranks: dict[int, int] = {}
    for item in retrieved_items or []:
        indices = []
        for source in item.get("source_turn_ids") or []:
            match = re.fullmatch(r"C(\d{4})", str(source))
            if match:
                indices.append(int(match.group(1)))
        if not indices:
            match = _CHUNK_RX.search(str(item.get("memory_id", "")))
            if match:
                indices.append(int(match.group(1)))
        rank = int(item.get("rank", 0))
        for index in indices:
            if index not in chunks:
                chunks.append(index)
            ranks[index] = min(ranks.get(index, rank), rank)
    chunks.sort(key=lambda index: (ranks.get(index, 10 ** 9), index))
    return chunks, ranks


def _multi_hop(subset: Any) -> bool:
    text = str(subset or "").lower()
    return "mh" in text or "multi" in text


class SessionDiagnostics:
    """Per-session deterministic diagnostics for one MAB conversation."""

    def __init__(self, conversation: list[dict], strategy: str = "rag"):
        if isinstance(conversation, dict):
            conversation = list(conversation.values())
        conversation = conversation or []
        self.conversation = {turn["turn_id"]: turn for turn in conversation}
        self.strategy = strategy
        ingest = [turn for turn in conversation if turn.get("role") == "ingest"]
        self.ingest = sorted(ingest, key=lambda turn: (
            _as_dict(turn.get("turn_metadata")).get("chunk_index", 10 ** 9), turn.get("turn_id", "")))
        self.chunks = [turn.get("observation", "") for turn in self.ingest]
        self.joined = " ".join(self.chunks)
        self.spans: list[tuple[int, int]] = []
        position = 0
        for index, chunk in enumerate(self.chunks):
            if index:
                position += 1
            self.spans.append((position, position + len(chunk)))
            position += len(chunk)
        self.facts, self.parse_report = parse_facts(self.joined)
        self.by_serial = {fact["serial"]: fact for fact in self.facts}
        self.split_facts = []
        for fact in self.facts:
            chunks = _chunks_for_span(fact["start"], fact["end"], self.spans)
            if len(chunks) > 1:
                self.split_facts.append({"serial": fact["serial"], "chunks": chunks})

    # ------------------------------------------------------------------ per-item

    def diagnose(self, turn_id: str, retrieved_items: list[dict], answer: str,
                 strategy: Optional[str] = None) -> dict[str, Any]:
        strategy = strategy or self.strategy
        turn = self.conversation.get(turn_id, {})
        metadata = _as_dict(turn.get("turn_metadata"))
        aliases = _string_values(metadata.get("answers")) or _string_values(turn.get("expected_answer"))
        aliases = [str(alias) for alias in aliases if alias is not None and str(alias).strip()]
        aliases = list(dict.fromkeys(aliases)) or [""]
        question = turn.get("observation", "")
        subset = metadata.get("subset")
        multi_hop = _multi_hop(subset)

        gold_facts = [fact for fact in self.facts
                      if any(normalize_mab_answer(alias) and normalize_mab_answer(alias) in normalize_mab_answer(fact["text"])
                             for alias in aliases)]
        gold_serials = sorted(fact["serial"] for fact in gold_facts)

        target = None
        overlap = None
        conflict = "not_determined"
        outdated: dict[int, str] = {}

        if not multi_hop and gold_facts:
            scored = sorted(gold_facts, key=lambda fact: (_overlap(question, fact["text"]), fact["serial"]),
                            reverse=True)
            best = scored[0]
            best_overlap = _overlap(question, best["text"])
            if best_overlap > 0:
                target, overlap = best, best_overlap
                found_template = False
                for alias in aliases:
                    normalized_fact = normalize_mab_answer(target["text"])
                    normalized_alias = normalize_mab_answer(alias)
                    position = normalized_fact.find(normalized_alias) if normalized_alias else -1
                    if position < 0:
                        continue
                    prefix = normalized_fact[:position]
                    suffix = normalized_fact[position + len(normalized_alias):]
                    if max(len(prefix.strip()), len(suffix.strip())) < _MIN_TEMPLATE:
                        continue
                    found_template = True
                    for other in self.facts:
                        if other["serial"] == target["serial"]:
                            continue
                        normalized_other = normalize_mab_answer(other["text"])
                        if prefix and not normalized_other.startswith(prefix):
                            continue
                        if suffix and not normalized_other.endswith(suffix):
                            continue
                        stop = len(normalized_other) - len(suffix) if suffix else len(normalized_other)
                        value = normalized_other[len(prefix):stop].strip()
                        if not value or value == normalized_alias:
                            continue
                        outdated[other["serial"]] = value
                if found_template:
                    conflict = "determined" if outdated else "no_conflict"

        if conflict == "determined":
            serial_rule_ok = all(serial < target["serial"] for serial in outdated) if target else None
        elif conflict == "no_conflict":
            serial_rule_ok = True
        else:
            serial_rule_ok = None

        # -------------------------------------------------------------- retrieval
        retrieved_chunks, chunk_ranks = _retrieved_chunks(retrieved_items)
        retrieved_text = " ".join(str(item.get("content", "")) for item in retrieved_items or [])
        gold_in_context = any(normalize_mab_answer(alias) and normalize_mab_answer(alias) in normalize_mab_answer(retrieved_text)
                              for alias in aliases)
        memory_strategy = strategy == "mem1"
        if memory_strategy:
            gold_fact_retrieved = None
            target_fact_retrieved = None
            outdated_fact_retrieved = None
            stale_in_context = None
            gold_chunk: list[int] = []
            gold_chunk_rank = None
            coverage_trivial = None
            retrieved_importance = [float(item["importance_score"]) for item in retrieved_items or []
                                    if item.get("importance_score") is not None]
        else:
            all_gold_chunks = sorted({chunk for fact in gold_facts
                                      for chunk in _chunks_for_span(fact["start"], fact["end"], self.spans)})
            gold_fact_retrieved = any(chunk in chunk_ranks for chunk in all_gold_chunks)
            target_chunks = (_chunks_for_span(target["start"], target["end"], self.spans)
                             if target else [])
            target_fact_retrieved = any(chunk in chunk_ranks for chunk in target_chunks) if target else None
            outdated_chunks = sorted({chunk for serial in outdated
                                      for chunk in _chunks_for_span(self.by_serial[serial]["start"],
                                                                    self.by_serial[serial]["end"], self.spans)})
            if conflict == "determined":
                outdated_fact_retrieved = any(chunk in chunk_ranks for chunk in outdated_chunks)
                stale_in_context = (bool(outdated_fact_retrieved and not target_fact_retrieved)
                                    if target else None)
            elif conflict == "no_conflict":
                outdated_fact_retrieved = False
                stale_in_context = False if target else None
            else:
                outdated_fact_retrieved = None
                stale_in_context = None
            gold_chunk = target_chunks if target else all_gold_chunks
            gold_chunk_rank = min((chunk_ranks[chunk] for chunk in gold_chunk if chunk in chunk_ranks),
                                  default=None)
            coverage_trivial = (len(set(retrieved_chunks)) >= len(self.chunks)) if self.chunks else None
            retrieved_importance = [float(item["importance_score"]) for item in retrieved_items or []
                                    if item.get("importance_score") is not None]

        # -------------------------------------------------------------- answer
        normalized_answer = normalize_mab_answer(answer)
        if is_abstention(answer):
            answer_status = "abstained"
        else:
            has_gold = any(normalize_mab_answer(alias) and normalize_mab_answer(alias) in normalized_answer
                           for alias in aliases)
            has_outdated = any(value and value in normalized_answer for value in outdated.values())
            answer_status = ("both" if has_gold and has_outdated else
                             "current" if has_gold else
                             "outdated" if has_outdated else "neither")

        return {
            "gold_serials": gold_serials,
            "gold_fact_serial": target["serial"] if target else None,
            "gold_fact_text": target["text"] if target else None,
            "gold_fact_overlap": overlap,
            "outdated_values": {str(serial): value for serial, value in sorted(outdated.items())},
            "outdated_serials": sorted(outdated),
            "outdated_candidates": list(outdated.values()),
            "conflict_status": conflict,
            "serial_rule_ok": serial_rule_ok,
            "gold_in_context": gold_in_context,
            "gold_fact_retrieved": gold_fact_retrieved,
            "target_fact_retrieved": target_fact_retrieved,
            "outdated_fact_retrieved": outdated_fact_retrieved,
            "stale_in_context": stale_in_context,
            "answer_status": answer_status,
            "retrieved_chunks": retrieved_chunks,
            "gold_chunk": gold_chunk,
            "gold_chunk_rank": gold_chunk_rank,
            "coverage_trivial": coverage_trivial,
            "retrieved_importance": retrieved_importance,
        }


def make_diagnoser(run, conversation: list[dict]):
    """Factory matching ``mab_judge.collect_items_report(..., diagnose=...)``."""
    diagnostics = SessionDiagnostics(conversation, strategy=getattr(run, "strategy", "rag"))

    def diagnose(turn_id: str, retrieved_items: list[dict], answer: str) -> dict[str, Any]:
        return diagnostics.diagnose(turn_id, retrieved_items, answer)

    return diagnose


# ---------------------------------------------------------------------- summaries

def _rate(items: list[dict], key: str) -> Optional[float]:
    values = [item.get(key) for item in items if item.get(key) is not None]
    return sum(bool(value) for value in values) / len(values) if values else None


def _jaccard(a: Iterable[int], b: Iterable[int]) -> float:
    left, right = set(a or []), set(b or [])
    return len(left & right) / len(left | right) if (left | right) else 1.0


def summarize(items: list[dict], importance: Optional[list[float]] = None) -> dict[str, Any]:
    """Per session+strategy diagnostics summary. ``items`` must carry the diagnose fields."""
    items = list(items)
    n = len(items)
    sets = [tuple(sorted(set(item.get("retrieved_chunks") or []))) for item in items]
    sequences = [tuple(item.get("retrieved_chunks") or []) for item in items]
    distinct_sets = len(set(sets))
    distinct_sequences = len(set(sequences))
    if n > 1:
        mean_jaccard = statistics.mean(_jaccard(a, b) for a, b in combinations(sets, 2))
    else:
        mean_jaccard = None
    if importance is None:
        importance = [value for item in items for value in item.get("retrieved_importance") or []]
    importance = [float(value) for value in importance if value is not None]
    answer_status: dict[str, int] = {}
    conflict_status: dict[str, int] = {}
    for item in items:
        answer_status[item.get("answer_status") or "unknown"] = answer_status.get(item.get("answer_status") or "unknown", 0) + 1
        conflict_status[item.get("conflict_status") or "unknown"] = conflict_status.get(item.get("conflict_status") or "unknown", 0) + 1
    return {
        "n": n,
        "distinct_retrieved_sets": distinct_sets,
        "distinct_retrieved_sequences": distinct_sequences,
        "mean_jaccard": mean_jaccard,
        "gold_in_context_rate": _rate(items, "gold_in_context"),
        "gold_fact_retrieved_rate": _rate(items, "gold_fact_retrieved"),
        "target_fact_retrieved_rate": _rate(items, "target_fact_retrieved"),
        "stale_in_context_rate": _rate(items, "stale_in_context"),
        "coverage_trivial_rate": _rate(items, "coverage_trivial"),
        "answer_status": answer_status,
        "conflict_status": conflict_status,
        "serial_rule_violations": sum(item.get("serial_rule_ok") is False for item in items),
        "importance_mean": statistics.mean(importance) if importance else None,
        "importance_sd": statistics.pstdev(importance) if importance else None,
        "importance_n": len(importance),
    }


def importance_from_writes(run_or_path) -> dict[str, Any]:
    """Read saved Episodic write importance (non-reflection writes) without a model."""
    path = Path(getattr(run_or_path, "path", run_or_path))
    writes_path = path / "writes.json"
    if not writes_path.exists():
        return {"importance": [], "rule": [], "by_chunk": {}, "n": 0}
    writes = json.loads(writes_path.read_text(encoding="utf-8"))
    values, rules, by_chunk = [], set(), {}
    for write in writes:
        memory_id = str(write.get("memory_id", ""))
        if memory_id.startswith("refl_"):
            continue
        details = write.get("strategy_specific") or {}
        value = details.get("importance")
        if value is None:
            continue
        values.append(float(value))
        if details.get("importance_rule"):
            rules.add(str(details["importance_rule"]))
        match = _CHUNK_RX.search(memory_id) or _CHUNK_RX.search(str(write.get("turn_id", "")))
        if match:
            by_chunk[int(match.group(1))] = float(value)
    return {"importance": values, "rule": sorted(rules), "by_chunk": by_chunk, "n": len(values)}
