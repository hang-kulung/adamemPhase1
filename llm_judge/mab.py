"""MemoryAgentBench (FactConsolidation) judge: answer correctness (0-5, plus uses_outdated_fact)
and context support (0-5).

Items, prompts and records as in the Selene bundle (evaluator/mab_judge.py there), with the
deterministic diagnostics (llm_judge/mab_diagnostics.py) supplying the older conflicting values
the answer call sees. The answer gold is authoritative even when it contradicts real-world facts.
Call 1 is skipped for empty answers and abstentions (score 0); call 2 runs for every item with an
answer, abstentions included, with excerpts in original chunk order and the "largest serial
number wins" rule. The Selene run used answer calls only (its 4k context could not hold the
26k-token contexts); with Haiku both calls fit.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Callable, Iterable, Optional

from evaluator.locomo_metrics import is_abstention
from evaluator.mab_metrics import _string_values, normalize_mab_answer
from llm_judge import core

NAME, RAW_DIR, METRIC = "mab", "memoryagentbench", "mab_match"
DEFAULT_CUTOFFS = core.CONFIG_DIR / "mab_judge_haiku_v1.yaml"
DEFAULT_PROMPTS = "v1"
CALLS = core.CALLS
PROMPT_FILES = {"v1": ("mab_answer_v1.md", "mab_context_v1.md", "mab_fewshot_v1.json")}
FACT_RULE = ("If facts conflict, use the fact with the largest serial number; "
             "larger serial numbers are newer.")

_TAG_RX = re.compile(r"<(output|answer)>(.*?)(?:</\1>|$)", re.I | re.S)
_IS_RX = re.compile(r"<IS>.*?</IS>", re.I | re.S)
_TAG_ONLY = re.compile(r"\s*</?(?:output|answer|IS)>\s*", re.I)
_LEADING_TAG = re.compile(r"^\s*<(?:output|answer)>\s*", re.I)
_TRAILING_TAG = re.compile(r"\s*</(?:output|answer)>\s*$", re.I)
_C_RX = re.compile(r"C(\d{4})")


def load_prompts(version: str = DEFAULT_PROMPTS) -> core.PromptSet:
    return core.PromptSet.load(*PROMPT_FILES[version])


def parse(raw: str, call: str) -> dict[str, Any]:
    out = core.parse_judge_output(raw, call)
    if call == "answer":
        out.pop("fully_resolved", None)
        out["uses_outdated_fact"] = core.extract_bool_field(raw, "uses_outdated_fact") if out["parse_status"] != "failed" else None
    return out


# --------------------------------------------------------------------------- answer extraction

def _clean_answer(value: Any) -> str:
    """Strip output/answer tags and whitespace; a tag-only value becomes an empty string."""
    text = str(value or "").strip()
    if not text or _TAG_ONLY.fullmatch(text):
        return ""
    text = _LEADING_TAG.sub("", text)
    text = _TRAILING_TAG.sub("", text)
    text = _IS_RX.sub("", text)
    return text.strip()


def _tag_answer(response: str) -> str:
    text = _IS_RX.sub("", response or "")
    match = _TAG_RX.search(text)
    return _clean_answer(match.group(2) if match else text)


def _extracted(details: dict, turn: dict) -> str:
    """Details first, then parsed output, then the response tag; tag-only values are missing."""
    for value in ((details or {}).get("extracted_answer"), (turn.get("strategy_specific") or {}).get("parsed_output")):
        cleaned = _clean_answer(value)
        if cleaned:
            return cleaned
    return _tag_answer(turn.get("response") or "")


# --------------------------------------------------------------------------- items

def _subset_label(subset: Any) -> str:
    text = str(subset or "").lower()
    if "sh" in text or "single" in text:
        return "FC-single-hop (single-hop)"
    if "mh" in text or "multi" in text:
        return "FC-multi-hop (multi-hop)"
    return str(subset or "unknown")


def _context_in_chunk_order(strategy: str, data: core.RunData, turn_id: str) -> list[dict]:
    """The judge context with each item's original chunk index, so excerpts can be shown in
    serial order even when the strategies rank them differently."""
    items = core.get_context(strategy, data, turn_id)
    by_id = {str(it.get("memory_id")): it for it in data.retrieval(turn_id).get("retrieved_items", [])}
    out = []
    for item in items:
        raw = by_id.get(str(item.get("id")), {})
        indices = [int(m.group(1)) for s in raw.get("source_turn_ids") or []
                   for m in [re.fullmatch(r"C(\d{4})", str(s))] if m]
        if not indices:
            m = _C_RX.search(str(item.get("id", "")))
            if m:
                indices.append(int(m.group(1)))
        if not indices and item.get("id") == "is_state":
            indices.append(0)
        out.append({**item, "chunk_index": min(indices) if indices else 10 ** 9})
    out.sort(key=lambda x: (x["chunk_index"], int(x.get("rank", 0)), str(x.get("id"))))
    return out


def _gold_fields(turn: dict, metadata: dict, details: dict) -> tuple[str, list[str]]:
    aliases = _string_values(metadata.get("answers")) or _string_values(turn.get("expected_answer"))
    if not aliases:
        aliases = _string_values((details or {}).get("gold_used"))
    aliases = list(dict.fromkeys(str(a) for a in aliases if a is not None and str(a).strip()))
    gold = turn.get("expected_answer")
    if gold is None:
        gold = (details or {}).get("gold_used")
        if isinstance(gold, (list, tuple)):
            gold = gold[0] if gold else None
    gold = "" if gold is None else str(gold)
    if not gold and aliases:
        gold = aliases[0]
    if not aliases and gold:
        aliases = [gold]
    return gold, aliases


def default_diagnoser():
    from llm_judge import mab_diagnostics
    return mab_diagnostics.make_diagnoser


def collect_items_report(roots, strategies: Optional[Iterable[str]] = None,
                         diagnose: Any = "default") -> tuple[list[dict], list[dict]]:
    """One item per MAB query turn of every EVALUATED run. ``diagnose`` is a factory
    ``(run, conversation) -> (turn_id, retrieved_items, answer) -> dict`` (default: the
    deterministic diagnostics); None disables it."""
    if diagnose == "default":
        diagnose = default_diagnoser()
    roots = [roots] if isinstance(roots, (str, Path)) else list(roots)
    items, excluded = [], []
    for root in roots:
        runs, exc = core.discover_runs(Path(root), RAW_DIR, strategies)
        excluded += exc
        for run in runs:
            d = run.path
            session_meta = (core.read_json(d / "config.json", {}) or {}).get("session_metadata") or {}
            conversation = core.read_json(d / "conversation.json", []) or []
            conv = {c["turn_id"]: c for c in conversation}
            data = core.RunData(run)
            diag = diagnose(run, conversation) if diagnose else None
            for evaluation in (core.read_json(d / "evaluation.json", {"turn_evals": []}) or {})["turn_evals"]:
                if evaluation.get("metric") != METRIC:
                    continue
                turn_id, details = evaluation["turn_id"], evaluation.get("details") or {}
                turn = conv.get(turn_id, {})
                metadata = core.as_dict(turn.get("turn_metadata"))
                ss = turn.get("strategy_specific") or {}
                ss = ss if isinstance(ss, dict) else {}
                gold, aliases = _gold_fields(turn, metadata, details)
                answer = _extracted(details, turn)
                abstained = details.get("abstained")
                if not isinstance(abstained, bool):
                    abstained = is_abstention(answer)
                item = {
                    "item_id": f"mab|{run.session}|{run.strategy}|{run.seed}|{turn_id}",
                    "session_id": run.session, "strategy": run.strategy, "seed": run.seed, "turn_id": turn_id,
                    "conv_id": session_meta.get("conv_id"),
                    "context_group_id": metadata.get("context_group_id") or session_meta.get("conv_id"),
                    "question": turn.get("observation", ""), "gold": gold, "gold_aliases": aliases,
                    "extracted_answer": answer,
                    "subset": metadata.get("subset") or session_meta.get("subset"),
                    "context_len": metadata.get("context_len") or session_meta.get("context_len"),
                    "qa_pair_id": metadata.get("qa_pair_id"),
                    "source": metadata.get("source") or session_meta.get("source"),
                    "source_row_index": metadata.get("source_row_index") or session_meta.get("source_row_index"),
                    "format_ok": ss.get("format_ok"), "closed_tag": ss.get("closed_tag"),
                    "prompt_tokens": ss.get("prompt_tokens"), "completion_tokens": ss.get("completion_tokens"),
                    "substring_exact_match": details.get("substring_exact_match"),
                    "exact_match": details.get("exact_match"),
                    "success": details.get("success", details.get("substring_exact_match")),
                    "matched_alias": details.get("matched_alias"), "abstained": abstained,
                    "answer_tokens": details.get("answer_tokens"), "scoring_version": details.get("scoring_version"),
                    "outdated_candidates": [],
                    "context": _context_in_chunk_order(run.strategy, data, turn_id),
                    "skip_reason": "no_answer" if not answer else "abstain" if abstained else None,
                }
                if diag:
                    item.update(diag(turn_id, data.retrieval(turn_id).get("retrieved_items", []), answer) or {})
                item.setdefault("outdated_candidates", [])
                items.append(item)
    return items, excluded


# --------------------------------------------------------------------------- prompts

def _outdated_list(value: Any) -> list[str]:
    if isinstance(value, dict):
        value = list(value.values())
    return [str(x) for x in (value or []) if x]


def _render_answer_case(subset, question, gold, aliases, outdated, answer) -> str:
    alias_list = [str(a) for a in (aliases or [gold]) if a is not None]
    old = "; ".join(_outdated_list(outdated)) or "none"
    return (f"Subset: {_subset_label(subset)}\nQuestion: {question}\nGold: {gold}\n"
            f"Acceptable answers: {json.dumps(alias_list, ensure_ascii=False)}\n"
            f"Outdated values: {old}\nCandidate answer: {answer}")


def build_answer_prompt(item: dict, prompts: core.PromptSet) -> str:
    parts = [prompts.answer_text.strip(), "\n## Examples"]
    for ex in prompts.fewshot["answer"]:
        parts.append(_render_answer_case(ex["subset"], ex["question"], ex["gold"], ex["gold_aliases"],
                                         ex.get("outdated"), ex["answer"])
                     + "\nJSON: " + json.dumps(ex["output"], ensure_ascii=False))
    parts.append("\n## Case to grade")
    parts.append(_render_answer_case(item.get("subset"), item["question"], item["gold"], item["gold_aliases"],
                                     item.get("outdated_candidates"), item["extracted_answer"]) + "\nJSON:")
    return "\n\n".join(parts)


def _render_ctx_case(subset, question, gold, aliases, excerpts: list[tuple[str, str]]) -> str:
    alias_list = [str(a) for a in (aliases or [gold]) if a is not None]
    rendered = "\n".join(f"[{alias}] {text}" for alias, text in excerpts) or "(no excerpts)"
    return (f"Subset: {_subset_label(subset)}\nQuestion: {question}\nGold: {gold}\n"
            f"Acceptable answers: {json.dumps(alias_list, ensure_ascii=False)}\n"
            f"Conflict rule: {FACT_RULE}\nExcerpts:\n{rendered}")


def select_context_with_order(context: list[dict], budget: int,
                              count: Callable[[str], int] = core.approx_tokens) -> tuple[list[dict], bool, bool, int]:
    """Select by rank (drop lowest-ranked first), then present in original chunk order.
    Returns (used_in_chunk_order, truncated, over_budget, used_tokens). Rank 1 is always kept."""
    ordered = sorted(context, key=lambda i: (int(i.get("rank", 0)), i.get("chunk_index", 10 ** 9)))
    used, total = [], 0
    for item in ordered:
        size = count(item["text"])
        if used and total + size > budget:
            break
        used.append(item)
        total += size
    truncated, over_budget = len(used) < len(ordered), total > budget
    used.sort(key=lambda i: (i.get("chunk_index", 10 ** 9), int(i.get("rank", 0)), str(i.get("id"))))
    return used, truncated, over_budget, total


def build_context_prompt(item: dict, prompts: core.PromptSet, budget: int,
                         count: Callable[[str], int] = core.approx_tokens) -> tuple[str, dict]:
    used, truncated, over_budget, total = select_context_with_order(item["context"], budget, count)
    alias_map = {f"E{n}": entry["id"] for n, entry in enumerate(used, 1)}
    excerpts = [(f"E{n}", entry["text"]) for n, entry in enumerate(used, 1)]
    parts = [prompts.context_text.strip(), "\n## Examples"]
    for ex in prompts.fewshot["context"]:
        parts.append(_render_ctx_case(ex["subset"], ex["question"], ex["gold"], ex["gold_aliases"],
                                      [(c["id"], c["text"]) for c in ex["context"]])
                     + "\nJSON: " + json.dumps(ex["output"], ensure_ascii=False))
    parts.append("\n## Case to rate")
    parts.append(_render_ctx_case(item.get("subset"), item["question"], item["gold"], item["gold_aliases"],
                                  excerpts) + "\nJSON:")
    return "\n\n".join(parts), {"aliases": alias_map, "excerpts": excerpts, "truncated": truncated,
                                "over_budget": over_budget, "n_used": len(used), "used_tokens": total,
                                "used_items": used}


# --------------------------------------------------------------------------- mock

class MockJudge:
    """Deterministic stand-in for plumbing tests (no model)."""
    model_id, revision, quantization, backend = "mock-judge", "mock", "none", "mock"

    @staticmethod
    def _alias_score(gold: str, text: str) -> int:
        g, t = normalize_mab_answer(gold), normalize_mab_answer(text)
        if g and g in t:
            return 5
        return 2 if set(g.split()) & set(t.split()) else 0

    @classmethod
    def _score(cls, aliases: Iterable[str], text: str) -> int:
        return max((cls._alias_score(a, text) for a in aliases), default=0)

    def generate(self, requests: list[core.JudgeRequest]) -> list[str]:
        outs = []
        for r in requests:
            p = r.payload
            if r.call == "answer":
                score = self._score(p["gold_aliases"], p["answer"])
                used_old = any(normalize_mab_answer(v) in normalize_mab_answer(p["answer"]) for v in p.get("outdated", []))
                outs.append(json.dumps({"score": score, "uses_outdated_fact": bool(used_old and score < 4),
                                        "reason": "mock"}))
            else:
                supporting = [a for a, t in p["excerpts"] if self._score(p["gold_aliases"], t) == 5]
                score = 5 if supporting else 2 if any(self._score(p["gold_aliases"], t) == 2 for _, t in p["excerpts"]) else 0
                outs.append(json.dumps({"score": score, "supporting_ids": supporting, "reason": "mock"}))
        return outs


# --------------------------------------------------------------------------- judging

def judge_items(items: list[dict], judge: core.Judge, prompts: core.PromptSet, settings: core.Settings,
                cache: Optional[core.Cache] = None, batch_size: Optional[int] = None,
                progress: Optional[Callable[[int, int], None]] = None,
                calls: tuple[str, ...] = CALLS) -> list[dict]:
    cache = cache or core.Cache()
    batch_size = batch_size or settings.limits["default_batch_size"]
    budget, max_tokens = settings.limits["ctx_token_budget"], settings.limits["max_tokens"]
    plan, reqs = [], []
    for item in items:
        entry: dict[str, Any] = {"item": item}
        outdated = _outdated_list(item.get("outdated_candidates"))
        if "answer" in calls and not item["skip_reason"]:
            prompt = build_answer_prompt(item, prompts)
            fields = {"question": item["question"], "gold": item["gold"], "gold_aliases": item["gold_aliases"],
                      "answer": item["extracted_answer"], "subset": item.get("subset"),
                      "outdated": sorted(outdated), "cutoffs": settings.sha256}
            entry["a_key"] = core.cache_key(judge, prompts, "answer", fields)
            entry["answer_prompt_tokens"] = core.approx_tokens(prompt)
            reqs.append((entry["a_key"], core.JudgeRequest(
                "answer", prompt, {"gold": item["gold"], "gold_aliases": item["gold_aliases"],
                                   "answer": item["extracted_answer"], "outdated": outdated,
                                   "subset": item.get("subset")}, max_tokens)))
        if "ctx" in calls and item["skip_reason"] != "no_answer":
            prompt, meta = build_context_prompt(item, prompts, budget)
            fields = {"question": item["question"], "gold": item["gold"], "gold_aliases": item["gold_aliases"],
                      "subset": item.get("subset"), "budget": budget,
                      "items": [(i["id"], i["text"]) for i in meta["used_items"]], "cutoffs": settings.sha256}
            entry["c_key"], entry["c_meta"] = core.cache_key(judge, prompts, "ctx", fields), meta
            entry["ctx_prompt_tokens"] = core.approx_tokens(prompt)
            reqs.append((entry["c_key"], core.JudgeRequest(
                "ctx", prompt, {"gold": item["gold"], "gold_aliases": item["gold_aliases"],
                                "excerpts": meta["excerpts"], "outdated": outdated, "subset": item.get("subset")},
                max_tokens)))
        plan.append(entry)
    res = core.run_requests(judge, reqs, cache, batch_size, progress, parse)

    out = []
    for entry in plan:
        item = entry["item"]
        record = {k: v for k, v in item.items() if k != "context"}
        record["n_ctx_items"] = len(item["context"])
        status, raw, latency, hit, backend = {}, {}, {}, {}, {}
        if "a_key" in entry:
            r = res[entry["a_key"]]
            p = r["parsed"]
            status["answer"], raw["answer"], latency["answer"], hit["answer"] = p["parse_status"], r["raw"], r["latency_s"], r["cache_hit"]
            backend["answer"] = r.get("backend")
            score = p["score"]
            record.update(answer_score=score, uses_outdated_fact=p.get("uses_outdated_fact"),
                          answer_reason=p.get("reason"), answer_prompt_tokens=entry.get("answer_prompt_tokens"))
        else:
            skipped = bool(item["skip_reason"])
            status["answer"] = "skipped" if skipped else "not_run"
            raw["answer"], latency["answer"], hit["answer"] = None, 0.0, False
            score = 0 if skipped else None
            record.update(answer_score=score, uses_outdated_fact=False if skipped else None,
                          answer_reason=None, answer_prompt_tokens=0)
        record["answer_class"] = core.answer_class(score, settings)
        record["ctx_skip_reason"] = None
        if "c_key" in entry:
            r = res[entry["c_key"]]
            p, meta = r["parsed"], entry["c_meta"]
            status["ctx"], raw["ctx"], latency["ctx"], hit["ctx"] = p["parse_status"], r["raw"], r["latency_s"], r["cache_hit"]
            backend["ctx"] = r.get("backend")
            alias_map = meta["aliases"]
            record.update(
                ctx_score=p["score"], ctx_class=core.ctx_class(p["score"], settings),
                ctx_supporting_ids=[alias_map[a] for a in p.get("supporting_ids", []) if a in alias_map],
                ctx_reason=p.get("reason"), ctx_quote=p.get("quote"),
                ctx_truncated=("items_dropped" if meta["truncated"] else "over_budget" if meta["over_budget"] else None),
                n_ctx_items_used=meta["n_used"], ctx_excerpt_map=alias_map,
                ctx_excerpts=[list(x) for x in meta["excerpts"]], ctx_prompt_tokens=entry.get("ctx_prompt_tokens"))
        else:
            no_answer = item["skip_reason"] == "no_answer"
            status["ctx"] = "skipped" if no_answer else "not_run"
            raw["ctx"], latency["ctx"], hit["ctx"] = None, 0.0, False
            record.update(ctx_score=None, ctx_class=None, ctx_supporting_ids=[], ctx_reason=None, ctx_quote=None,
                          ctx_truncated=None, n_ctx_items_used=None, ctx_excerpt_map={}, ctx_excerpts=[],
                          ctx_skip_reason="no_answer" if no_answer else None, ctx_prompt_tokens=0)
        record.update(parse_status=status, raw_output=raw, latency_s=latency, cache_hit=hit, judge_backend=backend)
        out.append(record)
    return out
