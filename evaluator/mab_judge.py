"""MemoryAgentBench LLM-judge pipeline (0-5 scores) computed offline from saved run folders.

Reuses the LoCoMo judge mechanics (cache, sharding, batching, parsing, derived classes,
selection/budgeting, output writing) by import. Run folders are only read.

Two calls per item:
  * answer correctness, with the gold authoritative even when it contradicts real-world facts
    and an optional list of older conflicting values from the deterministic diagnostics;
  * context support, with excerpts in original chunk order (E1..En) and the FactConsolidation
    rule: the fact with the largest serial number wins.

Call 1 is skipped for empty/missing answers and for abstentions (both score 0). Call 2 runs
for every item except ``no_answer``; abstentions still get it.

Blindness: prompts never contain strategy names, paths, seeds, session ids or raw memory ids.
Excerpts use neutral ids ``E1..En``; the mapping back to real ids is stored in the output.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Callable, Iterable, Optional

from evaluator import locomo_judge as lj
from evaluator.locomo_metrics import is_abstention
from evaluator.mab_metrics import _string_values, normalize_mab_answer

ROOT = Path(__file__).resolve().parent.parent
PROMPT_DIR = lj.PROMPT_DIR
DEFAULT_CUTOFFS = ROOT / "configs" / "mab_judge_cutoffs_v1.yaml"
CALLS = lj.CALLS
PROMPT_FILES = {"v1": ("mab_answer_v1.md", "mab_context_v1.md", "mab_fewshot_v1.json")}

FACT_RULE = ("If facts conflict, use the fact with the largest serial number; "
             "larger serial numbers are newer.")

Settings = lj.Settings
Cache = lj.Cache

_TAG_RX = re.compile(r"<(output|answer)>(.*?)(?:</\1>|$)", re.I | re.S)
_IS_RX = re.compile(r"<IS>.*?</IS>", re.I | re.S)
_TAG_ONLY = re.compile(r"\s*</?(?:output|answer|IS)>\s*", re.I)
_LEADING_TAG = re.compile(r"^\s*<(?:output|answer)>\s*", re.I)
_TRAILING_TAG = re.compile(r"\s*</(?:output|answer)>\s*$", re.I)
_C_RX = re.compile(r"C(\d{4})")
_UO_RX = re.compile(r'"uses_outdated_fact"\s*:\s*(true|false)')


def load_prompts(version: str = "v1", directory: Path = PROMPT_DIR) -> lj.PromptSet:
    return lj.PromptSet.load(directory, *PROMPT_FILES[version])


# --------------------------------------------------------------------------- run discovery

def discover_runs(root: Path, strategies: Optional[Iterable[str]] = None) -> tuple[list[lj.RunDir], list[dict]]:
    """Accepts a run root, its raw/memoryagentbench directory, or one session folder.

    Returns (EVALUATED runs, excluded). Mirrors ``adamem_judge.discover_runs`` but uses the
    MAB raw-directory name.
    """
    root = Path(root)
    wanted = set(strategies) if strategies else None
    if (root / "raw" / "memoryagentbench").is_dir():
        base, kind = root / "raw" / "memoryagentbench", "root"
    elif any(root.glob("*/*/seed*")):
        base, kind = root, "raw"
    elif any(root.glob("*/seed*")):
        base, kind = root.parent, "session"
    else:
        return [], []

    frozen = lj._find_frozen(root, kind)
    sessions = [root] if kind == "session" else sorted(p for p in base.iterdir() if p.is_dir())
    runs, excluded = [], []
    for sdir in sessions:
        if frozen is not None and sdir.name not in frozen:
            continue
        for strat_dir in sorted(p for p in sdir.iterdir() if p.is_dir()):
            if wanted and strat_dir.name not in wanted:
                continue
            for seed_dir in sorted(strat_dir.glob("seed*")):
                status = (lj._read_json(seed_dir / "status.json", {}) or {}).get("status")
                if status == "EVALUATED":
                    runs.append(lj.RunDir(sdir.name, strat_dir.name, seed_dir.name.replace("seed", ""), seed_dir))
                else:
                    excluded.append({"session": sdir.name, "strategy": strat_dir.name, "status": status})
    if frozen is not None and wanted:
        have = {(r.session, r.strategy) for r in runs} | {(e["session"], e["strategy"]) for e in excluded}
        for sid in frozen:
            for s in wanted:
                if (sid, s) not in have:
                    excluded.append({"session": sid, "strategy": s, "status": "missing"})
    return runs, excluded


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
    for value in ((details or {}).get("extracted_answer"),
                  (turn.get("strategy_specific") or {}).get("parsed_output")):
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


def _context_in_chunk_order(strategy: str, data: lj.RunData, turn_id: str) -> list[dict]:
    """The judge context, presented in original chunk order rather than retrieval rank.

    Each returned dict carries ``chunk_index`` so the prompt builder can order excerpts by
    serial position even when the two strategies rank them differently.
    """
    items = lj.get_context(strategy, data, turn_id)
    rec = data.retrieval(turn_id)
    by_id = {str(it.get("memory_id")): it for it in rec.get("retrieved_items", [])}
    out = []
    for item in items:
        raw = by_id.get(str(item.get("id")), {})
        indices = []
        for source in raw.get("source_turn_ids") or []:
            match = re.fullmatch(r"C(\d{4})", str(source))
            if match:
                indices.append(int(match.group(1)))
        if not indices:
            match = _C_RX.search(str(item.get("id", "")))
            if match:
                indices.append(int(match.group(1)))
        if not indices and item.get("id") == "is_state":
            indices.append(0)
        chunk = min(indices) if indices else 10 ** 9
        out.append({**item, "chunk_index": chunk})
    out.sort(key=lambda x: (x["chunk_index"], int(x.get("rank", 0)), str(x.get("id"))))
    return out


def _gold_fields(turn: dict, metadata: dict, details: dict) -> tuple[str, list[str]]:
    aliases = _string_values(metadata.get("answers")) or _string_values(turn.get("expected_answer"))
    if not aliases:
        aliases = _string_values((details or {}).get("gold_used"))
    aliases = [str(a) for a in aliases if a is not None and str(a).strip()]
    aliases = list(dict.fromkeys(aliases))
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


def collect_items(roots, strategies: Optional[Iterable[str]] = None, diagnose=None) -> list[dict]:
    return collect_items_report(roots, strategies, diagnose)[0]


def collect_items_report(roots, strategies: Optional[Iterable[str]] = None, diagnose=None) -> tuple[list[dict], list[dict]]:
    """Collect one item per MAB query turn from EVALUATED runs.

    ``diagnose`` is an optional factory ``factory(run, conversation) -> diagnose_turn`` where
    ``diagnose_turn(turn_id, retrieved_items, answer) -> dict`` attaches deterministic fields
    such as ``outdated_candidates``. Phase 1 tests use ``diagnose=None``; Phase 2 supplies the
    diagnostics module. If the returned dict lacks ``outdated_candidates`` it defaults to [].
    """
    roots = [roots] if isinstance(roots, (str, Path)) else list(roots)
    items, excluded = [], []
    for root in roots:
        runs, exc = discover_runs(Path(root), strategies)
        excluded += exc
        for run in runs:
            d = run.path
            config = lj._read_json(d / "config.json", {}) or {}
            session_meta = config.get("session_metadata") or {}
            conversation = lj._read_json(d / "conversation.json", []) or []
            conv = {c["turn_id"]: c for c in conversation}
            data = lj.RunData(run)
            diag = diagnose(run, conversation) if diagnose else None
            for evaluation in (lj._read_json(d / "evaluation.json", {"turn_evals": []}) or {})["turn_evals"]:
                if evaluation.get("metric") != "mab_match":
                    continue
                turn_id = evaluation["turn_id"]
                details = evaluation.get("details") or {}
                turn = conv.get(turn_id, {})
                metadata = lj._as_dict(turn.get("turn_metadata"))
                strategy_specific = turn.get("strategy_specific") or {}
                gold, aliases = _gold_fields(turn, metadata, details)
                answer = _extracted(details, turn)
                abstained = details.get("abstained")
                if not isinstance(abstained, bool):
                    abstained = is_abstention(answer)
                skip = "no_answer" if not answer else "abstain" if abstained else None
                context = _context_in_chunk_order(run.strategy, data, turn_id)
                item = {
                    "item_id": f"mab|{run.session}|{run.strategy}|{run.seed}|{turn_id}",
                    "session_id": run.session, "strategy": run.strategy, "seed": run.seed,
                    "turn_id": turn_id,
                    "conv_id": session_meta.get("conv_id"),
                    "context_group_id": metadata.get("context_group_id") or session_meta.get("conv_id"),
                    "question": turn.get("observation", ""),
                    "gold": gold, "gold_aliases": aliases,
                    "extracted_answer": answer,
                    "subset": metadata.get("subset") or session_meta.get("subset"),
                    "context_len": metadata.get("context_len") or session_meta.get("context_len"),
                    "qa_pair_id": metadata.get("qa_pair_id"),
                    "source": metadata.get("source") or session_meta.get("source"),
                    "source_row_index": metadata.get("source_row_index") or session_meta.get("source_row_index"),
                    "format_ok": strategy_specific.get("format_ok"),
                    "closed_tag": strategy_specific.get("closed_tag"),
                    "prompt_tokens": strategy_specific.get("prompt_tokens"),
                    "completion_tokens": strategy_specific.get("completion_tokens"),
                    "substring_exact_match": details.get("substring_exact_match"),
                    "exact_match": details.get("exact_match"),
                    "success": details.get("success", details.get("substring_exact_match")),
                    "matched_alias": details.get("matched_alias"),
                    "abstained": abstained,
                    "answer_tokens": details.get("answer_tokens"),
                    "scoring_version": details.get("scoring_version"),
                    "outdated_candidates": [],
                    "context": context,
                    "skip_reason": skip,
                }
                retrieved = data.retrieval(turn_id).get("retrieved_items", [])
                if diag:
                    item.update(diag(turn_id, retrieved, answer) or {})
                item.setdefault("outdated_candidates", [])
                items.append(item)
    return items, excluded


# --------------------------------------------------------------------------- prompts

def _render_answer_case(subset: Any, question: Any, gold: Any, aliases: Any,
                        outdated: Any, answer: Any) -> str:
    alias_list = [str(a) for a in (aliases or [gold]) if a is not None]
    if isinstance(outdated, dict):
        outdated = list(outdated.values())
    old = "; ".join(str(x) for x in (outdated or []) if x) or "none"
    return (f"Subset: {_subset_label(subset)}\nQuestion: {question}\nGold: {gold}\n"
            f"Acceptable answers: {json.dumps(alias_list, ensure_ascii=False)}\n"
            f"Outdated values: {old}\nCandidate answer: {answer}")


def build_answer_prompt(item: dict, prompts: lj.PromptSet) -> str:
    parts = [prompts.answer_text.strip(), "\n## Examples"]
    for example in prompts.fewshot["answer"]:
        parts.append(_render_answer_case(example["subset"], example["question"], example["gold"],
                                         example["gold_aliases"], example.get("outdated"), example["answer"])
                     + "\nJSON: " + json.dumps(example["output"], ensure_ascii=False))
    parts.append("\n## Case to grade")
    parts.append(_render_answer_case(item.get("subset"), item["question"], item["gold"],
                                     item["gold_aliases"], item.get("outdated_candidates"),
                                     item["extracted_answer"]) + "\nJSON:")
    return "\n\n".join(parts)


def _render_ctx_case(subset: Any, question: Any, gold: Any, aliases: Any,
                     excerpts: list[tuple[str, str]]) -> str:
    alias_list = [str(a) for a in (aliases or [gold]) if a is not None]
    rendered = "\n".join(f"[{alias}] {text}" for alias, text in excerpts) or "(no excerpts)"
    return (f"Subset: {_subset_label(subset)}\nQuestion: {question}\nGold: {gold}\n"
            f"Acceptable answers: {json.dumps(alias_list, ensure_ascii=False)}\n"
            f"Conflict rule: {FACT_RULE}\nExcerpts:\n{rendered}")


def _select_context_with_order(context: list[dict], budget: int,
                               count: Callable[[str], int] = lj.approx_tokens
                               ) -> tuple[list[dict], bool, bool, int]:
    """Select by rank (drop lowest-ranked first), then present in original chunk order.

    Returns (used_in_chunk_order, truncated, over_budget, used_tokens). Rank 1 is always kept.
    ``truncated`` means at least one excerpt was dropped; ``over_budget`` means the kept
    excerpts alone exceed the budget (only possible when rank 1 is too large).
    """
    ordered = sorted(context, key=lambda i: (int(i.get("rank", 0)), i.get("chunk_index", 10 ** 9)))
    used, total = [], 0
    for item in ordered:
        size = count(item["text"])
        if used and total + size > budget:
            break
        used.append(item)
        total += size
    truncated = len(used) < len(ordered)
    over_budget = total > budget
    used.sort(key=lambda i: (i.get("chunk_index", 10 ** 9), int(i.get("rank", 0)), str(i.get("id"))))
    return used, truncated, over_budget, total


def build_context_prompt(item: dict, prompts: lj.PromptSet, budget: int,
                         count: Callable[[str], int] = lj.approx_tokens) -> tuple[str, dict]:
    used, truncated, over_budget, total = _select_context_with_order(item["context"], budget, count)
    alias_map = {f"E{n}": entry["id"] for n, entry in enumerate(used, 1)}
    excerpts = [(f"E{n}", entry["text"]) for n, entry in enumerate(used, 1)]
    parts = [prompts.context_text.strip(), "\n## Examples"]
    for example in prompts.fewshot["context"]:
        parts.append(_render_ctx_case(example["subset"], example["question"], example["gold"],
                                      example["gold_aliases"],
                                      [(c["id"], c["text"]) for c in example["context"]])
                     + "\nJSON: " + json.dumps(example["output"], ensure_ascii=False))
    parts.append("\n## Case to rate")
    parts.append(_render_ctx_case(item.get("subset"), item["question"], item["gold"], item["gold_aliases"],
                                  excerpts) + "\nJSON:")
    return "\n\n".join(parts), {"aliases": alias_map, "excerpts": excerpts, "truncated": truncated,
                                "over_budget": over_budget, "n_used": len(used),
                                "n_items": len(item["context"]), "used_tokens": total,
                                "used_items": used}


# --------------------------------------------------------------------------- parsing

def extract_uses_outdated(raw: str) -> Optional[bool]:
    """Reads the call-1 flag from the raw output; the shared parser only knows LoCoMo fields."""
    blob = lj._first_object(raw or "")
    if blob:
        try:
            value = json.loads(blob).get("uses_outdated_fact")
            if isinstance(value, bool):
                return value
            if isinstance(value, str) and value.strip().lower() in {"true", "false"}:
                return value.strip().lower() == "true"
        except (json.JSONDecodeError, AttributeError):
            pass
    match = _UO_RX.search(raw or "")
    return {"true": True, "false": False}[match.group(1)] if match else None


def parse_judge_output(raw: str, call: str) -> dict[str, Any]:
    out = lj.parse_judge_output(raw, call)
    if call == "answer":
        out.pop("fully_resolved", None)
        out["uses_outdated_fact"] = extract_uses_outdated(raw) if out["parse_status"] != "failed" else None
    return out


# --------------------------------------------------------------------------- mock judge

def _outdated_list(value: Any) -> list[str]:
    if isinstance(value, dict):
        value = list(value.values())
    return [str(x) for x in (value or []) if x]


class MabMockJudge(lj.MockJudge):
    """Deterministic stand-in for plumbing tests (no model)."""

    def __init__(self):
        self.prompts: list[str] = []

    @staticmethod
    def _alias_score(gold: str, text: str) -> int:
        normalized_gold = normalize_mab_answer(gold)
        normalized_text = normalize_mab_answer(text)
        if normalized_gold and normalized_gold in normalized_text:
            return 5
        gold_tokens = set(normalized_gold.split())
        return 2 if gold_tokens & set(normalized_text.split()) else 0

    @classmethod
    def _score(cls, aliases: Iterable[str], text: str) -> int:
        return max((cls._alias_score(alias, text) for alias in aliases), default=0)

    @staticmethod
    def _outdated(outdated: Any) -> list[str]:
        return _outdated_list(outdated)

    def generate(self, requests: list[lj.JudgeRequest]) -> list[str]:
        outputs = []
        for request in requests:
            self.prompts.append(request.prompt)
            payload = request.payload
            if request.call == "answer":
                score = self._score(payload["gold_aliases"], payload["answer"])
                normalized_answer = normalize_mab_answer(payload["answer"])
                used_old = any(normalize_mab_answer(value) in normalized_answer
                               for value in self._outdated(payload.get("outdated")))
                outputs.append(json.dumps({"score": score,
                                           "uses_outdated_fact": bool(used_old and score < 4),
                                           "reason": "mock"}))
            else:
                excerpts = payload["excerpts"]
                supporting = [alias for alias, text in excerpts
                              if self._score(payload["gold_aliases"], text) == 5]
                outdated = self._outdated(payload.get("outdated"))
                if supporting:
                    score = 5
                elif any(normalize_mab_answer(value) in normalize_mab_answer(text)
                         for value in outdated for _, text in excerpts):
                    score = 1
                elif any(self._score(payload["gold_aliases"], text) == 2 for _, text in excerpts):
                    score = 2
                else:
                    score = 0
                outputs.append(json.dumps({"score": score, "supporting_ids": supporting,
                                           "reason": "mock"}))
        return outputs


def _token_counter(judge: lj.Judge) -> Callable[[str], int]:
    tokenizer = getattr(judge, "tok", None)
    if tokenizer is not None:
        def count(text: str) -> int:
            try:
                return int(len(tokenizer.encode(text, add_special_tokens=False)))
            except Exception:
                return lj.approx_tokens(text)
        return count
    return lj.approx_tokens


def _prompt_tokens(judge: lj.Judge, text: str) -> int:
    return _token_counter(judge)(text)


# --------------------------------------------------------------------------- judging

def judge_items(items: list[dict], judge: lj.Judge, prompts: lj.PromptSet, settings: lj.Settings,
                cache: Optional[lj.Cache] = None, batch_size: Optional[int] = None,
                progress: Optional[Callable[[int, int], None]] = None,
                calls: tuple[str, ...] = CALLS,
                budget: Optional[int] = None) -> list[dict]:
    cache = cache or lj.Cache()
    batch_size = batch_size or settings.limits["default_batch_size"]
    budget = budget if budget is not None else settings.limits["ctx_token_budget"]
    count = _token_counter(judge)
    plan: list[dict] = []
    requests: list[tuple[str, lj.JudgeRequest]] = []

    for item in items:
        entry: dict[str, Any] = {"item": item}
        outdated = _outdated_list(item.get("outdated_candidates"))
        if "answer" in calls and not item["skip_reason"]:
            prompt = build_answer_prompt(item, prompts)
            payload = {"gold": item["gold"], "gold_aliases": item["gold_aliases"],
                       "answer": item["extracted_answer"], "outdated": outdated,
                       "subset": item.get("subset")}
            fields = {"question": item["question"], "gold": item["gold"],
                      "gold_aliases": item["gold_aliases"], "answer": item["extracted_answer"],
                      "subset": item.get("subset"), "outdated": sorted(outdated),
                      "cutoffs": settings.sha256}
            entry["a_key"] = lj.cache_key(judge, prompts, "answer", fields)
            entry["answer_prompt_tokens"] = _prompt_tokens(judge, prompt)
            requests.append((entry["a_key"], lj.JudgeRequest(
                "answer", prompt, payload, settings.limits["answer_max_new_tokens"])))
        if "ctx" in calls and item["skip_reason"] != "no_answer":
            prompt, meta = build_context_prompt(item, prompts, budget, count)
            fields = {"question": item["question"], "gold": item["gold"],
                      "gold_aliases": item["gold_aliases"], "subset": item.get("subset"),
                      "budget": budget,
                      "items": [(i["id"], i["text"]) for i in meta["used_items"]],
                      "cutoffs": settings.sha256}
            entry["c_key"], entry["c_meta"] = lj.cache_key(judge, prompts, "ctx", fields), meta
            entry["ctx_prompt_tokens"] = _prompt_tokens(judge, prompt)
            requests.append((entry["c_key"], lj.JudgeRequest(
                "ctx", prompt,
                {"gold": item["gold"], "gold_aliases": item["gold_aliases"],
                 "excerpts": meta["excerpts"], "outdated": outdated,
                 "subset": item.get("subset")},
                settings.limits["context_max_new_tokens"])))
        plan.append(entry)

    results_by_key = lj._run_requests(judge, requests, cache, prompts, batch_size, progress)

    out = []
    for entry in plan:
        item = entry["item"]
        record = {key: value for key, value in item.items() if key != "context"}
        record["n_ctx_items"] = len(item["context"])
        status, raw, latency, cache_hit = {}, {}, {}, {}

        if "a_key" in entry:
            result = results_by_key[entry["a_key"]]
            parsed = (parse_judge_output(result["raw"], "answer")
                      if result["parsed"]["parse_status"] != "failed" else result["parsed"])
            status["answer"] = result["parsed"]["parse_status"]
            raw["answer"], latency["answer"], cache_hit["answer"] = (result["raw"], result["latency_s"],
                                                                    result["cache_hit"])
            score = parsed["score"]
            record.update(answer_score=score, uses_outdated_fact=parsed.get("uses_outdated_fact"),
                          answer_reason=parsed.get("reason"),
                          answer_prompt_tokens=entry.get("answer_prompt_tokens"))
        else:
            skipped = bool(item["skip_reason"])
            status["answer"] = "skipped" if skipped else "not_run"
            raw["answer"], latency["answer"], cache_hit["answer"] = None, 0.0, False
            score = 0 if skipped else None
            record.update(answer_score=score, uses_outdated_fact=False if skipped else None,
                          answer_reason=None, answer_prompt_tokens=0)

        record["answer_class"] = lj.answer_class(score, settings)
        record["ctx_skip_reason"] = None

        if "c_key" in entry:
            result = results_by_key[entry["c_key"]]
            parsed, meta = result["parsed"], entry["c_meta"]
            status["ctx"] = parsed["parse_status"]
            raw["ctx"], latency["ctx"], cache_hit["ctx"] = result["raw"], result["latency_s"], result["cache_hit"]
            alias_map = meta["aliases"]
            record.update(
                ctx_score=parsed["score"], ctx_class=lj.ctx_class(parsed["score"], settings),
                ctx_supporting_ids=[alias_map[a] for a in parsed.get("supporting_ids", []) if a in alias_map],
                ctx_reason=parsed.get("reason"), ctx_quote=parsed.get("quote"),
                ctx_truncated=("items_dropped" if meta["truncated"]
                               else "over_budget" if meta["over_budget"] else None),
                n_ctx_items_used=meta["n_used"], ctx_excerpt_map=alias_map,
                ctx_excerpts=[list(x) for x in meta["excerpts"]],
                ctx_prompt_tokens=entry.get("ctx_prompt_tokens"))
        else:
            no_answer = item["skip_reason"] == "no_answer"
            status["ctx"] = "skipped" if no_answer else "not_run"
            raw["ctx"], latency["ctx"], cache_hit["ctx"] = None, 0.0, False
            record.update(ctx_score=None, ctx_class=None, ctx_supporting_ids=[], ctx_reason=None,
                          ctx_quote=None, ctx_truncated=None, n_ctx_items_used=None,
                          ctx_excerpt_map={}, ctx_excerpts=[],
                          ctx_skip_reason="no_answer" if no_answer else None,
                          ctx_prompt_tokens=0)

        record.update(parse_status=status, raw_output=raw, latency_s=latency, cache_hit=cache_hit)
        out.append(record)
    return out
