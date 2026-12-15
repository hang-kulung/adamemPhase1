"""AdaMem judge: answer correctness (0-5, plus uses_outdated_fact) and context support (0-5).

Items, prompts and records as in the Selene bundle (evaluator/adamem_judge.py there). Abstentions
are judged, not skipped: for irrelevant_memory_rejection tasks they are the correct answer, and
those tasks get no context call. Default prompt set v4 (answer v1, context v2, few-shot v4), the
set used for the Selene run.
"""
from __future__ import annotations

import json
import re
import unicodedata
from pathlib import Path
from typing import Any, Callable, Iterable, Optional

from evaluator.locomo_metrics import is_abstention, normalize_answer
from llm_judge import core
from llm_judge.locomo import MockJudge as _LocomoMock

NAME, RAW_DIR, METRIC = "adamem", "adamem", "adamem_hybrid"
DEFAULT_CUTOFFS = core.CONFIG_DIR / "adamem_judge_haiku_v1.yaml"
DEFAULT_PROMPTS = "v4"
CALLS = core.CALLS
REJECTION_CATEGORIES = frozenset({"irrelevant_memory_rejection"})
PROMPT_FILES = {"v1": ("adamem_answer_v1.md", "adamem_context_v1.md", "adamem_fewshot_v1.json"),
                "v2": ("adamem_answer_v2.md", "adamem_context_v2.md", "adamem_fewshot_v2.json"),
                "v3": ("adamem_answer_v3.md", "adamem_context_v3.md", "adamem_fewshot_v3.json"),
                "v4": ("adamem_answer_v1.md", "adamem_context_v2.md", "adamem_fewshot_v4.json")}
ANSWER_FIELDS = ("question", "gold", "gold_short", "expected_reasoning", "extracted_answer", "memory_category",
                 "difficulty", "obsolete_facts")


def load_prompts(version: str = DEFAULT_PROMPTS) -> core.PromptSet:
    return core.PromptSet.load(*PROMPT_FILES[version])


def parse(raw: str, call: str) -> dict[str, Any]:
    out = core.parse_judge_output(raw, call)
    if call == "answer":
        out.pop("fully_resolved", None)
        out["uses_outdated_fact"] = core.extract_bool_field(raw, "uses_outdated_fact") if out["parse_status"] != "failed" else None
    return out


# --------------------------------------------------------------------------- items

_TAG_RX = re.compile(r"<(output|answer)>(.*?)</\1>", re.I | re.S)


def _tag_answer(response: str) -> str:
    m = _TAG_RX.search(response or "")
    return m.group(2).strip() if m else re.sub(r"<IS>.*?</IS>", "", response or "", flags=re.I | re.S).strip()


def _extracted(details: dict, turn: dict) -> str:
    ans = (details or {}).get("extracted_answer")
    if ans is None:
        ans = (turn.get("strategy_specific") or {}).get("parsed_output")
    if ans is None:
        ans = _tag_answer(turn.get("response") or "")
    return str(ans).strip()


def collect_items_report(roots, strategies: Optional[Iterable[str]] = None) -> tuple[list[dict], list[dict]]:
    roots = [roots] if isinstance(roots, (str, Path)) else list(roots)
    items, excluded = [], []
    for root in roots:
        runs, exc = core.discover_runs(Path(root), RAW_DIR, strategies)
        excluded += exc
        for run in runs:
            d = run.path
            sm = (core.read_json(d / "config.json", {}) or {}).get("session_metadata") or {}
            conv = {c["turn_id"]: c for c in core.read_json(d / "conversation.json", []) or []}
            data = core.RunData(run)
            for e in (core.read_json(d / "evaluation.json", {"turn_evals": []}) or {})["turn_evals"]:
                if e.get("metric") != METRIC:
                    continue
                tid, details = e["turn_id"], e.get("details") or {}
                c = conv.get(tid, {})
                md = core.as_dict(c.get("turn_metadata"))
                answer = _extracted(details, c)
                short = md.get("expected_answer_short")
                items.append({
                    "item_id": f"adamem|{run.session}|{run.strategy}|{run.seed}|{tid}",
                    "session_id": run.session, "strategy": run.strategy, "seed": run.seed, "turn_id": tid,
                    "source_session_id": md.get("source_session_id") or sm.get("source_session_id"),
                    "question": c.get("observation", ""), "gold": str(c.get("expected_answer") or ""),
                    "gold_short": [str(x) for x in short] if isinstance(short, list) else [],
                    "expected_reasoning": md.get("expected_reasoning"),
                    "extracted_answer": answer,
                    "memory_category": md.get("memory_category") or sm.get("memory_category"),
                    "difficulty": md.get("difficulty") or sm.get("difficulty"),
                    "domain": sm.get("domain"), "scenario_template": sm.get("scenario_template"),
                    "required_memory_ids": list(md.get("required_memory_ids") or sm.get("required_memory_ids") or []),
                    "distractor_memory_ids": list(md.get("distractor_memory_ids") or sm.get("distractor_memory_ids") or []),
                    "evidence_turn_ids": core.as_list(c.get("evidence_turn_ids") or md.get("evidence_turn_ids")),
                    "obsolete_facts": [n["content"] for n in sm.get("memory_nodes", [])
                                       if n.get("status_at_evaluation") == "obsolete"],
                    "deterministic_correct": details.get("deterministic_correct"),
                    "context": core.get_context(run.strategy, data, tid),
                    "skip_reason": None if answer else "no_answer"})
    return items, excluded


# --------------------------------------------------------------------------- prompts

def _render_answer_case(category, difficulty, question, gold, gold_short, reasoning, outdated, answer) -> str:
    short = json.dumps(gold_short, ensure_ascii=False) if gold_short else "none"
    old = "; ".join(outdated) if outdated else "none"
    return (f"Category: {category}\nDifficulty: {difficulty}\nQuestion: {question}\nGold: {gold}\n"
            f"Acceptable short answers: {short}\nExpected reasoning: {reasoning or 'none'}\n"
            f"Outdated facts: {old}\nCandidate answer: {answer}")


def build_answer_prompt(item: dict, prompts: core.PromptSet) -> str:
    parts = [prompts.answer_text.strip(), "\n## Examples"]
    for ex in prompts.fewshot["answer"]:
        parts.append(_render_answer_case(ex["category"], ex["difficulty"], ex["question"], ex["gold"], ex["gold_short"],
                                         ex["expected_reasoning"], ex["outdated"], ex["answer"])
                     + "\nJSON: " + json.dumps(ex["output"], ensure_ascii=False))
    parts.append("\n## Case to grade")
    parts.append(_render_answer_case(item["memory_category"], item["difficulty"], item["question"], item["gold"],
                                     item["gold_short"], item["expected_reasoning"], item["obsolete_facts"],
                                     item["extracted_answer"]) + "\nJSON:")
    return "\n\n".join(parts)


def _render_ctx_case(category, question, gold, gold_short, excerpts: list[tuple[str, str]]) -> str:
    ex = "\n".join(f"[{a}] {t}" for a, t in excerpts) or "(no excerpts)"
    short = json.dumps(gold_short, ensure_ascii=False) if gold_short else "none"
    return (f"Category: {category}\nQuestion: {question}\nGold: {gold}\nAcceptable short answers: {short}\n"
            f"Excerpts:\n{ex}")


def build_context_prompt(item: dict, prompts: core.PromptSet, budget: int,
                         count: Callable[[str], int] = core.approx_tokens) -> tuple[str, dict]:
    used, truncated = core.select_context(item["context"], budget, count)
    aliases = {f"E{n}": i["id"] for n, i in enumerate(used, 1)}
    excerpts = [(f"E{n}", i["text"]) for n, i in enumerate(used, 1)]
    parts = [prompts.context_text.strip(), "\n## Examples"]
    for ex in prompts.fewshot["context"]:
        parts.append(_render_ctx_case(ex["category"], ex["question"], ex["gold"], ex["gold_short"],
                                      [(c["id"], c["text"]) for c in ex["context"]])
                     + "\nJSON: " + json.dumps(ex["output"], ensure_ascii=False))
    parts.append("\n## Case to rate")
    parts.append(_render_ctx_case(item["memory_category"], item["question"], item["gold"], item["gold_short"],
                                  excerpts) + "\nJSON:")
    return "\n\n".join(parts), {"aliases": aliases, "excerpts": excerpts, "truncated": truncated, "n_used": len(used)}


# --------------------------------------------------------------------------- offline quote check

QUOTE_RECALL_OK = 0.8
_QTOKEN_RX = re.compile(r"[a-z0-9$%]+")


def _qtokens(text: str) -> list[str]:
    return _QTOKEN_RX.findall(unicodedata.normalize("NFKC", text or "").lower())


def quote_support(quote: Optional[str], excerpts: list) -> Optional[dict[str, Any]]:
    """Does the judge's context quote come from the excerpts it was shown? None when there is no quote."""
    qt = _qtokens(quote or "")
    if not qt:
        return None
    best, exact = 0.0, False
    for _, text in excerpts:
        et = _qtokens(text)
        best = max(best, sum(t in set(et) for t in qt) / len(qt))
        exact = exact or any(et[i:i + len(qt)] == qt for i in range(len(et) - len(qt) + 1))
    return {"exact": exact, "recall": round(best, 3), "ok": exact or best >= QUOTE_RECALL_OK}


# --------------------------------------------------------------------------- mock

class MockJudge(_LocomoMock):
    """Deterministic stand-in: rejection tasks score 5 only for an abstention, others as the LoCoMo mock."""

    def generate(self, requests: list[core.JudgeRequest]) -> list[str]:
        outs = []
        for r in requests:
            p = r.payload
            if r.call == "answer":
                score = (5 if is_abstention(p["answer"]) else 0) if p["rejection"] else self._score(p["gold"], p["answer"])
                norm = normalize_answer(p["answer"])
                outdated = any(normalize_answer(o.split("=")[-1]) in norm for o in p["outdated"] if o) and score < 4
                outs.append(json.dumps({"score": score, "uses_outdated_fact": bool(outdated), "reason": "mock"}))
            else:
                ids = [a for a, t in p["excerpts"] if self._score(p["gold"], t) > 0]
                score = self._score(p["gold"], " ".join(t for _, t in p["excerpts"]))
                outs.append(json.dumps({"quote": "", "supporting_ids": ids, "score": score}))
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
    for it in items:
        entry: dict[str, Any] = {"item": it}
        rejection = it["memory_category"] in REJECTION_CATEGORIES
        if "answer" in calls and not it["skip_reason"]:
            payload = {"gold": it["gold"], "answer": it["extracted_answer"], "outdated": it["obsolete_facts"],
                       "rejection": rejection}
            entry["a_key"] = core.cache_key(judge, prompts, "answer", {k: it[k] for k in ANSWER_FIELDS})
            reqs.append((entry["a_key"], core.JudgeRequest("answer", build_answer_prompt(it, prompts), payload,
                                                           max_tokens)))
        if "ctx" in calls and not rejection:
            prompt, meta = build_context_prompt(it, prompts, budget)
            fields = {"question": it["question"], "gold": it["gold"], "gold_short": it["gold_short"],
                      "memory_category": it["memory_category"], "budget": budget,
                      "items": [(i["id"], i["text"]) for i in core.select_context(it["context"], budget)[0]]}
            entry["c_key"], entry["c_meta"] = core.cache_key(judge, prompts, "ctx", fields), meta
            reqs.append((entry["c_key"], core.JudgeRequest("ctx", prompt, {"gold": it["gold"], "excerpts": meta["excerpts"]},
                                                           max_tokens)))
        plan.append(entry)
    res = core.run_requests(judge, reqs, cache, batch_size, progress, parse)

    out = []
    for e in plan:
        it = e["item"]
        rec = {k: v for k, v in it.items() if k != "context"}
        rec["n_ctx_items"] = len(it["context"])
        status, raw, lat, hit, backend = {}, {}, {}, {}, {}
        if "a_key" in e:
            r = res[e["a_key"]]
            p = r["parsed"]
            status["answer"], raw["answer"], lat["answer"], hit["answer"] = p["parse_status"], r["raw"], r["latency_s"], r["cache_hit"]
            backend["answer"] = r.get("backend")
            score = p["score"]
            rec.update(answer_score=score, uses_outdated_fact=p.get("uses_outdated_fact"), answer_reason=p.get("reason"))
        else:
            skipped = bool(it["skip_reason"])
            status["answer"], raw["answer"], lat["answer"], hit["answer"] = ("skipped" if skipped else "not_run"), None, 0.0, False
            score = 0 if skipped else None
            rec.update(answer_score=score, uses_outdated_fact=None, answer_reason=None)
        rec["answer_class"] = core.answer_class(score, settings)
        rec["ctx_skip_reason"] = None
        if "c_key" in e:
            r = res[e["c_key"]]
            p, meta = r["parsed"], e["c_meta"]
            status["ctx"], raw["ctx"], lat["ctx"], hit["ctx"] = p["parse_status"], r["raw"], r["latency_s"], r["cache_hit"]
            backend["ctx"] = r.get("backend")
            alias_map = meta["aliases"]
            rec.update(ctx_score=p["score"], ctx_class=core.ctx_class(p["score"], settings),
                       ctx_supporting_ids=[alias_map[a] for a in p.get("supporting_ids", []) if a in alias_map],
                       ctx_reason=p.get("reason"), ctx_quote=p.get("quote"), ctx_truncated=meta["truncated"],
                       n_ctx_items_used=meta["n_used"], ctx_excerpt_map=alias_map,
                       ctx_excerpts=[list(x) for x in meta["excerpts"]],
                       ctx_quote_check=quote_support(p.get("quote"), meta["excerpts"]))
        else:
            rejection = it["memory_category"] in REJECTION_CATEGORIES
            status["ctx"], raw["ctx"], lat["ctx"], hit["ctx"] = ("skipped" if rejection else "not_run"), None, 0.0, False
            rec.update(ctx_score=None, ctx_class=None, ctx_supporting_ids=[], ctx_reason=None, ctx_quote=None,
                       ctx_truncated=None, n_ctx_items_used=None, ctx_excerpt_map={}, ctx_excerpts=[],
                       ctx_quote_check=None, ctx_skip_reason="rejection_category" if rejection else None)
        rec.update(parse_status=status, raw_output=raw, latency_s=lat, cache_hit=hit, judge_backend=backend)
        out.append(rec)
    return out
