"""LoCoMo judge: answer correctness (0-5) and context support (0-5) per scored question.

Items, prompts and records as in the Selene bundle (evaluator/locomo_judge.py there).
Abstentions and empty answers skip the answer call and score 0.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable, Iterable, Optional

from evaluator.locomo_metrics import CATEGORY_NAMES, extract_answer, is_abstention, normalize_answer
from llm_judge import core

NAME, RAW_DIR, METRIC = "locomo", "locomo", "locomo_f1"
DEFAULT_CUTOFFS = core.CONFIG_DIR / "locomo_judge_haiku_v1.yaml"
DEFAULT_PROMPTS = "v3"
PROMPT_FILES = {"v1": ("locomo_answer_v1.md", "locomo_context_v1.md", "locomo_fewshot_v1.json"),
                "v2": ("locomo_answer_v2.md", "locomo_context_v2.md", "locomo_fewshot_v2.json"),
                "v3": ("locomo_answer_v2.md", "locomo_context_v3.md", "locomo_fewshot_v3.json")}
CALLS = core.CALLS
parse = core.parse_judge_output


def load_prompts(version: str = DEFAULT_PROMPTS) -> core.PromptSet:
    return core.PromptSet.load(*PROMPT_FILES[version])


# --------------------------------------------------------------------------- items

def _session_date(cfg: dict) -> str:
    meta = cfg.get("session_metadata") or {}
    dates = meta.get("session_dates") or {}
    for s in meta.get("window_sessions") or []:
        if str(s) in dates:
            return dates[str(s)]
    return next(iter(dates.values()), "")


def _extracted(ev_details: dict, conv_turn: dict) -> str:
    ans = (ev_details or {}).get("extracted_answer")
    if ans is None:
        ans = (conv_turn.get("strategy_specific") or {}).get("parsed_output")
    if ans is None:
        ans = extract_answer(conv_turn.get("response") or "")
    return str(ans).strip()


def collect_items_report(roots, strategies: Optional[Iterable[str]] = None) -> tuple[list[dict], list[dict]]:
    roots = [roots] if isinstance(roots, (str, Path)) else list(roots)
    items, excluded = [], []
    for root in roots:
        runs, exc = core.discover_runs(Path(root), RAW_DIR, strategies)
        excluded += exc
        for run in runs:
            d = run.path
            cfg = core.read_json(d / "config.json", {}) or {}
            conv = {c["turn_id"]: c for c in core.read_json(d / "conversation.json", []) or []}
            data = core.RunData(run)
            for e in (core.read_json(d / "evaluation.json", {"turn_evals": []}) or {})["turn_evals"]:
                if e.get("metric") != METRIC:
                    continue
                tid, details = e["turn_id"], e.get("details") or {}
                c = conv.get(tid, {})
                answer = _extracted(details, c)
                gold = c.get("expected_answer")
                gold = details.get("gold_used", "") if gold is None else gold
                meta = core.as_dict(c.get("turn_metadata"))
                cat = details.get("category_id", meta.get("category_id"))
                skip = ("no_answer" if not answer else
                        "abstain" if details.get("abstained", is_abstention(answer)) else None)
                items.append({
                    "item_id": f"locomo|{run.session}|{run.strategy}|{run.seed}|{tid}",
                    "session_id": run.session, "strategy": run.strategy, "seed": run.seed, "turn_id": tid,
                    "conv_id": (cfg.get("session_metadata") or {}).get("conv_id"),
                    "question": c.get("observation", ""), "gold": "" if gold is None else str(gold),
                    "extracted_answer": answer, "category_id": int(cat) if cat is not None else None,
                    "session_date": _session_date(cfg), "evidence_turn_ids": core.as_list(c.get("evidence_turn_ids")),
                    "strict_success": details.get("success"), "strict_f1": details.get("f1"),
                    "context": core.get_context(run.strategy, data, tid), "skip_reason": skip})
    return items, excluded


# --------------------------------------------------------------------------- prompts

def _render_answer_case(question, gold, answer, category, session_date) -> str:
    cat = f"{category} ({CATEGORY_NAMES.get(category, 'unknown')})" if category is not None else "unknown"
    return (f"Category: {cat}\nSession date: {session_date}\nQuestion: {question}\n"
            f"Gold: {gold}\nCandidate answer: {answer}")


def build_answer_prompt(item: dict, prompts: core.PromptSet) -> str:
    parts = [prompts.answer_text.strip(), "\n## Examples"]
    for ex in prompts.fewshot["answer"]:
        parts.append(_render_answer_case(ex["question"], ex["gold"], ex["answer"], ex["category"], ex["session_date"])
                     + "\nJSON: " + json.dumps(ex["output"], ensure_ascii=False))
    parts.append("\n## Case to grade")
    parts.append(_render_answer_case(item["question"], item["gold"], item["extracted_answer"], item["category_id"],
                                     item["session_date"]) + "\nJSON:")
    return "\n\n".join(parts)


def _render_ctx_case(question, gold, session_date, excerpts: list[tuple[str, str]]) -> str:
    ex = "\n".join(f"[{a}] {t}" for a, t in excerpts) or "(no excerpts)"
    return f"Session date: {session_date}\nQuestion: {question}\nGold: {gold}\nExcerpts:\n{ex}"


def build_context_prompt(item: dict, prompts: core.PromptSet, budget: int,
                         count: Callable[[str], int] = core.approx_tokens) -> tuple[str, dict]:
    used, truncated = core.select_context(item["context"], budget, count)
    aliases = {f"E{n}": i["id"] for n, i in enumerate(used, 1)}
    excerpts = [(f"E{n}", i["text"]) for n, i in enumerate(used, 1)]
    parts = [prompts.context_text.strip(), "\n## Examples"]
    for ex in prompts.fewshot["context"]:
        parts.append(_render_ctx_case(ex["question"], ex["gold"], ex["session_date"],
                                      [(c["id"], c["text"]) for c in ex["context"]])
                     + "\nJSON: " + json.dumps(ex["output"], ensure_ascii=False))
    parts.append("\n## Case to rate")
    parts.append(_render_ctx_case(item["question"], item["gold"], item["session_date"], excerpts) + "\nJSON:")
    return "\n\n".join(parts), {"aliases": aliases, "excerpts": excerpts, "truncated": truncated, "n_used": len(used)}


# --------------------------------------------------------------------------- mock

class MockJudge:
    """Deterministic stand-in: 5 if the normalized gold is contained, 2 on token overlap, else 0."""
    model_id, revision, quantization, backend = "mock-judge", "mock", "none", "mock"

    @staticmethod
    def _tokset(s: str) -> set[str]:
        return set(normalize_answer(s).split())

    def _score(self, gold: str, text: str) -> int:
        g = normalize_answer(gold)
        if g and g in normalize_answer(text):
            return 5
        return 2 if self._tokset(gold) & self._tokset(text) else 0

    def generate(self, requests: list[core.JudgeRequest]) -> list[str]:
        outs = []
        for r in requests:
            p = r.payload
            if r.call == "answer":
                outs.append(json.dumps({"score": self._score(p["gold"], p["answer"]), "fully_resolved": None,
                                        "reason": "mock"}))
            else:
                ids = [a for a, t in p["excerpts"] if self._score(p["gold"], t) > 0]
                score = self._score(p["gold"], " ".join(t for _, t in p["excerpts"]))
                outs.append(json.dumps({"score": score, "supporting_ids": ids, "reason": "mock"}))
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
        if "answer" in calls and not it["skip_reason"]:
            fields = {k: it[k] for k in ("question", "gold", "extracted_answer", "category_id", "session_date")}
            entry["a_key"] = core.cache_key(judge, prompts, "answer", fields)
            reqs.append((entry["a_key"], core.JudgeRequest("answer", build_answer_prompt(it, prompts),
                                                           {"gold": it["gold"], "answer": it["extracted_answer"]},
                                                           max_tokens)))
        if "ctx" in calls:
            prompt, meta = build_context_prompt(it, prompts, budget)
            fields = {"question": it["question"], "gold": it["gold"], "session_date": it["session_date"],
                      "items": [(i["id"], i["text"]) for i in core.select_context(it["context"], budget)[0]],
                      "budget": budget}
            entry["c_key"], entry["c_meta"] = core.cache_key(judge, prompts, "ctx", fields), meta
            reqs.append((entry["c_key"], core.JudgeRequest("ctx", prompt, {"gold": it["gold"],
                                                                           "excerpts": meta["excerpts"]}, max_tokens)))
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
            rec.update(answer_score=score, fully_resolved=p.get("fully_resolved"), answer_reason=p.get("reason"))
        else:
            skipped = bool(it["skip_reason"])
            status["answer"], raw["answer"], lat["answer"], hit["answer"] = ("skipped" if skipped else "not_run"), None, 0.0, False
            score = 0 if skipped else None
            rec.update(answer_score=score, fully_resolved=None, answer_reason=None)
        rec["answer_class"] = core.answer_class(score, settings)
        if "c_key" in e:
            r = res[e["c_key"]]
            p, meta = r["parsed"], e["c_meta"]
            status["ctx"], raw["ctx"], lat["ctx"], hit["ctx"] = p["parse_status"], r["raw"], r["latency_s"], r["cache_hit"]
            backend["ctx"] = r.get("backend")
            alias_map = meta["aliases"]
            rec.update(ctx_score=p["score"], ctx_class=core.ctx_class(p["score"], settings),
                       ctx_supporting_ids=[alias_map[a] for a in p.get("supporting_ids", []) if a in alias_map],
                       ctx_reason=p.get("reason"), ctx_quote=p.get("quote"), ctx_truncated=meta["truncated"],
                       n_ctx_items_used=meta["n_used"], ctx_excerpts=[list(x) for x in meta["excerpts"]])
        else:
            status["ctx"], raw["ctx"], lat["ctx"], hit["ctx"] = "not_run", None, 0.0, False
            rec.update(ctx_score=None, ctx_class=None, ctx_supporting_ids=[], ctx_reason=None, ctx_quote=None,
                       ctx_truncated=None, n_ctx_items_used=None, ctx_excerpts=[])
        rec.update(parse_status=status, raw_output=raw, latency_s=lat, cache_hit=hit, judge_backend=backend)
        out.append(rec)
    return out
