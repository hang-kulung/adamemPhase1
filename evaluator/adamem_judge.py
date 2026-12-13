"""AdaMem LLM-judge pipeline (0-5 scores) computed offline from saved run folders.

Reuses the LoCoMo judge mechanics (cache, sharding, batching, parsing, derived classes). Run folders are only read.
Two calls per item: answer correctness and context support. The judge never sees strategy names, memory ids or paths
(context excerpts get anonymous aliases E1..En). Abstentions are judged, not skipped: for rejection tasks they are correct.
"""
from __future__ import annotations

import json
import re
import unicodedata
from pathlib import Path
from typing import Any, Callable, Iterable, Optional

from evaluator import locomo_judge as lj

ROOT = Path(__file__).resolve().parent.parent
PROMPT_DIR = lj.PROMPT_DIR
DEFAULT_CUTOFFS = ROOT / "configs" / "adamem_judge_cutoffs_v1.yaml"
CALLS = lj.CALLS
REJECTION_CATEGORIES = frozenset({"irrelevant_memory_rejection"})
PROMPT_FILES = {"v1": ("adamem_answer_v1.md", "adamem_context_v1.md", "adamem_fewshot_v1.json"),
                "v2": ("adamem_answer_v2.md", "adamem_context_v2.md", "adamem_fewshot_v2.json"),
                "v3": ("adamem_answer_v3.md", "adamem_context_v3.md", "adamem_fewshot_v3.json"),
                "v4": ("adamem_answer_v1.md", "adamem_context_v2.md", "adamem_fewshot_v4.json")}
ANSWER_FIELDS = ("question", "gold", "gold_short", "expected_reasoning", "extracted_answer", "memory_category",
                 "difficulty", "obsolete_facts")

Settings = lj.Settings
Cache = lj.Cache


def load_prompts(version: str = "v1", directory: Path = PROMPT_DIR) -> lj.PromptSet:
    return lj.PromptSet.load(directory, *PROMPT_FILES[version])


# --------------------------------------------------------------------------- run discovery / items

def discover_runs(root: Path, strategies: Optional[Iterable[str]] = None) -> tuple[list[lj.RunDir], list[dict]]:
    """Accepts a run root, its raw/adamem directory, or one session folder. Returns (EVALUATED runs, excluded)."""
    root = Path(root)
    wanted = set(strategies) if strategies else None
    if (root / "raw" / "adamem").is_dir():
        base, kind = root / "raw" / "adamem", "root"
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


def collect_items(roots, strategies: Optional[Iterable[str]] = None) -> list[dict]:
    return collect_items_report(roots, strategies)[0]


def collect_items_report(roots, strategies: Optional[Iterable[str]] = None) -> tuple[list[dict], list[dict]]:
    roots = [roots] if isinstance(roots, (str, Path)) else list(roots)
    items, excluded = [], []
    for root in roots:
        runs, exc = discover_runs(Path(root), strategies)
        excluded += exc
        for run in runs:
            d = run.path
            sm = (lj._read_json(d / "config.json", {}) or {}).get("session_metadata") or {}
            conv = {c["turn_id"]: c for c in lj._read_json(d / "conversation.json", []) or []}
            data = lj.RunData(run)
            for e in (lj._read_json(d / "evaluation.json", {"turn_evals": []}) or {})["turn_evals"]:
                if e.get("metric") != "adamem_hybrid":
                    continue
                tid, details = e["turn_id"], e.get("details") or {}
                c = conv.get(tid, {})
                md = lj._as_dict(c.get("turn_metadata"))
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
                    "evidence_turn_ids": lj._as_list(c.get("evidence_turn_ids") or md.get("evidence_turn_ids")),
                    "obsolete_facts": [n["content"] for n in sm.get("memory_nodes", [])
                                       if n.get("status_at_evaluation") == "obsolete"],
                    "deterministic_correct": details.get("deterministic_correct"),
                    "context": lj.get_context(run.strategy, data, tid),
                    "skip_reason": None if answer else "no_answer"})
    return items, excluded


# --------------------------------------------------------------------------- prompts

def _render_answer_case(category, difficulty, question, gold, gold_short, reasoning, outdated, answer) -> str:
    short = json.dumps(gold_short, ensure_ascii=False) if gold_short else "none"
    old = "; ".join(outdated) if outdated else "none"
    return (f"Category: {category}\nDifficulty: {difficulty}\nQuestion: {question}\nGold: {gold}\n"
            f"Acceptable short answers: {short}\nExpected reasoning: {reasoning or 'none'}\n"
            f"Outdated facts: {old}\nCandidate answer: {answer}")


def build_answer_prompt(item: dict, prompts: lj.PromptSet) -> str:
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


def build_context_prompt(item: dict, prompts: lj.PromptSet, budget: int,
                         count: Callable[[str], int] = lj.approx_tokens) -> tuple[str, dict]:
    used, truncated = lj.select_context(item["context"], budget, count)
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


# --------------------------------------------------------------------------- parsing

_UO_RX = re.compile(r'"uses_outdated_fact"\s*:\s*(true|false)')


def extract_uses_outdated(raw: str) -> Optional[bool]:
    """Reads the call-1 flag from the raw output; the shared parser only knows the LoCoMo fields."""
    blob = lj._first_object(raw or "")
    if blob:
        try:
            v = json.loads(blob).get("uses_outdated_fact")
            if isinstance(v, bool):
                return v
        except (json.JSONDecodeError, AttributeError):
            pass
    m = _UO_RX.search(raw or "")
    return {"true": True, "false": False}[m.group(1)] if m else None


def parse_judge_output(raw: str, call: str) -> dict[str, Any]:
    out = lj.parse_judge_output(raw, call)
    if call == "answer":
        out.pop("fully_resolved", None)
        out["uses_outdated_fact"] = extract_uses_outdated(raw) if out["parse_status"] != "failed" else None
    return out


# --------------------------------------------------------------------------- mock judge

class AdaMemMockJudge(lj.MockJudge):
    """Deterministic stand-in: rejection tasks score 5 only for an abstention, others as the LoCoMo mock."""

    def __init__(self):
        self.prompts: list[str] = []

    def generate(self, requests: list[lj.JudgeRequest]) -> list[str]:
        outs = []
        for r in requests:
            self.prompts.append(r.prompt)
            p = r.payload
            if r.call == "answer":
                if p["rejection"]:
                    score = 5 if lj.is_abstention(p["answer"]) else 0
                else:
                    score = self._score(p["gold"], p["answer"])
                norm = lj.normalize_answer(p["answer"])
                outdated = any(lj.normalize_answer(o.split("=")[-1]) in norm for o in p["outdated"] if o) and score < 4
                outs.append(json.dumps({"score": score, "uses_outdated_fact": bool(outdated), "reason": "mock"}))
            else:
                ids = [a for a, t in p["excerpts"] if self._score(p["gold"], t) > 0]
                score = self._score(p["gold"], " ".join(t for _, t in p["excerpts"]))
                outs.append(json.dumps({"quote": "", "supporting_ids": ids, "score": score}))
        return outs


# --------------------------------------------------------------------------- judging

def judge_items(items: list[dict], judge: lj.Judge, prompts: lj.PromptSet, settings: lj.Settings,
                cache: Optional[lj.Cache] = None, batch_size: Optional[int] = None,
                progress: Optional[Callable[[int, int], None]] = None,
                calls: tuple[str, ...] = CALLS) -> list[dict]:
    cache = cache or lj.Cache()
    batch_size = batch_size or settings.limits["default_batch_size"]
    budget = settings.limits["ctx_token_budget"]
    plan, reqs = [], []
    for it in items:
        entry: dict[str, Any] = {"item": it}
        rejection = it["memory_category"] in REJECTION_CATEGORIES
        if "answer" in calls and not it["skip_reason"]:
            payload = {"gold": it["gold"], "answer": it["extracted_answer"], "outdated": it["obsolete_facts"],
                       "rejection": rejection}
            entry["a_key"] = lj.cache_key(judge, prompts, "answer", {k: it[k] for k in ANSWER_FIELDS})
            reqs.append((entry["a_key"], lj.JudgeRequest("answer", build_answer_prompt(it, prompts), payload,
                                                         settings.limits["answer_max_new_tokens"])))
        if "ctx" in calls and not rejection:
            prompt, meta = build_context_prompt(it, prompts, budget)
            fields = {"question": it["question"], "gold": it["gold"], "gold_short": it["gold_short"],
                      "memory_category": it["memory_category"], "budget": budget,
                      "items": [(i["id"], i["text"]) for i in lj.select_context(it["context"], budget)[0]]}
            entry["c_key"], entry["c_meta"] = lj.cache_key(judge, prompts, "ctx", fields), meta
            reqs.append((entry["c_key"], lj.JudgeRequest("ctx", prompt, {"gold": it["gold"], "excerpts": meta["excerpts"]},
                                                         settings.limits["context_max_new_tokens"])))
        plan.append(entry)
    res = lj._run_requests(judge, reqs, cache, prompts, batch_size, progress)

    out = []
    for e in plan:
        it = e["item"]
        rec = {k: v for k, v in it.items() if k != "context"}
        rec["n_ctx_items"] = len(it["context"])
        status, raw, lat, hit = {}, {}, {}, {}
        if "a_key" in e:
            r = res[e["a_key"]]
            p = parse_judge_output(r["raw"], "answer") if r["parsed"]["parse_status"] != "failed" else r["parsed"]
            status["answer"], raw["answer"], lat["answer"], hit["answer"] = (r["parsed"]["parse_status"], r["raw"],
                                                                              r["latency_s"], r["cache_hit"])
            score = p["score"]
            rec.update(answer_score=score, uses_outdated_fact=p.get("uses_outdated_fact"),
                       answer_reason=p.get("reason"))
        else:
            skipped = bool(it["skip_reason"])
            status["answer"], raw["answer"], lat["answer"], hit["answer"] = ("skipped" if skipped else "not_run"), None, 0.0, False
            score = 0 if skipped else None
            rec.update(answer_score=score, uses_outdated_fact=None, answer_reason=None)
        rec["answer_class"] = lj.answer_class(score, settings)
        rec["ctx_skip_reason"] = None
        if "c_key" in e:
            r = res[e["c_key"]]
            p, meta = r["parsed"], e["c_meta"]
            status["ctx"], raw["ctx"], lat["ctx"], hit["ctx"] = p["parse_status"], r["raw"], r["latency_s"], r["cache_hit"]
            alias_map = meta["aliases"]
            rec.update(ctx_score=p["score"], ctx_class=lj.ctx_class(p["score"], settings),
                       ctx_supporting_ids=[alias_map[a] for a in p.get("supporting_ids", []) if a in alias_map],
                       ctx_reason=p.get("reason"), ctx_quote=p.get("quote"), ctx_truncated=meta["truncated"],
                       n_ctx_items_used=meta["n_used"], ctx_excerpt_map=alias_map,
                       ctx_excerpts=[list(x) for x in meta["excerpts"]])
        else:
            rejection = it["memory_category"] in REJECTION_CATEGORIES
            status["ctx"], raw["ctx"], lat["ctx"], hit["ctx"] = ("skipped" if rejection else "not_run"), None, 0.0, False
            rec.update(ctx_score=None, ctx_class=None, ctx_supporting_ids=[], ctx_reason=None, ctx_quote=None,
                       ctx_truncated=None, n_ctx_items_used=None, ctx_excerpt_map={}, ctx_excerpts=[],
                       ctx_skip_reason="rejection_category" if rejection else None)
        rec.update(parse_status=status, raw_output=raw, latency_s=lat, cache_hit=hit)
        out.append(rec)
    return out
