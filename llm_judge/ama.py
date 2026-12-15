"""AMA-Bench judge, answer call only (no context call).

v2 (default): graded 0-5 with a one-sentence reason and few-shot examples, in the layout of the
LoCoMo/AdaMem bundle prompts (prompts/ama_answer_v2.md, ama_fewshot_v2.json); correct >= 4.
Gold explanation the question did not ask for is not required (v1 marked such answers "no").

v1: the upstream binary verdict (yes/no).

The instructions are the upstream judge prompt kept in evaluator/ama_judge.py (task type, task
context, question, reference answer, predicted answer; answer "yes" or "no"), split into the
static instructions (prompts/ama_answer_v1.md) and the case. The verdict is parsed as upstream
(last "yes"/"no" wins, evaluator.ama_judge.parse_ama_judgment). answer_score is 1 (yes) or 0
(no); empty answers skip the call and score 0. Episode ids are not shown to the judge.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Callable, Iterable, Optional

from evaluator.ama_judge import parse_ama_judgment
from llm_judge import core

NAME, RAW_DIR, METRIC = "ama", "ama_bench", "ama_match"
DEFAULT_PROMPTS = "v2"
CUTOFFS = {"v1": core.CONFIG_DIR / "ama_judge_haiku_v1.yaml", "v2": core.CONFIG_DIR / "ama_judge_haiku_v2.yaml"}
DEFAULT_CUTOFFS = CUTOFFS[DEFAULT_PROMPTS]
CALLS = ("answer",)
PROMPT_FILES = {"v1": ("ama_answer_v1.md", None, None),
                "v2": ("ama_answer_v2.md", None, "ama_fewshot_v2.json")}
RETRY_SUFFIX = '\n\nAnswer with the single word "yes" or "no".'
_TAG_RX = re.compile(r"<(output|answer)>(.*?)(?:</\1>|$)", re.I | re.S)
_TASK_RX = re.compile(r"Task: (.*?)\n\nStep ", re.S)


def load_prompts(version: str = DEFAULT_PROMPTS) -> core.PromptSet:
    return core.PromptSet.load(*PROMPT_FILES[version])


def is_graded(prompts: core.PromptSet) -> bool:
    return bool(prompts.fewshot)


def parser_for(prompts: core.PromptSet):
    return parse_graded if is_graded(prompts) else parse


def parse_graded(raw: str, call: str) -> dict[str, Any]:
    out = core.parse_judge_output(raw, call)
    out.pop("fully_resolved", None)
    return out


def parse(raw: str, call: str) -> dict[str, Any]:
    """v1: yes/no verdict."""
    verdict = parse_ama_judgment(raw or "")
    if verdict is None:
        return {"parse_status": "failed", "score": None}
    return {"parse_status": "ok", "score": int(verdict), "reason": ""}


def _extracted(details: dict, turn: dict) -> str:
    ans = (details or {}).get("extracted_answer")
    if ans is None:
        ans = (turn.get("strategy_specific") or {}).get("parsed_output") if isinstance(turn.get("strategy_specific"), dict) else None
    if ans is None:
        text = re.sub(r"<IS>.*?</IS>", "", turn.get("response") or "", flags=re.I | re.S)
        m = _TAG_RX.search(text)
        ans = m.group(2) if m else text
    return str(ans).strip()


def collect_items_report(roots, strategies: Optional[Iterable[str]] = None) -> tuple[list[dict], list[dict]]:
    roots = [roots] if isinstance(roots, (str, Path)) else list(roots)
    items, excluded = [], []
    for root in roots:
        runs, exc = core.discover_runs(Path(root), RAW_DIR, strategies)
        excluded += exc
        for run in runs:
            d = run.path
            conversation = core.read_json(d / "conversation.json", []) or []
            conv = {c["turn_id"]: c for c in conversation}
            first = next((c for c in conversation if c.get("role") == "ingest"), {})
            m = _TASK_RX.match(first.get("observation", "") or "")
            task_from_trace = m.group(1) if m else ""
            for e in (core.read_json(d / "evaluation.json", {"turn_evals": []}) or {})["turn_evals"]:
                if e.get("metric") != METRIC:
                    continue
                tid, details = e["turn_id"], e.get("details") or {}
                c = conv.get(tid, {})
                md = core.as_dict(c.get("turn_metadata"))
                answer = _extracted(details, c)
                items.append({
                    "item_id": f"ama|{run.session}|{run.strategy}|{run.seed}|{tid}",
                    "session_id": run.session, "strategy": run.strategy, "seed": run.seed, "turn_id": tid,
                    "episode_id": md.get("episode_id"), "domain": md.get("domain"),
                    "task_type": md.get("task_type") or md.get("qa_type") or "",
                    "category": e.get("category"),
                    "task_description": md.get("task") or task_from_trace,
                    "question": c.get("observation", ""), "gold": str(c.get("expected_answer") or ""),
                    "extracted_answer": answer, "proxy_score": e.get("answer_accuracy"),
                    "context": [], "skip_reason": None if answer else "no_answer"})
    return items, excluded


def _render_graded_case(task_type, task_context, question, gold, answer) -> str:
    return (f"Task type: {task_type or 'unknown'}\nTask: {task_context or 'unknown'}\nQuestion: {question}\n"
            f"Gold: {gold}\nCandidate answer: {answer}")


def build_answer_prompt(item: dict, prompts: core.PromptSet) -> str:
    if is_graded(prompts):
        parts = [prompts.answer_text.strip(), "\n## Examples"]
        for ex in prompts.fewshot["answer"]:
            parts.append(_render_graded_case(ex["task_type"], ex["task_context"], ex["question"], ex["gold"], ex["answer"])
                         + "\nJSON: " + json.dumps(ex["output"], ensure_ascii=False))
        parts.append("\n## Case to grade")
        parts.append(_render_graded_case(item["task_type"], item["task_description"], item["question"], item["gold"],
                                         item["extracted_answer"]) + "\nJSON:")
        return "\n\n".join(parts)
    context = "\n".join(p for p in (f"Task Type: {item['task_type']}" if item["task_type"] else "",
                                    f"Task Context: {item['task_description']}" if item["task_description"] else "") if p)
    case = "\n\n".join(p for p in (context, f"Question: {item['question']}", f"Reference Answer: {item['gold']}",
                                   f"Predicted Answer: {item['extracted_answer']}",
                                   'Is the predicted answer correct? Respond with ONLY "yes" or "no".', "Answer:") if p)
    return "\n\n".join([prompts.answer_text.strip(), "\n## Case to grade", case])


class MockJudge:
    """Deterministic stand-in: correct if the reference is contained in the answer."""
    model_id, revision, quantization, backend = "mock-judge", "mock", "none", "mock"

    def generate(self, requests: list[core.JudgeRequest]) -> list[str]:
        outs = []
        for r in requests:
            hit = bool(r.payload["gold"].strip()) and r.payload["gold"].lower() in r.payload["answer"].lower()
            outs.append(json.dumps({"score": 5 if hit else 0, "reason": "mock"}) if r.payload.get("graded")
                        else ("yes" if hit else "no"))
        return outs


def judge_items(items: list[dict], judge: core.Judge, prompts: core.PromptSet, settings: core.Settings,
                cache: Optional[core.Cache] = None, batch_size: Optional[int] = None,
                progress: Optional[Callable[[int, int], None]] = None,
                calls: tuple[str, ...] = CALLS) -> list[dict]:
    cache = cache or core.Cache()
    batch_size = batch_size or settings.limits["default_batch_size"]
    graded = is_graded(prompts)
    plan, reqs = [], []
    for it in items:
        entry: dict[str, Any] = {"item": it}
        if "answer" in calls and not it["skip_reason"]:
            fields = {k: it[k] for k in ("task_type", "task_description", "question", "gold", "extracted_answer")}
            entry["a_key"] = core.cache_key(judge, prompts, "answer", fields)
            reqs.append((entry["a_key"], core.JudgeRequest("answer", build_answer_prompt(it, prompts),
                                                           {"gold": it["gold"], "answer": it["extracted_answer"],
                                                            "graded": graded},
                                                           settings.limits["max_tokens"])))
        plan.append(entry)
    res = core.run_requests(judge, reqs, cache, batch_size, progress, parser_for(prompts),
                            core.RETRY_SUFFIX if graded else RETRY_SUFFIX)
    out = []
    for e in plan:
        it = e["item"]
        rec = {k: v for k, v in it.items() if k != "context"}
        if "a_key" in e:
            r = res[e["a_key"]]
            p = r["parsed"]
            status, raw, lat, hit, backend = p["parse_status"], r["raw"], r["latency_s"], r["cache_hit"], r.get("backend")
            score, reason = p["score"], p.get("reason") or None
        else:
            status, raw, lat, hit, backend = ("skipped" if it["skip_reason"] else "not_run"), None, 0.0, False, None
            score, reason = (0 if it["skip_reason"] else None), None
        cls = core.answer_class(score, settings)
        rec.update(answer_score=score, judge_correct=None if score is None else cls == "correct",
                   answer_class=cls, answer_reason=reason, ctx_score=None,
                   parse_status={"answer": status}, raw_output={"answer": raw}, latency_s={"answer": lat},
                   cache_hit={"answer": hit}, judge_backend={"answer": backend})
        out.append(rec)
    return out
