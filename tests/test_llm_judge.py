"""llm_judge: prompt split, item collection, mock runs, handoff round trip, CLI and API backends."""
from __future__ import annotations

import json
import os
import stat
import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import pytest  # noqa: E402

from llm_judge import adamem, ama, backends, core, locomo, mab  # noqa: E402
from llm_judge.__main__ import PENDING_EXIT, main  # noqa: E402


# --------------------------------------------------------------------------- fixtures

def _write(p: Path, obj) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj), encoding="utf-8")


def make_locomo_root(tmp: Path, strategies=("rag", "mem1")) -> Path:
    root = tmp / "locomo_run"
    _write(root / "agent_run_sessions.json", {"session_ids": ["W1"]})
    for s in strategies:
        d = root / "raw" / "locomo" / "W1" / s / "seed0"
        _write(d / "status.json", {"status": "EVALUATED"})
        _write(d / "config.json", {"session_metadata": {"conv_id": "conv-1", "window_sessions": [1],
                                                          "session_dates": {"1": "8 May 2023"}}})
        _write(d / "conversation.json", [
            {"turn_id": "D1_1", "role": "ingest", "observation": "Caroline: I went to the support group yesterday."},
            {"turn_id": "q0000", "role": "query", "observation": "When did Caroline go to the support group?",
             "expected_answer": "7 May 2023", "response": "<output>7 May 2023</output>",
             "turn_metadata": {"category_id": 2}},
            {"turn_id": "q0001", "role": "query", "observation": "What is Caroline's dog called?",
             "expected_answer": "Rex", "response": "<output>I don't know</output>",
             "turn_metadata": {"category_id": 1}}])
        _write(d / "evaluation.json", {"turn_evals": [
            {"turn_id": "q0000", "metric": "locomo_f1", "details": {"extracted_answer": "7 May 2023", "f1": 1.0}},
            {"turn_id": "q0001", "metric": "locomo_f1", "details": {"extracted_answer": "I don't know",
                                                                      "abstained": True}}]})
        item = ({"memory_id": "is_state", "rank": 1, "content": "EVENT: Caroline went to the support group on 7 May 2023"}
                if s == "mem1" else
                {"memory_id": "rag_D1_1", "rank": 1, "content": "Caroline: I went to the support group yesterday."})
        _write(d / "retrieval.json", [{"turn_id": "q0000", "retrieved_items": [item]},
                                      {"turn_id": "q0001", "retrieved_items": [item]}])
    return root


# --------------------------------------------------------------------------- core

def test_split_prompt_roundtrip_and_blindness(tmp_path):
    items, _ = locomo.collect_items_report(make_locomo_root(tmp_path))
    prompts = locomo.load_prompts()
    for it in items:
        for prompt in (locomo.build_answer_prompt(it, prompts), locomo.build_context_prompt(it, prompts, 3000)[0]):
            system, user = core.split_prompt(prompt)
            assert system + "\n\n" + user == prompt
            assert user.lstrip().startswith("## Case to")
            assert "## Case to" not in system
            for leak in ("rag", "mem1", "W1", "is_state", "rag_D1_1"):
                assert leak not in user
    # the system part is shared by every case of one call type (cacheable, one file per handoff batch)
    systems = {core.split_prompt(locomo.build_answer_prompt(it, prompts))[0] for it in items}
    assert len(systems) == 1


def test_cache_key_ignores_backend():
    prompts = locomo.load_prompts()
    a = SimpleNamespace(model_id=backends.HAIKU, revision="", backend="api")
    b = SimpleNamespace(model_id=backends.HAIKU, revision="", backend="subagent")
    assert core.cache_key(a, prompts, "answer", {"x": 1}) == core.cache_key(b, prompts, "answer", {"x": 1})


def test_sample_is_deterministic():
    items = [{"item_id": f"i{n}"} for n in range(50)]
    assert core.sample_items(items, 7) == core.sample_items(list(reversed(items)), 7)
    assert len(core.sample_items(items, 7)) == 7


# --------------------------------------------------------------------------- mock run via CLI

def test_mock_run_writes_bundle_format(tmp_path):
    root = make_locomo_root(tmp_path)
    out = tmp_path / "judge"
    assert main(["run", "locomo", "--root", str(root), "--backend", "mock", "--out", str(out)]) == 0
    d = out / "locomo_judge_mock-judge_v3"
    recs = [json.loads(l) for l in (d / "items.jsonl").read_text().splitlines()]
    info = json.loads((d / "run_info.json").read_text())
    assert len(recs) == 4 and info["counts"]["items"] == 4
    answered = [r for r in recs if r["turn_id"] == "q0000"]
    assert all(r["answer_score"] == 5 and r["answer_class"] == "correct" for r in answered)
    abstained = [r for r in recs if r["turn_id"] == "q0001"]
    assert all(r["answer_score"] == 0 and r["parse_status"]["answer"] == "skipped" for r in abstained)
    mem1 = next(r for r in answered if r["strategy"] == "mem1")
    assert mem1["ctx_supporting_ids"] == ["is_state"] and mem1["ctx_score"] == 5
    for key in ("answer_score", "answer_class", "ctx_score", "ctx_class", "parse_status", "raw_output",
                "latency_s", "cache_hit", "judge_backend"):
        assert key in mem1


def test_dry_run_writes_nothing(tmp_path, capsys):
    root = make_locomo_root(tmp_path)
    out = tmp_path / "judge"
    assert main(["run", "locomo", "--root", str(root), "--backend", "mock", "--out", str(out), "--dry-run"]) == 0
    assert not out.exists()
    assert "calls answer/ctx" in capsys.readouterr().out


def test_output_inside_run_root_is_refused(tmp_path):
    root = make_locomo_root(tmp_path)
    with pytest.raises(ValueError):
        main(["run", "locomo", "--root", str(root), "--backend", "mock", "--out", str(root / "judge")])


# --------------------------------------------------------------------------- handoff round trip

def _answer_batches(handoff: Path, fn) -> int:
    n = 0
    for bf in sorted((handoff / "batches").glob("*.jsonl")):
        lines = [json.loads(l) for l in bf.read_text().splitlines() if l.strip()]
        system = (handoff / "systems" / f"{lines[0]['system']}.md").read_text()
        assert system and all(l["system"] == lines[0]["system"] for l in lines)
        res = [{"key": l["key"], "output": fn(l)} for l in lines]
        (handoff / "results" / bf.name).write_text("".join(json.dumps(r) + "\n" for r in res))
        n += len(lines)
    return n


def test_handoff_export_import_and_requeue(tmp_path, capsys):
    root = make_locomo_root(tmp_path)
    out = tmp_path / "judge"
    args = ["run", "locomo", "--root", str(root), "--backend", "handoff", "--out", str(out)]
    assert main(args) == PENDING_EXIT
    d = out / "locomo_judge_claude-haiku-5-5_v3"
    handoff = d / "handoff"
    assert not (d / "items.jsonl").exists()
    assert (handoff / "README.md").exists()
    # 1 answer call (abstentions skipped; the rag and mem1 answers are the same case) + 4 ctx calls
    assert sum(len(b.read_text().splitlines()) for b in (handoff / "batches").glob("*.jsonl")) == 5
    for b in (handoff / "batches").glob("*.jsonl"):
        for line in b.read_text().splitlines():
            rec = json.loads(line)
            assert set(rec) == {"key", "call", "system", "case"}
            assert "mem1" not in rec["case"] and "rag" not in rec["case"]

    # answer everything, but the answer call is unparseable: it must be requeued, not cached
    def reply(line):
        if line["call"] == "answer":
            return "no idea"
        return json.dumps({"score": 5, "supporting_ids": ["E1"], "reason": "ok"})
    assert _answer_batches(handoff, reply) == 5
    assert main(args) == PENDING_EXIT
    assert "imported 4 answers" in capsys.readouterr().out
    remaining = [json.loads(l) for b in (handoff / "batches").glob("*.jsonl") for l in b.read_text().splitlines()]
    assert len(remaining) == 1 and remaining[0]["call"] == "answer"
    assert main(["agent-prompts", "--dir", str(d)]) == 0
    prompt = json.loads(capsys.readouterr().out.splitlines()[0])["prompt"]
    assert "README.md" in prompt and "results" in prompt

    _answer_batches(handoff, lambda l: '{"score": 3, "fully_resolved": false, "reason": "partly"}')
    assert main(args) == 0
    recs = [json.loads(l) for l in (d / "items.jsonl").read_text().splitlines()]
    info = json.loads((d / "run_info.json").read_text())
    assert info["counts"]["parse_failed_calls"] == 0
    assert info["answers_by_backend"] == {"subagent": 6}   # item-calls: 2 answer + 4 ctx
    assert sorted(r["answer_score"] for r in recs if r["turn_id"] == "q0000") == [3, 3]
    assert main(["status", "--dir", str(d)]) == 0


# --------------------------------------------------------------------------- claude CLI backend

FAKE_CLAUDE = """#!/usr/bin/env python3
import json, sys
args = sys.argv[1:]
system = args[args.index("--system-prompt") + 1]
case = sys.stdin.read()
assert "--tools" in args and "--no-session-persistence" in args
log = open(__LOG__, "a"); log.write(json.dumps({"args": args, "case": case}) + "\\n"); log.close()
if "LIMIT" in case:
    print(json.dumps({"type": "result", "subtype": "success", "is_error": True, "api_error_status": 429,
                      "result": "You've hit your usage limit"}))
    sys.exit(1)
score = 5 if "Candidate answer: 7 May 2023" in case else 1
print(json.dumps({"type": "result", "subtype": "success", "is_error": False,
                  "result": json.dumps({"score": score, "fully_resolved": True, "reason": "fake"}),
                  "usage": {"input_tokens": 10, "output_tokens": 5}, "total_cost_usd": 0.0001,
                  "modelUsage": {"claude-haiku-5-5": {}}}))
"""


def _fake_claude(tmp_path: Path) -> tuple[Path, Path]:
    log = tmp_path / "calls.jsonl"
    exe = tmp_path / "bin" / "claude"
    exe.parent.mkdir()
    exe.write_text(FAKE_CLAUDE.replace("__LOG__", repr(str(log))))
    exe.chmod(exe.stat().st_mode | stat.S_IEXEC)
    return exe, log


def test_claude_cli_backend(tmp_path):
    exe, log = _fake_claude(tmp_path)
    judge = backends.ClaudeCLIJudge(binary=str(exe), workers=2, cwd=tmp_path / "cwd", retries=0)
    items, _ = locomo.collect_items_report(make_locomo_root(tmp_path))
    settings = core.Settings.load(locomo.DEFAULT_CUTOFFS)
    cache = core.Cache(tmp_path / "cache.jsonl")
    recs = locomo.judge_items(items, judge, locomo.load_prompts(), settings, cache, calls=("answer",))
    assert {r["answer_score"] for r in recs if r["turn_id"] == "q0000"} == {5}
    calls = [json.loads(l) for l in log.read_text().splitlines()]
    assert len(calls) == 1   # the rag and mem1 answer cases are identical: one key, one call
    sysp = calls[0]["args"][calls[0]["args"].index("--system-prompt") + 1]
    assert "## Examples" in sysp and "## Case to grade" not in sysp
    assert calls[0]["case"].startswith("## Case to grade")
    cached = [json.loads(l) for l in (tmp_path / "cache.jsonl").read_text().splitlines()]
    assert all(c["backend"] == "claude_cli" and c["model"] == "claude-haiku-5-5" for c in cached)


def test_claude_cli_usage_limit_stops(tmp_path):
    exe, _ = _fake_claude(tmp_path)
    judge = backends.ClaudeCLIJudge(binary=str(exe), workers=1, cwd=tmp_path / "cwd", retries=0)
    req = core.JudgeRequest("answer", "instructions\n\n\n## Case to grade\n\nLIMIT", {})
    with pytest.raises(backends.ClaudeCLIUsageLimit):
        judge.generate([req])


# --------------------------------------------------------------------------- API backend

class FakeMessages:
    def __init__(self):
        self.calls = []

    def create(self, **kw):
        self.calls.append(kw)
        text = '{"score": 4, "fully_resolved": true, "reason": "fake"}'
        return SimpleNamespace(
            model=kw["model"], stop_reason="end_turn",
            content=[SimpleNamespace(type="thinking", thinking=""), SimpleNamespace(type="text", text=text)],
            usage=SimpleNamespace(input_tokens=100, output_tokens=20, cache_read_input_tokens=80,
                                  cache_creation_input_tokens=0))


def test_api_backend_request_shape(tmp_path):
    client = SimpleNamespace(messages=FakeMessages())
    judge = backends.AnthropicJudge(client=client, workers=2, effort="low", max_tokens=2048)
    items, _ = locomo.collect_items_report(make_locomo_root(tmp_path))
    settings = core.Settings.load(locomo.DEFAULT_CUTOFFS)
    recs = locomo.judge_items(items, judge, locomo.load_prompts(), settings, core.Cache(), calls=("answer",))
    assert {r["answer_score"] for r in recs if r["turn_id"] == "q0000"} == {4}
    kw = client.messages.calls[0]
    assert kw["model"] == "claude-haiku-5-5" and kw["max_tokens"] == 2048
    assert kw["system"][0]["cache_control"] == {"type": "ephemeral"}
    assert kw["output_config"] == {"effort": "low"}
    assert kw["messages"][0]["content"].startswith("## Case to grade")
    assert "temperature" not in kw and "thinking" not in kw
    assert judge.stats["cache_read"] == 80


# --------------------------------------------------------------------------- other benchmarks (parsers, prompts)

def test_benchmark_parsers():
    assert adamem.parse('{"score": 2, "uses_outdated_fact": true, "reason": "x"}', "answer")["uses_outdated_fact"] is True
    assert mab.parse('{"score": 0, "uses_outdated_fact": false}', "answer")["uses_outdated_fact"] is False
    assert ama.parse("Yes.", "answer")["score"] == 1
    assert ama.parse("no", "answer")["score"] == 0
    assert ama.parse("maybe", "answer")["parse_status"] == "failed"


def test_ama_prompt_split():
    it = {"task_type": "webshop", "task_description": "buy a lamp", "question": "Q?", "gold": "A",
          "extracted_answer": "A"}
    system, user = core.split_prompt(ama.build_answer_prompt(it, ama.load_prompts("v1")))
    assert "Respond with ONLY" in system and "Reference Answer: A" in user and "Predicted Answer: A" in user
    v2 = ama.load_prompts()   # default: graded 0-5
    system, user = core.split_prompt(ama.build_answer_prompt(it, v2))
    assert "## Examples" in system and "Gold: A" in user and user.rstrip().endswith("JSON:")
    assert ama.parser_for(v2)('{"score": 4, "reason": "ok"}', "answer")["score"] == 4
    assert ama.parser_for(v2)("yes", "answer")["parse_status"] == "failed"
    settings = core.Settings.load(ama.CUTOFFS["v2"])
    rec = ama.judge_items([{**it, "item_id": "x", "strategy": "rag", "session_id": "s", "seed": "0", "turn_id": "q",
                            "context": [], "skip_reason": None}], ama.MockJudge(), v2, settings)[0]
    assert rec["answer_score"] == 5 and rec["answer_class"] == "correct" and rec["judge_correct"] is True
