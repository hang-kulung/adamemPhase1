"""Phase 1 checks for the LoCoMo judge module (mock judge only; no model)."""
import hashlib
import json
import re
import shutil
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from evaluator import locomo_judge as lj

REPO = Path(__file__).resolve().parent.parent
SETTINGS = lj.Settings.load()
PROMPTS = lj.PromptSet.load()


def _write(p: Path, obj):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj), encoding="utf-8")


def make_run(raw: Path, session: str, strategy: str, status="EVALUATED", answers=None):
    """Real-shaped run folder with three queries: correct, abstained, empty."""
    d = raw / session / strategy / "seed1337"
    answers = answers or ["Yesterday", "No information available", ""]
    golds = ["5 July 2023", "blue car", "Paris"]
    conv, evals, retr = [], [], []
    for n, (a, g) in enumerate(zip(answers, golds)):
        tid = f"q{n:04d}"
        conv.append({"turn_id": tid, "role": "query", "observation": f"Question {n}?", "response": f"<output>{a}</output>",
                     "expected_answer": g, "evidence_turn_ids": "['D1_1']",
                     "turn_metadata": {"metric": "locomo_f1", "category_id": 2},
                     "strategy_specific": {"parsed_output": a}})
        evals.append({"turn_id": tid, "metric": "locomo_f1", "details": {
            "extracted_answer": a, "category_id": 2, "abstained": "No information" in a, "gold_used": g}})
        if strategy == "mem1":
            items = [{"memory_id": "is_state", "score": 1.0, "rank": 1, "content": "state: blue car in Paris", "source_turn_ids": []}]
        else:
            pre = "refl_" if strategy == "episodic" else "rag_"
            items = [{"memory_id": f"{pre}D1_{k}", "score": 1 - k / 10, "rank": k, "content": f"memory text {k} blue car",
                      "source_turn_ids": ["D1_1"]} for k in (2, 1, 3)]
        retr.append({"turn_id": tid, "query": "q", "retrieved_items": items})
    _write(d / "conversation.json", conv)
    _write(d / "evaluation.json", {"turn_evals": evals})
    _write(d / "retrieval.json", retr)
    _write(d / "status.json", {"status": status})
    _write(d / "config.json", {"session_metadata": {"conv_id": "conv-1", "window_sessions": [1],
                                                    "session_dates": {"1": "8:18 pm on 6 July, 2023"}}})
    return d


@pytest.fixture
def run_root(tmp_path):
    root = tmp_path / "run"
    raw = root / "raw" / "locomo"
    for s in ("locomo_conv-1_s01", "locomo_conv-1_s02"):
        for st in ("rag", "episodic", "mem1"):
            make_run(raw, s, st)
    make_run(raw, "locomo_conv-1_s03", "rag", status="FAILED")
    _write(root / "agent_run_sessions.json", {"benchmark": "locomo",
           "session_ids": ["locomo_conv-1_s01", "locomo_conv-1_s02", "locomo_conv-1_s03"]})
    return root


def tree_hash(root: Path) -> str:
    h = hashlib.sha256()
    for p in sorted(root.rglob("*")):
        if p.is_file():
            h.update(str(p.relative_to(root)).encode())
            h.update(p.read_bytes())
    return h.hexdigest()


def test_collect_items_run_root(run_root):
    items, excluded = lj.collect_items_report(run_root, ["rag", "episodic", "mem1"])
    assert len(items) == 2 * 3 * 3
    assert {"session": "locomo_conv-1_s03", "strategy": "rag", "status": "FAILED"} in excluded
    it = next(i for i in items if i["strategy"] == "rag" and i["turn_id"] == "q0000")
    assert it["item_id"] == "locomo|locomo_conv-1_s01|rag|1337|q0000"
    assert it["session_date"] == "8:18 pm on 6 July, 2023" and it["category_id"] == 2
    assert it["evidence_turn_ids"] == ["D1_1"] and [c["rank"] for c in it["context"]] == [1, 2, 3]


def test_three_root_forms(run_root):
    a = lj.collect_items(run_root, ["rag"])
    b = lj.collect_items(run_root / "raw" / "locomo", ["rag"])
    c = lj.collect_items(run_root / "raw" / "locomo" / "locomo_conv-1_s01", ["rag"])
    assert len(a) == 6 and len(b) == 6 and len(c) == 3
    assert {i["session_id"] for i in c} == {"locomo_conv-1_s01"}


def test_adapters_all_strategies(run_root):
    by = {s: lj.collect_items(run_root, [s])[0] for s in ("rag", "episodic", "mem1")}
    assert [c["id"] for c in by["rag"]["context"]] == ["rag_D1_1", "rag_D1_2", "rag_D1_3"]
    assert by["episodic"]["context"][0]["id"].startswith("refl_")
    assert by["mem1"]["context"] == [{"id": "is_state", "rank": 1, "text": "state: blue car in Paris"}]
    with pytest.raises(KeyError):
        lj.get_context("nope", None, "q")


@pytest.mark.skipif(not (REPO / "experiments_locomo_mem1_15b_pilot/raw/locomo").is_dir(), reason="no MEM1 fixture")
def test_real_mem1_fixture():
    items = lj.collect_items(REPO / "experiments_locomo_mem1_15b_pilot", ["mem1"])
    assert items and all(i["context"][0]["id"] == "is_state" for i in items)


def test_prompts_are_blind(run_root):
    forbidden = re.compile(r"\b(rag|episodic|mem1|refl|epi|is_state|raw|seed\d*|experiments?)\b|full_benchmark|/home/|\.json",
                           re.I)
    for it in lj.collect_items(run_root, ["rag", "episodic", "mem1"]):
        for text in (lj.build_answer_prompt(it, PROMPTS), lj.build_context_prompt(it, PROMPTS, 3000)[0]):
            assert not forbidden.search(text), forbidden.search(text).group(0)


@pytest.mark.parametrize("raw,score", [
    ('{"score": 4, "fully_resolved": true, "reason": "ok"}', 4),
    ('Sure! {"score": "4/5", "fully_resolved": null, "reason": "x"} done', 4),
    ('{"score": 3, "fully_resolved": fal', 3),
    ('**Reasoning:** fine\n\n**Result:** 5', 5),
])
def test_parser_accepts(raw, score):
    p = lj.parse_judge_output(raw, "answer")
    assert p["score"] == score and p["parse_status"] in ("ok", "regex")


@pytest.mark.parametrize("raw", ['{"score": 3.5}', '{"score": 6}', 'no json', '{"score": -1}', '{"score": true}'])
def test_parser_rejects(raw):
    assert lj.parse_judge_output(raw, "answer")["parse_status"] == "failed"


def test_parser_ctx_ids():
    p = lj.parse_judge_output('{"score": 4, "supporting_ids": ["[E1]", "E3"], "reason": "r"}', "ctx")
    assert p["supporting_ids"] == ["E1", "E3"]


class CountingJudge(lj.MockJudge):
    calls = 0

    def generate(self, requests):
        type(self).calls += len(requests)
        return super().generate(requests)


class GarbageJudge(lj.MockJudge):
    def generate(self, requests):
        return ["I cannot say" for _ in requests]


class FlakyJudge(lj.MockJudge):
    def generate(self, requests):
        outs = super().generate(requests)
        return [o if r.prompt.endswith(lj.RETRY_SUFFIX) else "garbage" for r, o in zip(requests, outs)]


def test_parse_failure_is_missing_not_zero(run_root, tmp_path):
    items = lj.collect_items(run_root, ["rag"])
    cache = lj.Cache(tmp_path / "cache.jsonl")
    res = lj.judge_items(items, GarbageJudge(), PROMPTS, SETTINGS, cache)
    judged = [r for r in res if not r["skip_reason"]][0]
    assert judged["answer_score"] is None and judged["answer_class"] is None
    assert judged["ctx_score"] is None and judged["parse_status"]["ctx"] == "failed"
    assert not cache.data


def test_single_retry_recovers(run_root):
    res = lj.judge_items(lj.collect_items(run_root, ["rag"]), FlakyJudge(), PROMPTS, SETTINGS)
    assert all(r["ctx_score"] is not None for r in res)


def test_skips_keep_reason_and_run_ctx(run_root):
    res = {r["turn_id"]: r for r in lj.judge_items(lj.collect_items(run_root, ["rag"]), lj.MockJudge(), PROMPTS, SETTINGS)
           if r["session_id"] == "locomo_conv-1_s01"}
    assert res["q0000"]["skip_reason"] is None and res["q0000"]["answer_score"] == 0
    assert res["q0001"]["skip_reason"] == "abstain" and res["q0001"]["answer_score"] == 0
    assert res["q0002"]["skip_reason"] == "no_answer" and res["q0002"]["parse_status"]["answer"] == "skipped"
    assert all(r["ctx_score"] is not None for r in res.values())


def test_resume_skips_cached(run_root, tmp_path):
    items = lj.collect_items(run_root, ["rag", "episodic"])
    CountingJudge.calls = 0
    r1 = lj.judge_items(items, CountingJudge(), PROMPTS, SETTINGS, lj.Cache(tmp_path / "c.jsonl"))
    first = CountingJudge.calls
    assert first > 0
    r2 = lj.judge_items(items, CountingJudge(), PROMPTS, SETTINGS, lj.Cache(tmp_path / "c.jsonl"))
    assert CountingJudge.calls == first
    assert all(all(r["cache_hit"].values() for r in [x]) or x["skip_reason"] for x in r2)
    assert [x["ctx_score"] for x in r1] == [x["ctx_score"] for x in r2]


def test_shards_stable_disjoint_cover(run_root):
    items = lj.collect_items(run_root, ["rag", "episodic", "mem1"])
    parts = [lj.select_shard(items, (i, 3)) for i in range(3)]
    ids = [x["item_id"] for p in parts for x in p]
    assert sorted(ids) == sorted(x["item_id"] for x in items) and len(ids) == len(set(ids))
    assert [x["item_id"] for x in lj.select_shard(items, (1, 3))] == [x["item_id"] for x in parts[1]]
    assert lj.parse_shard("1/2") == (1, 2)


def test_context_truncation_drops_lowest_ranked():
    ctx = [{"id": f"m{k}", "rank": k, "text": " ".join(["w"] * 100)} for k in (3, 1, 2)]
    used, truncated = lj.select_context(ctx, 200)
    assert [u["id"] for u in used] == ["m1"] and truncated
    used, truncated = lj.select_context(ctx, 10_000)
    assert [u["id"] for u in used] == ["m1", "m2", "m3"] and not truncated


def test_prompt_hash_changes_with_rubric(tmp_path):
    d = tmp_path / "p"
    shutil.copytree(lj.PROMPT_DIR, d)
    assert lj.PromptSet.load(d).hashes == PROMPTS.hashes
    (d / "locomo_answer_v1.md").write_text("changed", encoding="utf-8")
    changed = lj.PromptSet.load(d).hashes
    assert changed["answer"] != PROMPTS.hashes["answer"] and changed["ctx"] == PROMPTS.hashes["ctx"]


def test_cache_key_depends_on_prompt_hash(tmp_path):
    d = tmp_path / "p"
    shutil.copytree(lj.PROMPT_DIR, d)
    (d / "locomo_answer_v1.md").write_text("changed", encoding="utf-8")
    other = lj.PromptSet.load(d)
    j = lj.MockJudge()
    assert lj.cache_key(j, PROMPTS, "answer", {"a": 1}) != lj.cache_key(j, other, "answer", {"a": 1})


def test_derived_classes_follow_cutoffs():
    assert [lj.answer_class(s, SETTINGS) for s in range(6)] == ["incorrect"] * 2 + ["partial"] * 2 + ["correct"] * 2
    assert [lj.ctx_class(s, SETTINGS) for s in (0, 1, 2, 3, 4, 5)] == \
        ["not_answerable"] * 2 + ["partial"] * 2 + ["answerable"] * 2
    assert lj.answer_class(None, SETTINGS) is None


def test_supporting_ids_map_back_and_outputs(run_root, tmp_path):
    before = tree_hash(run_root)
    items = lj.collect_items(run_root, ["episodic"])
    res = lj.judge_items(items, lj.MockJudge(), PROMPTS, SETTINGS, lj.Cache(tmp_path / "out" / "cache.jsonl"))
    r = next(x for x in res if x["turn_id"] == "q0000")
    assert all(i.startswith("refl_") for i in r["ctx_supporting_ids"])
    info = lj.build_run_info(res, lj.MockJudge(), PROMPTS, SETTINGS, "test")
    lj.write_outputs(tmp_path / "out", res, info)
    assert (tmp_path / "out" / "items.jsonl").exists() and info["prompt_hashes"]["answer"]
    assert info["counts"]["skipped_by_reason"] == {"abstain": 2, "no_answer": 2} and info["cutoffs_sha256"]
    assert tree_hash(run_root) == before
    with pytest.raises(ValueError):
        lj.assert_outside(run_root / "raw", [run_root])
    lj.assert_outside(tmp_path / "out", [run_root])


def test_prompt_v2_loads_blind_and_differs(run_root):
    v2 = lj.PromptSet.for_version("v2")
    assert v2.version == "locomo_judge_prompts_v2"
    assert all(v2.hashes[k] != PROMPTS.hashes[k] for k in ("answer", "ctx", "fewshot"))
    forbidden = re.compile(r"\b(rag|episodic|mem1|refl|epi|is_state|seed\d*)\b|full_benchmark|/home/", re.I)
    for it in lj.collect_items(run_root, ["rag", "episodic", "mem1"]):
        for text in (lj.build_answer_prompt(it, v2), lj.build_context_prompt(it, v2, 3000)[0]):
            assert not forbidden.search(text)
    res = lj.judge_items(lj.collect_items(run_root, ["rag"]), lj.MockJudge(), v2, SETTINGS)
    assert all(r["ctx_score"] is not None for r in res)


def test_prompt_v3_quote_parsing_and_ctx_only(run_root):
    v3 = lj.PromptSet.for_version("v3")
    assert v3.version == "locomo_judge_prompts_v3" and v3.hashes["answer"] == lj.PromptSet.for_version("v2").hashes["answer"]
    assert v3.hashes["ctx"] != lj.PromptSet.for_version("v2").hashes["ctx"]
    p = lj.parse_judge_output('{"quote": "bought it yesterday", "supporting_ids": ["E2"], "score": 5}', "ctx")
    assert p["score"] == 5 and p["quote"] == "bought it yesterday" and p["supporting_ids"] == ["E2"]
    res = lj.judge_items(lj.collect_items(run_root, ["rag"]), lj.MockJudge(), v3, SETTINGS, calls=("ctx",))
    assert all(r["ctx_score"] is not None and r["parse_status"]["answer"] in ("skipped", "not_run") for r in res)
    assert all(r["answer_score"] is None for r in res if not r["skip_reason"])
