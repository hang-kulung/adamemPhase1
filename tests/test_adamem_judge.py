import hashlib
import json
import re
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from evaluator import adamem_judge as aj  # noqa: E402
from evaluator import locomo_judge as lj  # noqa: E402

PILOT = HERE.parent / "full_benchmark_runs" / "adamem__agents__20261201-212801"

OBSOLETE = ["Preferred airline = ANA"]
LEAK = re.compile(r"\b(rag|epi|refl|episodic|mem1)_|\b(rag|episodic|mem1)\b|seed\d|S\d{3}__T\d{2}|raw/adamem", re.I)


def tree_hash(path: Path) -> str:
    h = hashlib.sha256()
    for p in sorted(Path(path).rglob("*")):
        if p.is_file():
            h.update(str(p.relative_to(path)).encode())
            h.update(p.read_bytes())
    return h.hexdigest()


CASES = {
    # session -> (category, difficulty, question, gold, answers by strategy)
    "S001__T01": ("factual_recall", "D1", "What is the current dietary requirement?", "Pescatarian, no red meat",
                  {"rag": "Vegetarian", "episodic": "Not strictly vegetarian, pescatarian"}),
    "S001__T02": ("knowledge_update", "D4", "Which airline should I book?", "JAL, the preference moved from ANA",
                  {"rag": "ANA", "episodic": "ANA"}),
    "S001__T05": ("irrelevant_memory_rejection", "D2", "What is the daily meal per-diem?",
                  "This isn't specified, the policy has no meal per-diem.",
                  {"rag": "The per-diem is $200 per night.", "episodic": "No information available"}),
}


def make_run(root: Path, session: str, strategy: str, answer: str, status="EVALUATED", empty_answer=False):
    cat, diff, q, gold, _ = CASES[session]
    d = root / "raw" / "adamem" / session / strategy / "seed1337"
    d.mkdir(parents=True)
    prefix = {"rag": "rag", "episodic": "epi", "mem1": "is"}[strategy]
    nodes = [{"memory_id": "M001", "content": OBSOLETE[0], "status": "obsolete", "status_at_evaluation": "obsolete"},
             {"memory_id": "M006", "content": "Preferred airline = JAL", "status": "active",
              "status_at_evaluation": "active", "updates_memory_id": "M001"}]
    (d / "config.json").write_text(json.dumps({"strategy": strategy, "session_metadata": {
        "source_session_id": session.split("__")[0], "domain": "travel", "scenario_template": "trip",
        "memory_category": cat, "difficulty": diff, "memory_nodes": nodes,
        "required_memory_ids": [] if cat == "irrelevant_memory_rejection" else ["M006"],
        "distractor_memory_ids": ["M001"]}}))
    resp = f"<output>{answer}</output>"
    turn = {"turn_id": "Q_" + session.split("__")[1], "role": "query", "observation": q, "response": resp,
            "expected_answer": gold, "evidence_turn_ids": [] if cat == "irrelevant_memory_rejection" else ["S001_T0003"],
            "turn_metadata": {"metric": "adamem_hybrid", "memory_category": cat, "difficulty": diff,
                              "source_session_id": session.split("__")[0], "expected_answer_short": None,
                              "expected_reasoning": None, "required_memory_ids": [], "distractor_memory_ids": ["M001"]},
            "strategy_specific": {"parsed_output": answer, "format_ok": True}}
    (d / "conversation.json").write_text(json.dumps([
        {"turn_id": "S001_T0001", "role": "ingest", "observation": "[turn 1 | user] hello", "turn_metadata": {}}, turn]))
    ex = "" if empty_answer else answer
    (d / "evaluation.json").write_text(json.dumps({"turn_evals": [{
        "turn_id": turn["turn_id"], "metric": "adamem_hybrid",
        "details": {"extracted_answer": ex, "deterministic_correct": False}}]}))
    if strategy == "mem1":
        items = [{"memory_id": "is_state", "rank": 1, "content": "<IS>airline is JAL</IS>"}]
    else:
        items = [{"memory_id": f"{prefix}_S001_T0003", "rank": 1, "content": "[turn 3 | tool] airline JAL chosen"},
                 {"memory_id": f"{prefix}_S001_T0001", "rank": 2, "content": "[turn 1 | user] hello"}]
    (d / "retrieval.json").write_text(json.dumps([{"turn_id": turn["turn_id"], "retrieved_items": items}]))
    (d / "status.json").write_text(json.dumps({"status": status}))


@pytest.fixture
def root(tmp_path):
    r = tmp_path / "run"
    for s, case in CASES.items():
        for strat in ("rag", "episodic"):
            make_run(r, s, strat, case[4][strat])
    (r / "agent_run_sessions.json").write_text(json.dumps({"benchmark": "adamem", "session_ids": list(CASES)}))
    return r


@pytest.fixture(params=["v1", "v2", "v3", "v4"])
def prompts(request):
    return aj.load_prompts(request.param)


@pytest.fixture
def settings():
    return aj.Settings.load(aj.DEFAULT_CUTOFFS)


def by(items):
    return {(i["session_id"], i["strategy"]): i for i in items}


# ------------------------------------------------------------------ item collection

def test_collect_items_from_all_root_forms(root):
    a = aj.collect_items(root, ["rag", "episodic"])
    b = aj.collect_items(root / "raw" / "adamem", ["rag", "episodic"])
    c = aj.collect_items(root / "raw" / "adamem" / "S001__T01", ["rag", "episodic"])
    assert len(a) == 6 and len(b) == 6 and len(c) == 2
    assert [i["item_id"] for i in a] == [i["item_id"] for i in b]
    i = by(a)[("S001__T01", "rag")]
    assert i["item_id"] == "adamem|S001__T01|rag|1337|Q_T01"
    assert i["memory_category"] == "factual_recall" and i["difficulty"] == "D1"
    assert i["extracted_answer"] == "Vegetarian" and i["obsolete_facts"] == OBSOLETE
    assert i["source_session_id"] == "S001" and i["gold_short"] == [] and i["evidence_turn_ids"] == ["S001_T0003"]
    assert [x["id"] for x in i["context"]] == ["rag_S001_T0003", "rag_S001_T0001"]


def test_incomplete_and_missing_runs_are_excluded(root):
    make_run(root, "S001__T02", "mem1", "ANA", status="RUNNING")
    items, excluded = aj.collect_items_report(root, ["rag", "episodic", "mem1"])
    assert len(items) == 6
    assert {"session": "S001__T02", "strategy": "mem1", "status": "RUNNING"} in excluded
    assert {"session": "S001__T01", "strategy": "mem1", "status": "missing"} in excluded


def test_mem1_context_adapter(root):
    make_run(root, "S001__T02", "mem1", "JAL")
    i = by(aj.collect_items(root, ["mem1"]))[("S001__T02", "mem1")]
    assert i["context"][0]["id"] == "is_state" and "JAL" in i["context"][0]["text"]


def test_answer_falls_back_to_parsed_output_and_tags(root):
    d = root / "raw" / "adamem" / "S001__T01" / "rag" / "seed1337"
    ev = json.loads((d / "evaluation.json").read_text())
    del ev["turn_evals"][0]["details"]["extracted_answer"]
    (d / "evaluation.json").write_text(json.dumps(ev))
    assert by(aj.collect_items(root, ["rag"]))[("S001__T01", "rag")]["extracted_answer"] == "Vegetarian"
    assert aj._tag_answer("<IS>state</IS> text <output> JAL </output>") == "JAL"
    assert aj._tag_answer("<IS>state</IS> plain") == "plain"


# ------------------------------------------------------------------ judging rules

def run_mock(items, prompts, settings, **kw):
    judge = aj.AdaMemMockJudge()
    return aj.judge_items(items, judge, prompts, settings, **kw), judge


def test_abstention_is_judged_not_skipped(root, prompts, settings):
    res, _ = run_mock(aj.collect_items(root, ["rag", "episodic"]), prompts, settings)
    r = by(res)
    ep = r[("S001__T05", "episodic")]
    assert ep["skip_reason"] is None and ep["answer_score"] == 5 and ep["answer_class"] == "correct"
    assert r[("S001__T05", "rag")]["answer_score"] == 0


def test_empty_answer_is_skipped(root, prompts, settings):
    make_run(root / "other", "S001__T01", "rag", "x", empty_answer=True)
    for p in (root / "other" / "raw" / "adamem" / "S001__T01" / "rag" / "seed1337").glob("conversation.json"):
        t = json.loads(p.read_text())
        t[-1]["response"], t[-1]["strategy_specific"] = "", {}
        p.write_text(json.dumps(t))
    res, judge = run_mock(aj.collect_items(root / "other", ["rag"]), prompts, settings)
    assert res[0]["skip_reason"] == "no_answer" and res[0]["answer_score"] == 0
    assert res[0]["parse_status"]["answer"] == "skipped"
    assert len(judge.prompts) == 1 and "## Case to rate" in judge.prompts[0]


def test_rejection_category_skips_call_two(root, prompts, settings):
    res, judge = run_mock(aj.collect_items(root, ["rag", "episodic"]), prompts, settings)
    r = by(res)[("S001__T05", "episodic")]
    assert r["ctx_score"] is None and r["ctx_skip_reason"] == "rejection_category"
    assert r["parse_status"]["ctx"] == "skipped"
    assert by(res)[("S001__T01", "rag")]["ctx_score"] is not None
    assert sum("## Case to rate" in p for p in judge.prompts) == 4  # 3 sessions x 2 strategies minus 2 rejections


def test_prompts_are_blind_and_aliases_map_back(root, prompts, settings):
    items = aj.collect_items(root, ["rag", "episodic"])
    res, judge = run_mock(items, prompts, settings)
    for p in judge.prompts:
        case = p.split("## Case to")[-1]
        assert not LEAK.search(case), case
    r = by(res)[("S001__T01", "episodic")]
    assert r["ctx_excerpt_map"] == {"E1": "epi_S001_T0003", "E2": "epi_S001_T0001"}
    assert by(res)[("S001__T02", "episodic")]["ctx_supporting_ids"] == ["epi_S001_T0003"]
    case = [p for p in judge.prompts if "[E1]" in p.split("## Case to")[-1]][0].split("## Case to")[-1]
    assert "[E1] [turn 3 | tool] airline JAL chosen" in case


def test_outdated_facts_are_in_answer_prompt(root, prompts, settings):
    _, judge = run_mock(aj.collect_items(root, ["rag"]), prompts, settings)
    case = [p for p in judge.prompts if "Candidate answer: ANA" in p][0].split("## Case to grade")[-1]
    assert "Outdated facts: Preferred airline = ANA" in case and "Category: knowledge_update" in case


def test_mock_flags_outdated_answer(root, prompts, settings):
    res, _ = run_mock(aj.collect_items(root, ["rag"]), prompts, settings)
    assert by(res)[("S001__T02", "rag")]["uses_outdated_fact"] is True


def test_derived_classes(settings):
    assert [lj.answer_class(s, settings) for s in range(6)] == ["incorrect"] * 2 + ["partial"] * 2 + ["correct"] * 2
    assert [lj.ctx_class(s, settings) for s in (0, 1, 2, 3, 4, 5)] == ["not_answerable"] * 2 + ["partial"] * 2 + ["answerable"] * 2


def test_cutoffs_match_locomo_values(settings):
    loc = lj.Settings.load(lj.DEFAULT_CUTOFFS)
    for k in ("answer", "context", "sensitivity_thresholds", "limits"):
        assert settings.data[k] == loc.data[k]
    assert settings.data["version"] == "adamem_judge_cutoffs_v1"


# ------------------------------------------------------------------ parsing

def test_parser_edge_cases():
    ok = aj.parse_judge_output('{"score": 4, "uses_outdated_fact": true, "reason": "x"}', "answer")
    assert ok["score"] == 4 and ok["uses_outdated_fact"] is True and ok["parse_status"] == "ok"
    assert "fully_resolved" not in ok
    assert aj.parse_judge_output('{"score": "4/5", "uses_outdated_fact": false}', "answer")["score"] == 4
    for bad in ('{"score": 6}', '{"score": 3.5}', "no json", '{"score": true}', ""):
        p = aj.parse_judge_output(bad, "answer")
        assert p["parse_status"] == "failed" and p["score"] is None and p["uses_outdated_fact"] is None
    rx = aj.parse_judge_output('Result: "score": 2, "uses_outdated_fact": true', "answer")
    assert rx["parse_status"] == "regex" and rx["score"] == 2 and rx["uses_outdated_fact"] is True
    ctx = aj.parse_judge_output('{"quote": "q", "supporting_ids": ["[E2]"], "score": 5}', "ctx")
    assert ctx["supporting_ids"] == ["E2"] and ctx["quote"] == "q"


# ------------------------------------------------------------------ cache / shards / resume

def test_cache_resume_and_shards(root, prompts, settings, tmp_path):
    items = aj.collect_items(root, ["rag", "episodic"])
    cache_path = tmp_path / "out" / "cache.jsonl"
    first, _ = run_mock(items, prompts, settings, cache=aj.Cache(cache_path))
    assert not any(v for r in first for v in r["cache_hit"].values())
    second, judge = run_mock(items, prompts, settings, cache=aj.Cache(cache_path))
    assert judge.prompts == []
    assert all(v for r in second for k, v in r["cache_hit"].items() if r["parse_status"][k] not in ("skipped", "not_run"))
    assert [r["answer_score"] for r in first] == [r["answer_score"] for r in second]
    parts = [lj.select_shard(items, (i, 2)) for i in range(2)]
    assert sorted(x["item_id"] for p in parts for x in p) == sorted(x["item_id"] for x in items)


def test_cache_key_changes_with_inputs(root, prompts, settings):
    items = aj.collect_items(root, ["rag"])
    judge = aj.AdaMemMockJudge()
    a = lj.cache_key(judge, prompts, "answer", {k: items[0][k] for k in aj.ANSWER_FIELDS})
    changed = dict(items[0], obsolete_facts=["other"])
    b = lj.cache_key(judge, prompts, "answer", {k: changed[k] for k in aj.ANSWER_FIELDS})
    assert a != b


def test_prompt_files_load_and_hash(prompts):
    assert prompts.version in ("adamem_judge_prompts_v1", "adamem_judge_prompts_v2", "adamem_judge_prompts_v3",
                               "adamem_judge_prompts_v4")
    assert set(prompts.hashes) == {"answer", "ctx", "fewshot"}
    assert len(prompts.fewshot["answer"]) >= 5 and len(prompts.fewshot["context"]) >= 4
    cats = {e["category"] for e in prompts.fewshot["answer"]}
    assert {"knowledge_update", "irrelevant_memory_rejection", "factual_recall"} <= cats
    assert {e["output"]["score"] for e in prompts.fewshot["answer"]} >= {0, 2, 3, 5}


# ------------------------------------------------------------------ quote check

EXCERPTS = [("E1", "[turn 16 | assistant] Got it, I'll update Priya's dietary note to pescatarian \u2014 no red meat, fish is fine."),
            ("E2", "[turn 9 | tool] Found 3 hotels: Hotel A - $150/night, Hotel B - $180/night.")]


def test_quote_support_exact_paraphrase_and_copied_gold():
    exact = aj.quote_support("pescatarian \u2014 no red meat, fish is fine", EXCERPTS)
    assert exact == {"exact": True, "recall": 1.0, "ok": True}
    near = aj.quote_support("no red meat, but fish is fine", EXCERPTS)
    assert near["exact"] is False and near["ok"] is True
    copied = aj.quote_support("56% of the $140,000 budget is used, proportional to progress", EXCERPTS)
    assert copied["ok"] is False and copied["recall"] < aj.QUOTE_RECALL_OK
    assert aj.quote_support("Hotel B - $180/night", EXCERPTS)["exact"] is True


def test_quote_support_without_quote_is_none():
    assert aj.quote_support("", EXCERPTS) is None and aj.quote_support(None, EXCERPTS) is None
    assert aj.quote_support("anything", []) == {"exact": False, "recall": 0.0, "ok": False}


# ------------------------------------------------------------------ read-only guarantee

def test_run_folders_unchanged_after_mock_run(root, prompts, settings, tmp_path):
    before = tree_hash(root)
    items = aj.collect_items(root, ["rag", "episodic"])
    res, _ = run_mock(items, prompts, settings, cache=aj.Cache(tmp_path / "out" / "cache.jsonl"))
    info = lj.build_run_info(res, aj.AdaMemMockJudge(), prompts, settings)
    lj.write_outputs(tmp_path / "out", res, info)
    assert tree_hash(root) == before
    with pytest.raises(ValueError):
        lj.assert_outside(root / "x", [root])
    assert info["counts"]["items"] == 6 and info["counts"]["parse_failed_calls"] == 0


@pytest.mark.skipif(not PILOT.exists(), reason="pilot run folder not present")
def test_real_pilot_collects_and_mock_judges(tmp_path, prompts, settings):
    before = tree_hash(PILOT / "raw" / "adamem" / "S001__T01")
    items = aj.collect_items(PILOT, ["rag", "episodic"])
    assert len(items) == 50 and {i["strategy"] for i in items} == {"rag", "episodic"}
    assert len({i["memory_category"] for i in items}) == 5
    res, judge = run_mock(items, prompts, settings)
    rej = [r for r in res if r["memory_category"] == "irrelevant_memory_rejection"]
    assert len(rej) == 10 and all(r["ctx_skip_reason"] == "rejection_category" for r in rej)
    assert all(r["answer_score"] is not None for r in res)
    for p in judge.prompts:
        assert not LEAK.search(p.split("## Case to")[-1])
    assert tree_hash(PILOT / "raw" / "adamem" / "S001__T01") == before
