"""Phase 1 tests for the MAB judge module (no real model, no 96 MB run)."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from evaluator import locomo_judge as lj
from evaluator import mab_judge as mj

CHUNK0 = ("Here is a list of facts:\n"
          "0. The archivist was born in Lisbon. "
          "1. The archivist plays the lute. "
          "2. goaltender is associated with the sport of ice hockey. "
          "3. The capital of France is Paris. "
          "4.")
CHUNK1 = "The archivist plays the theorbo. 5. The capital of Portugal is Lisbon."

QUERIES = [
    {"tid": "q0000", "question": "What instrument does the archivist play?", "gold": "theorbo",
     "answer": "lute", "subset": "fc_sh", "category": "FC-single-hop", "parsed": "lute",
     "format_ok": True, "closed": True, "response": "<output>lute</output>",
     "success": False, "abstained": False, "extracted": "lute", "matched": None},
    {"tid": "q0001", "question": "What instrument does the archivist play?", "gold": "theorbo",
     "answer": "The archivist plays the theorbo.", "subset": "fc_sh", "category": "FC-single-hop",
     "parsed": "The archivist plays the theorbo.", "format_ok": True, "closed": True,
     "response": "<output>The archivist plays the theorbo.</output>", "success": True,
     "abstained": False, "extracted": "The archivist plays the theorbo.", "matched": "theorbo"},
    {"tid": "q0002", "question": "What instrument does the archivist play?", "gold": "theorbo",
     "answer": "There is no information available.", "subset": "fc_sh", "category": "FC-single-hop",
     "parsed": "There is no information available.", "format_ok": True, "closed": True,
     "response": "<output>There is no information available.</output>", "success": False,
     "abstained": True, "extracted": "There is no information available.", "matched": None},
    {"tid": "q0003", "question": "What instrument does the archivist play?", "gold": "theorbo",
     "answer": "", "subset": "fc_sh", "category": "FC-single-hop", "parsed": None,
     "format_ok": False, "closed": False, "response": "<output>", "success": False,
     "abstained": False, "extracted": "<output>", "matched": None},
    {"tid": "q0004", "question": "Which city is the birthplace of the person who plays the theorbo?",
     "gold": "Lisbon", "answer": "Portugal", "subset": "fc_mh", "category": "FC-multi-hop",
     "parsed": "Portugal", "format_ok": True, "closed": True, "response": "<output>Portugal</output>",
     "success": False, "abstained": False, "extracted": "Portugal", "matched": None},
]


def _write(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2), encoding="utf-8")


def _ingest_turns() -> list[dict]:
    return [
        {"turn_id": "C0000", "role": "ingest", "observation": CHUNK0,
         "turn_metadata": {"chunk_index": 0, "context_group_id": "ctx_test", "source_row_index": 0}},
        {"turn_id": "C0001", "role": "ingest", "observation": CHUNK1,
         "turn_metadata": {"chunk_index": 1, "context_group_id": "ctx_test", "source_row_index": 0}},
    ]


def _query_turns() -> list[dict]:
    turns = []
    for index, query in enumerate(QUERIES):
        turns.append({
            "turn_id": query["tid"], "role": "query", "observation": query["question"],
            "expected_answer": query["gold"], "category": query["category"],
            "turn_metadata": {
                "metric": "mab_match", "competency": "selective_forgetting",
                "subset": query["subset"], "context_len": 6000, "qa_index": index,
                "answers": [query["gold"]], "qa_pair_id": f"test_no{index}",
                "source": "synthetic_sh_6k" if query["subset"] == "fc_sh" else "synthetic_mh_6k",
                "source_row_index": 0, "context_group_id": "ctx_test",
                "benchmark_rule": mj.FACT_RULE,
            },
            "strategy_specific": {
                "parsed_output": query["parsed"], "format_ok": query["format_ok"],
                "closed_tag": query["closed"], "prompt_tokens": 100, "completion_tokens": 5,
            },
            "response": query["response"],
        })
    return turns


def _evaluations() -> list[dict]:
    evaluations = []
    for query in QUERIES:
        evaluations.append({
            "turn_id": query["tid"], "task_id": f"mab_fc_sh_6k_r0_{query['tid']}",
            "role": "query", "category": query["category"],
            "task_success": query["success"], "answer_accuracy": 1.0 if query["success"] else 0.0,
            "metric": "mab_match",
            "details": {
                "extracted_answer": query["extracted"], "gold_used": [query["gold"]],
                "matched_alias": query["matched"], "substring_exact_match": query["success"],
                "exact_match": False, "accuracy": 1.0 if query["success"] else 0.0,
                "success": query["success"], "success_lenient": query["success"],
                "content_hit": query["success"], "abstained": query["abstained"],
                "answer_tokens": len(query["answer"].split()) if query["answer"] else 0,
                "category": query["category"], "scoring_version": "mab_match_v1",
            },
            "judge": None, "retrieval": None,
        })
    return evaluations


def _retrieval(prefix: str, strategy: str) -> list[dict]:
    def item(turn: str, rank: int) -> dict:
        raw = {"memory_id": f"{prefix}_{turn}", "rank": rank,
               "content": CHUNK0 if turn == "C0000" else CHUNK1,
               "source_turn_ids": [turn]}
        if strategy == "episodic":
            raw.update({"is_reflection": False, "importance_score": 5.0})
        return raw

    records = []
    for query in QUERIES:
        tid = query["tid"]
        if tid in {"q0000", "q0001"}:
            # Deliberately reverse the retrieval ranks; the judge must use chunk order.
            items = [item("C0001", 1), item("C0000", 2)]
        elif tid == "q0004":
            items = [item("C0001", 1)]
        else:
            items = [item("C0000", 1)]
        records.append({"turn_id": tid, "retrieved_items": items,
                        "strategy_specific": {"similarity": "cosine"}})
    return records


def _mem1_retrieval() -> list[dict]:
    state = "State: the archivist plays the theorbo."
    return [{"turn_id": query["tid"],
             "retrieved_items": [{"memory_id": "is_state", "rank": 1, "content": state}],
             "strategy_specific": {"is_state_before": state}} for query in QUERIES]


def _make_run(tmp_path: Path, status: str = "EVALUATED") -> Path:
    run_root = Path(tmp_path) / "mab__test__20260101-000000"
    raw = run_root / "raw" / "memoryagentbench"
    session = "mab_fc_sh_6k_r0"
    _write(run_root / "agent_run_sessions.json", {"session_ids": [session]})
    for strategy, prefix in (("rag", "rag"), ("episodic", "epi"), ("mem1", "is_state")):
        seed = raw / session / strategy / "seed1337"
        _write(seed / "config.json", {"session_metadata": {
            "conv_id": "ctx_test", "source": "synthetic_sh_6k", "subset": "fc_sh",
            "context_len": 6000, "num_ingest": 2, "num_queries": len(QUERIES)}})
        _write(seed / "conversation.json", _ingest_turns() + _query_turns())
        _write(seed / "evaluation.json", {"turn_evals": _evaluations()})
        _write(seed / "retrieval.json", _mem1_retrieval() if strategy == "mem1" else _retrieval(prefix, strategy))
        _write(seed / "status.json", {"status": status})
    return run_root


def _prompts():
    return mj.load_prompts("v1")


def _settings():
    return mj.Settings.load(mj.DEFAULT_CUTOFFS)


def _hash_tree(root: Path) -> dict[str, str]:
    return {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(Path(root).rglob("*")) if p.is_file()}


def _find(items, strategy: str, tid: str) -> dict:
    return next(i for i in items if i["strategy"] == strategy and i["turn_id"] == tid)


def test_collect_items_all_root_forms(tmp_path):
    run_root = _make_run(tmp_path)
    raw = run_root / "raw" / "memoryagentbench"
    expected = None
    for root in (run_root, raw, raw / "mab_fc_sh_6k_r0"):
        items, excluded = mj.collect_items_report(root, ["rag", "episodic"])
        ids = {i["item_id"] for i in items}
        assert len(items) == 10
        assert excluded == []
        assert all(i["item_id"].startswith("mab|mab_fc_sh_6k_r0|") for i in items)
        expected = ids if expected is None else expected
        assert ids == expected


def test_item_fields_and_chunk_order(tmp_path):
    items, _ = mj.collect_items_report(_make_run(tmp_path), ["rag", "episodic"])
    item = _find(items, "rag", "q0000")
    assert item["item_id"] == "mab|mab_fc_sh_6k_r0|rag|1337|q0000"
    assert item["gold"] == "theorbo"
    assert item["gold_aliases"] == ["theorbo"]
    assert item["extracted_answer"] == "lute"
    assert item["subset"] == "fc_sh" and item["context_len"] == 6000
    assert [c["id"] for c in item["context"]] == ["rag_C0000", "rag_C0001"]
    assert [c["chunk_index"] for c in item["context"]] == [0, 1]
    assert _find(items, "rag", "q0002")["skip_reason"] == "abstain"
    empty = _find(items, "rag", "q0003")
    assert empty["skip_reason"] == "no_answer"
    assert empty["extracted_answer"] == ""
    assert empty["format_ok"] is False


def test_build_context_prompt_order_and_map(tmp_path):
    items, _ = mj.collect_items_report(_make_run(tmp_path), ["rag"])
    item = _find(items, "rag", "q0000")
    prompt, meta = mj.build_context_prompt(item, _prompts(), 100000)
    assert meta["n_used"] == 2
    assert meta["truncated"] is False and meta["over_budget"] is False
    assert meta["aliases"] == {"E1": "rag_C0000", "E2": "rag_C0001"}
    case = prompt.split("## Case to rate", 1)[1]
    assert "[E1] Here is a list of facts:" in case
    assert "[E2] The archivist plays the theorbo." in case
    assert case.index("[E1]") < case.index("[E2]")
    assert "rag_" not in prompt and "epi_" not in prompt


def test_context_budget_never_silent(tmp_path):
    items, _ = mj.collect_items_report(_make_run(tmp_path), ["rag"])
    item = _find(items, "rag", "q0000")
    prompt, meta = mj.build_context_prompt(item, _prompts(), 1)
    assert meta["n_used"] == 1
    assert meta["truncated"] is True
    assert meta["over_budget"] is True
    assert meta["aliases"] == {"E1": "rag_C0001"}
    case = prompt.split("## Case to rate", 1)[1]
    assert "[E1] The archivist plays the theorbo." in case and "[E2]" not in case

    judge = mj.MabMockJudge()
    results = mj.judge_items(items, judge, _prompts(), _settings(), batch_size=1, budget=1)
    q0000 = _find(results, "rag", "q0000")
    assert q0000["ctx_truncated"] == "items_dropped"
    assert q0000["n_ctx_items"] == 2 and q0000["n_ctx_items_used"] == 1
    q0002 = _find(results, "rag", "q0002")
    assert q0002["ctx_truncated"] == "over_budget"
    assert q0002["n_ctx_items_used"] == 1
    assert _find(results, "rag", "q0003")["ctx_truncated"] is None


def test_abstain_and_no_answer_skip_behavior(tmp_path):
    items, _ = mj.collect_items_report(_make_run(tmp_path), ["rag"])
    judge = mj.MabMockJudge()
    results = mj.judge_items(items, judge, _prompts(), _settings(), batch_size=1)

    abstained = _find(results, "rag", "q0002")
    assert abstained["skip_reason"] == "abstain"
    assert abstained["answer_score"] == 0 and abstained["answer_class"] == "incorrect"
    assert abstained["parse_status"]["answer"] == "skipped"
    assert abstained["parse_status"]["ctx"] == "ok"
    assert abstained["ctx_score"] is not None
    assert abstained["ctx_skip_reason"] is None

    empty = _find(results, "rag", "q0003")
    assert empty["skip_reason"] == "no_answer"
    assert empty["answer_score"] == 0
    assert empty["parse_status"]["answer"] == "skipped"
    assert empty["parse_status"]["ctx"] == "skipped"
    assert empty["ctx_score"] is None
    assert empty["ctx_skip_reason"] == "no_answer"

    correct = _find(results, "rag", "q0001")
    assert correct["answer_score"] == 5 and correct["answer_class"] == "correct"
    assert correct["parse_status"]["answer"] == "ok"
    assert correct["ctx_score"] == 5 and correct["ctx_class"] == "answerable"

    wrong = _find(results, "rag", "q0000")
    assert wrong["answer_score"] == 0
    assert wrong["uses_outdated_fact"] is False
    assert "rag_C0001" in wrong["ctx_supporting_ids"]
    assert wrong["ctx_excerpt_map"] == {"E1": "rag_C0000", "E2": "rag_C0001"}
    assert wrong["ctx_excerpts"] == [["E1", CHUNK0], ["E2", CHUNK1]]


def test_stub_diagnostics_and_outdated_prompt(tmp_path):
    def factory(run, conversation):
        def diagnose(turn_id, retrieved_items, answer):
            if turn_id == "q0000":
                return {"outdated_candidates": ["lute"], "answer_status": "outdated",
                        "conflict_status": "determined"}
            return {"outdated_candidates": [], "answer_status": "neither",
                    "conflict_status": "not_determined"}
        return diagnose

    items, _ = mj.collect_items_report(_make_run(tmp_path), ["rag"], diagnose=factory)
    q0000 = _find(items, "rag", "q0000")
    assert q0000["outdated_candidates"] == ["lute"]
    assert q0000["answer_status"] == "outdated"
    judge = mj.MabMockJudge()
    results = mj.judge_items(items, judge, _prompts(), _settings(), batch_size=1)
    assert _find(results, "rag", "q0000")["uses_outdated_fact"] is True
    assert _find(results, "rag", "q0001")["uses_outdated_fact"] is False
    prompt = next(p for p in judge.prompts if "Candidate answer: lute" in p)
    assert "Outdated values: lute" in prompt


def test_prompt_blindness(tmp_path):
    items, _ = mj.collect_items_report(_make_run(tmp_path), ["rag", "episodic"])
    judge = mj.MabMockJudge()
    results = mj.judge_items(items, judge, _prompts(), _settings(), batch_size=1)
    for prompt in judge.prompts:
        for forbidden in ("rag_", "epi_", "refl_", "seed1337", "memoryagentbench",
                          "raw/", "mab_fc_sh_6k_r0", "checkpoints"):
            assert forbidden not in prompt
    q0000 = _find(results, "rag", "q0000")
    assert q0000["ctx_excerpt_map"] == {"E1": "rag_C0000", "E2": "rag_C0001"}
    assert q0000["ctx_supporting_ids"] == ["rag_C0001"]


def test_parser_edge_cases():
    parsed = mj.parse_judge_output('{"score": 4, "uses_outdated_fact": true, "reason": "x"}', "answer")
    assert parsed["parse_status"] == "ok" and parsed["score"] == 4
    assert parsed["uses_outdated_fact"] is True
    assert mj.parse_judge_output("score: 4/5", "answer")["parse_status"] == "regex"
    assert mj.parse_judge_output('{"score": 3.5}', "answer")["score"] is None
    assert mj.parse_judge_output('{"score": 6}', "answer")["parse_status"] == "failed"
    assert mj.parse_judge_output('{"score": 0, "uses_outdated_fact": false}', "answer")["score"] == 0
    assert mj.parse_judge_output("garbage", "ctx")["parse_status"] == "failed"
    ctx = mj.parse_judge_output('{"score": 5, "supporting_ids": ["E1"], "reason": "x"}', "ctx")
    assert ctx["score"] == 5 and ctx["supporting_ids"] == ["E1"]
    assert mj.extract_uses_outdated('text "uses_outdated_fact": true text') is True


def test_cache_and_shards(tmp_path):
    items, _ = mj.collect_items_report(_make_run(tmp_path), ["rag"])
    judge = mj.MabMockJudge()
    cache = lj.Cache(tmp_path / "cache.jsonl")
    first = mj.judge_items(items, judge, _prompts(), _settings(), cache=cache, batch_size=1)
    second = mj.judge_items(items, judge, _prompts(), _settings(), cache=cache, batch_size=1)
    for before, after in zip(first, second):
        assert before["answer_score"] == after["answer_score"]
        if before["parse_status"]["answer"] in ("ok", "regex"):
            assert after["cache_hit"]["answer"] is True
        if before["parse_status"]["ctx"] in ("ok", "regex"):
            assert after["cache_hit"]["ctx"] is True
    shard0 = lj.select_shard(items, (0, 2))
    shard1 = lj.select_shard(items, (1, 2))
    assert {i["item_id"] for i in shard0} | {i["item_id"] for i in shard1} == {i["item_id"] for i in items}
    assert not ({i["item_id"] for i in shard0} & {i["item_id"] for i in shard1})
    assert lj.parse_shard("0/2") == (0, 2)
    with pytest.raises(ValueError):
        lj.parse_shard("2/2")
    fields = {"x": 1}
    key = lj.cache_key(judge, _prompts(), "answer", fields)
    assert key == lj.cache_key(judge, _prompts(), "answer", fields)
    assert key != lj.cache_key(judge, _prompts(), "answer", {"x": 2})


def test_derived_classes():
    settings = _settings()
    assert settings.data["version"] == "mab_judge_cutoffs_v1"
    assert settings.limits["ctx_token_budget"] == 26000
    assert settings.limits["default_batch_size"] == 2
    assert [lj.answer_class(s, settings) for s in (5, 4, 3, 2, 1, 0, None)] == [
        "correct", "correct", "partial", "partial", "incorrect", "incorrect", None]
    assert [lj.ctx_class(s, settings) for s in (5, 4, 3, 2, 1, 0, None)] == [
        "answerable", "answerable", "partial", "partial", "not_answerable", "not_answerable", None]


def test_run_folders_unchanged(tmp_path):
    run_root = _make_run(tmp_path)
    before = _hash_tree(run_root)
    items, _ = mj.collect_items_report(run_root, ["rag", "episodic"])
    mj.judge_items(items, mj.MabMockJudge(), _prompts(), _settings(), batch_size=1)
    assert _hash_tree(run_root) == before


def test_mem1_fixture(tmp_path):
    run_root = _make_run(tmp_path)
    items, _ = mj.collect_items_report(run_root, ["rag", "episodic", "mem1"])
    mem_items = [i for i in items if i["strategy"] == "mem1"]
    assert len(mem_items) == len(QUERIES)
    item = _find(mem_items, "mem1", "q0000")
    assert [c["id"] for c in item["context"]] == ["is_state"]
    assert item["context"][0]["chunk_index"] == 0
    judge = mj.MabMockJudge()
    results = mj.judge_items(mem_items, judge, _prompts(), _settings(), batch_size=1)
    assert _find(results, "mem1", "q0001")["ctx_score"] == 5
    assert _find(results, "mem1", "q0001")["ctx_supporting_ids"] == ["is_state"]
    assert _find(results, "mem1", "q0001")["ctx_excerpt_map"] == {"E1": "is_state"}
    for prompt in judge.prompts:
        assert "is_state" not in prompt


def test_excluded_missing_strategy(tmp_path):
    run_root = _make_run(tmp_path)
    items, excluded = mj.collect_items_report(run_root, ["rag", "episodic", "mem1", "missing"])
    assert len(items) == 15
    assert any(e["strategy"] == "missing" and e["status"] == "missing" for e in excluded)


def test_failed_status_is_excluded(tmp_path):
    run_root = _make_run(tmp_path / "failed", status="FAILED")
    items, excluded = mj.collect_items_report(run_root, ["rag", "episodic"])
    assert items == []
    assert {e["status"] for e in excluded} == {"FAILED"}
