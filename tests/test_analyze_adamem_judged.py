import json
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parent / "scripts"))
sys.path.insert(0, str(HERE))

import analyze_adamem_judged as an  # noqa: E402
import judge_adamem as judge_cli  # noqa: E402
from test_adamem_judge import tree_hash  # noqa: E402

PILOT = HERE.parent / "full_benchmark_runs" / "adamem__agents__20261201-212801"
TAG = "adamem_judge_mock-judge_adamem_judge_prompts_v1"

NODES = [
    {"memory_id": "M001", "content": "Preferred airline = ANA", "status": "obsolete", "status_at_evaluation": "obsolete",
     "introduced_turn": 1, "updated_turn": 3, "updates_memory_id": None},
    {"memory_id": "M003", "content": "Hotel cost cap = $200 per night", "status": "active", "status_at_evaluation": "active",
     "introduced_turn": 2, "updated_turn": None, "updates_memory_id": None},
    {"memory_id": "M006", "content": "Preferred airline = JAL (ANA unavailable)", "status": "active",
     "status_at_evaluation": "active", "introduced_turn": 3, "updated_turn": None, "updates_memory_id": "M001"}]
TASKS = {  # task -> (category, difficulty, question, gold, required, distractors, answers per strategy)
    "T01": ("knowledge_update", "D4", "Which airline should I book?", "JAL, the preference moved from ANA", ["M006"], ["M001"],
            {"rag": "ANA", "episodic": "JAL", "mem1": "JAL"}),
    "T02": ("factual_recall", "D1", "What is the hotel cap?", "$200 per night", ["M003"], [],
            {"rag": "$200 per night", "episodic": "$200", "mem1": "No information available"}),
    "T03": ("irrelevant_memory_rejection", "D2", "What is the meal per-diem?", "This isn't specified.", [], ["M003"],
            {"rag": "It is $50 per day.", "episodic": "No information available", "mem1": "Not specified"}),
}


def write(path: Path, obj):
    path.write_text(json.dumps(obj))


def build_run(root: Path, n_sources: int, strategies=("rag", "episodic"), running=()):
    sessions = []
    for i in range(1, n_sources + 1):
        sid = f"S{i:03d}"
        for task, (cat, diff, q, gold, req, dist, answers) in TASKS.items():
            session = f"{sid}__{task}"
            sessions.append(session)
            for strat in strategies:
                d = root / "raw" / "adamem" / session / strat / "seed1337"
                d.mkdir(parents=True)
                prefix = {"rag": "rag", "episodic": "epi", "mem1": "is"}[strat]
                write(d / "status.json", {"status": "RUNNING" if (session, strat) in running else "EVALUATED"})
                write(d / "config.json", {"strategy": strat, "_episodic_importance": {"rule_name": "heuristic_v1", "rule_sha256": "ab" * 32},
                                          "session_metadata": {"source_session_id": sid, "domain": "travel", "scenario_template": "trip",
                                                               "memory_category": cat, "difficulty": diff, "memory_nodes": NODES,
                                                               "required_memory_ids": req, "distractor_memory_ids": dist}})
                ingest = [{"turn_id": f"{sid}_T000{n}", "role": "ingest", "observation": f"[turn {n} | user] text {n}",
                           "turn_metadata": {"source_memory_ids": [m["memory_id"] for m in NODES if m["introduced_turn"] == n]}}
                          for n in (1, 2, 3)]
                ans = answers[strat]
                query = {"turn_id": f"Q_{task}", "role": "query", "observation": q, "response": f"<output>{ans}</output>",
                         "expected_answer": gold,
                         "turn_metadata": {"memory_category": cat, "difficulty": diff, "source_session_id": sid,
                                           "expected_answer_short": None, "expected_reasoning": None,
                                           "required_memory_ids": req, "distractor_memory_ids": dist},
                         "strategy_specific": {"parsed_output": ans, "format_ok": True, "prompt_tokens": 100, "completion_tokens": 5}}
                write(d / "conversation.json", ingest + [query])
                rej = cat == "irrelevant_memory_rejection"
                write(d / "evaluation.json", {"turn_evals": [{
                    "turn_id": query["turn_id"], "metric": "adamem_hybrid", "details": {"extracted_answer": ans, "deterministic_correct": ans == gold},
                    "retrieval": None if rej else {"precision": 0.5, "recall": 1.0, "mrr": 0.5}}]})
                if strat == "mem1":
                    items = [{"memory_id": "is_state", "rank": 1, "content": "<IS>airline JAL hotel cap 200</IS>"}]
                else:
                    items = [{"memory_id": f"{prefix}_{sid}_T0001", "rank": 1, "score": 0.9, "content": "[turn 1 | user] text 1",
                              "source_turn_ids": [f"{sid}_T0001"]},
                             {"memory_id": f"{prefix}_{sid}_T0003", "rank": 2, "score": 0.8, "content": "[turn 3 | user] airline JAL",
                              "source_turn_ids": [f"{sid}_T0003"]}]
                    if strat == "episodic":
                        items.append({"memory_id": f"refl_{sid}_T0003", "rank": 3, "score": 0.5, "is_reflection": True,
                                      "content": "summary hotel cap 200", "source_turn_ids": [f"{sid}_T0002"]})
                write(d / "retrieval.json", [{"turn_id": query["turn_id"], "retrieved_items": items}])
                writes = [{"turn_id": t["turn_id"], "memory_id": f"{prefix}_{t['turn_id']}", "strategy_specific":
                           {"source_turn_id": t["turn_id"], "importance": 3.0 + n}} for n, t in enumerate(ingest)]
                if strat == "episodic":
                    writes.append({"turn_id": f"{sid}_T0003", "memory_id": f"refl_{sid}_T0003", "strategy_specific": {"importance": 4.0}})
                if strat == "mem1":
                    writes = [{"turn_id": t["turn_id"], "memory_id": "is_state", "strategy_specific":
                               {"state_token_count": 50, "format_ok": True}} for t in ingest]
                write(d / "writes.json", writes)
                write(d / "timings.json", {"total_ms": 1000.0 * (n_sources if False else 1), "per_turn": [
                    {"turn_id": t["turn_id"], "retrieval_latency_ms": 0.0, "generation_latency_ms": 0.0, "write_latency_ms": 10.0,
                     "total_turn_ms": 10.0} for t in ingest] + [{"turn_id": query["turn_id"], "retrieval_latency_ms": 5.0,
                                                                 "generation_latency_ms": 100.0, "write_latency_ms": 0,
                                                                 "total_turn_ms": 110.0}]})
    write(root / "agent_run_sessions.json", {"benchmark": "adamem", "session_ids": sessions})
    return root


def judge(root, tmp_path, *strategies):
    judge_cli.main(["--root", str(root), "--out", str(tmp_path / "out"), "--mock", "--strategies", *strategies])
    return tmp_path / "out" / TAG


def analyze(root, jdir, tmp_path, *strategies, out=None):
    out = out or tmp_path / "ana"
    assert an.main(["--root", str(root), "--judge-dir", str(jdir), "--out", str(out), "--strategies", *strategies]) == 0
    return (out / "analysis_adamem_judged.txt").read_text(), out


@pytest.fixture
def run3(tmp_path):
    return build_run(tmp_path / "run", 3, ("rag", "episodic", "mem1"))


def test_all_sections_with_three_strategies(run3, tmp_path, capsys):
    jdir = judge(run3, tmp_path, "rag", "episodic", "mem1")
    text, out = analyze(run3, jdir, tmp_path, "rag", "episodic", "mem1")
    capsys.readouterr()
    for h in ("== A.", "== B.", "== C.", "== D.", "== E.", "== E2.", "== F.", "== G.", "== H."):
        assert h in text, h
    assert "SMOKE-SIZE: 3 source sessions" in text and "n/a: no run" not in text
    assert "rag vs episodic" in text and "rag vs mem1" in text and "episodic vs mem1" in text
    assert "[mem1] format_ok queries" in text and "[episodic] importance mean" in text and "[rag] required evidence retrieved" in text
    assert (out / "analysis_adamem_judged.json").exists() and (out / "questions_merged.csv").exists()
    rows = (out / "questions_merged.csv").read_text().splitlines()
    assert len(rows) == 1 + 27


def test_missing_mem1_is_reported_as_no_run(tmp_path, capsys):
    root = build_run(tmp_path / "run", 3)
    jdir = judge(root, tmp_path, "rag", "episodic")
    text, _ = analyze(root, jdir, tmp_path, "rag", "episodic", "mem1")
    capsys.readouterr()
    assert "mem1: n/a: no run" in text and "[mem1] n/a: no run" in text


def test_scope_excludes_tasks_incomplete_for_any_strategy(tmp_path, capsys):
    root = build_run(tmp_path / "run", 3, running={("S002__T01", "episodic")})
    jdir = judge(root, tmp_path, "rag", "episodic")
    text, out = analyze(root, jdir, tmp_path, "rag", "episodic")
    capsys.readouterr()
    assert "excluded (not EVALUATED for all compared): 1 ['S002__T01#1337']" in text
    assert len((out / "questions_merged.csv").read_text().splitlines()) == 1 + 16


def test_stale_section_uses_decisive_cases_only(run3, tmp_path, capsys):
    jdir = judge(run3, tmp_path, "rag", "episodic")
    text, _ = analyze(run3, jdir, tmp_path, "rag", "episodic")
    capsys.readouterr()
    rag = text.split("[rag] tasks=")[1].split("\n")[0]
    # rag answers ANA on the knowledge update in all 3 sources, JAL-free elsewhere: 3 obsolete decisive, factual task is not applicable
    assert "obsolete=3" in rag and "not_applicable=" in rag
    assert "stale rate among decisive (obsolete or both): 1.00 (n=3)" in text
    assert "episodic] tasks=" in text.replace("[", "]") or "[episodic] tasks=" in text


def test_analysis_is_deterministic_and_leaves_runs_unchanged(run3, tmp_path, capsys):
    jdir = judge(run3, tmp_path, "rag", "episodic")
    before = tree_hash(run3)
    a, _ = analyze(run3, jdir, tmp_path, "rag", "episodic", out=tmp_path / "a1")
    b, _ = analyze(run3, jdir, tmp_path, "rag", "episodic", out=tmp_path / "a2")
    capsys.readouterr()
    assert a == b and tree_hash(run3) == before
    with pytest.raises(ValueError):
        an.main(["--root", str(run3), "--judge-dir", str(jdir), "--out", str(run3 / "inside")])


def test_full_size_banner_with_many_sources(tmp_path, capsys):
    root = build_run(tmp_path / "run", 10, ("rag",))
    jdir = judge(root, tmp_path, "rag")
    text, _ = analyze(root, jdir, tmp_path, "rag")
    capsys.readouterr()
    assert "FULL-SIZE: 10 source sessions" in text and "n/a: fewer than two strategies with runs" in text


# ------------------------------------------------------------------ unit tests

def row(**kw):
    base = {"category": "factual_recall", "answer": "x", "answer_score": 5, "answer_class": "correct", "ctx_score": 5,
            "ctx_class": "answerable", "format_ok": True, "uses_outdated": False, "stale": "current", "source": "S1"}
    return {**base, **kw}


@pytest.mark.parametrize("kw,expected", [
    ({}, "correct_with_evidence"),
    ({"ctx_class": "not_answerable"}, "correct_without_evidence"),
    ({"answer_class": "incorrect", "answer_score": 0}, "evidence_present_wrong"),
    ({"answer_class": "incorrect", "answer_score": 0, "ctx_class": "partial", "stale": "neither"}, "evidence_missing_wrong"),
    ({"answer": "No information available", "answer_class": "incorrect", "answer_score": 0}, "evidence_present_abstained"),
    ({"answer": "Not mentioned", "answer_class": "incorrect", "answer_score": 0, "ctx_class": "not_answerable"}, "evidence_missing_abstained"),
    ({"answer_class": "incorrect", "answer_score": 0, "uses_outdated": True}, "stale_memory_use"),
    ({"answer_class": "incorrect", "answer_score": 1, "stale": "obsolete", "uses_outdated": None}, "stale_memory_use"),
    ({"answer_class": "correct", "uses_outdated": True}, "correct_with_evidence"),
    ({"category": "irrelevant_memory_rejection", "ctx_score": None, "ctx_class": None, "answer": "No information"}, "correct_rejection"),
    ({"category": "irrelevant_memory_rejection", "ctx_score": None, "answer_class": "incorrect", "answer_score": 0}, "rejection_failure"),
    ({"format_ok": False}, "format_failure"),
    ({"answer_score": None}, "unjudged"),
    ({"ctx_score": None}, "unjudged"),
])
def test_classify(kw, expected):
    assert an.classify(row(**kw)) == expected


def test_unverified_quote_lines_are_reported(run3, tmp_path, capsys):
    jdir = judge(run3, tmp_path, "rag", "episodic")
    text, out = analyze(run3, jdir, tmp_path, "rag", "episodic")
    capsys.readouterr()
    assert "ctx score>=4 with a quote not found in the excerpts" in text
    assert "evidence_present_wrong with an unverified context quote" in text
    assert "quote_ok" in (out / "questions_merged.csv").read_text().splitlines()[0]


def test_clusters_are_keyed_by_source_session():
    rs = [row(source="S1"), row(source="S1"), row(source="S2")]
    c = an.clusters_of(rs, lambda r: 1)
    assert {k: len(v) for k, v in c.items()} == {"S1": 2, "S2": 1}


def test_decisive_excludes_neither_and_not_applicable():
    rs = [row(stale=s) for s in ("current", "obsolete", "both", "neither", "not_applicable")]
    assert [r["stale"] for r in an.decisive(rs)] == ["current", "obsolete", "both"]


@pytest.mark.skipif(not PILOT.exists(), reason="pilot run folder not present")
def test_real_pilot_with_mock_judge(tmp_path, capsys):
    jdir = judge(PILOT, tmp_path, "rag", "episodic")
    before = tree_hash(PILOT / "raw" / "adamem" / "S001__T01")
    text, out = analyze(PILOT, jdir, tmp_path, "rag", "episodic", "mem1")
    capsys.readouterr()
    assert "SMOKE-SIZE: 5 source sessions" in text and "mem1: n/a: no run" in text
    for h in ("== B.", "== D.", "== E2.", "== H."):
        assert h in text
    assert len((out / "questions_merged.csv").read_text().splitlines()) == 1 + 50
    assert tree_hash(PILOT / "raw" / "adamem" / "S001__T01") == before
