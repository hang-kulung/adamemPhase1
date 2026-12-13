"""Phase 4 tests for scripts/analyze_mab_judged.py (mock judge, no real model)."""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parent / "scripts"))
sys.path.insert(0, str(HERE))

import analyze_mab_judged as aa  # noqa: E402
import judge_mab as cli  # noqa: E402
from test_mab_judge import _hash_tree, _make_run  # noqa: E402

TAG = "mab_judge_mock-judge_mab_judge_prompts_v1"
SESSION = "mab_fc_sh_6k_r0"
SECTIONS = [
    "== A. COVERAGE AND VALIDITY ==",
    "== B. CORRECTNESS",
    "== C. PAIRED COMPARISON ==",
    "== D. EVIDENCE AND CONFLICT HANDLING ==",
    "== E. FAILURE TAXONOMY",
    "== F. EFFICIENCY ==",
    "== G. STRATEGY-SPECIFIC ==",
    "== H. REVIEW LISTS",
]


def judge_dir(tmp_path: Path) -> Path:
    return tmp_path / "out" / TAG


def _judge(root: Path, tmp_path: Path, strategies=("rag", "episodic")) -> int:
    return cli.main(["--root", str(root), "--out", str(tmp_path / "out"), "--mock",
                     "--strategies", *strategies])


def _analyze(root: Path, tmp_path: Path, strategies=("rag", "episodic", "mem1"),
             out: Path = None, evidence: str = None) -> int:
    cmd = ["--root", str(root), "--judge-dir", str(judge_dir(tmp_path)),
           "--strategies", *strategies, "--out", str(out or tmp_path / "analysis")]
    if evidence:
        cmd += ["--evidence", evidence]
    return aa.main(cmd)


def _read(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def test_end_to_end_prints_all_sections(tmp_path):
    root = _make_run(tmp_path)
    shutil.rmtree(root / "raw" / "memoryagentbench" / SESSION / "mem1")
    before = _hash_tree(root)
    assert _judge(root, tmp_path) == 0
    assert _analyze(root, tmp_path) == 0

    out = tmp_path / "analysis"
    text = _read(out / "analysis_mab_judged.txt")
    for header in SECTIONS:
        assert header in text
    assert "mem1: n/a: no run" in text and "[mem1] n/a: no run" in text
    assert "NOT comparable to published MemoryAgentBench results" in text
    assert "independent contexts=1" in text

    assert (out / "analysis_mab_judged.json").exists()
    assert "strategy,session" in _read(out / "questions_merged.csv")
    assert _hash_tree(root) == before


def test_output_inside_run_root_is_rejected(tmp_path):
    root = _make_run(tmp_path)
    _judge(root, tmp_path)
    with pytest.raises(ValueError):
        aa.main(["--root", str(root), "--judge-dir", str(judge_dir(tmp_path)),
                 "--strategies", "rag", "episodic", "--out", str(root / "inside")])


def test_mem1_fixture_is_rendered(tmp_path):
    root = _make_run(tmp_path)
    assert _judge(root, tmp_path, ("rag", "episodic", "mem1")) == 0
    assert _analyze(root, tmp_path, ("rag", "episodic", "mem1")) == 0
    text = _read(tmp_path / "analysis" / "analysis_mab_judged.txt")
    assert "[mem1]" in text
    assert "[mem1] n/a: no run" not in text and "mem1: n/a: no run" not in text
    assert "state tokens" in text


def test_deterministic_rerun(tmp_path):
    root = _make_run(tmp_path)
    _judge(root, tmp_path)
    assert _analyze(root, tmp_path, out=tmp_path / "a1") == 0
    assert _analyze(root, tmp_path, out=tmp_path / "a2") == 0
    first = _read(tmp_path / "a1" / "analysis_mab_judged.txt")
    second = _read(tmp_path / "a2" / "analysis_mab_judged.txt")
    assert first == second


def test_json_summary_keys(tmp_path):
    root = _make_run(tmp_path)
    _judge(root, tmp_path)
    _analyze(root, tmp_path, ("rag", "episodic"))
    data = json.loads(_read(tmp_path / "analysis" / "analysis_mab_judged.json"))
    for key in ("coverage", "correctness", "pairs", "taxonomy", "disagreements"):
        assert key in data
    assert set(data["correctness"]) == {"rag", "episodic"}


def test_bootstrap_is_fixed_seed_and_bounded():
    values = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0]
    assert aa.BOOTSTRAP_SEED == 1337
    assert aa.bootstrap_ci(values) == aa.bootstrap_ci(values)
    lo, hi = aa.bootstrap_ci(values)
    assert 0.0 <= lo <= hi <= 5.0
    assert aa.bootstrap_ci([]) == (None, None)


def test_classify_deterministic_evidence():
    correct = {"answer_score": 5, "answer_class": "correct"}
    assert aa.classify({**correct, "gold_in_context": True}, "deterministic") == "correct_with_evidence"
    assert aa.classify({**correct, "gold_in_context": False}, "deterministic") == "correct_without_evidence"
    wrong = {"answer_score": 0, "answer_class": "incorrect"}
    assert aa.classify({**wrong, "gold_in_context": True}, "deterministic") == "evidence_present_wrong"
    assert aa.classify({**wrong, "gold_in_context": False}, "deterministic") == "evidence_missing_wrong"
    abstain = {"answer_score": 0, "skip_reason": "abstain"}
    assert aa.classify({**abstain, "gold_in_context": True}, "deterministic") == "evidence_present_abstained"
    assert aa.classify({**abstain, "gold_in_context": False}, "deterministic") == "evidence_missing_abstained"


def test_answer_only_deterministic_analysis(tmp_path):
    root = _make_run(tmp_path)
    assert cli.main(["--root", str(root), "--out", str(tmp_path / "out"), "--mock",
                     "--strategies", "rag", "episodic", "--calls", "answer"]) == 0
    assert _analyze(root, tmp_path, ("rag", "episodic"), evidence="deterministic") == 0
    text = _read(tmp_path / "analysis" / "analysis_mab_judged.txt")
    assert "evidence mode: deterministic" in text
    data = json.loads(_read(tmp_path / "analysis" / "analysis_mab_judged.json"))
    assert data["evidence"] == "deterministic"
    assert data["taxonomy"]["rag"].get("unjudged", 0) == 0


def test_classify_rules():
    assert aa.classify({"format_ok": False}) == "format_failure"
    assert aa.classify({"format_ok": True, "answer_score": None}) == "unjudged"
    assert aa.classify({"answer_score": 0, "skip_reason": "no_answer"}) == "evidence_missing_abstained"
    abstain = {"answer_score": 0, "skip_reason": "abstain"}
    assert aa.classify({**abstain, "ctx_class": "answerable"}) == "evidence_present_abstained"
    assert aa.classify({**abstain, "ctx_class": "not_answerable"}) == "evidence_missing_abstained"
    correct = {"answer_score": 5, "answer_class": "correct", "ctx_score": 5}
    assert aa.classify({**correct, "ctx_class": "answerable"}) == "correct_with_evidence"
    assert aa.classify({**correct, "ctx_class": "partial"}) == "correct_without_evidence"
    wrong = {"answer_score": 0, "answer_class": "incorrect", "ctx_score": 0}
    assert aa.classify({**wrong, "ctx_class": "answerable"}) == "evidence_present_wrong"
    assert aa.classify({**wrong, "ctx_class": "not_answerable"}) == "evidence_missing_wrong"
