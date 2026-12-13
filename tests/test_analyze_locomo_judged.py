import json
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
for p in (REPO, REPO / "scripts", HERE):
    sys.path.insert(0, str(p))

import analyze_locomo_judged as ana  # noqa: E402
import judge_locomo as cli  # noqa: E402
from evaluator import judge_stats as st  # noqa: E402
from test_locomo_judge import _write, tree_hash  # noqa: E402

SECTIONS = ["== A.", "== B.", "== C.", "== D.", "== E.", "== F.", "== G.", "== H."]


def test_stats_fixed_seed():
    assert st.wilson(5, 10) == pytest.approx((0.2366, 0.7634), abs=1e-4)
    assert st.wilson(0, 0) == (None, None)
    assert st.sign_test_p(0, 5) == pytest.approx(0.0625)
    assert st.sign_test_p(1, 5) == pytest.approx(0.21875)
    assert st.sign_test_p(0, 0) == 1.0
    assert st.wilcoxon_p([1, 2, 3, 4, 5, 6]) == pytest.approx(0.03125)
    assert st.wilcoxon_p([0, 0]) is None
    assert st.auc([3, 4], [1, 3]) == pytest.approx(0.875)
    clusters = {"a": [1, 1], "b": [0, 0], "c": [1, 0]}
    assert st.cluster_bootstrap(clusters) == st.cluster_bootstrap(clusters) == (0.0, 1.0)
    assert st.cluster_bootstrap({"a": [0.5, 0.5], "b": [0.5]}) == (0.5, 0.5)
    assert st.cluster_bootstrap({"a": [1]}) == (None, None)


def full_run(raw: Path, session: str, strategy: str, i: int):
    d = raw / session / strategy / "seed1337"
    conv = [{"turn_id": f"D1_{k}", "role": "ingest", "observation": f"msg {k}"} for k in range(1, 7)]
    evals, retr = [], []
    for n in range(4):
        tid = f"q{n:04d}"
        gold = ["blue car", "5 July 2023", "Paris", "tennis"][n]
        ans = [gold, "Yesterday", "No information available", "swimming"][(n + i) % 4]
        conv.append({"turn_id": tid, "role": "query", "observation": f"Q{n}?", "response": f"<output>{ans}</output>",
                     "expected_answer": gold, "evidence_turn_ids": "['D1_2']",
                     "turn_metadata": {"category_id": 2 if n == 1 else 4},
                     "strategy_specific": {"format_ok": n != 3 or strategy != "mem1", "prompt_tokens": 500,
                                           "completion_tokens": 5}})
        evals.append({"turn_id": tid, "metric": "locomo_f1", "category": "temporal" if n == 1 else "single-hop",
                      "details": {"extracted_answer": ans, "category_id": 2 if n == 1 else 4, "gold_used": gold,
                                  "abstained": "No information" in ans, "success": ans == gold, "f1": float(ans == gold),
                                  "date_gold": n == 1},
                      "retrieval": None if strategy == "mem1" else {"recall": 1.0, "precision": 0.2, "mrr": 0.5}})
        if strategy == "mem1":
            items = [{"memory_id": "is_state", "score": 1.0, "rank": 1, "content": "blue car Paris", "source_turn_ids": []}]
        else:
            items = [{"memory_id": f"{'refl' if k == 1 and strategy == 'episodic' else 'm'}_D1_{k}", "score": 0.9 - k / 10,
                      "rank": k, "content": f"text {k} blue car", "source_turn_ids": [f"D1_{k + 1}"],
                      "is_reflection": k == 1 and strategy == "episodic"} for k in (1, 2, 3)]
        retr.append({"turn_id": tid, "query": "q", "retrieved_items": items})
    writes = [{"turn_id": f"D1_{k}", "memory_id": f"m_D1_{k}", "content": "c", "destination": strategy, "write_time_ms": 5,
               "strategy_specific": {"source_turn_id": f"D1_{k}", "importance": 3.0 + k, "state_token_count": 10}}
              for k in range(1, 7)]
    if strategy == "episodic":
        writes.append({"turn_id": "D1_6", "memory_id": "refl_D1_6", "content": "r", "destination": "episodic",
                       "write_time_ms": 9, "strategy_specific": {}})
    timings = [{"turn_id": f"D1_{k}", "retrieval_latency_ms": 0, "generation_latency_ms": 0, "write_latency_ms": 5 * k,
                "total_turn_ms": 10} for k in range(1, 7)]
    timings += [{"turn_id": f"q{n:04d}", "retrieval_latency_ms": 1.0 + n, "generation_latency_ms": 100.0 * (n + 1),
                 "write_latency_ms": 0, "total_turn_ms": 150.0} for n in range(4)]
    _write(d / "conversation.json", conv)
    _write(d / "evaluation.json", {"turn_evals": evals})
    _write(d / "retrieval.json", retr)
    _write(d / "writes.json", writes)
    _write(d / "timings.json", {"total_ms": 1000, "per_turn": timings})
    _write(d / "status.json", {"status": "EVALUATED"})
    _write(d / "config.json", {"_episodic_importance": {"rule_name": "heuristic_v1", "rule_sha256": "abcdef123456"},
                               "session_metadata": {"conv_id": f"conv-{session[-1]}", "window_sessions": [1],
                                                    "session_dates": {"1": "8:18 pm on 6 July, 2023"}}})


def judge_and_analyze(root, tmp_path, strategies, extra=()):
    common = ["--root", str(root), "--out", str(tmp_path / "j"), "--mock", "--strategies", *strategies]
    cli.main(common)
    jdir = next((tmp_path / "j").iterdir())
    ana.main(["--root", str(root), "--judge-dir", str(jdir), "--strategies", *strategies, *extra])
    return jdir / "analysis"


def test_synthetic_all_sections_and_mem1(tmp_path):
    root = tmp_path / "run"
    for s in ("a1", "a2", "a3"):
        for i, strat in enumerate(("rag", "episodic", "mem1")):
            full_run(root / "raw" / "locomo", f"locomo_{s}", strat, i)
    before = tree_hash(root)
    out = judge_and_analyze(root, tmp_path, ["rag", "episodic", "mem1"])
    text = (out / "analysis_locomo_judged.txt").read_text()
    assert all(sec in text for sec in SECTIONS)
    assert "heuristic_v1" in text and "rag vs episodic" in text and "[mem1] format_ok" in text
    assert (out / "analysis_locomo_judged.json").exists() and (out / "questions_merged.csv").exists()
    assert "importance AUC" in text and "date_resolved=" in text
    assert tree_hash(root) == before


def test_missing_strategy_is_na(tmp_path):
    root = tmp_path / "run"
    for strat in ("rag", "episodic"):
        full_run(root / "raw" / "locomo", "locomo_a1", strat, 0)
    out = judge_and_analyze(root, tmp_path, ["rag", "episodic", "mem1"])
    text = (out / "analysis_locomo_judged.txt").read_text()
    assert "mem1: n/a: no run" in text and "[mem1] n/a: no run" in text


def test_scope_excludes_sessions_missing_a_strategy(tmp_path):
    root = tmp_path / "run"
    full_run(root / "raw" / "locomo", "locomo_a1", "rag", 0)
    full_run(root / "raw" / "locomo", "locomo_a1", "episodic", 0)
    full_run(root / "raw" / "locomo", "locomo_a2", "rag", 0)
    out = judge_and_analyze(root, tmp_path, ["rag", "episodic"])
    text = (out / "analysis_locomo_judged.txt").read_text()
    assert "sessions in scope: 1" in text and "excluded" in text and "locomo_a2#1337" in text


def test_output_inside_root_rejected(tmp_path):
    root = tmp_path / "run"
    full_run(root / "raw" / "locomo", "locomo_a1", "rag", 0)
    cli.main(["--root", str(root), "--out", str(tmp_path / "j"), "--mock", "--strategies", "rag"])
    jdir = next((tmp_path / "j").iterdir())
    with pytest.raises(ValueError):
        ana.main(["--root", str(root), "--judge-dir", str(jdir), "--strategies", "rag", "--out", str(root / "x")])


@pytest.mark.skipif(not (REPO / "experiments_locomo_mem1_15b_pilot/raw/locomo").is_dir(), reason="no MEM1 fixture")
def test_real_mem1_fixture_all_three(tmp_path):
    out = judge_and_analyze(REPO / "experiments_locomo_mem1_15b_pilot", tmp_path, ["rag", "episodic", "mem1"])
    text = (out / "analysis_locomo_judged.txt").read_text()
    assert all(sec in text for sec in SECTIONS) and "mem1 /" in text


@pytest.mark.skipif(not (REPO / "full_benchmark_runs/locomo__agents_full__20261201-212801/raw/locomo/locomo_conv-26_s06").is_dir(),
                    reason="no real run")
def test_real_sample_folder(tmp_path):
    folder = REPO / "full_benchmark_runs/locomo__agents_full__20261201-212801/raw/locomo/locomo_conv-26_s06"
    out = judge_and_analyze(folder, tmp_path, ["rag", "episodic"])
    text = (out / "analysis_locomo_judged.txt").read_text()
    assert all(sec in text for sec in SECTIONS) and "Episodic importance rule: heuristic_v1" in text
