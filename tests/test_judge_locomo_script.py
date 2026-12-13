import csv
import json
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parent / "scripts"))
sys.path.insert(0, str(HERE))

import judge_locomo as cli  # noqa: E402
from evaluator import judge_stats as st  # noqa: E402
from test_locomo_judge import make_run, tree_hash  # noqa: E402


@pytest.fixture
def root(tmp_path):
    raw = tmp_path / "run" / "raw" / "locomo"
    for s in ("locomo_conv-1_s01", "locomo_conv-1_s02"):
        for strat in ("rag", "episodic"):
            make_run(raw, s, strat)
    return tmp_path / "run"


def out_dir(tmp_path):
    return tmp_path / "out" / "locomo_judge_mock-judge_locomo_judge_prompts_v3"


def test_stats_fixed_values():
    assert st.weighted_kappa([1, 1, 2, 2], [1, 2, 2, 2], (1, 2)) == pytest.approx(0.5)
    assert st.weighted_kappa([0, 3, 5], [0, 3, 5]) == pytest.approx(1.0)
    assert st.weighted_kappa([0, 5], [5, 0]) < 0
    assert st.agreement([0, 1, 5], [0, 3, 4]) == {"n": 3, "exact": 1 / 3, "within_one": 2 / 3}
    assert st.spearman([1, 2, 3, 4], [10, 20, 30, 40]) == pytest.approx(1.0)
    assert st.spearman([1, 2, 3], [3, 2, 1]) == pytest.approx(-1.0)
    assert st.spearman([1, 1, 1], [1, 2, 3]) is None
    assert st.confusion([0, 1], [0, 2])[1][2] == 1


def test_mock_run_outputs_and_raw_unchanged(root, tmp_path):
    before = tree_hash(root)
    assert cli.main(["--root", str(root), "--strategies", "rag", "episodic", "mem1", "--out", str(tmp_path / "out"),
                     "--mock"]) == 0
    d = out_dir(tmp_path)
    recs = [json.loads(x) for x in (d / "items.jsonl").read_text().splitlines()]
    info = json.loads((d / "run_info.json").read_text())
    assert len(recs) == 12 and (d / "cache.jsonl").exists() and info["judge_model"] == "mock-judge"
    assert info["counts"]["items"] == 12 and info["cutoffs_sha256"] and info["prompt_hashes"]["answer"]
    assert tree_hash(root) == before


def test_dry_run_writes_nothing_and_reports_missing_strategy(root, tmp_path, capsys):
    cli.main(["--root", str(root), "--out", str(tmp_path / "out"), "--dry-run"])
    text = capsys.readouterr().out
    assert "mem1: n/a: no run" in text and "total judge calls" in text
    assert not (tmp_path / "out").exists()


def test_limit_and_output_inside_root_rejected(root, tmp_path):
    cli.main(["--root", str(root), "--out", str(tmp_path / "out"), "--mock", "--limit", "3"])
    assert len((out_dir(tmp_path) / "items.jsonl").read_text().splitlines()) == 3
    with pytest.raises(ValueError):
        cli.main(["--root", str(root), "--out", str(root / "x"), "--mock"])


def test_shards_then_merge(root, tmp_path):
    for i in (0, 1):
        cli.main(["--root", str(root), "--out", str(tmp_path / "out"), "--mock", "--shard", f"{i}/2"])
    d = out_dir(tmp_path)
    assert {p.name for p in d.glob("items.shard*")} == {"items.shard0of2.jsonl", "items.shard1of2.jsonl"}
    cli.main(["--root", str(root), "--out", str(tmp_path / "out"), "--mock", "--merge"])
    ids = [json.loads(x)["item_id"] for x in (d / "items.jsonl").read_text().splitlines()]
    assert len(ids) == len(set(ids)) == 12


def test_calibration_export_blind_and_score(root, tmp_path):
    common = ["--root", str(root), "--out", str(tmp_path / "out"), "--mock"]
    cli.main(common)
    cli.main(common + ["--export-calibration", "6"])
    cal = out_dir(tmp_path) / "calibration"
    path = cal / "calibration_6.csv"
    text = path.read_text()
    assert "rag" not in text.lower().replace("storage", "") and "episodic" not in text and "judge" not in text
    rows = list(csv.DictReader(path.open()))
    assert len(rows) == 6 and set(rows[0]) == {"cal_id", "question", "gold", "answer", "session_date", "context",
                                               "human_score", "human_ctx_score"}
    for r in rows:
        r["human_score"], r["human_ctx_score"] = "5", "3"
    labeled = tmp_path / "labeled.csv"
    with labeled.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    cli.main(common + ["--score-calibration", str(labeled)])
    rep = json.loads((cal / "calibration_report.json").read_text())
    assert rep["answer"]["n"] == 6 and len(rep["answer"]["confusion_human_rows_judge_cols"]) == 6
    assert "vs_strict" in rep["answer"] and rep["context"]["n"] == 6
