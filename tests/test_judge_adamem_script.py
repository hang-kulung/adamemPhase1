import csv
import json
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parent / "scripts"))
sys.path.insert(0, str(HERE))

import judge_adamem as cli  # noqa: E402
from test_adamem_judge import CASES, make_run, tree_hash  # noqa: E402

TAG = "adamem_judge_mock-judge_adamem_judge_prompts_v1"
PILOT = HERE.parent / "full_benchmark_runs" / "adamem__agents__20261201-212801"


@pytest.fixture
def root(tmp_path):
    r = tmp_path / "run"
    for s, case in CASES.items():
        for strat in ("rag", "episodic"):
            make_run(r, s, strat, case[4][strat])
    (r / "agent_run_sessions.json").write_text(json.dumps({"benchmark": "adamem", "session_ids": list(CASES)}))
    return r


def out_dir(tmp_path):
    return tmp_path / "out" / TAG


def run(root, tmp_path, *extra):
    return cli.main(["--root", str(root), "--out", str(tmp_path / "out"), "--mock",
                     "--strategies", "rag", "episodic", "mem1", *extra])


def read(path):
    return [json.loads(x) for x in path.read_text().splitlines() if x.strip()]


def test_dry_run_writes_nothing_and_reports_missing_mem1(root, tmp_path, capsys):
    before = tree_hash(root)
    assert run(root, tmp_path, "--dry-run") == 0
    out = capsys.readouterr().out
    assert "mem1: n/a: no run" in out and "rag: tasks=3" in out and "total judge calls" in out
    assert "ctx_skipped_rejection=1" in out
    assert not (tmp_path / "out").exists() and tree_hash(root) == before


def test_dry_run_counts_calls(root):
    items, excluded = cli.aj.collect_items_report(root, ["rag", "episodic"])
    d = cli.dry_run(items, excluded, cli.aj.load_prompts("v1"), cli.aj.Settings.load(cli.aj.DEFAULT_CUTOFFS), ["rag", "episodic"])
    # per strategy: 3 answer calls and 2 ctx calls (the rejection task skips call 2)
    assert d["total_calls"] == 2 * (3 + 2)
    assert d["per_strategy"]["rag"]["by_category"]["irrelevant_memory_rejection"] == 1


def test_mock_run_outputs_outside_root_and_run_unchanged(root, tmp_path, capsys):
    before = tree_hash(root)
    assert run(root, tmp_path) == 0
    d = out_dir(tmp_path)
    items = read(d / "items.jsonl")
    assert len(items) == 6
    info = json.loads((d / "run_info.json").read_text())
    assert info["counts"]["items"] == 6 and info["ctx_skipped_by_reason"] == {"rejection_category": 2}
    assert info["judge_model"] == "mock-judge" and set(info["prompt_hashes"]) == {"answer", "ctx", "fewshot"}
    assert (d / "cache.jsonl").exists() and tree_hash(root) == before
    capsys.readouterr()


def test_rerun_is_fully_cached(root, tmp_path):
    run(root, tmp_path)
    first = read(out_dir(tmp_path) / "items.jsonl")
    run(root, tmp_path)
    second = read(out_dir(tmp_path) / "items.jsonl")
    assert [r["answer_score"] for r in first] == [r["answer_score"] for r in second]
    assert all(v for r in second for k, v in r["cache_hit"].items() if r["parse_status"][k] not in ("skipped", "not_run"))


def test_shards_then_merge_equals_single_run(root, tmp_path):
    run(root, tmp_path, "--shard", "0/2")
    run(root, tmp_path, "--shard", "1/2")
    assert run(root, tmp_path, "--merge") == 0
    merged = {r["item_id"]: r for r in read(out_dir(tmp_path) / "items.jsonl")}
    single_dir = tmp_path / "single"
    cli.main(["--root", str(root), "--out", str(single_dir), "--mock", "--strategies", "rag", "episodic"])
    single = {r["item_id"]: r for r in read(single_dir / TAG / "items.jsonl")}
    assert merged.keys() == single.keys()
    assert all(merged[k]["answer_score"] == single[k]["answer_score"] for k in merged)
    info = json.loads((out_dir(tmp_path) / "run_info.json").read_text())
    assert info["counts"]["items"] == 6 and info["ctx_skipped_by_reason"] == {"rejection_category": 2}
    assert len(info["merged_shards"]) == 2


def test_limit_and_output_must_be_outside_root(root, tmp_path):
    run(root, tmp_path, "--limit", "2")
    assert len(read(out_dir(tmp_path) / "items.jsonl")) == 2
    with pytest.raises(ValueError):
        cli.main(["--root", str(root), "--out", str(root / "inside"), "--mock"])


def test_duplicate_ids_across_roots_are_refused(root, tmp_path):
    with pytest.raises(SystemExit, match="duplicate item ids"):
        cli.main(["--root", str(root), "--root", str(root), "--out", str(tmp_path / "o"), "--mock"])


def test_calibration_export_is_blind_stratified_and_scores(root, tmp_path, capsys):
    run(root, tmp_path)
    assert cli.main(["--root", str(root), "--out", str(tmp_path / "out"), "--mock", "--export-calibration", "6"]) == 0
    cal = out_dir(tmp_path) / "calibration"
    rows = list(csv.DictReader((cal / "calibration_6.csv").open()))
    key = {r["cal_id"]: r for r in csv.DictReader((cal / "calibration_key.csv").open())}
    assert len(rows) == 6 and {r["memory_category"] for r in rows} == {c[0] for c in CASES.values()}
    text = (cal / "calibration_6.csv").read_text().lower()
    assert "episodic" not in text and "rag_" not in text and "epi_" not in text and "strategy" not in text
    assert all(r["human_score"] == "" for r in rows)
    ctx_rows = [r for r in rows if r["memory_category"] != "irrelevant_memory_rejection"]
    assert all("[E1]" in r["context"] for r in ctx_rows)
    assert all(r["context"] == "" for r in rows if r["memory_category"] == "irrelevant_memory_rejection")
    labeled = cal / "labeled.csv"
    with labeled.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        for r in rows:
            r["human_score"] = key[r["cal_id"]]["judge_answer_score"] or ""
            r["human_ctx_score"] = key[r["cal_id"]]["judge_ctx_score"] if key[r["cal_id"]]["judge_ctx_score"] != "None" else ""
            w.writerow(r)
    capsys.readouterr()
    assert cli.main(["--root", str(root), "--out", str(tmp_path / "out"), "--mock", "--score-calibration", str(labeled)]) == 0
    report = json.loads((cal / "calibration_report.json").read_text())
    assert report["answer"]["exact"] == 1.0 and report["answer"]["n"] == 6
    assert set(report["answer"]["by_category"]) == {c[0] for c in CASES.values()}
    assert "vs_deterministic" in report["answer"] and report["context"]["n"] == 4
    assert "[answer]" in capsys.readouterr().out


def test_judge_dir_overrides_the_derived_folder(root, tmp_path, capsys):
    run(root, tmp_path)
    renamed = tmp_path / "out" / "adamem_pilot_judge"
    out_dir(tmp_path).rename(renamed)
    assert cli.main(["--root", str(root), "--judge-dir", str(renamed), "--mock", "--export-calibration", "4"]) == 0
    assert (renamed / "calibration" / "calibration_4.csv").exists() and (renamed / "calibration" / "calibration_key.csv").exists()
    capsys.readouterr()


@pytest.mark.skipif(not PILOT.exists(), reason="pilot run folder not present")
def test_real_pilot_dry_run_and_mock(tmp_path, capsys):
    before = tree_hash(PILOT / "raw" / "adamem" / "S001__T01")
    assert cli.main(["--root", str(PILOT), "--out", str(tmp_path / "o"), "--mock", "--dry-run",
                     "--strategies", "rag", "episodic", "mem1"]) == 0
    out = capsys.readouterr().out
    assert "rag: tasks=25 source_sessions=5" in out and "episodic: tasks=25" in out and "mem1: n/a: no run" in out
    assert "total judge calls: 90" in out  # 2 x (25 answers + 20 ctx calls)
    assert cli.main(["--root", str(PILOT), "--out", str(tmp_path / "o"), "--mock", "--strategies", "rag", "episodic"]) == 0
    items = read(tmp_path / "o" / TAG / "items.jsonl")
    assert len(items) == 50 and sum(r["ctx_skip_reason"] == "rejection_category" for r in items) == 10
    assert tree_hash(PILOT / "raw" / "adamem" / "S001__T01") == before
