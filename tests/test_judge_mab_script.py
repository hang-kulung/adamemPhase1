"""Phase 3 tests for scripts/judge_mab.py (mock/dry-run, no real model)."""
from __future__ import annotations

import csv
import json
import shutil
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parent / "scripts"))
sys.path.insert(0, str(HERE))

import judge_mab as cli  # noqa: E402
from evaluator import mab_diagnostics as md  # noqa: E402
from evaluator import mab_judge as mj  # noqa: E402
from test_mab_judge import _hash_tree, _make_run  # noqa: E402

TAG = "mab_judge_mock-judge_mab_judge_prompts_v1"
SESSION = "mab_fc_sh_6k_r0"


def out_dir(tmp_path: Path) -> Path:
    return tmp_path / "out" / TAG


def run(root: Path, tmp_path: Path, *extra, strategies=("rag", "episodic")):
    return cli.main(["--root", str(root), "--out", str(tmp_path / "out"), "--mock",
                     "--strategies", *strategies, *extra])


def read(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def test_dry_run_writes_nothing_and_reports_calls(tmp_path, capsys):
    root = _make_run(tmp_path)
    before = _hash_tree(root)
    assert cli.main(["--root", str(root), "--out", str(tmp_path / "out"), "--dry-run",
                     "--strategies", "rag", "episodic"]) == 0
    text = capsys.readouterr().out
    assert "rag: items=5" in text and "calls(answer/ctx)=3/4" in text
    assert "total judge calls: 14" in text
    assert "ctx_items_dropped=0" in text and "estimated GPU time" in text
    assert not (tmp_path / "out").exists()
    assert _hash_tree(root) == before


def test_dry_run_reports_missing_mem1(tmp_path, capsys):
    root = _make_run(tmp_path)
    shutil.rmtree(root / "raw" / "memoryagentbench" / SESSION / "mem1")
    assert cli.main(["--root", str(root), "--out", str(tmp_path / "out"), "--dry-run",
                     "--strategies", "rag", "episodic", "mem1"]) == 0
    text = capsys.readouterr().out
    assert "mem1: n/a: no run" in text and "excluded runs: 1" in text


def test_dry_run_call_counts_direct(tmp_path):
    root = _make_run(tmp_path)
    items, excluded = mj.collect_items_report(root, ["rag", "episodic"], diagnose=md.make_diagnoser)
    result = cli.dry_run(items, excluded, mj.load_prompts("v1"),
                         mj.Settings.load(mj.DEFAULT_CUTOFFS), ["rag", "episodic"])
    assert result["total_calls"] == 14
    assert result["per_strategy"]["rag"]["answer_calls"] == 3
    assert result["per_strategy"]["rag"]["ctx_calls"] == 4


def test_mock_run_outputs_and_run_unchanged(tmp_path):
    root = _make_run(tmp_path)
    before = _hash_tree(root)
    assert run(root, tmp_path) == 0
    d = out_dir(tmp_path)
    items = read(d / "items.jsonl")
    info = json.loads((d / "run_info.json").read_text())
    assert len(items) == 10 and info["counts"]["items"] == 10
    assert info["judge_model"] == "mock-judge"
    assert info["ctx_budget_tokens"] == 26000
    assert info["ctx_skipped_by_reason"] == {"no_answer": 2}
    assert info["ctx_truncated_counts"] == {}
    assert info["counts"]["skipped_by_reason"] == {"abstain": 2, "no_answer": 2}
    assert (d / "cache.jsonl").exists()
    assert _hash_tree(root) == before


def test_rerun_is_fully_cached(tmp_path):
    root = _make_run(tmp_path)
    run(root, tmp_path)
    first = read(out_dir(tmp_path) / "items.jsonl")
    run(root, tmp_path)
    second = read(out_dir(tmp_path) / "items.jsonl")
    assert [r["answer_score"] for r in first] == [r["answer_score"] for r in second]
    for before, after in zip(first, second):
        for call in ("answer", "ctx"):
            if before["parse_status"][call] in ("ok", "regex"):
                assert after["cache_hit"][call] is True


def test_shards_then_merge(tmp_path):
    root = _make_run(tmp_path)
    run(root, tmp_path, "--shard", "0/2")
    run(root, tmp_path, "--shard", "1/2")
    assert cli.main(["--root", str(root), "--out", str(tmp_path / "out"), "--mock", "--merge"]) == 0
    d = out_dir(tmp_path)
    items = read(d / "items.jsonl")
    info = json.loads((d / "run_info.json").read_text())
    assert len(items) == len({item["item_id"] for item in items}) == 10
    assert len(info["merged_shards"]) == 2
    assert info["counts"]["items"] == 10
    assert info["ctx_skipped_by_reason"] == {"no_answer": 2}


def test_session_limit_and_output_outside_root(tmp_path):
    root = _make_run(tmp_path)
    run(root, tmp_path, "--session", SESSION, "--limit", "2")
    items = read(out_dir(tmp_path) / "items.jsonl")
    assert len(items) == 2 and all(item["session_id"] == SESSION for item in items)
    with pytest.raises(ValueError):
        cli.main(["--root", str(root), "--out", str(root / "inside"), "--mock"])


def test_ctx_budget_override_records_truncation(tmp_path):
    root = _make_run(tmp_path)
    run(root, tmp_path, "--ctx-budget-tokens", "1")
    d = out_dir(tmp_path)
    items = read(d / "items.jsonl")
    info = json.loads((d / "run_info.json").read_text())
    assert info["ctx_budget_tokens"] == 1
    assert any(item.get("ctx_truncated") for item in items)
    assert info["ctx_truncated_counts"]


def test_calls_answer_only(tmp_path):
    root = _make_run(tmp_path)
    run(root, tmp_path, "--calls", "answer")
    items = read(out_dir(tmp_path) / "items.jsonl")
    assert all(item["ctx_score"] is None for item in items)
    assert all(item["parse_status"]["ctx"] in ("not_run", "skipped") for item in items)


def test_calibration_export_is_blind_and_scores(tmp_path):
    root = _make_run(tmp_path)
    run(root, tmp_path)
    assert cli.main(["--root", str(root), "--out", str(tmp_path / "out"), "--mock",
                     "--strategies", "rag", "episodic", "--export-calibration", "6"]) == 0
    cal = out_dir(tmp_path) / "calibration"
    rows = list(csv.DictReader((cal / "calibration_6.csv").open(encoding="utf-8")))
    key = {row["cal_id"]: row for row in csv.DictReader((cal / "calibration_key.csv").open(encoding="utf-8"))}
    assert len(rows) == 6
    text = (cal / "calibration_6.csv").read_text(encoding="utf-8").lower()
    assert "rag" not in text and "episodic" not in text and "strategy" not in text
    assert all(row["human_score"] == "" for row in rows)
    assert any("[E1]" in row["context"] for row in rows)

    labeled = cal / "labeled.csv"
    with labeled.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        for row in rows:
            key_row = key[row["cal_id"]]
            row["human_score"] = key_row["judge_answer_score"] or ""
            row["human_ctx_score"] = key_row["judge_ctx_score"] if key_row["judge_ctx_score"] != "None" else ""
            writer.writerow(row)
    assert cli.main(["--root", str(root), "--out", str(tmp_path / "out"), "--mock",
                     "--strategies", "rag", "episodic", "--score-calibration", str(labeled)]) == 0
    report = json.loads((cal / "calibration_report.json").read_text())
    assert report["answer"]["n"] == 6 and report["answer"]["exact"] == 1.0
    assert "vs_mab_match" in report["answer"]
    assert report["context"]["n"] >= 1


def test_duplicate_roots_are_refused(tmp_path):
    root = _make_run(tmp_path)
    with pytest.raises(SystemExit, match="duplicate item ids"):
        cli.main(["--root", str(root), "--root", str(root), "--out", str(tmp_path / "o"), "--mock"])


def test_judge_dir_override(tmp_path):
    root = _make_run(tmp_path)
    run(root, tmp_path)
    renamed = tmp_path / "out" / "renamed"
    out_dir(tmp_path).rename(renamed)
    assert cli.main(["--root", str(root), "--judge-dir", str(renamed), "--mock",
                     "--export-calibration", "4"]) == 0
    assert (renamed / "calibration" / "calibration_4.csv").exists()
    assert (renamed / "calibration" / "calibration_key.csv").exists()


def test_mab_judge_decodes_without_an_attention_mask():
    import inspect

    assert hasattr(cli.MabSeleneJudge, "_generate_one")
    source = inspect.getsource(cli.MabSeleneJudge._generate_one)
    assert '"attention_mask": None' in source
    assert "past_key_values" in source
    assert "self.model(**forward_kwargs)" in source
    assert "logits_to_keep" in source
    assert "enable_mem_efficient=True" in source
    assert "No available kernel" in source
    assert "efficient if use_efficient" in source
    assert "use_gqa_in_sdpa" in inspect.getsource(cli._disable_sdpa_gqa)
    assert "for request in requests" in inspect.getsource(cli.MabSeleneJudge.generate)
