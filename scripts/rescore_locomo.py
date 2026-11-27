#!/usr/bin/env python
"""Re-score saved LoCoMo runs with the current (strict, v2) scorer - no model calls.

    python scripts/rescore_locomo.py outputs/<run>   # also rebuilds <run>/datasets and <run>/experiments.sqlite

Per run it rewrites evaluation.json, metrics.json and the success/score columns of conversation.json
from the stored responses, keeping the originals as *_v1.json (only the first time). It then rebuilds
the per-session comparison files and, with --datasets, the three label datasets, so the Read-MLP
labels use the strict success definition.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from comparison.compare import compare_strategies
from evaluator.locomo_metrics import score_locomo
from runner.experiment_runner import _aggregate


def load(p: Path, default=None):
    return json.load(open(p)) if p.exists() else default


def dump(p: Path, obj) -> None:
    with open(p, "w") as f:
        json.dump(obj, f, indent=2)


def backup(p: Path) -> None:
    b = p.with_name(p.stem + "_v1" + p.suffix)
    if p.exists() and not b.exists():
        shutil.copy(p, b)


def rescore_run(run_dir: Path, success_f1: float) -> dict | None:
    if (load(run_dir / "status.json", {}) or {}).get("status") != "EVALUATED":
        return None
    ev = load(run_dir / "evaluation.json", {"turn_evals": []})
    conv = {c["turn_id"]: c for c in load(run_dir / "conversation.json", [])}
    if not any(e.get("metric") == "locomo_f1" for e in ev["turn_evals"]):
        return None
    for name in ("evaluation.json", "metrics.json", "conversation.json"):
        backup(run_dir / name)
    for e in ev["turn_evals"]:
        if e.get("metric") != "locomo_f1":
            continue
        c = conv[e["turn_id"]]
        d = score_locomo(int(e["details"]["category_id"]), c["response"], c["expected_answer"], success_f1)
        e["task_success"], e["answer_accuracy"], e["details"] = d["success"], d["f1"], d
        c["success"] = str(d["success"]) if isinstance(c.get("success"), str) else d["success"]
        c["score"] = str(d["f1"]) if isinstance(c.get("score"), str) else d["f1"]
    metrics = _aggregate(ev["turn_evals"], load(run_dir / "writes.json", []), load(run_dir / "timings.json", {}))
    dump(run_dir / "evaluation.json", ev)
    dump(run_dir / "metrics.json", metrics)
    dump(run_dir / "conversation.json", list(conv.values()))
    return metrics


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("root", help="run folder, e.g. outputs/<benchmark>__<variant>__<timestamp>")
    ap.add_argument("--datasets", default=None, help="datasets root to regenerate (default: <root>/datasets)")
    ap.add_argument("--db", default=None, help="sqlite index to rebuild (default: <root>/experiments.sqlite)")
    ap.add_argument("--success-f1", type=float, default=0.5)
    args = ap.parse_args()
    root = Path(args.root)
    if args.datasets is None and (root / "datasets").is_dir():
        args.datasets = root / "datasets"
    if args.db is None and (root / "experiments.sqlite").exists():
        args.db = root / "experiments.sqlite"

    new: dict[tuple, dict] = {}
    for cfg in sorted((root / "raw").rglob("config.json")):
        run_dir = cfg.parent
        m = rescore_run(run_dir, args.success_f1)
        if m is not None:
            new[(run_dir.parent.parent.name, run_dir.name.replace("seed", ""), run_dir.parent.name)] = m
    print(f"[rescore] {len(new)} runs re-scored (originals kept as *_v1.json)")

    for path in sorted((root / "processed").rglob("*__comparison.json")):
        comp = json.load(open(path))
        sid, seed = comp["session_id"].split("__seed")
        results = {s: v for s, v in comp.items() if isinstance(v, dict) and "task_success_rate" in v}
        for s, v in results.items():
            m = new.get((sid, seed, s))
            if m:
                v["task_success_rate"], v["answer_accuracy"] = m["task_success_rate"], m["answer_accuracy"]
        dump(path, compare_strategies(comp["session_id"], results))
        print(f"  {comp['session_id']}: " + "  ".join(f"{s}={v['task_success_rate']:.2f}/{v['answer_accuracy']:.2f}"
                                                     for s, v in results.items()) + f"  -> {compare_strategies(comp['session_id'], results)['winner']}")

    if args.datasets:
        from labeling.importance_labels import generate_importance_dataset
        from labeling.read_mlp_labels import generate_read_mlp_dataset
        from labeling.write_mlp_labels import generate_write_mlp_dataset
        d = Path(args.datasets)
        generate_read_mlp_dataset(root, d / "read_mlp")
        generate_write_mlp_dataset(root, d / "write_mlp")
        generate_importance_dataset(root, d / "importance_scorer")
        print(f"[rescore] datasets regenerated in {d}")
    if args.db:
        from db.index import build_index
        build_index(root, Path(args.db))
        print(f"[rescore] index rebuilt: {args.db}")


if __name__ == "__main__":
    main()
