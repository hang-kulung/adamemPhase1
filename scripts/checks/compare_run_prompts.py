#!/usr/bin/env python
"""Compare every saved prompt of two run trees byte for byte (e.g. mock runs before/after a code change).

    .venv/bin/python scripts/checks/compare_run_prompts.py BEFORE AFTER

Runs are matched on their path from raw/ down (raw/<benchmark>/<session>/<strategy>/seed<seed>).
Writes outputs/checks/compare_run_prompts__<stamp>.md and exits 1 on any difference.
"""
from __future__ import annotations

import json
import sys
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def runs(tree: Path) -> dict[str, Path]:
    return {str(p.parent)[str(p.parent).index("/raw/") + 5:]: p for p in tree.rglob("conversation.json")}


def main() -> int:
    before, after = runs(Path(sys.argv[1])), runs(Path(sys.argv[2]))
    stats, bad = defaultdict(lambda: [0, 0, 0]), []
    for key in sorted(before.keys() & after.keys()):
        bench, _, strategy, _ = key.split("/")
        a, b = (json.loads(d[key].read_text()) for d in (before, after))
        s = stats[bench, strategy]
        s[0] += 1
        same_len = len(a) == len(b)
        for x, y in zip(a, b):
            s[1] += 1
            if not same_len or (x["turn_id"], x["prompt"], x["turn_metadata"]) != (y["turn_id"], y["prompt"], y["turn_metadata"]):
                s[2] += 1
                bad.append(f"{key} {x['turn_id']}")
    unmatched = sorted(before.keys() ^ after.keys())
    lines = ["# Prompt comparison", "", f"- before: {sys.argv[1]}", f"- after: {sys.argv[2]}",
             f"- runs in only one tree: {len(unmatched)} {unmatched[:3]}", "",
             "| benchmark | strategy | runs | turns | turns with a different prompt or turn metadata |", "|---|---|---|---|---|"]
    lines += [f"| {b} | {s} | {r} | {t} | {d} |" for (b, s), (r, t, d) in sorted(stats.items())]
    lines += ["", f"First differences: {bad[:5]}" if bad else "All prompts identical."]
    out = ROOT / "outputs" / "checks" / f"compare_run_prompts__{time.strftime('%Y%m%d-%H%M%S')}.md"
    out.write_text("\n".join(lines) + "\n")
    print("\n".join(lines[5:]), f"\n{out}")
    return 1 if bad or unmatched or not stats else 0


if __name__ == "__main__":
    raise SystemExit(main())
