#!/usr/bin/env python
"""Pooled judge summary of two MAB arms, plus a check of sessions with identical ingest input.

    .venv/bin/python scripts/checks/summarize_mab_judge_arms.py \
        --arm A0=ROOT[,ROOT] --arm A1=ROOT[,ROOT] --judge A0=items.jsonl --judge A1=items.jsonl

Complements compare_mab_arms.py (per-session tables). Raw artifacts and saved judge items only; no
model calls. Writes outputs/checks/mab_judge_summary__<stamp>.md.
"""
from __future__ import annotations

import argparse
import json
import statistics as st
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from compare_mab_arms import STRATEGIES, load_run, sign_p, wilson  # noqa: E402

GROUPS = {
    "all": lambda x: True,
    "single-hop": lambda x: x["subset"] == "fc_sh",
    "single-hop, conflict": lambda x: x["conflict_status"] == "determined",
    "single-hop, no conflict": lambda x: x["conflict_status"] == "no_conflict",
    "multi-hop": lambda x: x["subset"] == "fc_mh",
}


def correct(x) -> bool:
    return (x["answer_score"] or 0) >= 4


def good_context(x) -> bool:
    return (x["ctx_score"] or 0) >= 4


def runs(roots: str) -> dict:
    out = {}
    for root in roots.split(","):
        for p in Path(root).glob("raw/memoryagentbench/*/*/seed*"):
            out[p.parent.name, p.parent.parent.name] = p
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arm", action="append", required=True)
    ap.add_argument("--judge", action="append", required=True)
    a = ap.parse_args()
    arms = {n: runs(r) for n, r in (s.split("=", 1) for s in a.arm)}
    judge = {n: {(x["strategy"], x["session_id"], x["turn_id"]): x for x in map(json.loads, open(p))}
             for n, p in (s.split("=", 1) for s in a.judge)}
    first, second = arms
    out = ["# MAB arms: pooled judge summary", "",
           "Judge correct = answer score 4 or 5. Good context = context score 4 or 5. Wilson 95% intervals; questions "
           "share two fact lists, so the intervals are optimistic. p = exact two-sided sign test, uncorrected.", ""]
    out += [f"- {s}" for s in a.arm + a.judge]

    keys = {s: sorted(k for k in judge[first] if k[0] == s) for s in STRATEGIES}
    out += ["", "## Per agent and arm", "",
            "| agent | arm | judge correct | SubEM | judge and SubEM differ | declined | good context | correct with good "
            "context | correct without | gold string in context | prompt tokens, mean |", "|" + "---|" * 11]
    for s in STRATEGIES:
        for n in arms:
            if set(keys[s]) != {k for k in judge[n] if k[0] == s}:
                raise SystemExit(f"{s}: question sets differ between arms")
            v = [judge[n][k] for k in keys[s]]
            good, bad = [x for x in v if good_context(x)], [x for x in v if not good_context(x)]
            out.append(f"| {s} | {n} | {wilson(sum(map(correct, v)), len(v))} | {sum(x['substring_exact_match'] for x in v)} | "
                       f"{sum(correct(x) != x['substring_exact_match'] for x in v)} | {sum(x['abstained'] for x in v)} | "
                       f"{len(good)} | {sum(map(correct, good))}/{len(good)} | {sum(map(correct, bad))}/{len(bad)} | "
                       f"{sum(x['gold_in_context'] for x in v)} | {st.mean(x['prompt_tokens'] for x in v):.0f} |")

    out += ["", f"## Paired contrasts, {second} - {first} (judge correct)", "",
            f"| agent | questions | {first} | {second} | difference | gained | lost | p |", "|" + "---|" * 8]
    for s in STRATEGIES:
        for name, keep in GROUPS.items():
            pairs = [(correct(judge[first][k]), correct(judge[second][k])) for k in keys[s] if keep(judge[first][k])]
            g, l, n = sum(y > x for x, y in pairs), sum(y < x for x, y in pairs), len(pairs)
            x, y = sum(p[0] for p in pairs), sum(p[1] for p in pairs)
            out.append(f"| {s} | {name} ({n}) | {x} ({100 * x / n:.1f}%) | {y} ({100 * y / n:.1f}%) | "
                       f"{100 * (y - x) / n:+.1f} pp | {g} | {l} | {sign_p(g, l):.3f} |")

    out += ["", "## Single-hop conflict questions", "",
            "Shown = the exact fact text is in the memory given to the agent (MEM1 paraphrases, so exact text undercounts it).", "",
            "| agent | arm | gives old value | judge: uses outdated fact | both facts shown: correct | only current shown: "
            "correct | only old shown: correct | neither shown: correct |", "|" + "---|" * 8]
    for s in STRATEGIES:
        for n in arms:
            cells = {c: [0, 0] for c in ((1, 1), (1, 0), (0, 1), (0, 0))}
            old = used = total = 0
            for (strat, session), run in sorted(arms[n].items()):
                if strat != s or "_sh_" not in session:
                    continue
                for q, item in load_run(run, s)["items"].items():
                    if not item["conflict"]:
                        continue
                    x = judge[n][s, session, q]
                    c = cells[int(item["current_shown"]), int(item["old_shown"])]
                    c[0] += correct(x); c[1] += 1
                    total += 1; old += item["status"] == "outdated"; used += bool(x["uses_outdated_fact"])
            out.append(f"| {s} | {n} | {old}/{total} | {used}/{total} | " + " | ".join(f"{k}/{m}" for k, m in cells.values()) + " |")

    out += ["", "## Sessions with identical ingest input", "",
            "Single-hop and multi-hop sessions of the same length use the same fact list, so every ingest prompt before the "
            "first different reply is the same. Memory that still differs comes from the model server, not from the data.", "",
            "| agent | arm | sessions | same observations | first ingest step with a different reply | its prompt the same | "
            "same memory at the end |", "|" + "---|" * 7]
    for s in STRATEGIES:
        for n in arms:
            for length in ("6k", "32k"):
                pair = sorted(k[1] for k in arms[n] if k[0] == s and f"_{length}_" in k[1])
                conv = [[t for t in json.loads((arms[n][s, p] / "conversation.json").read_text()) if t["role"] == "ingest"]
                        for p in pair]
                same = [x["observation"] == y["observation"] for x, y in zip(*conv)]
                diff = next((i for i, (x, y) in enumerate(zip(*conv)) if x["response"] != y["response"]), None)
                end = [[w["content"] for w in json.loads((arms[n][s, p] / "writes.json").read_text())] for p in pair]
                end = end[0][-1] == end[1][-1] if s == "mem1" else sorted(end[0]) == sorted(end[1])
                out.append(f"| {s} | {n} | {' / '.join(pair)} | {sum(same)}/{len(same)} | "
                           f"{'none' if diff is None else conv[0][diff]['turn_id']} | "
                           f"{'-' if diff is None else conv[0][diff]['prompt'] == conv[1][diff]['prompt']} | {end} |")

    path = ROOT / "outputs/checks" / f"mab_judge_summary__{time.strftime('%Y%m%d-%H%M%S')}.md"
    path.write_text("\n".join(out) + "\n", encoding="utf-8")
    print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
