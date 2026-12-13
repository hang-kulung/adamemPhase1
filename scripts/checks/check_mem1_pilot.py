#!/usr/bin/env python
"""Compare MEM1 benchmark runs side by side (e.g. the two ingest framings, or run 4 vs run 3).

    python scripts/checks/check_mem1_pilot.py \
        --group tool_result outputs/locomo__agents__S outputs/mab__agents__S ... \
        --group user_observation outputs/locomo__agents_obs__S ... \
        --group run3 outputs/locomo__agents__20261130-213016 ...

Reads every raw/<benchmark>/<session>/mem1/seed*/checkpoints/<turn>/turn.json (authoritative raw
artifacts) and reports, per group and benchmark:

ingest  steps, generated (non-cache) steps, runaways (no closed <IS>; for v1.3 runs the
        recorded finish_reason=length), state updates, sessions that end with an empty <IS>,
        <IS> size in words, <IS> with repeated lines, <IS> with a "Next:" line, and immediate
        capture (share of the observation's fact tokens present in the state after the step);
query   scored queries, mean score (benchmark evaluator; AdaMem = deterministic part only, the
        judge is deferred), success rate, abstentions, query format failures, answers that hit
        the token cap, and answer-in-<IS> (share of the gold answer's fact tokens present in the
        <IS> given at query time; a lexical proxy from check_mem1_is_profile.facts).
Runs without the v1.3 diagnostics (run 3) are measured from the raw response text only.
Writes outputs/checks/mem1_pilot__<timestamp>.md.
"""
from __future__ import annotations

import argparse
import collections
import json
import re
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "checks"))
from check_mem1_is_profile import facts  # noqa: E402

CLOSED_IS = re.compile(r"<IS>(.*?)</IS>", re.S)
PROMPT_IS = re.compile(r"<IS>\n(.*?)\n</IS>", re.S)
ABSTAIN = re.compile(r"\b(don't|do not|didn't|did not|cannot|can't|no information|not mentioned|"
                     r"not sure|unknown|haven't|have not)\b", re.I)


def pct(n: int, d: int) -> str:
    return f"{100 * n / d:.0f}% ({n}/{d})" if d else "–"


def med_p95(xs: list[float]) -> str:
    if not xs:
        return "–"
    q = sorted(xs)
    return f"{statistics.median(q):.0f} / {q[-(-95 * (len(q) - 1) // 100)]:.0f}"


def mean(xs: list[float]) -> str:
    return f"{statistics.fmean(xs):.3f}" if xs else "–"


def repeated_lines(state: str) -> bool:
    lines = [ln.strip() for ln in state.splitlines() if ln.strip()]
    return len(lines) >= 4 and len(set(lines)) < 0.8 * len(lines)


def benchmark_of(run: Path) -> str:
    return run.parents[2].name


def scan_run(run: Path, acc: dict, examples: dict) -> None:
    turns = sorted((run / "checkpoints").glob("*/turn.json"))
    conv = {t["turn_id"]: i for i, t in enumerate(json.loads((run / "conversation.json").read_text()))}
    turns.sort(key=lambda p: conv.get(p.parent.name, 10 ** 9))
    last_state = ""
    for path in turns:
        rec = json.loads(path.read_text())
        c = rec["conversation"]
        ss = c.get("strategy_specific") or {}
        if not isinstance(ss, dict):
            ss = {}
        response = c.get("response") or ""
        closed = CLOSED_IS.findall(response)
        if c["role"] == "ingest":
            acc["ingest"] += 1
            cache_hit = bool(ss.get("cache_hit"))
            acc["generated"] += 0 if cache_hit else 1
            if "finish_reason" in ss:
                runaway = ss.get("finish_reason") == "length"
            else:
                runaway = len(closed) != 1
            before = ss.get("is_state_before") or ""
            big = len(before.split()) > 500
            if not cache_hit:
                acc["big_gen" if big else "small_gen"] += 1
                acc["big_run" if big else "small_run"] += runaway
                acc["over_len"] += bool(ss.get("over_trained_length"))
            if runaway:
                acc["runaway"] += 1
                acc["runaway_generated"] += 0 if cache_hit else 1
                if len(examples["runaway"]) < 4:
                    examples["runaway"].append(f"{run.parents[1].name}/{c['turn_id']}")
            snap = (rec.get("state_snapshot") or {}).get("is_state", "")
            if "state_updated" in ss:
                updated = bool(ss["state_updated"])
            else:
                updated = snap != last_state
            acc["updated"] += updated
            last_state = snap
            if snap:
                acc["is_words"].append(len(snap.split()))
                acc["is_repeat"] += repeated_lines(snap)
                acc["is_next"] += "next:" in snap.lower()
                acc["is_n"] += 1
            obs_facts = facts(c.get("observation") or "")
            if obs_facts:
                low = snap.lower()
                acc["capture"].append(sum(f in low for f in obs_facts) / len(obs_facts))
        elif c["role"] in ("query", "turn") and c.get("score") is not None:
            acc["queries"] += 1
            acc["score"].append(float(c["score"]))
            acc["success"] += bool(c.get("success"))
            ev = rec.get("evaluation") or {}
            det = ev.get("details") or {}
            answer = det.get("extracted_answer") or ""
            ab = det.get("abstained")
            acc["abstain"] += bool(ab) if ab is not None else bool(ABSTAIN.search(answer))
            if "format_ok" in ss:
                acc["q_format_fail"] += not ss["format_ok"]
            else:
                acc["q_format_fail"] += "<output>" not in response
            acc["q_cap"] += bool(ss.get("hit_token_cap"))
            given = ss.get("is_state_before")
            if given is None:
                m = PROMPT_IS.search(c.get("prompt") or "")
                given = m.group(1) if m else ""
            acc["q_is_words"].append(len(given.split()))
            acc["q_empty_is"] += not given.strip()
            gold = c.get("expected_answer")
            gold_text = " ".join(map(str, gold)) if isinstance(gold, list) else str(gold or "")
            gf = facts(gold_text)
            if gf:
                low = given.lower()
                acc["ans_in_is"].append(sum(f in low for f in gf) / len(gf))
        lat = (rec.get("timings") or {}).get("generation_latency_ms")
        if lat:
            acc["gen_ms"] += lat
    acc["sessions"] += 1
    acc["end_empty"] += not last_state.strip()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--group", nargs="+", action="append", required=True, metavar=("NAME", "FOLDER"),
                    help="group name followed by its output folders")
    ap.add_argument("--out", type=Path, default=ROOT / "outputs" / "checks")
    args = ap.parse_args()

    table: dict[tuple[str, str], dict] = {}
    examples: dict[tuple[str, str], dict] = {}
    found: dict[str, dict[tuple[str, str, str], Path]] = {}
    skipped: list[str] = []
    for name, *folders in args.group:
        runs = found.setdefault(name, {})
        for folder in folders:
            for run in sorted(Path(folder).glob("raw/*/*/mem1/seed*")):
                if (run / "conversation.json").exists():
                    runs[(benchmark_of(run), run.parents[1].name, run.name)] = run
                else:
                    skipped.append(f"{name}: `{run.relative_to(folder)}` (no conversation.json, run not completed)")
    common = set.intersection(*(set(r) for r in found.values()))
    for name, runs in found.items():
        for k in sorted(set(runs) - common):
            skipped.append(f"{name}: {k[0]}/{k[1]} (not in every group)")
    for name, runs in found.items():
        for k in sorted(common):
            run = runs[k]
            if True:
                key = (name, benchmark_of(run))
                if key not in table:
                    table[key] = collections.defaultdict(int, {
                        k: [] for k in ("is_words", "capture", "score", "q_is_words", "ans_in_is")})
                acc = table[key]
                scan_run(run, acc, examples.setdefault(key, {"runaway": []}))

    groups = [g[0] for g in args.group]
    benches = sorted({b for _, b in table})
    lines = ["# MEM1 runs compared", "",
             f"Generated {time.strftime('%Y-%m-%d %H:%M:%S')}. Groups: "
             + "; ".join(f"**{g[0]}** = " + ", ".join(f"`{Path(f).name}`" for f in g[1:]) for g in args.group),
             "", "Fact shares are a lexical proxy (numbers, capitalised names). AdaMem score is the "
             "deterministic part only (judge deferred). Runaway = no closed `<IS>` (v1.3: finish_reason "
             "length); a runaway keeps the previous state.",
             f"Only runs present and completed in every group are compared ({len(common)} per group)."
             + (" Left out: " + "; ".join(skipped) if skipped else ""), ""]
    lines += ["## Ingest", "",
              "| benchmark | group | sessions | steps | generated | runaway (all) | runaway (generated) | "
              "state updated | ends empty | `<IS>` words med/p95 | repeated lines | `Next:` | capture | "
              "runaway, prior `<IS>` ≤500 / >500 words | over trained length (generated) |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for b in benches:
        for g in groups:
            a = table.get((g, b))
            if not a:
                continue
            lines.append(
                f"| {b} | {g} | {a['sessions']} | {a['ingest']} | {a['generated']} | "
                f"{pct(a['runaway'], a['ingest'])} | {pct(a['runaway_generated'], a['generated'])} | "
                f"{pct(a['updated'], a['ingest'])} | {pct(a['end_empty'], a['sessions'])} | "
                f"{med_p95(a['is_words'])} | {pct(a['is_repeat'], a['is_n'])} | {pct(a['is_next'], a['is_n'])} | "
                f"{mean(a['capture'])} | {pct(a['small_run'], a['small_gen'])} / {pct(a['big_run'], a['big_gen'])} | "
                f"{pct(a['over_len'], a['generated'])} |")
    lines += ["", "## Queries", "",
              "| benchmark | group | scored | mean score | success | abstain | format fail | hit cap | "
              "`<IS>` given: words med/p95 | empty `<IS>` | answer-in-`<IS>` | generation h |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for b in benches:
        for g in groups:
            a = table.get((g, b))
            if not a:
                continue
            lines.append(
                f"| {b} | {g} | {a['queries']} | {mean(a['score'])} | {pct(a['success'], a['queries'])} | "
                f"{pct(a['abstain'], a['queries'])} | {pct(a['q_format_fail'], a['queries'])} | "
                f"{pct(a['q_cap'], a['queries'])} | {med_p95(a['q_is_words'])} | "
                f"{pct(a['q_empty_is'], a['queries'])} | {mean(a['ans_in_is'])} | {a['gen_ms'] / 3.6e6:.2f} |")
    lines += ["", "## Runaway examples", ""]
    for (g, b), ex in sorted(examples.items()):
        if ex["runaway"]:
            lines.append(f"- {g} / {b}: " + ", ".join(f"`{e}`" for e in ex["runaway"]))
    args.out.mkdir(parents=True, exist_ok=True)
    out = args.out / f"mem1_pilot__{time.strftime('%Y%m%d-%H%M%S')}.md"
    out.write_text("\n".join(lines) + "\n")
    print(out)


if __name__ == "__main__":
    main()
