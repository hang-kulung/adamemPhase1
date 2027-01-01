"""Check Stage 2 adaptive routing logs across every run (plan rules).

Reads every memory_dump/routing.json under a run root.
Ingest rules: class 0 in neither store; class 2 in both; class 1 in exactly one store chosen by the
router gate (full, no_selector) or RAG only (no_router); no_scorer sends every turn to both.
Query rules: budgets only for rag and epi (floor of w x 800); the MEM1 state is not budgeted.
Records without a 'destinations' list fail (legacy 'destination' labels are not accepted).
Writes a short report to outputs/checks/adaptive_routing__<YYYYMMDD-HHMMSS>.md.

    python scripts/checks/check_adaptive_routing.py outputs/adaptive_stage2/full_dev
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
STORES = ("rag", "epi", "mem1")
GATED = ("rag", "epi")
BUDGET = 800
EXAMPLES = 3
TOL = 1e-9


def logged_dests(rec: dict) -> list[str]:
    """Destinations of an ingest record. A record without a 'destinations' list yields ['?'] (fails)."""
    if "destinations" in rec:
        return list(rec["destinations"])
    return ["?"]


def check_query(rec: dict, cfg: str, fails: Counter, examples: dict, where: str) -> None:
    def fail(rule: str):
        fails[rule] += 1
        examples[rule].append(f"{where} {rec.get('turn_id')}")

    w = rec["weights"]
    if any(w[s] < -TOL for s in STORES):
        fail("weights_nonnegative")
    if abs(sum(w[s] for s in STORES) - 1.0) > 1e-6:
        fail("weights_sum_to_one")
    if cfg == "no_selector" and any(abs(w[s] - 1 / 3) > 1e-9 for s in STORES):
        fail("no_selector_uniform_weights")

    b = rec["budget"]
    if set(b) != set(GATED):
        fail("budget_stores_rag_epi_only")
    if sum(b.get(s, 0) for s in GATED) > BUDGET:
        fail("budgets_within_800")
    for s in GATED:
        if b.get(s) != math.floor(w[s] * BUDGET):
            fail("budget_is_floor_of_weight")
        if rec["tokens_used"][s] > b.get(s, 0):
            fail("tokens_used_within_budget")
        if rec["lines_total"][s] < rec["lines_dropped"][s]:
            fail("dropped_not_more_than_total")
    if "mem1" in rec["tokens_used"] or "mem1" in rec["lines_dropped"]:
        fail("mem1_not_budgeted")
    if not rec.get("total_prompt_tokens") or rec["total_prompt_tokens"] <= 0:
        fail("total_prompt_tokens_logged")


def check_ingest(rec: dict, cfg: str, fails: Counter, examples: dict, where: str) -> None:
    def fail(rule: str):
        fails[rule] += 1
        examples[rule].append(f"{where} {rec.get('turn_id')}")

    dests = logged_dests(rec)
    both = sorted(dests) == ["epi", "rag"]
    if any(d not in GATED for d in dests) or len(set(dests)) != len(dests):
        fail("destinations_valid")
    if rec["class_used"] not in (0, 1, 2):
        fail("class_valid")
    if cfg == "no_scorer":
        if rec["class_used"] != 2:
            fail("no_scorer_class_is_2")
        if not both:
            fail("no_scorer_both_stores")
    if rec["class_used"] == 0 and dests:
        fail("class0_neither")
    if rec["class_used"] == 2 and not both:
        fail("class2_both_stores")
    if rec["class_used"] == 1:
        if cfg == "no_router":
            if dests != ["rag"]:
                fail("no_router_class1_rag_only")
        else:
            want = ["epi"] if rec["p_epi"] > rec["threshold"] else ["rag"]
            if dests != want:
                fail("class1_router_gate")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("run_root", type=Path)
    args = ap.parse_args(argv)
    root = args.run_root if args.run_root.is_absolute() else REPO_ROOT / args.run_root
    files = sorted(root.rglob("memory_dump/routing.json"))
    if not files:
        print(f"no routing.json under {root}", file=sys.stderr)
        return 1

    fails: Counter = Counter()
    examples: dict = defaultdict(list)
    per_cfg = Counter()
    n_query = n_ingest = 0
    dest_counts: dict = defaultdict(Counter)
    for f in files:
        d = json.loads(f.read_text(encoding="utf-8"))
        cfg = d["configuration"]
        where = str(f.relative_to(root).parent.parent)
        for rec in d["ingest"]:
            n_ingest += 1
            per_cfg[cfg] += 1
            dest_counts[cfg][",".join(logged_dests(rec)) or "neither"] += 1
            check_ingest(rec, cfg, fails, examples, where)
        for rec in d["query"]:
            n_query += 1
            check_query(rec, cfg, fails, examples, where)

    lines = [
        f"# Adaptive routing check: {root.relative_to(REPO_ROOT) if root.is_relative_to(REPO_ROOT) else root}",
        "",
        f"- routing files: {len(files)}",
        f"- ingest records: {n_ingest}",
        f"- query records: {n_query}",
        "",
        "## Destinations per configuration",
        "",
    ]
    for cfg in sorted(dest_counts):
        c = dest_counts[cfg]
        lines.append(f"- {cfg}: " + ", ".join(f"{k}={v}" for k, v in sorted(c.items())))
    lines += ["", "## Rule results", "", "| rule | failures |", "|---|---|"]
    rules = [
        "weights_nonnegative", "weights_sum_to_one", "no_selector_uniform_weights",
        "budget_stores_rag_epi_only", "budgets_within_800", "budget_is_floor_of_weight",
        "tokens_used_within_budget", "dropped_not_more_than_total", "mem1_not_budgeted",
        "total_prompt_tokens_logged", "destinations_valid", "class_valid", "no_scorer_class_is_2",
        "no_scorer_both_stores", "class0_neither", "class2_both_stores",
        "no_router_class1_rag_only", "class1_router_gate",
    ]
    for r in rules:
        lines.append(f"| {r} | {fails.get(r, 0)} |")
    if fails:
        lines += ["", "## Example failures (up to 3 per rule)", ""]
        for r, ex in examples.items():
            lines.append(f"- {r}: " + ", ".join(ex[:EXAMPLES]))
    status = "PASS" if not fails else "FAIL"
    lines = [f"Status: **{status}**", ""] + lines

    out_dir = REPO_ROOT / "outputs" / "checks"
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    out = out_dir / f"adaptive_routing__{stamp}.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"{status}: wrote {out.relative_to(REPO_ROOT)}")
    return 0 if not fails else 2


if __name__ == "__main__":
    raise SystemExit(main())
