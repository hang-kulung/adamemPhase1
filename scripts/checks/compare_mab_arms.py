#!/usr/bin/env python
"""Paired comparison of MAB arms (docs/MAB_CHUNK512_EVAL_PLAN.md) from raw artifacts; no model calls.

    .venv/bin/python scripts/checks/compare_mab_arms.py --arm A0=ROOT[,ROOT] --arm A1=ROOT --arm A2=ROOT \
        [--judge A0=items.jsonl ...]

Joins on (session_id, question id). Only sessions present in every arm of a strategy are compared.
Writes outputs/checks/mab_arms__<stamp>.md.
"""
from __future__ import annotations

import argparse
import json
import math
import statistics as st
import sys
import time
from collections import Counter
from itertools import combinations
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from evaluator.mab_metrics import normalize_mab_answer as norm  # noqa: E402
from llm_judge.mab_diagnostics import SessionDiagnostics  # noqa: E402

STRATEGIES = ("rag", "episodic", "mem1")


def wilson(k, n, z=1.96):
    p, d = k / n, 1 + z * z / n
    c, r = (p + z * z / (2 * n)) / d, z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return f"{100 * k / n:.0f}% ({k}/{n}; {100 * (c - r):.0f}-{100 * (c + r):.0f})"


def sign_p(a, b):
    n = a + b
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(min(a, b) + 1)) / 2 ** n) if n else 1.0


def load_run(run: Path, strategy: str) -> dict:
    read = lambda f: json.loads((run / f).read_text())
    conv, retrieval = read("conversation.json"), {r["turn_id"]: r["retrieved_items"] for r in read("retrieval.json")}
    evals = {e["turn_id"]: e["details"] for e in read("evaluation.json")["turn_evals"]}
    times = {t["turn_id"]: t["total_turn_ms"] / 1000 for t in read("timings.json")["per_turn"]}
    diag, items = SessionDiagnostics(conv, strategy), {}
    for turn in conv:
        if turn["role"] != "query":
            continue
        qid, e = turn["turn_id"], evals[turn["turn_id"]]
        d = diag.diagnose(qid, retrieval[qid], e["extracted_answer"])
        text = norm(" ".join(i["content"] for i in retrieval[qid]))
        # exact fact text in the shown memory, not only the answer string (which occurs in many facts)
        has = lambda serial: norm(diag.by_serial[serial]["text"]) in text
        conflict = d["conflict_status"] == "determined"
        items[qid] = {"ok": e["success"], "abstained": e["abstained"], "conflict": conflict, "words": e["answer_tokens"],
                      "answer": e["extracted_answer"], "gold_string": d["gold_in_context"], "status": d["answer_status"],
                      "current_shown": conflict and has(d["gold_fact_serial"]),
                      "old_shown": conflict and any(has(s) for s in d["outdated_serials"]),
                      "set": tuple(sorted(i["memory_id"] for i in retrieval[qid])),
                      "refl": sum(bool(i.get("is_reflection")) for i in retrieval[qid]), "n_items": len(retrieval[qid]),
                      "format_ok": turn["strategy_specific"]["format_ok"], "tokens": turn["strategy_specific"]["prompt_tokens"]}
    writes = read("writes.json")
    ingest = [t["turn_id"] for t in conv if t["role"] == "ingest"]
    return {"items": items, "n_ingest": len(ingest), "ingest_s": st.mean(times[t] for t in ingest),
            "query_s": st.mean(times[q] for q in items),
            "reflections": sum(str(w["memory_id"]).startswith("refl_") for w in writes),
            "states": len({w["content"] for w in writes}) if strategy == "mem1" else None,
            "empty_states": sum(not w["content"].strip() for w in writes) if strategy == "mem1" else None,
            "ingest_ok": (sum(bool(w["strategy_specific"].get("format_ok")) for w in writes), len(writes))
            if strategy == "mem1" else None,
            "last_state": writes[-1]["content"] if strategy == "mem1" else None}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", action="append", required=True)
    ap.add_argument("--judge", action="append", default=[])
    a = ap.parse_args()
    arms = {}
    for spec in a.arm:
        name, roots = spec.split("=", 1)
        for root in roots.split(","):
            for run in Path(root).glob("raw/memoryagentbench/*/*/seed*"):
                arms.setdefault(name, {})[run.parts[-2], run.parts[-3]] = run
    judged = {}
    for spec in a.judge:
        name, path = spec.split("=", 1)
        for line in Path(path).read_text().splitlines():
            x = json.loads(line)
            judged[name, x["strategy"], x["session_id"], x["turn_id"]] = x
    names = list(arms)
    keys = sorted(set.intersection(*(set(v) for v in arms.values())), key=lambda k: (STRATEGIES.index(k[0]), k[1]))
    data = {(n, *k): load_run(arms[n][k], k[0]) for n in names for k in keys}
    L = ["# MAB arms, paired", "", "SubEM and retrieval diagnostics from raw artifacts (no model calls). Percentages with "
         "95% Wilson intervals; questions share one fact list, so the intervals are optimistic.", ""]
    L += [f"- {s}" for s in a.arm] + ["", "## Per arm", "",
          "| strategy | session | arm | SubEM, all | SubEM, conflict | gives old value (conflict) | current fact shown | old fact shown | "
          "both shown | SubEM when both shown | gold string in context | abstained |", "|" + "---|" * 12]
    ops = ["", "## Run health", "", "| strategy | session | arm | ingest turns | s/ingest | s/query | prompt tokens mean/max | format ok | "
           "answer words mean/max | answers with old and new value | distinct retrieved sets | reflections stored | "
           "reflections among retrieved |", "|" + "---|" * 13]
    for k in keys:
        for n in names:
            r = data[(n, *k)]
            x = list(r["items"].values())
            c = [i for i in x if i["conflict"]]
            both = [i for i in c if i["current_shown"] and i["old_shown"]]
            m = k[0] == "mem1"
            L.append(f"| {k[0]} | {k[1]} | {n} | {wilson(sum(i['ok'] for i in x), len(x))} | "
                     + (f"{wilson(sum(i['ok'] for i in c), len(c))} | {sum(i['status'] in ('outdated', 'both') for i in c)} | "
                        f"{sum(i['current_shown'] for i in c)} | {sum(i['old_shown'] for i in c)} | {len(both)} | "
                        f"{wilson(sum(i['ok'] for i in both), len(both)) if both else '-'} | " if c else "- | " * 6)
                     + f"{sum(i['gold_string'] for i in x)} | {sum(i['abstained'] for i in x)} |")
            ops.append(f"| {k[0]} | {k[1]} | {n} | {r['n_ingest']} | {r['ingest_s']:.1f} | {r['query_s']:.1f} | "
                       f"{st.mean(i['tokens'] for i in x):.0f} / {max(i['tokens'] for i in x)} | {sum(bool(i['format_ok']) for i in x)}/{len(x)} | "
                       f"{st.mean(i['words'] for i in x):.1f} / {max(i['words'] for i in x)} | {sum(i['status'] == 'both' for i in x)} | "
                       + ("- | - | - |" if m else f"{len({i['set'] for i in x})} | {r['reflections']} | "
                          f"{sum(i['refl'] for i in x)}/{sum(i['n_items'] for i in x)} |"))
    L += ops + ["", "## Paired contrasts", "", "Gained/lost = questions right only in the second / only in the first arm; p = exact sign test.", "",
                "| strategy | session | contrast | questions | metric | first | second | difference | gained | lost | p | same answer text |",
                "|" + "---|" * 12]
    for k in keys:
        for first, second in combinations(names, 2):
            A, B = data[(first, *k)]["items"], data[(second, *k)]["items"]
            common = [q for q in A if q in B]     # an arm stopped early is compared on the questions it reached
            metrics = {"SubEM": (lambda n, q: data[(n, *k)]["items"][q]["ok"])}
            if all((n, *k, q) in judged for n in (first, second) for q in common):
                metrics["judge correct"] = lambda n, q: (judged[(n, *k, q)]["answer_score"] or 0) >= 4
            for label, qs in (("all", common), ("conflict", [q for q in common if A[q]["conflict"]])):
                if not qs:
                    continue
                for metric, f in metrics.items():
                    a1, b1 = [f(first, q) for q in qs], [f(second, q) for q in qs]
                    gain, lost = sum(y and not x for x, y in zip(a1, b1)), sum(x and not y for x, y in zip(a1, b1))
                    same = sum(norm(A[q]["answer"]) == norm(B[q]["answer"]) for q in qs)
                    L.append(f"| {k[0]} | {k[1]} | {second} - {first} | {label} ({len(qs)}) | {metric} | {100 * st.mean(a1):.0f}% | "
                             f"{100 * st.mean(b1):.0f}% | {100 * (st.mean(b1) - st.mean(a1)):+.1f} pp | {gain} | {lost} | "
                             f"{sign_p(gain, lost):.3f} | {same} |")
    mem = [(n, *k) for k in keys if k[0] == "mem1" for n in names]
    if mem:
        L += ["", "## MEM1 state", ""]
        for key in mem:
            r = data[key]
            L += [f"- {key[0]} {key[2]}: {r['states']} distinct states over {r['n_ingest']} ingest turns, {r['empty_states']} empty, "
                  f"ingest format ok {r['ingest_ok'][0]}/{r['ingest_ok'][1]}; final state: `{r['last_state'][:400]}`"]
    out = ROOT / "outputs" / "checks" / f"mab_arms__{time.strftime('%Y%m%d-%H%M%S')}.md"
    out.write_text("\n".join(L) + "\n")
    print(out)


if __name__ == "__main__":
    main()
