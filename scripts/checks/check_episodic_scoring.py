"""Verify the documented Episodic scoring formulas against saved runs, and profile the features.

    python scripts/checks/check_episodic_scoring.py outputs/*__agents_full__20261201-212801

Covers the previous Episodic version only (agents/episodic/); Episodic v2 runs are counted and
skipped (their formulas are covered by tests/test_episodic_v2.py).

For every EVALUATED episodic run it recomputes, from writes.json, retrieval.json and
memory_dump/episodes.sqlite (no model calls):
  A importance     = heuristic score(content, obs_kind, logged maxcos)
  B maxcos         = max cosine to every row stored earlier (episodes and reflections)
  C reflection     = round(mean of source importances, 1)
  D recency        = 1 - (T - t)/(T + 1), normalized = min-max over all stored rows (= t/T)
  E importance norm = min-max over all stored rows
  F final score    = weighted sum of the three normalized components
Writes outputs/checks/episodic_scoring__<timestamp>.md.
"""
from __future__ import annotations

import argparse
import json
import sqlite3
import statistics as st
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from agents.episodic.importance import load_rule, score  # noqa: E402

TOL = 1e-4


def pct(a, b):
    return f"{100 * a / b:.1f}%" if b else "-"


def q(xs, p):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(p * len(xs)))]


def minmax(v):
    lo, hi = min(v), max(v)
    return [0.0] * len(v) if hi == lo else [(x - lo) / (hi - lo) for x in v]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("roots", nargs="+", type=Path)
    args = ap.parse_args()
    rule = load_rule()
    out = ["# Episodic scoring check", "", f"Generated {time.strftime('%Y-%m-%d %H:%M:%S')}", ""]
    for root in args.roots:
        checks: dict[str, Counter] = defaultdict(Counter)
        fails: dict[str, list] = defaultdict(list)
        eps, refl_ok, refl_bad, runs, queries = [], 0, 0, 0, 0
        kinds, selected, refl_selected, stored_rows, t_over = Counter(), 0, 0, [], 0
        imp_sd, rec_sd, weights = [], [], Counter()
        v2_runs = 0
        top_ref, contrib = Counter(), defaultdict(list)
        for d in sorted(root.glob("raw/*/*/episodic/seed*")):
            if (json.loads((d / "status.json").read_text()) or {}).get("status") != "EVALUATED":
                continue
            if json.loads((d / "config.json").read_text()).get("_episodic_version"):
                v2_runs += 1
                continue
            runs += 1
            writes = json.loads((d / "writes.json").read_text())
            conn = sqlite3.connect(f"file:{d / 'memory_dump' / 'episodes.sqlite'}?mode=ro", uri=True)
            rows = conn.execute("SELECT episode_id, turn_index, importance, embedding, is_reflection "
                                "FROM episodes ORDER BY rowid").fetchall()
            conn.close()
            order = {r[0]: n for n, r in enumerate(rows)}
            emb = np.stack([np.frombuffer(r[3], dtype=np.float32) for r in rows])
            stored_rows.append(len(rows))

            def check(name, ok, ref):
                checks[name]["ok" if ok else "bad"] += 1
                if not ok and len(fails[name]) < 3:
                    fails[name].append(ref)

            for w in writes:
                s, ref = w["strategy_specific"], f"{d.parent.parent.name}/{w['memory_id']}"
                if s.get("is_reflection"):
                    refl_ok += 1
                    vals = s["source_importances"]
                    check("C reflection", abs(round(sum(vals) / len(vals), 1) - s["importance"]) < TOL, ref)
                    continue
                eps.append(s)
                kinds[s["obs_kind"]] += 1
                check("A importance", abs(score(w["content"], s["obs_kind"], s["maxcos"], rule)["importance"]
                                          - s["importance"]) < TOL, ref)
                n = order[w["memory_id"]]
                if n == 0:
                    check("B maxcos", s["maxcos"] is None, ref)
                else:
                    e = emb[n]
                    sims = emb[:n] @ e / (np.linalg.norm(emb[:n], axis=1) * np.linalg.norm(e))
                    check("B maxcos", abs(float(sims.max()) - s["maxcos"]) < 1e-3, ref)
            conv = json.loads((d / "conversation.json").read_text())
            n_ingest = sum(1 for c in conv if c.get("role") == "ingest")
            refl_bad += n_ingest // 5 - sum(1 for r in rows if r[4])

            T = max(r[1] for r in rows)
            idx = {r[0]: r[1] for r in rows}
            rec_n = dict(zip(idx, minmax([1 - (T - r[1]) / (T + 1) for r in rows])))
            imp_n = dict(zip(idx, minmax([r[2] / 10 for r in rows])))
            if len(rows) > 1:
                imp_sd.append(st.pstdev(imp_n.values())); rec_sd.append(st.pstdev(rec_n.values()))
            for r in json.loads((d / "retrieval.json").read_text()):
                if not r.get("retrieved_items"):
                    continue
                queries += 1
                w = (r.get("strategy_specific") or {}).get("weights") or {"recency": .34, "relevance": .33, "importance": .33}
                weights[json.dumps(w)] += 1
                for i in r["retrieved_items"]:
                    m, ref = i["memory_id"], f"{d.parent.parent.name}/{r['turn_id']}/{i['memory_id']}"
                    selected += 1; refl_selected += i["is_reflection"]
                    if i["rank"] == 1:
                        top_ref["reflection" if i["is_reflection"] else "episode"] += 1
                    check("D recency", abs(i["recency_score"] - (1 - (T - idx[m]) / (T + 1))) < TOL
                          and abs(i["normalized_recency_score"] - rec_n[m]) < TOL
                          and (T == 0 or abs(rec_n[m] - idx[m] / T) < TOL), ref)
                    check("E importance norm", abs(i["normalized_importance_score"] - imp_n[m]) < TOL, ref)
                    s = (w["recency"] * i["normalized_recency_score"] + w["relevance"] * i["normalized_relevance_score"]
                         + w["importance"] * i["normalized_importance_score"])
                    check("F final score", abs(s - i["score"]) < TOL, ref)
                    for k in ("recency", "relevance", "importance"):
                        contrib[k].append(i[f"normalized_{k}_score"])
        if v2_runs:
            out += [f"## {root.name}", "", f"- {v2_runs} Episodic v2 runs skipped", ""]
        if not runs:
            continue
        n = len(eps)
        out += [f"## {root.name}", "",
                f"- runs {runs}, episodes {n}, reflections stored {refl_ok} (discarded: {refl_bad}), "
                f"questions with retrieval {queries}, stored rows per run median {st.median(stored_rows):g} "
                f"min {min(stored_rows)} max {max(stored_rows)}", f"- weights used: {dict(weights)}", "",
                "| check | ok | failed | examples |", "|---|---|---|---|"]
        out += [f"| {k} | {v['ok']} | {v['bad']} | {fails[k]} |" for k, v in sorted(checks.items())]
        imp = [s["importance"] for s in eps]; mc = [s["maxcos"] for s in eps if s["maxcos"] is not None]
        out += ["", f"- obs kinds: {dict(kinds)}",
                f"- f_num = 1: {pct(sum(s['f_num'] >= 1 for s in eps), n)}; f_num = 0: {pct(sum(s['f_num'] == 0 for s in eps), n)}",
                f"- f_ent = 1: {pct(sum(s['f_ent'] >= 1 for s in eps), n)}; f_ent = 0: {pct(sum(s['f_ent'] == 0 for s in eps), n)}",
                f"- f_fact = 1: {pct(sum(s['f_fact'] >= 1 for s in eps), n)}",
                f"- maxcos p10/p50/p90: {q(mc, .1):.3f} / {q(mc, .5):.3f} / {q(mc, .9):.3f}; "
                f"nov mean {st.mean(s['nov'] for s in eps):.3f}",
                f"- episode importance min/p10/p50/p90/max: {min(imp)} / {q(imp, .1)} / {q(imp, .5)} / {q(imp, .9)} / {max(imp)}",
                f"- spread (std) of normalized values over all stored rows, run mean: recency {st.mean(rec_sd):.3f}, importance {st.mean(imp_sd):.3f}",
                f"- selected top-5 items that are reflections: {pct(refl_selected, selected)}; rank 1: {dict(top_ref)}",
                "- mean normalized value of selected items: " + ", ".join(f"{k} {st.mean(v):.3f}" for k, v in contrib.items()), ""]
    path = ROOT / "outputs" / "checks" / f"episodic_scoring__{time.strftime('%Y%m%d-%H%M%S')}.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(out) + "\n", encoding="utf-8")
    print(path)


if __name__ == "__main__":
    main()
