"""Stage 3 offline gating check on dev sessions (BGE only, no LLM).

Reads the routing logs of the Stage 3 dev run and writes
outputs/checks/adaptive_stage3_recall__<YYYYMMDD-HHMMSS>.md with, per benchmark and configuration:
- turn destinations (skipped, RAG only, Episodic only, both), each unique turn counted once;
- gold evidence turns stored in at least one store and in RAG;
- RAG top-5 evidence recall per question, gated stores vs full stores, and the difference;
- the same recall split by question category.
Figures are optimistic: the MLPs were trained on these sessions.

Usage: python scripts/checks/adaptive_stage3_recall.py [run_root]
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from agents.adaptive.dev_sessions import load_dev_sessions  # noqa: E402
from agents.adaptive.embedder import BGEEmbedder  # noqa: E402

CONFIG = REPO_ROOT / "configs" / "adaptive" / "stage2_mix.yaml"
DEFAULT_RUN = REPO_ROOT / "outputs" / "adaptive_stage3" / "dev"
OUT_DIR = REPO_ROOT / "outputs" / "checks"
SEED_DIR = "seed1337"
TOP_K = 5
CONFIG_FOLDERS = {"full": "adaptive_full", "no_router": "adaptive_no_router", "no_scorer": "adaptive_no_scorer"}
CONFIG_ORDER = list(CONFIG_FOLDERS)
BENCH_ORDER = ["adamem", "locomo"]


def load_destinations(run_root: Path, bench: str, session_id: str) -> dict[str, dict[str, list[str]]]:
    out = {}
    for name, folder in CONFIG_FOLDERS.items():
        path = run_root / "raw" / bench / session_id / folder / SEED_DIR / "memory_dump" / "routing.json"
        data = json.loads(path.read_text(encoding="utf-8"))
        out[name] = {r["turn_id"]: list(r["destinations"]) for r in data["ingest"]}
    return out


def categorize(dests: list[str]) -> str:
    if not dests:
        return "skipped"
    if "rag" in dests and "epi" in dests:
        return "both"
    return "rag_only" if "rag" in dests else "epi_only"


def topk(sims: np.ndarray, mask: np.ndarray, ids: list[str]) -> list[str]:
    idx = np.flatnonzero(mask)
    if idx.size == 0:
        return []
    order = idx[np.argsort(-sims[idx], kind="stable")][:TOP_K]
    return [ids[i] for i in order]


def pct(x: float) -> str:
    return f"{100 * x:.1f}%"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("run_root", nargs="?", type=Path, default=DEFAULT_RUN)
    args = ap.parse_args(argv)
    run_root = args.run_root if args.run_root.is_absolute() else REPO_ROOT / args.run_root

    cfg = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    emb = cfg["embedding"]
    embedder = BGEEmbedder(emb["model"], device=emb["device"], dim=emb["dim"],
                           max_tokens=emb["max_tokens"], batch_size=emb["batch_size"])
    sessions = load_dev_sessions(cfg["data"], cfg["tasks"], cfg["benches"])

    turn_cat = defaultdict(lambda: defaultdict(int))     # (bench, cfg) -> category -> turns
    question_turns = defaultdict(int)                     # bench -> question ingest turns
    pairs = defaultdict(int)                              # bench -> evidence pairs
    missing = defaultdict(int)                            # bench -> evidence ids never ingested
    ev_stored = defaultdict(int)                          # (bench, cfg) -> pairs stored in any store
    ev_rag = defaultdict(int)                             # (bench, cfg) -> pairs stored in RAG
    n_q = defaultdict(int)                                # bench -> questions with evidence
    n_no_ev = defaultdict(int)                            # bench -> questions without evidence
    recall = defaultdict(list)                            # (bench, cfg) -> per-question recall
    contam = defaultdict(int)                             # (bench, cfg) -> questions with own question turn in top-5
    cat_recall = defaultdict(list)                        # (bench, category, cfg) -> per-question recall
    cat_n = defaultdict(int)                              # (bench, category) -> questions

    for s in sessions:
        bench = s.benchmark
        ingest = [t for t in s.turns if t.role == "ingest"]
        queries = [t for t in s.turns if t.role == "query"]
        ids = [t.turn_id for t in ingest]
        idx_of = {tid: i for i, tid in enumerate(ids)}
        dests = load_destinations(run_root, bench, s.session_id)
        for name in CONFIG_ORDER:
            if set(dests[name]) != set(ids):
                raise ValueError(f"{s.session_id}/{name}: routing turns differ from ingest turns")

        q_ids = {t.turn_id for t in ingest if t.metadata.get("is_question")}
        question_turns[bench] += len(q_ids)
        for name in CONFIG_ORDER:
            for tid in ids:
                turn_cat[(bench, name)][categorize(dests[name][tid])] += 1

        # Same inputs as the live agent: raw observation for stored turns, observation for queries.
        vecs = np.asarray(embedder.embed32([t.observation for t in ingest] + [q.observation for q in queries]),
                          dtype=np.float64)
        M, Q = vecs[: len(ingest)], vecs[len(ingest):]
        full_mask = np.ones(len(ids), dtype=bool)
        masks = {name: np.array(["rag" in dests[name][tid] for tid in ids], dtype=bool) for name in CONFIG_ORDER}

        for qi, q in enumerate(queries):
            E = list(dict.fromkeys(q.ground_truth_evidence_turn_ids or []))
            if not E:
                n_no_ev[bench] += 1
                continue
            n_q[bench] += 1
            cat = q.category or "unknown"
            cat_n[(bench, cat)] += 1
            sims = M @ Q[qi]

            for e in E:
                pairs[bench] += 1
                if e not in idx_of:
                    missing[bench] += 1
                    continue
                for name in CONFIG_ORDER:
                    d = dests[name][e]
                    ev_stored[(bench, name)] += bool(d)
                    ev_rag[(bench, name)] += "rag" in d

            top_full = topk(sims, full_mask, ids)
            r_full = len(set(E) & set(top_full)) / len(E)
            cat_recall[(bench, cat, "all")].append(r_full)
            recall[(bench, "all")].append(r_full)
            for name in CONFIG_ORDER:
                top = topk(sims, masks[name], ids)
                r = len(set(E) & set(top)) / len(E)
                recall[(bench, name)].append(r)
                cat_recall[(bench, cat, name)].append(r)
                if q_ids & set(top):
                    contam[(bench, name)] += 1
            if q_ids & set(top_full):
                contam[(bench, "all")] += 1

    try:
        shown_run = run_root.relative_to(REPO_ROOT)
    except ValueError:
        shown_run = run_root

    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / f"adaptive_stage3_recall__{stamp}.md"

    L = [
        f"# Adaptive Stage 3 gating and recall check: {shown_run}",
        "",
        f"Generated: {datetime.now().isoformat(timespec='seconds')}",
        "",
        "**Optimistic.** The MLPs were trained on these same dev sessions, so these figures overstate held-out gating quality.",
        "",
        "## Disclosures",
        "",
        "- Dev sessions only. BGE only (`BAAI/bge-small-en-v1.5`, CPU). No LLM, no judge.",
        "- Destinations are read from the Stage 3 dev run `routing.json` (mock LLM; routing does not depend on it).",
        "- Thresholds and MLPs unchanged.",
        "- Full store = every ingest turn of the session (no gating). Gated store = ingest turns whose destinations include RAG, per configuration.",
        "- Retrieval follows the live RAG rule: stored text is the raw observation (with header); the query is the observation; cosine top-5; the question's own ingest turn is not excluded.",
        "- Recall per question = (gold evidence turns in top-5) / (gold evidence turns). Evidence ids never ingested count as not retrieved. Questions without evidence are skipped.",
        "- Evidence pairs are pooled over question-evidence pairs; one turn used as evidence by several questions is counted once per question.",
        "- Episodic retrieval quality is not reported (its ratings come from the mock model).",
        "- `no_selector` is not part of this check (it has the same gating as `full`).",
        "",
        "## 1. Turn destinations (each unique ingest turn counted once)",
        "",
        "| benchmark | configuration | turns | skipped | RAG only | Episodic only | both | question turns |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for bench in BENCH_ORDER:
        for name in CONFIG_ORDER:
            c = turn_cat[(bench, name)]
            tot = sum(c.values())
            def sh(k):
                return f"{c[k]} ({pct(c[k] / tot)})" if tot else "0"
            L.append(f"| {bench} | {name} | {tot} | {sh('skipped')} | {sh('rag_only')} | {sh('epi_only')} | {sh('both')} | {question_turns[bench]} |")

    L += [
        "",
        "## 2. Gold evidence turns stored",
        "",
        "Pooled over question-evidence pairs. Denominator includes pairs whose turn was never ingested.",
        "",
        "| benchmark | configuration | pairs | never ingested | stored in at least one store | stored in RAG |",
        "|---|---|---|---|---|---|",
    ]
    for bench in BENCH_ORDER:
        for name in CONFIG_ORDER:
            P = pairs[bench]
            L.append(f"| {bench} | {name} | {P} | {missing[bench]} | {ev_stored[(bench, name)]} ({pct(ev_stored[(bench, name)] / P) if P else 'n/a'}) "
                     f"| {ev_rag[(bench, name)]} ({pct(ev_rag[(bench, name)] / P) if P else 'n/a'}) |")

    L += [
        "",
        "## 3. RAG top-5 evidence recall per question",
        "",
        "Difference = gated minus full, in percentage points (paired on the same questions).",
        "",
        "| benchmark | configuration | questions | full-store recall | gated recall | difference (pp) |",
        "|---|---|---|---|---|---|",
    ]
    for bench in BENCH_ORDER:
        full = recall[(bench, "all")]
        for name in CONFIG_ORDER:
            g = recall[(bench, name)]
            fm = np.mean(full) if full else float("nan")
            gm = np.mean(g) if g else float("nan")
            L.append(f"| {bench} | {name} | {n_q[bench]} (no evidence skipped: {n_no_ev[bench]}) | {pct(fm)} | {pct(gm)} | {100 * (gm - fm):+.1f} |")

    L += [
        "",
        "Share of questions with any question-ingest turn in the top-5 (contamination, as live):",
        "",
        "| benchmark | all stores | " + " | ".join(CONFIG_ORDER) + " |",
        "|---|---|" + "---|" * len(CONFIG_ORDER),
    ]
    for bench in BENCH_ORDER:
        n = n_q[bench]
        row = [pct(contam[(bench, "all")] / n) if n else "n/a"]
        row += [pct(contam[(bench, name)] / n) if n else "n/a" for name in CONFIG_ORDER]
        L.append(f"| {bench} | " + " | ".join(row) + " |")

    L += [
        "",
        "## 4. RAG top-5 recall by question category",
        "",
        "| benchmark | category | questions | configuration | full-store recall | gated recall | difference (pp) |",
        "|---|---|---|---|---|---|---|",
    ]
    cats = sorted({(b, c) for (b, c) in cat_n}, key=lambda x: (BENCH_ORDER.index(x[0]), str(x[1])))
    for bench, cat in cats:
        full = cat_recall[(bench, cat, "all")]
        fm = np.mean(full)
        for name in CONFIG_ORDER:
            g = cat_recall[(bench, cat, name)]
            gm = np.mean(g)
            L.append(f"| {bench} | {cat} | {cat_n[(bench, cat)]} | {name} | {pct(fm)} | {pct(gm)} | {100 * (gm - fm):+.1f} |")

    L += ["", f"Run root: {shown_run}", ""]
    out.write_text("\n".join(L), encoding="utf-8")
    print(f"wrote {out.relative_to(REPO_ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
