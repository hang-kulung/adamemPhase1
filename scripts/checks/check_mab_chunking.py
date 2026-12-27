#!/usr/bin/env python
"""Offline preflight for a MAB chunk-size change (no model, no network): chunk counts, cut facts,
separated serial numbers, BGE truncation, id stability against saved runs, and baseline facts.

    TIKTOKEN_CACHE_DIR=... NLTK_DATA=... .venv/bin/python scripts/checks/check_mab_chunking.py \
        --config configs/phase1_mab_agents_full.yaml --chunk-tokens 512 \
        --bge-tokenizer tokenizer.json --qwen-tokenizer weights/best_adapter_run04/tokenizer.json \
        --root outputs/mab__agents_full__20261201-212801 --root outputs/mab__agents_full__20261212-100930 \
        --judge-items outputs/judge/mab_judge_claude-haiku-5-5_v1/items.jsonl

Reads the benchmark data and saved runs; writes only outputs/checks/mab_chunking__<stamp>.md.
"""
from __future__ import annotations

import argparse
import json
import statistics as st
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import yaml
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from benchmarks.memoryagentbench import _encoding, load_mab  # noqa: E402
from llm_judge.mab_diagnostics import SessionDiagnostics  # noqa: E402

BGE_LIMIT = 512   # includes [CLS] and [SEP]


def table(head, rows):
    out = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    return out + ["| " + " | ".join(str(c) for c in r) + " |" for r in rows] + [""]


def pct(k, n):
    return f"{100 * k / n:.1f}% ({k}/{n})" if n else "-"


def load(cfg, chunk_tokens):
    b = cfg["benchmark"]
    return load_mab(ROOT / b["data_path"], subsets=b["subsets"], context_lengths=b["context_lengths"],
                    chunk_tokens=chunk_tokens, seed=b["window_seed"])


def conversation(session):
    return [{"turn_id": t.turn_id, "role": t.role, "observation": t.observation,
             "expected_answer": t.expected_answer, "turn_metadata": t.metadata} for t in session.turns]


def analyse(session, enc, bge, qwen):
    diag = SessionDiagnostics(conversation(session), "rag")
    chunks, spans = diag.chunks, diag.spans
    chunk_of = lambda pos: next(i for i, (a, b) in enumerate(spans) if a <= pos < b)
    orphan, cut = {}, {}
    for f in diag.facts:
        text_start = diag.joined.index(f["text"], f["start"]) if f["text"] else f["start"]
        first, body = chunk_of(f["start"]), chunk_of(text_start)
        last = chunk_of(text_start + max(len(f["text"]) - 1, 0))
        if body != first:
            orphan[f["serial"]] = (first, body)      # number in one chunk, fact text in the next
        if last != body:
            cut[f["serial"]] = (body, last)          # fact text itself split
        f["body_chunk"], f["body_offset"] = body, text_start - spans[body][0]
    bge_tokens, visible_chars = [], []
    for c in chunks:
        e = bge.encode(c)
        bge_tokens.append(len(e.ids))
        visible_chars.append(len(c) if len(e.ids) <= BGE_LIMIT else e.offsets[BGE_LIMIT - 2][1])
    hidden = {f["serial"] for f in diag.facts if f["body_offset"] >= visible_chars[f["body_chunk"]]}
    targets = {}
    for t in session.turns:
        if t.role != "query":
            continue
        d = diag.diagnose(t.turn_id, [], "")
        if d["conflict_status"] == "determined":
            targets[t.turn_id] = (d["gold_fact_serial"], d["outdated_serials"])
    by = {f["serial"]: f for f in diag.facts}
    return {"diag": diag, "chunks": chunks, "orphan": orphan, "cut": cut, "bge": bge_tokens, "hidden": hidden,
            "tik": [len(enc.encode(c)) for c in chunks], "qwen": [len(qwen.encode(c).ids) for c in chunks],
            "targets": targets,
            "t_orphan": sum(g in orphan for g, _ in targets.values()),
            "t_hidden": sum(g in hidden for g, _ in targets.values()),
            "same_chunk": sum(any(by[o]["body_chunk"] == by[g]["body_chunk"] for o in old)
                              for g, old in targets.values()),
            "n_facts": len(diag.facts), "continuity": diag.parse_report["continuity"]}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--chunk-tokens", type=int, required=True)
    ap.add_argument("--bge-tokenizer", required=True)
    ap.add_argument("--qwen-tokenizer", required=True)
    ap.add_argument("--root", action="append", default=[])
    ap.add_argument("--judge-items")
    ap.add_argument("--out-dir", default=str(ROOT / "outputs" / "checks"))
    a = ap.parse_args()
    cfg = yaml.safe_load(Path(a.config).read_text())
    base = cfg["benchmark"]["chunk_tokens"]
    enc, bge, qwen = _encoding(), Tokenizer.from_file(a.bge_tokenizer), Tokenizer.from_file(a.qwen_tokenizer)
    bge.no_truncation(); bge.no_padding()
    L = [f"# MAB chunking preflight: {base} vs {a.chunk_tokens} tokens", "",
         "Chunk budget unit: tiktoken gpt-4o-mini tokens (the loader's tokenizer). No model was used.", ""]
    sessions = {n: load(cfg, n) for n in (base, a.chunk_tokens)}

    rows, res = [], {}
    for n, ss in sessions.items():
        for s in ss:
            r = res[n, s.session_id] = analyse(s, enc, bge, qwen)
            nc, bd = len(r["chunks"]), len(r["chunks"]) - 1
            over = [x for x in r["bge"] if x > BGE_LIMIT]
            rows.append([n, s.session_id, nc, r["n_facts"], f"{r['n_facts'] / nc:.0f}", r["tik"][-1],
                         f"{st.mean(r['qwen']):.0f} / {max(r['qwen'])}", f"{st.mean(r['bge']):.0f} / {max(r['bge'])}",
                         pct(len(over), nc),
                         f"{100 * sum(x - BGE_LIMIT for x in over) / sum(r['bge']):.1f}%",
                         f"{len(r['orphan'])} of {bd}", f"{len(r['cut'])} of {bd}", nc // 5])
    L += ["## Chunks", ""] + table(
        ["chunk_tokens", "session", "chunks", "facts", "facts/chunk", "last chunk (tiktoken)", "Qwen tokens mean/max",
         "BGE tokens mean/max", "chunks over BGE 512", "BGE tokens dropped", "boundaries separating a serial from its fact",
         "boundaries cutting fact text", "reflections (interval 5)"], rows)

    rows = []
    for (n, sid), r in res.items():
        t = len(r["targets"])
        if t:
            rows.append([n, sid, t, pct(r["t_orphan"], t), pct(r["t_hidden"], t), pct(r["same_chunk"], t),
                         f"{100 * min(5, len(r['chunks'])) / len(r['chunks']):.0f}%"])
    L += ["## Single-hop conflict questions", ""] + table(
        ["chunk_tokens", "session", "conflict questions", "current fact lost its serial", "current fact beyond BGE limit",
         "old and current fact in same chunk", "context covered by top 5"], rows)

    sid = "mab_fc_sh_6k_r4"
    r = res[a.chunk_tokens, sid]
    L += [f"## First 3 boundaries of {sid} at {a.chunk_tokens}", ""]
    for i in range(3):
        L += [f"- C{i:04d} ends: `{r['chunks'][i][-80:]}`", f"  C{i + 1:04d} starts: `{r['chunks'][i + 1][:80]}`"]
    L.append("")

    # --- saved runs: chunk reproduction, id stability, order, prompts
    rows, orows, prows = [], [], []
    for root in map(Path, a.root):
        for run in sorted((root / "raw" / "memoryagentbench").glob("*/*/seed*")):
            sess, strat = run.parts[-3], run.parts[-2]
            conv = json.loads((run / "conversation.json").read_text())
            new = {t.turn_id: t for t in next(s for s in sessions[a.chunk_tokens] if s.session_id == sess).turns}
            old_ing = [c["observation"] for c in conv if c["role"] == "ingest"]
            qs = [c for c in conv if c["role"] == "query"]
            same = sum(c["turn_id"] in new and new[c["turn_id"]].observation == c["observation"]
                       and new[c["turn_id"]].expected_answer == c["expected_answer"] for c in qs)
            rule = sum("larger serial numbers are newer" in c["prompt"] for c in qs)
            rows.append([strat, sess, old_ing == res[base, sess]["chunks"], pct(same, len(qs)), pct(rule, len(qs))])
            ret = json.loads((run / "retrieval.json").read_text())
            tm = json.loads((run / "timings.json").read_text())["per_turn"]
            ing = [t["total_turn_ms"] / 1000 for t in tm if t["turn_id"].startswith("C")]
            qt = [t["total_turn_ms"] / 1000 for t in tm if t["turn_id"].startswith("q")]
            ptok = [c["strategy_specific"]["prompt_tokens"] for c in qs]
            itok = [c["strategy_specific"].get("prompt_tokens") for c in conv
                    if c["role"] == "ingest" and c.get("strategy_specific")]
            itok = [x for x in itok if x]
            prows.append([strat, sess, f"{st.mean(ptok):.0f} / {max(ptok)}",
                          f"{st.mean(itok):.0f} / {max(itok)}" if itok else "-",
                          f"{st.mean(ing):.1f}", f"{st.mean(qt):.1f}", f"{(sum(ing) + sum(qt)) / 60:.0f}"])
            if strat != "mem1":
                seqs = [[i["source_turn_ids"] for i in x["retrieved_items"]] for x in ret]
                asc = sum(s == sorted(s) for s in seqs)
                refl = sum(bool(i.get("is_reflection")) for x in ret for i in x["retrieved_items"])
                tot = sum(len(x["retrieved_items"]) for x in ret)
                orows.append([strat, sess, pct(asc, len(seqs)), len({tuple(sorted(map(tuple, s))) for s in seqs}),
                              pct(refl, tot)])
    if rows:
        L += ["## Saved runs against the current loader", ""] + table(
            ["strategy", "session", f"saved chunks = loader at {base}",
             f"queries with same turn id, text and gold at {a.chunk_tokens}",
             "saved query prompts already stating the serial rule"], rows)
        L += ["## Retrieval order in the saved prompts", ""] + table(
            ["strategy", "session", "queries with memories in ascending position", "distinct retrieved sets",
             "retrieved items that are reflections"], orows)
        L += ["## Prompt size and time in the saved runs", ""] + table(
            ["strategy", "session", "query prompt tokens mean/max", "ingest prompt tokens mean/max",
             "s per ingest turn", "s per query", "sum of turn times (min)"], prows)

    if a.judge_items:
        groups = defaultdict(list)
        for line in Path(a.judge_items).read_text().splitlines():
            x = json.loads(line)
            groups[x["strategy"], x["session_id"]].append(x)
        rows = []
        for (strat, sess), xs in sorted(groups.items()):
            n, cf = len(xs), [x for x in xs if x["conflict_status"] == "determined"]
            status = Counter(x["answer_status"] for x in xs)
            rows.append([strat, sess, pct(sum(x["answer_score"] >= 4 for x in xs), n),
                         pct(sum(bool(x["success"]) for x in xs), n), pct(sum(bool(x["abstained"]) for x in xs), n),
                         pct(sum(bool(x["gold_in_context"]) for x in xs), n), len(cf),
                         sum(bool(x["uses_outdated_fact"]) for x in cf), status["both"],
                         f"{st.mean(x['answer_tokens'] for x in xs):.1f}"])
        L += ["## Judged baseline", ""] + table(
            ["strategy", "session", "judge correct", "SubEM", "abstained", "gold string in context", "conflict questions",
             "uses outdated (conflict)", "answers with old and new value", "mean answer words"], rows)

    out = Path(a.out_dir) / f"mab_chunking__{time.strftime('%Y%m%d-%H%M%S')}.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(L), encoding="utf-8")
    print(out)


if __name__ == "__main__":
    main()
