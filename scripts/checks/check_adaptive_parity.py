#!/usr/bin/env python
"""Parity check for the adaptive gates (Read, Write, Importance).

Compares the port in agents/adaptive/ against
  (a) the saved dataset files of adamem_MLP, and
  (b) the reference code of adamem_MLP, imported read-only and run live.

Scope: dev rows only. Read and Write features are computed only for dev rows;
Read sessions are selected only when they contain dev rows (groups are split as
a whole, so no held-out group is run). Write's reference loader reads every
group's text, but features and forward passes are computed for dev rows only.

  HF_HUB_OFFLINE=1 python scripts/checks/check_adaptive_parity.py

Writes outputs/checks/adaptive_parity__<YYYYMMDD-HHMMSS>.md and exits 1 on any failure.
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
import sys
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault("HF_HUB_OFFLINE", "1")
sys.dont_write_bytecode = True

import numpy as np  # noqa: E402
import torch  # noqa: E402
import yaml  # noqa: E402

PHASE1 = Path(__file__).resolve().parents[2]
REF = Path("/home/hang_kulung21/Downloads/Major/adamem_MLP")
sys.path.insert(0, str(PHASE1))

from agents.adaptive.config import (CONFIG_DIR, IMPORTANCE_MODEL_DIR, MODEL_DIR,  # noqa: E402
                                    READ_MODEL_DIR, SEEDS, WRITE_MODEL_DIR, load_yaml)
from agents.adaptive.embedder import BGEEmbedder  # noqa: E402
from agents.adaptive.features_read import EpisodicItem, FEATURES as READ_FEATURES  # noqa: E402
from agents.adaptive.features_read import ReadFeatures, ReadInput  # noqa: E402
from agents.adaptive.features_write import FEATURES as WRITE_FEATURES  # noqa: E402
from agents.adaptive.features_write import WriteFeatures  # noqa: E402
from agents.adaptive.importance import ImportanceScorer  # noqa: E402
from agents.adaptive.read_selector import ReadSelector  # noqa: E402
from agents.adaptive.write_router import WriteRouter  # noqa: E402

CSV_READ = REF / "datasets/read_mlp/read_mlp_dataset.csv"
CSV_WRITE = REF / "datasets/write_mlp/write_mlp_dataset.csv"
CSV_IMP = REF / "datasets/importance/importance_dataset.csv"
EMB_IMP = REF / "datasets/importance/embeddings.npy"
REF_RUNS = REF / "full_benchmark_runs(1)"

TOL_FEAT = 1e-5      # CSV features are rounded to 6 decimals; live reference uses float64 embeddings
TOL_FWD = 1e-6       # same inputs, same weights
TOL_EMB = 1e-4       # float32 batch composition differs from the saved run
TOL_SCORE = 1e-5


class Rule:
    def __init__(self, rid, title, tol):
        self.rid, self.title, self.tol = rid, title, tol
        self.n = 0
        self.worst = 0.0
        self.failed = []

    def add(self, key, diff, note=""):
        self.n += 1
        d = float(diff)
        if not np.isfinite(d):
            self.failed.append((key, note or "not finite"))
            return
        self.worst = max(self.worst, d)
        if d > self.tol:
            self.failed.append((key, note or f"{d:.3g}"))

    @property
    def ok(self):
        return self.n > 0 and not self.failed


def load_csv(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_reference():
    sys.path.insert(0, str(REF))
    import importance.train.mlp as IMLP
    import importance.train.stage_e as IE
    import read_mlp.features as RF
    import read_mlp.join as RJ
    import read_mlp.train.mlp as RMLP
    import write_mlp.features as WF
    import write_mlp.rows as WR
    import write_mlp.train.mlp as WMLP
    import write_mlp.turns as WT
    return SimpleNamespace(IMLP=IMLP, IE=IE, RF=RF, RJ=RJ, RMLP=RMLP, WF=WF, WR=WR, WMLP=WMLP, WT=WT)


# ---------------------------------------------------------------- R_H, R_C: files and configs
def check_files(rules):
    expected = []
    for s in SEEDS:
        expected += [(f"read/mlp_seed{s}.pt", f"models/read_mlp/mlp_seed{s}.pt"),
                     (f"write/mlp_seed{s}.pt", f"models/write_mlp/mlp_seed{s}.pt"),
                     (f"importance/mlp_seed_{s}.pt", f"models/importance/mlp_seed_{s}.pt")]
    expected += [("read/scaler.json", "models/read_mlp/scaler.json"),
                 ("write/scaler.json", "models/write_mlp/scaler.json"),
                 ("read/config.yaml", "models/read_mlp/config.yaml"),
                 ("write/config.yaml", "models/write_mlp/config.yaml"),
                 ("importance/config.yaml", "models/importance/config.yaml"),
                 ("importance/thresholds.json", "models/importance/thresholds.json")]

    sums = {}
    for line in (MODEL_DIR / "SHA256SUMS.txt").read_text().splitlines():
        if line.strip():
            digest, rel = line.split(maxsplit=1)
            rel = rel.strip().lstrip("*")
            sums[rel[2:] if rel.startswith("./") else rel] = digest
    listed = set(sums)
    wanted = {p for p, _ in expected}

    for port_rel, ref_rel in expected:
        port_path = MODEL_DIR / port_rel
        ref_path = REF / ref_rel
        actual = sha256(port_path)
        rules["H1"].add(port_rel, 0 if sums.get(port_rel) == actual else 1,
                        note="manifest mismatch or missing entry")
        rules["H2"].add(port_rel, 0 if actual == sha256(ref_path) else 1,
                        note=f"differs from {ref_rel}")
    extra = listed - wanted
    if extra or listed != wanted:
        rules["H1"].add("manifest", 1, note=f"entries differ from expected set: {sorted(extra)}")

    pairs = [("read_features.yaml", "read_mlp/config.yaml"),
             ("write_features.yaml", "write_mlp/config.yaml"),
             ("importance.yaml", "importance/config.yaml")]
    for port_name, ref_rel in pairs:
        same = load_yaml(CONFIG_DIR / port_name) == yaml.safe_load((REF / ref_rel).read_text())
        rules["C1"].add(port_name, 0 if same else 1, note=f"differs from {ref_rel}")


# ---------------------------------------------------------------- Read
def read_inputs(ns, run, bench, sid, entry, accepted):
    """Port inputs for every query of one session, built from the run artifacts.

    Mirrors read_mlp.features.process_session: AdaMem history stops before the
    evaluation turn; LoCoMo history is the whole ingest list.
    """
    RF = ns.RF
    conv = run["rag"]["conversation"]
    ingest = RF.ingest_turns(conv)
    rag_writes = tuple((RF._src(w), w["content"]) for w in run["rag"]["writes"])
    out = {}
    for qt in RF.query_turns(conv):
        query = qt["observation"]
        if bench == "adamem":
            i = RF.eval_ingest_index(entry, ingest, query, check_text=not accepted)
            history, eval_id = ingest[:i], ingest[i]["turn_id"]
        else:
            history, eval_id = ingest, None
        stored = next(r for r in run["episodic"]["retrieval"] if r["turn_id"] == qt["turn_id"])
        items = tuple(EpisodicItem(it["memory_id"], it["content"], tuple(it["source_turn_ids"]),
                                   bool(it["is_reflection"])) for it in stored["retrieved_items"])
        state = ""
        if history:
            ent = [m for m in run["mem1"]["memory_state"] if m["turn_id"] == history[-1]["turn_id"]]
            if len(ent) != 1:
                raise RuntimeError(f"{sid}: mem1 memory_state has {len(ent)} entries")
            state = ent[0]["is_state"] or ""
        out[qt["turn_id"]] = ReadInput(
            bench=bench, query=query,
            history_ids=tuple(t["turn_id"] for t in history),
            history_obs=tuple(t["observation"] for t in history),
            rag_writes=rag_writes, episodic_items=items, mem1_state=state, eval_turn_id=eval_id)
    return out


def ref_seed_models(build, model_dir, pattern, n_in, hidden, n_out_dropout, n_out=None):
    models = []
    for s in SEEDS:
        m = build(n_in, hidden, n_out_dropout)
        sd = torch.load(model_dir / pattern.format(seed=s), weights_only=True, map_location="cpu")
        m.load_state_dict(sd)
        m.eval()
        models.append(m)
    return models


def ref_standard_forward(models, mean, std, X, column=None):
    """Seed mean of softmax probabilities (column=None) or of one column."""
    x = torch.tensor((np.asarray(X, dtype=np.float64) - mean) / std, dtype=torch.float32)
    with torch.no_grad():
        probs = [torch.softmax(m(x).double(), dim=1).numpy() for m in models]
    out = np.mean(probs, axis=0)
    return out if column is None else out[:, column]


def check_read(ns, rules, emb):
    RF, RJ = ns.RF, ns.RJ
    rcfg_ref = RJ.load_config(REF / "read_mlp/config.yaml")
    rcfg = load_yaml(CONFIG_DIR / "read_features.yaml")
    ref_emb = RF.Embedder(rcfg_ref)
    kf = RF.KeywordFlags(rcfg_ref)
    cw = RF.ContentWords(rcfg_ref)
    port_feats = ReadFeatures(rcfg, emb)

    manifest = {s["session_id"]: s for s in
                json.loads((REF / rcfg_ref["paths"]["adamem_manifest"]).read_text())["sessions"]}

    rows = load_csv(CSV_READ)
    by_session = defaultdict(list)
    for r in rows:
        by_session[(r["benchmark"], r["question_id"].split("|")[0])].append(r)

    keys, X_port, X_csv = [], [], []
    dev_sessions = 0
    for (bench, sid), srows in sorted(by_session.items()):
        splits = {r["split"] for r in srows}
        if splits == {"heldout"}:
            continue
        if "heldout" in splits:
            raise RuntimeError(f"{bench}/{sid} mixes dev and held-out rows")
        dev_sessions += 1
        run = RF.load_run(REF_RUNS, bench, sid, seed_dir=rcfg_ref["seed_dir"])
        entry = manifest.get(sid)
        accepted = sid in rcfg_ref.get("eval_text_mismatch_accepted", [])
        live = {tid: f for tid, _q, f, _d in
                RF.process_session(rcfg_ref, ref_emb, kf, cw, run, bench, sid, entry)}
        inputs = read_inputs(ns, run, bench, sid, entry, accepted)

        for r in srows:
            if r["split"] != "dev":
                continue
            tid = r["question_id"].split("|")[1]
            key = f"read|{bench}|{r['question_id']}"
            if tid not in inputs or tid not in live:
                rules["R1"].add(key, np.inf, note="question not found in run")
                continue
            x = inputs[tid]
            rules["R4"].add(key, 0 if r["query"] == x.query else 1, note="query text differs")
            f_port, _ = port_feats.compute(x)
            p = np.array([f_port[n] for n in READ_FEATURES])
            c = np.array([float(r[n]) for n in READ_FEATURES])
            g = np.array([live[tid][n] for n in READ_FEATURES])
            rules["R1"].add(key, np.max(np.abs(p - c)))
            rules["R2"].add(key, np.max(np.abs(p - g)))
            keys.append(key)
            X_port.append(p)
            X_csv.append(c)

    # Forward passes on the same inputs
    X_port = np.array(X_port)
    X_csv = np.array(X_csv)
    ref_models = ref_seed_models(ns.RMLP.build, REF / "models/read_mlp", "mlp_seed{seed}.pt", 20, [64, 32], 0.0)
    rs = json.loads((REF / "models/read_mlp/scaler.json").read_text())
    ref_p_port = ref_standard_forward(ref_models, np.array(rs["mean"]), np.array(rs["std"]), X_port)
    ref_p_csv = ref_standard_forward(ref_models, np.array(rs["mean"]), np.array(rs["std"]), X_csv)

    selector = ReadSelector(READ_MODEL_DIR)
    port_p = selector.probabilities(X_port)
    for i, key in enumerate(keys):
        rules["R3"].add(key, np.max(np.abs(port_p[i] - ref_p_port[i])))
        rules["R5"].add(key, 0 if np.argmax(port_p[i]) == np.argmax(ref_p_csv[i]) else 1,
                        note="argmax differs from reference on dataset features")
    print(f"read: {len(keys)} dev rows over {dev_sessions} sessions", flush=True)


# ---------------------------------------------------------------- Write
def check_write(ns, rules, emb):
    WF, WR, WT = ns.WF, ns.WR, ns.WT
    wcfg_ref = WT.load_config(REF / "write_mlp/config.yaml")
    wcfg = load_yaml(CONFIG_DIR / "write_features.yaml")
    kw_ref = WF.Keywords(wcfg_ref)
    emb_ref = WF.Embedder(wcfg_ref)
    port_feats = WriteFeatures(wcfg, emb)

    index = {}
    for bench in ("adamem", "locomo"):
        loaded, unmatched = WR.load_rows(wcfg_ref, bench)
        if unmatched:
            print(f"write: {bench} has {len(unmatched)} unmatched stored turns (reference loader)", flush=True)
        for r in loaded:
            index[(r["benchmark"], r["group_id"], r["turn_id"])] = r

    rows = load_csv(CSV_WRITE)
    keys, X_port, X_csv = [], [], []
    for r in rows:
        if r["split"] != "dev":
            continue
        key = f"write|{r['benchmark']}|{r['group_id']}|{r['turn_id']}"
        ref_row = index.get((r["benchmark"], r["group_id"], r["turn_id"]))
        if ref_row is None or ref_row["split"] != "dev":
            rules["W1"].add(key, np.inf, note="row not produced by reference loader")
            continue
        rules["W1"].add(key, 0 if ref_row["text"] == r["text"] else 1, note="text differs")
        role, text, history = ref_row["role"], ref_row["text"], ref_row["history"]
        p = np.array([port_feats.compute(role, text, history)[n] for n in WRITE_FEATURES])
        c = np.array([float(r[n]) for n in WRITE_FEATURES])
        g = WF.turn_features(kw_ref, emb_ref, role, text, history, wcfg_ref["embedding"]["recent_turns"])
        g = np.array([g[n] for n in WRITE_FEATURES])
        rules["W2"].add(key, np.max(np.abs(p - c)))
        rules["W3"].add(key, np.max(np.abs(p - g)))
        keys.append(key)
        X_port.append(p)
        X_csv.append(c)

    X_port = np.array(X_port)
    X_csv = np.array(X_csv)
    ref_models = ref_seed_models(ns.WMLP.build, REF / "models/write_mlp", "mlp_seed{seed}.pt", 16, [16], 0.0)
    ws = json.loads((REF / "models/write_mlp/scaler.json").read_text())["mlp"]
    mean, std = np.array(ws["mean"]), np.array(ws["std"])
    ref_p_port = ref_standard_forward(ref_models, mean, std, X_port, column=1)
    ref_p_csv = ref_standard_forward(ref_models, mean, std, X_csv, column=1)
    threshold = float(load_yaml(REF / "models/write_mlp/config.yaml")["threshold"])

    router = WriteRouter(WRITE_MODEL_DIR)
    port_p = router.p_epi(X_port)
    port_dec = router.to_episodic(X_port)
    for i, key in enumerate(keys):
        rules["W4"].add(key, abs(port_p[i] - ref_p_port[i]))
        ref_dec = ref_p_csv[i] > threshold
        rules["W5"].add(key, 0 if bool(port_dec[i]) == bool(ref_dec) else 1,
                        note="routing decision differs from reference on dataset features")
    print(f"write: {len(keys)} dev rows", flush=True)


# ---------------------------------------------------------------- Importance
def check_importance(ns, rules, emb):
    IE, IMLP = ns.IE, ns.IMLP
    rows = load_csv(CSV_IMP)
    saved = np.load(EMB_IMP)
    if saved.shape != (len(rows), 384):
        raise RuntimeError(f"embeddings shape {saved.shape} does not match {len(rows)} rows")
    dev_idx = [i for i, r in enumerate(rows) if r["split"] == "dev"]
    keys = [f"importance|{rows[i]['benchmark']}|{rows[i]['turn_id']}" for i in dev_idx]

    port_emb = emb.embed32([rows[i]["text"] for i in dev_idx])
    saved_dev = saved[dev_idx]
    for key, a, b in zip(keys, port_emb, saved_dev):
        rules["I1"].add(key, np.max(np.abs(a.astype(np.float64) - b.astype(np.float64))))

    # Reference forward on the saved embeddings
    ref_scores = []
    members = []
    for s in SEEDS:
        ck = torch.load(REF / "models/importance" / f"mlp_seed_{s}.pt", weights_only=False, map_location="cpu")
        m = IMLP.build(ck["scaler_mean"].shape[0], list(ck["hidden"]), float(ck["dropout"]))
        m.load_state_dict(ck["state_dict"])
        m.eval()
        members.append((m, np.asarray(ck["scaler_mean"], dtype=np.float64),
                        np.asarray(ck["scaler_scale"], dtype=np.float64)))
    for m, mean, scale in members:
        x = torch.tensor((saved_dev.astype(np.float64) - mean) / scale, dtype=torch.float32)
        with torch.no_grad():
            ref_scores.append(torch.sigmoid(m(x).squeeze(1)).numpy().astype(np.float64))
    ref_scores = np.mean(ref_scores, axis=0)
    thr = json.loads((REF / "models/importance/thresholds.json").read_text())
    ref_cls = IE.classify(ref_scores, float(thr["t_low"]), float(thr["t_high"]))

    scorer = ImportanceScorer(IMPORTANCE_MODEL_DIR)
    port_scores = scorer.scores(port_emb)
    port_cls = scorer.classify(port_scores)
    for i, key in enumerate(keys):
        rules["I2"].add(key, abs(port_scores[i] - ref_scores[i]))
        rules["I3"].add(key, 0 if int(port_cls[i]) == int(ref_cls[i]) else 1,
                        note="class differs from reference")
    dist = np.bincount(np.asarray(ref_cls, dtype=int), minlength=3).tolist()
    print(f"importance: {len(keys)} dev rows, reference class counts (0,1,2) = {dist}", flush=True)


# ---------------------------------------------------------------- report
RULE_DEFS = [
    ("H1", "Model files match SHA256SUMS.txt (21 files, exact manifest set)", 0.0),
    ("H2", "Model copies are byte-identical to adamem_MLP sources", 0.0),
    ("C1", "configs/adaptive/*.yaml equal the reference configs (loaded dicts)", 0.0),
    ("R1", "Read features vs read_mlp_dataset.csv (dev rows)", TOL_FEAT),
    ("R2", "Read features vs live reference process_session (dev rows)", TOL_FEAT),
    ("R3", "Read softmax vs reference forward on the same features", TOL_FWD),
    ("R4", "Read query text vs dataset query column", 0.0),
    ("R5", "Read argmax vs reference argmax on dataset features", 0.0),
    ("W1", "Write rows from reference loader match dataset text (dev rows)", 0.0),
    ("W2", "Write features vs write_mlp_dataset.csv (dev rows)", TOL_FEAT),
    ("W3", "Write features vs live reference turn_features (dev rows)", TOL_FEAT),
    ("W4", "Write p_epi vs reference forward on the same features", TOL_FWD),
    ("W5", "Write routing (p_epi > threshold) vs reference on dataset features", 0.0),
    ("I1", "Re-embedded importance text vs embeddings.npy (dev rows)", TOL_EMB),
    ("I2", "Importance score vs reference forward on saved embeddings", TOL_SCORE),
    ("I3", "Importance class vs reference classify", 0.0),
]


def write_report(rules, path, elapsed):
    lines = ["# Adaptive gate parity check", "",
             f"- Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
             f"- Interpreter: {sys.executable}",
             f"- Torch {torch.__version__}, numpy {np.__version__}",
             f"- Scope: dev rows only. Reference code: {REF} (read-only, imported live).",
             f"- Elapsed: {elapsed:.0f} s", "",
             "| Rule | Check | Items | Worst diff | Tolerance | Failed | Status |",
             "|---|---|---:|---:|---:|---:|---|"]
    all_ok = True
    for rid, title, tol in RULE_DEFS:
        r = rules[rid]
        status = "PASS" if r.ok else "FAIL"
        all_ok &= r.ok
        lines.append(f"| {rid} | {title} | {r.n} | {r.worst:.3g} | {tol:g} | {len(r.failed)} | {status} |")
    lines += ["", f"**Overall: {'PASS' if all_ok else 'FAIL'}**", ""]
    failing = [(rid, rules[rid]) for rid, _, _ in RULE_DEFS if rules[rid].failed]
    if failing:
        lines += ["## Failures (first 5 per rule)", ""]
        for rid, r in failing:
            lines.append(f"- {rid}: " + "; ".join(f"`{k}` ({note})" for k, note in r.failed[:5]))
        lines.append("")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return all_ok


def main():
    t0 = time.time()
    rules = {rid: Rule(rid, title, tol) for rid, title, tol in RULE_DEFS}
    check_files(rules)
    print("files and configs checked", flush=True)

    ns = load_reference()
    emb = BGEEmbedder("BAAI/bge-small-en-v1.5", device="cpu", dim=384, max_tokens=512, batch_size=32)
    check_read(ns, rules, emb)
    check_write(ns, rules, emb)
    check_importance(ns, rules, emb)

    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    path = PHASE1 / "outputs" / "checks" / f"adaptive_parity__{stamp}.md"
    ok = write_report(rules, path, time.time() - t0)
    print(f"report: {path}", flush=True)
    print("OVERALL", "PASS" if ok else "FAIL", flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
