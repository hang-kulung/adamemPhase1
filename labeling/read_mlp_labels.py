"""Read MLP dataset from raw artifacts (no model calls).

train.csv           one row per scored query turn: strategy-independent features of the query and
                    the label = strategy with the best (success, score); ties are not labelled.
ties.csv            query turns where the best strategies are equal (e.g. all wrong) - kept, not trained on.
train_session.csv   one row per (session, seed): label = the comparison engine's winner, features
                    from the session's first scored turn.
Each row carries group_id (conversation) and split, and the source experiment ids.
"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any

from labeling.common import (FEATURE_NAMES, PLACEHOLDER_FEATURES, assign_splits, extract_features,
                             iter_runs, write_csv)


def generate_read_mlp_dataset(experiments_root: Path, output_dir: Path, split_seed: int = 1337) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    groups: dict[tuple, dict[str, dict]] = defaultdict(dict)   # (session, seed) -> strategy -> run
    for run in iter_runs(experiments_root):
        groups[(run["session_id"], run["seed"])][run["strategy"]] = run

    splits = assign_splits([r["group_id"] for g in groups.values() for r in g.values()], split_seed)
    rows, ties, session_rows = [], [], []

    for (session_id, seed), runs in sorted(groups.items()):
        if len(runs) < 2:
            continue
        ref = next(iter(runs.values()))
        conv = ref["conversation"]
        total = len(conv)
        evals = {s: {e["turn_id"]: e for e in r["evaluation"]["turn_evals"]} for s, r in runs.items()}
        scored = [c for c in conv if c["turn_id"] in evals[next(iter(evals))]]
        prev_text = None
        first_features = None
        for pos, c in enumerate(conv):
            if c["turn_id"] not in evals[next(iter(evals))]:
                continue
            feats = extract_features(c["task_type"], c["observation"], pos, total, prev_text)
            prev_text = c["observation"]
            if first_features is None:
                first_features = feats
            per = {s: evals[s].get(c["turn_id"]) for s in runs}
            if any(v is None for v in per.values()):
                continue
            key = {s: (float(v["task_success"]), float(v["answer_accuracy"])) for s, v in per.items()}
            best = max(key.values())
            winners = [s for s in key if key[s] == best]
            row = {"example_id": f"read_{session_id}__seed{seed}__{c['turn_id']}", "session_id": session_id,
                   "benchmark": ref["benchmark"], "group_id": ref["group_id"], "split": splits[ref["group_id"]],
                   "turn_id": c["turn_id"], "category": c.get("category"), "task_type": c["task_type"],
                   **dict(zip(FEATURE_NAMES, feats)),
                   **{f"success_{s}": int(key[s][0]) for s in key}, **{f"score_{s}": round(key[s][1], 4) for s in key},
                   "label": winners[0] if len(winners) == 1 else "tie",
                   "source_experiment_ids": ";".join(r["config"]["experiment_id"] for r in runs.values())}
            (rows if len(winners) == 1 else ties).append(row)

        comp_path = experiments_root / "processed" / ref["benchmark"] / f"{session_id}__seed{seed}__comparison.json"
        if comp_path.exists() and first_features is not None:
            comp = json.load(open(comp_path))
            session_rows.append({"example_id": f"read_{session_id}__seed{seed}", "session_id": session_id,
                                 "group_id": ref["group_id"], "split": splits[ref["group_id"]],
                                 **dict(zip(FEATURE_NAMES, first_features)), "label": comp["winner"],
                                 "source_experiment_ids": ";".join(r["config"]["experiment_id"] for r in runs.values())})

    write_csv(output_dir / "train.csv", rows)
    write_csv(output_dir / "ties.csv", ties)
    write_csv(output_dir / "train_session.csv", session_rows)
    label_counts: dict[str, int] = defaultdict(int)
    for r in rows:
        label_counts[r["label"]] += 1
    with open(output_dir / "metadata.json", "w") as f:
        json.dump({"num_query_examples": len(rows), "num_ties": len(ties), "num_session_examples": len(session_rows),
                   "label_counts": dict(label_counts), "feature_names": FEATURE_NAMES,
                   "placeholder_features_to_backfill": PLACEHOLDER_FEATURES,
                   "label_rule": "best (task_success, score); ties excluded from train.csv",
                   "split_unit": "group_id (conversation)", "generated_without_model_calls": True}, f, indent=2)
    return output_dir / "train.csv"
