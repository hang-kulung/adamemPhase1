"""
Generates the Write-Back MLP dataset (plan §24-§25).

For every memory written to RAG or Episodic during Phase 1, trace its lineage:
    written at turn T -> (retrieved later? used in a correct answer?)

Three lineage outcomes, kept DISTINCT (plan §25's safeguard):
    USED_CORRECTLY : retrieved later AND that turn's answer was correct
                      -> strong positive label = the store it was actually in
    NOT_USED       : never retrieved later
                      -> excluded from the classification training set by
                         default (it is not evidence of "wrong store"); kept
                         in a separate not_used.csv for later analysis
    WRONG_STORE     : not directly observable in Phase 1 (Phase 1 stores are
                      independent — a RAG-written memory literally cannot be
                      retrieved from the Episodic store to test the
                      counterfactual). This label requires either (a) the
                      Phase 2 AdaMem heterogeneous-session evaluation, where
                      both stores exist simultaneously, or (b) a dedicated
                      counterfactual replay in Phase 1 that queries BOTH
                      stores post-hoc with the same query embeddings even
                      though only one received the write. We implement the
                      cheaper option (b) below: replay each write's own turn
                      query against the sibling strategy's store snapshot IS
                      NOT POSSIBLE in Phase 1 either, since sibling strategies
                      don't share a store. So for Phase 1 pilot, WRONG_STORE
                      is left unlabeled (NaN) and flagged for Phase 2 —
                      documented explicitly rather than silently guessed.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

from labeling.read_mlp_labels import FEATURE_NAMES, extract_features_turn1


def _lineage_for_strategy(run_dir: Path) -> dict[str, dict[str, Any]]:
    """Returns {memory_id: {"written_turn_id", "content", "retrieved_later": bool,
    "used_in_correct_answer": bool}} for one strategy's run."""
    writes_path = run_dir / "writes.json"
    retrieval_path = run_dir / "retrieval.json"
    evaluation_path = run_dir / "evaluation.json"
    if not (writes_path.exists() and retrieval_path.exists()):
        return {}

    with open(writes_path) as f:
        writes = json.load(f)
    with open(retrieval_path) as f:
        retrievals = json.load(f)
    turn_success = {}
    if evaluation_path.exists():
        with open(evaluation_path) as f:
            ev = json.load(f)
        turn_success = {e["turn_id"]: e["task_success"] for e in ev.get("turn_evals", [])}

    # index: memory_id -> was it retrieved at some LATER turn, and was that
    # later turn's answer correct?
    retrieved_ids_by_turn: dict[str, set[str]] = {}
    for r in retrievals:
        retrieved_ids_by_turn[r["turn_id"]] = {item["memory_id"] for item in r.get("retrieved_items", [])}

    turn_order = [r["turn_id"] for r in retrievals]

    lineage: dict[str, dict[str, Any]] = {}
    for w in writes:
        memory_id = w["memory_id"]
        written_turn_id = w["turn_id"]
        lineage[memory_id] = {
            "written_turn_id": written_turn_id,
            "content": w["content"],
            "destination": w["destination"],
            "retrieved_later": False,
            "used_in_correct_answer": False,
        }
        if written_turn_id not in turn_order:
            continue
        write_idx = turn_order.index(written_turn_id)
        for later_turn_id in turn_order[write_idx + 1:]:
            if memory_id in retrieved_ids_by_turn.get(later_turn_id, set()):
                lineage[memory_id]["retrieved_later"] = True
                if turn_success.get(later_turn_id):
                    lineage[memory_id]["used_in_correct_answer"] = True

    return lineage


def generate_write_mlp_dataset(experiments_root: Path, output_dir: Path) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    not_used_rows: list[dict[str, Any]] = []

    for strategy in ("rag", "episodic"):
        for run_dir in (experiments_root / "raw").rglob(f"{strategy}/seed*"):
            conv_path = run_dir / "conversation.json"
            if not conv_path.exists():
                continue
            with open(conv_path) as f:
                conv = json.load(f)
            if not conv:
                continue

            task_type = conv[0].get("task_type", "unknown")
            base_features = extract_features_turn1(task_type, conv[0]["observation"])

            lineage = _lineage_for_strategy(run_dir)
            for memory_id, info in lineage.items():
                base_row = {
                    "example_id": f"write_{run_dir.parent.parent.name}_{memory_id}",
                    "session_id": run_dir.parent.parent.name,
                    "strategy_written_to": strategy,
                    "written_turn_id": info["written_turn_id"],
                    **dict(zip(FEATURE_NAMES, base_features)),
                    # placeholders for the two extra Write MLP features (plan §24):
                    # populated properly once Read MLP is trained and can supply
                    # real retrieval-weight/confidence values retroactively.
                    "highest_retrieval_weight": None,
                    "retrieval_confidence": None,
                }

                if info["retrieved_later"] and info["used_in_correct_answer"]:
                    rows.append({**base_row, "label": "USED_CORRECTLY", "actual_store": strategy})
                elif info["retrieved_later"]:
                    rows.append({**base_row, "label": "RETRIEVED_BUT_ANSWER_WRONG", "actual_store": strategy})
                else:
                    not_used_rows.append({**base_row, "label": "NOT_USED"})

    out_path = output_dir / "train.csv"
    not_used_path = output_dir / "not_used.csv"
    all_fieldnames = set()
    for r in rows + not_used_rows:
        all_fieldnames.update(r.keys())
    all_fieldnames = list(all_fieldnames)

    if rows:
        with open(out_path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=all_fieldnames)
            w.writeheader()
            w.writerows(rows)
    if not_used_rows:
        with open(not_used_path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=all_fieldnames)
            w.writeheader()
            w.writerows(not_used_rows)

    metadata = {
        "num_used_examples": len(rows),
        "num_not_used_examples": len(not_used_rows),
        "wrong_store_label_status": (
            "NOT AVAILABLE in Phase 1 by construction (strategies run with "
            "independent stores, so a RAG-written memory can never be "
            "observed being retrieved from the Episodic store, or vice "
            "versa). WRONG_STORE requires Phase 2 heterogeneous-session data "
            "where both stores coexist. See module docstring."
        ),
        "note": "highest_retrieval_weight / retrieval_confidence are placeholders "
                "until the Read MLP exists (plan §24); backfill before training.",
    }
    with open(output_dir / "metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)

    return out_path
