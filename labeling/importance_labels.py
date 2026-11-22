"""Importance Scorer dataset. Raw evidence is stored next to two derived labels so the rule can
change later without rerunning any model:

    label              v1 retrieval rule: retrieved later and used correctly -> 8, retrieved -> 5, never -> 3
    label_evidence_v1  8 if the turn is gold evidence for some question, else 3 (independent of how
                       good the retriever was)

Rows are RAG/Episodic raw memories (reflections are skipped: their hidden state would be the
turn's, not the reflection text's; MEM1 has no gated write). Hidden states are linked through the
manifest, with hidden_state_source = "observation" (ingest turns) or "response" (answered turns).
The same turn appears once per strategy/seed, so aggregate per (session_id, turn_id) when training.
"""
from __future__ import annotations

import json
from pathlib import Path

from labeling.common import assign_splits, hidden_dim, iter_runs, memory_lineage, write_csv


def _label_v1(count: int, used: bool) -> float:
    return 8.0 if (count > 0 and used) else 5.0 if count > 0 else 3.0


def generate_importance_dataset(experiments_root: Path, output_dir: Path, split_seed: int = 1337) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    runs = list(iter_runs(experiments_root, strategies=("rag", "episodic")))
    splits = assign_splits([r["group_id"] for r in runs], split_seed)
    rows = []
    for run in runs:
        for memory_id, info in memory_lineage(run).items():
            hs = run["hs_manifest"].get(info["written_turn_id"])
            if info["is_reflection"] or hs is None:
                continue
            rows.append({
                "example_id": f"imp_{run['session_id']}_seed{run['seed']}_{memory_id}",
                "session_id": run["session_id"], "group_id": run["group_id"], "split": splits[run["group_id"]],
                "strategy": run["strategy"], "seed": run["seed"], "turn_id": info["written_turn_id"],
                "hidden_state_path": str((run["run_dir"] / hs["path"]).relative_to(experiments_root)),
                "hidden_state_source": hs.get("source"),
                "retrieval_count_later": info["retrieval_count_later"],
                "used_in_correct_answer": info["used_in_correct_answer"],
                "evidence_used_correctly": info["evidence_used_correctly"],
                "is_gold_evidence": info["is_gold_evidence"],
                "num_questions_depending": info["num_questions_depending"],
                "label": _label_v1(info["retrieval_count_later"], info["used_in_correct_answer"]),
                "label_evidence_v1": 8.0 if info["is_gold_evidence"] else 3.0,
                "label_rule_version": "v1"})
    write_csv(output_dir / "labels.csv", rows)
    tiers = {"0-5": 0, "6-8": 0, "9-10": 0}
    for r in rows:
        tiers["0-5" if r["label"] <= 5 else "6-8" if r["label"] <= 8 else "9-10"] += 1
    with open(output_dir / "metadata.json", "w") as f:
        json.dump({"num_examples": len(rows), "tier_distribution_v1": tiers,
                   "hidden_state_dim": hidden_dim(experiments_root), "label_rule_version": "v1",
                   "alternative_label": "label_evidence_v1 (gold-evidence based)",
                   "split_unit": "group_id (conversation)"}, f, indent=2)
    return output_dir / "labels.csv"
