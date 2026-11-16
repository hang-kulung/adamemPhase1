"""
Generates the Importance Scorer dataset (plan §26-§28).

Retrospective rule (from proposal, kept as label_rule_version="v1" so it can
be revised without rerunning Qwen — plan §28):
    retrieved later AND used in a correct answer -> 8
    retrieved later, answer not correct           -> 5
    never retrieved                                -> 3

Raw evidence (retrieved_count_later, used_in_correct_answer) is stored
alongside the derived label so the rule can change later.

Each row links to its 4096-dim hidden state via hidden_states/manifest.json
rather than embedding the vector inline (plan §27).
"""
from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

from labeling.write_mlp_labels import _lineage_for_strategy


def _retrieval_count_later(run_dir: Path, memory_id: str, written_turn_id: str) -> int:
    retrieval_path = run_dir / "retrieval.json"
    if not retrieval_path.exists():
        return 0
    with open(retrieval_path) as f:
        retrievals = json.load(f)
    turn_order = [r["turn_id"] for r in retrievals]
    if written_turn_id not in turn_order:
        return 0
    write_idx = turn_order.index(written_turn_id)
    count = 0
    for r in retrievals[write_idx + 1:]:
        if any(item["memory_id"] == memory_id for item in r.get("retrieved_items", [])):
            count += 1
    return count


def _derive_label(retrieval_count: int, used_in_correct_answer: bool, rule_version: str = "v1") -> float:
    if rule_version != "v1":
        raise ValueError(f"Unknown label_rule_version {rule_version}")
    if retrieval_count > 0 and used_in_correct_answer:
        return 8.0
    if retrieval_count > 0:
        return 5.0
    return 3.0


def generate_importance_dataset(experiments_root: Path, output_dir: Path, label_rule_version: str = "v1") -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []

    for strategy in ("rag", "episodic"):  # MEM1 has no discrete "writes" comparable to importance-gated stores
        for run_dir in (experiments_root / "raw").rglob(f"{strategy}/seed*"):
            manifest_path = run_dir / "hidden_states" / "manifest.json"
            if not manifest_path.exists():
                continue
            with open(manifest_path) as f:
                hs_manifest = {m["turn_id"]: m["path"] for m in json.load(f)}

            lineage = _lineage_for_strategy(run_dir)
            for memory_id, info in lineage.items():
                written_turn_id = info["written_turn_id"]
                if written_turn_id not in hs_manifest:
                    continue  # no hidden state captured for this turn — skip, don't fabricate

                retrieval_count = _retrieval_count_later(run_dir, memory_id, written_turn_id)
                label = _derive_label(retrieval_count, info["used_in_correct_answer"], label_rule_version)

                rows.append(
                    {
                        "example_id": f"imp_{run_dir.parent.parent.name}_{memory_id}",
                        "session_id": run_dir.parent.parent.name,
                        "strategy": strategy,
                        "turn_id": written_turn_id,
                        "hidden_state_path": str((run_dir / hs_manifest[written_turn_id]).relative_to(experiments_root)),
                        "retrieval_count_later": retrieval_count,
                        "used_in_correct_answer": info["used_in_correct_answer"],
                        "label": label,
                        "label_rule_version": label_rule_version,
                    }
                )

    out_path = output_dir / "labels.csv"
    if rows:
        with open(out_path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)

    tier_counts = {"0-5": 0, "6-8": 0, "9-10": 0}
    for r in rows:
        label = r["label"]
        if label <= 5:
            tier_counts["0-5"] += 1
        elif label <= 8:
            tier_counts["6-8"] += 1
        else:
            tier_counts["9-10"] += 1

    metadata = {
        "num_examples": len(rows),
        "label_rule_version": label_rule_version,
        "tier_distribution": tier_counts,
        "hidden_state_dim": 4096,
        "note": "MEM1 excluded — its <IS> updates are unconditional (no tiered "
                "write-back concept), so there's no comparable importance-gated "
                "write event to label for that strategy in Phase 1.",
    }
    with open(output_dir / "metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)

    return out_path
