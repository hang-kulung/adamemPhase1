"""Write-Back MLP dataset (RAG and Episodic memories) from memory lineage: write -> later
retrieval -> later answer correct.

Labels kept distinct (an unused memory is NOT evidence of "wrong store"):
    USED_CORRECTLY, RETRIEVED_BUT_ANSWER_WRONG  -> train.csv
    NOT_USED                                    -> not_used.csv
WRONG_STORE is not observable in Phase 1 (the stores never coexist); it needs the Phase 2
heterogeneous-session runs. Gold-evidence columns come straight from the benchmark annotations.
"""
from __future__ import annotations

import json
from pathlib import Path

from labeling.common import (FEATURE_NAMES, PLACEHOLDER_FEATURES, assign_splits, extract_features,
                             iter_runs, memory_lineage, write_csv)


def generate_write_mlp_dataset(experiments_root: Path, output_dir: Path, split_seed: int = 1337) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    runs = list(iter_runs(experiments_root, strategies=("rag", "episodic")))
    splits = assign_splits([r["group_id"] for r in runs], split_seed)
    rows, not_used = [], []
    for run in runs:
        conv = run["conversation"]
        text_of = {c["turn_id"]: (i, c) for i, c in enumerate(conv)}
        for memory_id, info in memory_lineage(run).items():
            i, c = text_of[info["written_turn_id"]]
            prev = conv[i - 1]["observation"] if i > 0 else None
            feats = extract_features(c["task_type"], c["observation"], i, len(conv), prev)
            base = {"example_id": f"write_{run['session_id']}_seed{run['seed']}_{memory_id}",
                    "session_id": run["session_id"], "group_id": run["group_id"], "split": splits[run["group_id"]],
                    "strategy_written_to": run["strategy"], "written_turn_id": info["written_turn_id"],
                    "is_reflection": info["is_reflection"], **dict(zip(FEATURE_NAMES, feats)),
                    "highest_retrieval_weight": None, "retrieval_confidence": None,
                    "retrieval_count_later": info["retrieval_count_later"],
                    "evidence_used_correctly": info["evidence_used_correctly"],
                    "is_gold_evidence": info["is_gold_evidence"],
                    "num_questions_depending": info["num_questions_depending"]}
            if info["retrieval_count_later"] == 0:
                not_used.append({**base, "label": "NOT_USED"})
            elif info["used_in_correct_answer"]:
                rows.append({**base, "label": "USED_CORRECTLY", "actual_store": run["strategy"]})
            else:
                rows.append({**base, "label": "RETRIEVED_BUT_ANSWER_WRONG", "actual_store": run["strategy"]})
    write_csv(output_dir / "train.csv", rows)
    write_csv(output_dir / "not_used.csv", not_used)
    with open(output_dir / "metadata.json", "w") as f:
        json.dump({"num_used_examples": len(rows), "num_not_used_examples": len(not_used),
                   "wrong_store_label_status": "not available in Phase 1 (stores are independent)",
                   "placeholder_features_to_backfill": PLACEHOLDER_FEATURES + ["highest_retrieval_weight"],
                   "split_unit": "group_id (conversation)"}, f, indent=2)
    return output_dir / "train.csv"
