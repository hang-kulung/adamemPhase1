"""
Generates the Read MLP training dataset from raw artifacts + comparison
results only — no Qwen calls (plan §23, Stage C dry-run requirement).

12 features (per proposal Table 3-2 / plan §23), extracted from turn 1 of the
canonical session (any strategy's turn 1 works since observation/turn content
is identical across strategies by construction):

  1. task_type_factual (one-hot)
  2. task_type_planning (one-hot)
  3. task_type_tool_use (one-hot)
  4. query_length (normalized token count)
  5. turn_number (relative position)
  6. time_reference (0/1)
  7. tool_keyword (0/1)
  8. planning_keyword (0/1)
  9. recency_bias (age of previously retrieved info; 0 at turn 1)
  10. retrieval_confidence (top retrieval score; 0 at turn 1, no memory yet)
  11. topic_drift (semantic change vs previous turn; 0 at turn 1)
  12. proxy_reward (quality score from previous interaction; 0 at turn 1)
"""
from __future__ import annotations

import csv
import json
import re
from pathlib import Path
from typing import Any

TIME_WORDS = {"yesterday", "earlier", "before", "previously", "last time", "ago", "since"}
TOOL_WORDS = {"api", "call", "tool", "search", "query", "execute", "run"}
PLANNING_WORDS = {"plan", "step", "sequence", "then", "next", "schedule", "order"}


def extract_features_turn1(task_type: str, turn1_observation: str) -> list[float]:
    tokens = turn1_observation.split()
    query_length_norm = min(len(tokens) / 200.0, 1.0)  # normalize against a 200-token cap
    lower = turn1_observation.lower()

    return [
        1.0 if task_type == "factual_recall" else 0.0,
        1.0 if task_type == "planning" else 0.0,
        1.0 if task_type == "tool_use" else 0.0,
        query_length_norm,
        0.0,  # turn_number: turn 1 -> relative position 0
        1.0 if any(w in lower for w in TIME_WORDS) else 0.0,
        1.0 if any(w in lower for w in TOOL_WORDS) else 0.0,
        1.0 if any(w in lower for w in PLANNING_WORDS) else 0.0,
        0.0,  # recency_bias: no prior retrieval at turn 1
        0.0,  # retrieval_confidence: no prior retrieval at turn 1
        0.0,  # topic_drift: no previous turn to compare against
        0.0,  # proxy_reward: no previous interaction yet
    ]


FEATURE_NAMES = [
    "task_type_factual",
    "task_type_planning",
    "task_type_tool_use",
    "query_length_norm",
    "turn_number_norm",
    "time_reference",
    "tool_keyword",
    "planning_keyword",
    "recency_bias",
    "retrieval_confidence",
    "topic_drift",
    "proxy_reward",
]


def generate_read_mlp_dataset(experiments_root: Path, output_dir: Path) -> Path:
    """Scans experiments/processed/**/*_comparison.json + the matching raw
    conversation.json (any strategy — turn 1 observation is identical across
    strategies) to build read_mlp/train.csv without any model calls.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []

    comparison_files = list((experiments_root / "processed").rglob("*__comparison.json"))
    for comp_path in comparison_files:
        with open(comp_path) as f:
            comparison = json.load(f)

        session_seed_id = comp_path.stem.replace("__comparison", "")
        session_id, seed_part = session_seed_id.rsplit("__seed", 1)
        benchmark = comp_path.parent.name

        # any strategy's raw run works for turn-1 features; try rag first
        raw_conv = None
        used_strategy = None
        for strategy in ("rag", "episodic", "mem1"):
            conv_path = experiments_root / "raw" / benchmark / session_id / strategy / f"seed{seed_part}" / "conversation.json"
            if conv_path.exists():
                with open(conv_path) as f:
                    raw_conv = json.load(f)
                used_strategy = strategy
                break
        if not raw_conv:
            continue

        turn1 = raw_conv[0]
        task_type = turn1.get("task_type", "unknown")
        features = extract_features_turn1(task_type, turn1["observation"])

        rows.append(
            {
                "example_id": f"read_{session_seed_id}",
                "session_id": session_id,
                "benchmark": benchmark,
                "task_type": task_type,
                **dict(zip(FEATURE_NAMES, features)),
                "label": comparison["winner"],
                "source_experiment_ids": ";".join(
                    comparison[s]["experiment_id"] for s in ("rag", "episodic", "mem1") if s in comparison
                ),
                "_feature_source_strategy": used_strategy,
            }
        )

    out_path = output_dir / "train.csv"
    if rows:
        with open(out_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)

    metadata = {
        "num_examples": len(rows),
        "feature_names": FEATURE_NAMES,
        "labels": sorted({r["label"] for r in rows}) if rows else [],
        "label_rule": "task_success_then_accuracy (from comparison engine)",
        "generated_without_model_calls": True,
    }
    with open(output_dir / "metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)

    return out_path
