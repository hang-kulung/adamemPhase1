"""Dev-split sessions for Stage 2, built from the saved MEM1 turn records (read-only).

Only folders whose group is dev in the Read and Write datasets are opened. The question
ingest turn (source_turn_number == evaluation_turn) gets metadata is_question, and the query
turn gets eval_turn_id. Query turns are not scored in Stage 2 (mock answers carry no meaning).
"""
from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path

from schema.task_session import TaskSession, Turn


def dev_groups(csv_paths) -> dict[str, set[str]]:
    per_dataset = []
    for path in csv_paths:
        groups: dict[str, set[str]] = defaultdict(set)
        with Path(path).open(newline="", encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                if row["split"] == "dev":
                    groups[row["benchmark"]].add(row["group_id"])
        per_dataset.append({k: set(v) for k, v in groups.items()})
    if per_dataset[0] != per_dataset[1]:
        raise ValueError("read and write dataset dev groups differ")
    return per_dataset[0]


def group_of(bench: str, name: str) -> str:
    return name.split("__")[0] if bench == "adamem" else name.split("_")[1]


def load_saved_states(folder: Path, seed_dir: str) -> dict[str, str]:
    """Saved Phase 1 MEM1 state text per turn id (memory_state.json, read-only)."""
    path = folder / "mem1" / seed_dir / "memory_state.json"
    states: dict[str, str] = {}
    for row in json.loads(path.read_text(encoding="utf-8")):
        if row["turn_id"] in states:
            raise ValueError(f"{folder.name}: duplicate state entry {row['turn_id']}")
        states[row["turn_id"]] = row["is_state"]
    return states


def session_from_folder(bench: str, folder: Path, group: str, seed_dir: str,
                        task: dict) -> TaskSession:
    conv = json.loads((folder / "mem1" / seed_dir / "conversation.json").read_text(encoding="utf-8"))
    states = load_saved_states(folder, seed_dir)
    ingest_ids = [r["turn_id"] for r in conv if r.get("role") == "ingest"]
    missing = [t for t in ingest_ids if t not in states]
    if missing:
        raise ValueError(f"{folder.name}: no saved MEM1 state for {len(missing)} ingest turns")
    last_state = states[ingest_ids[-1]] if ingest_ids else ""
    queries = [r for r in conv if r.get("role") == "query"]
    for q in queries:
        if states.get(q["turn_id"]) != last_state:
            raise ValueError(f"{folder.name}: saved state of {q['turn_id']} is not the last ingest state")
    question_ingest_id = None
    if bench == "adamem":
        if len(queries) != 1:
            raise ValueError(f"{folder.name}: expected one query, found {len(queries)}")
        eval_src = (queries[0].get("turn_metadata") or {})["evaluation_turn"]
        matches = [r["turn_id"] for r in conv if r.get("role") == "ingest"
                   and (r.get("turn_metadata") or {}).get("source_turn_number") == eval_src]
        if len(matches) != 1:
            raise ValueError(f"{folder.name}: question ingest not unique (found {len(matches)})")
        question_ingest_id = matches[0]

    turns: list[Turn] = []
    for rec in conv:
        meta = dict(rec.get("turn_metadata") or {})
        meta["benchmark"] = bench
        role = rec.get("role")
        if role == "ingest":
            if rec["turn_id"] == question_ingest_id:
                meta["is_question"] = True
            meta["mem1_state"] = states[rec["turn_id"]]
            turns.append(Turn(turn_id=rec["turn_id"], task_id=rec.get("task_id"),
                              observation=rec.get("observation", ""), metadata=meta,
                              role="ingest", category=rec.get("category")))
        elif role == "query":
            if question_ingest_id is not None:
                meta["eval_turn_id"] = question_ingest_id
            turns.append(Turn(turn_id=rec["turn_id"], task_id=rec.get("task_id"),
                              observation=rec.get("observation", ""),
                              expected_answer=rec.get("expected_answer"),
                              ground_truth_evidence_turn_ids=list(rec.get("evidence_turn_ids") or []),
                              metadata=meta, role="query", category=rec.get("category"),
                              scored=False))
        else:
            raise ValueError(f"{folder.name}: unexpected role {role!r}")
    return TaskSession(session_id=folder.name, benchmark=bench,
                       task_type=task["task_type"], reward_type=task["reward_type"],
                       turns=turns,
                       metadata={"source_session_id": group, "folder": folder.name})


def load_dev_sessions(data: dict, tasks: dict, benches) -> list[TaskSession]:
    """Dev sessions only. Folders outside the dev groups are never opened."""
    runs = Path(data["runs_root"])
    groups = dev_groups(data["group_csvs"])
    sessions: list[TaskSession] = []
    for bench in benches:
        root = runs / f"{bench}_agents_full" / "raw" / bench
        for folder in sorted(p for p in root.iterdir() if p.is_dir()):
            group = group_of(bench, folder.name)
            if group not in groups.get(bench, set()):
                continue
            sessions.append(session_from_folder(bench, folder, group, data["seed_dir"], tasks[bench]))
    return sessions
