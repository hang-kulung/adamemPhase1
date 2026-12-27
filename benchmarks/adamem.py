"""Loader for the AdaMem heterogeneous conversational-memory benchmark."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Optional, Sequence

from schema.task_session import TaskSession, Turn


def sha256_file(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _artifact_text(artifact: dict, data_dir: Path) -> str:
    ref = str(artifact["content_ref"])
    candidate = (data_dir / ref).resolve()
    root = data_dir.resolve()
    try:
        is_file = candidate.is_file()
    except OSError:   # inline text longer than the OS file-name limit is content, not a path
        is_file = False
    if is_file:
        if root != candidate and root not in candidate.parents:
            raise ValueError(f"Artifact path escapes benchmark data directory: {ref}")
        return candidate.read_text(encoding="utf-8")
    return ref


def build_task_session(source: dict, data_dir: Path, source_path: Path) -> list[TaskSession]:
    """Expand one source session into independent conversation-prefix/task episodes."""
    meta = source["metadata"]
    session_id = meta["session_id"]
    turns_by_number = {int(t["turn_number"]): t for t in source["conversation"]}
    artifacts = {a["artifact_id"]: a for a in source.get("artifacts", [])}
    artifact_text = {aid: _artifact_text(a, data_dir) for aid, a in artifacts.items()}
    memory_by_id = {m["memory_id"]: m for m in source.get("memory_graph", [])}
    memory_ids_by_turn: dict[str, list[str]] = {}
    for node in source.get("memory_graph", []):
        turn_id = f"{session_id}_T{int(node['introduced_turn']):04d}"
        memory_ids_by_turn.setdefault(turn_id, []).append(node["memory_id"])

    out: list[TaskSession] = []
    for task in source["tasks"]:
        cutoff = int(task["evaluation_turn"])
        if cutoff not in turns_by_number:
            raise ValueError(f"{session_id}/{task['task_id']}: missing evaluation turn {cutoff}")
        task_session_id = f"{session_id}__{task['task_id']}"
        included: list[Turn] = []
        seen_artifacts: set[str] = set()
        for raw in source["conversation"]:
            turn_number = int(raw["turn_number"])
            if turn_number > cutoff:
                break
            speaker = raw["speaker"]
            turn_id = f"{session_id}_T{turn_number:04d}"
            text = f"[turn {turn_number} | {speaker}"
            if raw.get("tool_name"):
                text += f" | tool {raw['tool_name']}"
            text += f"] {raw['content']}"
            refs = list(raw.get("references_artifact_ids", []))
            for aid in refs:
                if aid not in artifacts:
                    raise ValueError(f"{session_id} turn {turn_number} references unknown artifact {aid}")
                if aid not in seen_artifacts:
                    artifact = artifacts[aid]
                    text += f"\n[artifact {aid}: {artifact['title']}]\n{artifact_text[aid]}"
                    seen_artifacts.add(aid)
            included.append(Turn(
                turn_id=turn_id, task_id=None, observation=text, role="ingest",
                metadata={
                    "speaker": speaker,
                    "source_session_id": session_id,
                    "source_turn_number": turn_number,
                    "hidden_state_cache_key": f"{session_id}:{turn_id}",
                    "references_memory_ids": list(raw.get("references_memory_ids", [])),
                    "references_artifact_ids": refs,
                    "content_format": raw.get("content_format", "prose"),
                    "source_memory_ids": memory_ids_by_turn.get(turn_id, []),
                }))

        required_ids = list(task.get("required_memories", []))
        missing = [mid for mid in required_ids if mid not in memory_by_id]
        if missing:
            raise ValueError(f"{session_id}/{task['task_id']}: unknown required memories {missing}")
        required_turns = list(dict.fromkeys(
            f"{session_id}_T{int(memory_by_id[mid]['introduced_turn']):04d}" for mid in required_ids))
        included_ids = {turn.turn_id for turn in included}
        if any(tid not in included_ids for tid in required_turns):
            raise ValueError(f"{session_id}/{task['task_id']}: required memory is introduced after evaluation turn")

        memory_nodes = []
        for node in source.get("memory_graph", []):
            if int(node["introduced_turn"]) > cutoff:
                continue
            node_at_eval = dict(node)
            node_at_eval["status_at_evaluation"] = (
                "obsolete" if node.get("status") == "obsolete" and node.get("updated_turn") is not None
                and int(node["updated_turn"]) <= cutoff else "active")
            memory_nodes.append(node_at_eval)

        task_metadata = {
            "metric": "adamem_hybrid",
            "source_session_id": session_id,
            "source_file": source_path.name,
            "task_id": task["task_id"],
            "difficulty": task["difficulty"],
            "memory_category": task["memory_category"],
            "evaluation_turn": cutoff,
            "expected_answer_short": task.get("expected_answer_short"),
            "expected_reasoning": task.get("expected_reasoning"),
            "content_format": turns_by_number[cutoff].get("content_format", "prose"),
            "required_memory_ids": required_ids,
            "distractor_memory_ids": list(task.get("distractor_memories", [])),
        }
        included.append(Turn(
            turn_id=f"Q_{task['task_id']}", task_id=task["task_id"], observation=task["question"],
            expected_answer=task["expected_answer"], ground_truth_evidence_turn_ids=required_turns,
            metadata=task_metadata, role="query", category=task["memory_category"]))

        session = TaskSession(
            session_id=task_session_id, benchmark="adamem", task_type="factual_recall", reward_type="dense",
            turns=included, evidence=required_turns,
            artifacts=[{"artifact_id": aid, "content": artifact_text[aid]} for aid in seen_artifacts],
            metadata={
                "conv_id": session_id,
                "source_session_id": session_id,
                "source_title": meta.get("title"),
                "schema_version": meta.get("schema_version"),
                "session_tier": meta.get("session_tier", "unspecified"),
                "domain": source["scenario"].get("domain", meta.get("scenario_template")),
                "scenario_template": meta.get("scenario_template"),
                "task_id": task["task_id"],
                "difficulty": task["difficulty"],
                "memory_category": task["memory_category"],
                "evaluation_turn": cutoff,
                "required_memory_ids": required_ids,
                "distractor_memory_ids": list(task.get("distractor_memories", [])),
                "memory_nodes": memory_nodes,
                "memory_ids_by_turn": {k: v for k, v in memory_ids_by_turn.items()
                                        if int(k.rsplit("T", 1)[1]) <= cutoff},
                "num_ingest": len(included) - 1,
                "source_turn_count": int(meta["turn_count"]),
            })
        session.validate()
        out.append(session)
    return out


def load_adamem(data_dir: Path, subset: str = "main",
                session_ids: Optional[Sequence[str]] = None) -> list[TaskSession]:
    """Load main sessions or the separate pilot examples, optionally filtered by source ID."""
    data_dir = Path(data_dir)
    if subset not in ("main", "pilot"):
        raise ValueError("subset must be 'main' or 'pilot'")
    folder = data_dir / ("sessions" if subset == "main" else "pilot_sessions")
    paths = sorted(folder.glob("*.json"))
    if not paths:
        raise FileNotFoundError(f"No AdaMem {subset} session JSON files in {folder}")
    wanted = set(session_ids or [])
    out = []
    seen_ids = set()
    for path in paths:
        source = json.loads(path.read_text(encoding="utf-8"))
        sid = source["metadata"]["session_id"]
        if wanted and sid not in wanted:
            continue
        if sid in seen_ids:
            raise ValueError(f"Duplicate AdaMem session_id {sid}")
        seen_ids.add(sid)
        out.extend(build_task_session(source, data_dir, path))
    missing = wanted - seen_ids
    if missing:
        raise ValueError(f"Unknown AdaMem source session IDs: {sorted(missing)}")
    return out


def write_manifest(sessions: Sequence[TaskSession], data_dir: Path, path: Path, subset: str) -> None:
    source_files = sorted((Path(data_dir) / ("sessions" if subset == "main" else "pilot_sessions")).glob("*.json"))
    source_sessions = sorted({s.metadata["source_session_id"] for s in sessions})
    source_hashes = {}
    for p in source_files:
        source = json.loads(p.read_text(encoding="utf-8"))
        sid = source["metadata"]["session_id"]
        if sid in source_sessions:
            source_hashes[p.name] = sha256_file(p)
    manifest = {
        "benchmark": "adamem", "subset": subset, "session_count": len(source_sessions),
        "task_count": len(sessions),
        "sessions": [{"session_id": s.session_id, "source_session_id": s.metadata["source_session_id"],
                      "task_id": s.metadata["task_id"], "evaluation_turn": s.metadata["evaluation_turn"],
                      "ingest_turns": s.metadata["num_ingest"]} for s in sessions],
        "source_sha256": source_hashes,
    }
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(manifest, indent=2), encoding="utf-8")
