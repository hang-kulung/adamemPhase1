"""
Writes the full raw-artifact set for one (session, seed, strategy) run:
    config.json, conversation.json, retrieval.json, writes.json,
    memory_state.json, tool_replay.json, timings.json, metrics.json,
    evaluation.json
plus hidden_states/*.npy + a manifest, per plan §11-§17, §27.

Checkpoints after every turn (plan §32) — never waits until the session ends
to write anything to disk.
"""
from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np


class ArtifactWriter:
    def __init__(self, run_dir: Path):
        self.run_dir = run_dir
        self.run_dir.mkdir(parents=True, exist_ok=True)
        (self.run_dir / "hidden_states").mkdir(exist_ok=True)

        self.conversation: list[dict[str, Any]] = []
        self.retrieval: list[dict[str, Any]] = []
        self.writes: list[dict[str, Any]] = []
        self.memory_state: list[dict[str, Any]] = []
        self.tool_replay: dict[str, Any] = {}
        self.timings: dict[str, Any] = {"total_ms": 0.0, "per_turn": []}
        self.metrics: dict[str, Any] = {}
        self.evaluation: dict[str, Any] = {}
        self._hidden_state_manifest: list[dict[str, Any]] = []
        self.status = "CREATED"
        self.failed_at: str | None = None
        self.error_type: str | None = None

    def write_config(self, config: dict[str, Any]) -> None:
        self._dump("config.json", config)

    def set_status(self, status: str, failed_at: str | None = None, error_type: str | None = None) -> None:
        self.status = status
        self.failed_at = failed_at
        self.error_type = error_type
        self._dump("status.json", {"status": status, "failed_at": failed_at, "error_type": error_type})

    def record_turn(
        self,
        turn_id: str,
        conversation_entry: dict[str, Any],
        retrieval_entry: dict[str, Any],
        write_entries: list[dict[str, Any]],
        state_snapshot: dict[str, Any],
        turn_timings: dict[str, float],
        hidden_state: np.ndarray | None = None,
    ) -> None:
        """Append one turn's worth of data and checkpoint to disk immediately."""
        self.conversation.append(conversation_entry)
        self.retrieval.append(retrieval_entry)
        self.writes.extend(write_entries)
        self.memory_state.append({"turn_id": turn_id, **state_snapshot})
        self.timings["per_turn"].append({"turn_id": turn_id, **turn_timings})

        if hidden_state is not None:
            hs_path = self.run_dir / "hidden_states" / f"{turn_id}.npy"
            np.save(hs_path, hidden_state)
            self._hidden_state_manifest.append(
                {"turn_id": turn_id, "path": str(hs_path.relative_to(self.run_dir)), "dim": int(hidden_state.shape[0])}
            )

        # Checkpoint after every turn (plan §32) — cheap since files are small.
        self._dump("conversation.json", self.conversation)
        self._dump("retrieval.json", self.retrieval)
        self._dump("writes.json", self.writes)
        self._dump("memory_state.json", self.memory_state)
        self._dump("timings.json", self.timings)
        self._dump("hidden_states/manifest.json", self._hidden_state_manifest)

    def record_tool_replay(self, tool_replay_dict: dict[str, Any]) -> None:
        self.tool_replay = tool_replay_dict
        self._dump("tool_replay.json", self.tool_replay)

    def record_metrics(self, metrics: dict[str, Any]) -> None:
        self.metrics = metrics
        self._dump("metrics.json", self.metrics)

    def record_evaluation(self, evaluation: dict[str, Any]) -> None:
        self.evaluation = evaluation
        self._dump("evaluation.json", self.evaluation)

    def finalize_timings(self, total_ms: float) -> None:
        self.timings["total_ms"] = total_ms
        self._dump("timings.json", self.timings)

    def _dump(self, filename: str, obj: Any) -> None:
        path = self.run_dir / filename
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            json.dump(obj, f, indent=2, default=_json_default)


def _json_default(o: Any) -> Any:
    if hasattr(o, "__dataclass_fields__"):
        return asdict(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.integer):
        return int(o)
    raise TypeError(f"Object of type {type(o)} is not JSON serializable")
