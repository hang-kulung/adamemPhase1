"""Raw artifact writer for one (session, seed, strategy) run. Checkpoints after every turn."""
from __future__ import annotations

import json
import os
from dataclasses import asdict
from pathlib import Path
from typing import Any, Optional

import numpy as np


class ArtifactWriter:
    def __init__(self, run_dir: Path, resume: bool = False):
        self.run_dir = run_dir
        run_dir.mkdir(parents=True, exist_ok=True)
        (run_dir / "hidden_states").mkdir(exist_ok=True)
        self.conversation: list[dict[str, Any]] = []
        self.retrieval: list[dict[str, Any]] = []
        self.writes: list[dict[str, Any]] = []
        self.memory_state: list[dict[str, Any]] = []
        self.tool_replay: dict[str, Any] = {}
        self.timings: dict[str, Any] = {"total_ms": 0.0, "per_turn": []}
        self.metrics: dict[str, Any] = {}
        self.evaluation: dict[str, Any] = {}
        self._hs_manifest: list[dict[str, Any]] = []
        if resume:
            self.conversation = self._load("conversation.json", [])
            self.retrieval = self._load("retrieval.json", [])
            self.writes = self._load("writes.json", [])
            self.memory_state = self._load("memory_state.json", [])
            self.tool_replay = self._load("tool_replay.json", {})
            self.timings = self._load("timings.json", {"total_ms": 0.0, "per_turn": []})
            self.metrics = self._load("metrics.json", {})
            self.evaluation = self._load("evaluation.json", {})
            self._hs_manifest = self._load("hidden_states/manifest.json", [])

    def write_config(self, config: dict[str, Any]) -> None:
        self._dump("config.json", config)

    def _load(self, filename: str, default: Any) -> Any:
        path = self.run_dir / filename
        if not path.exists():
            return default
        with path.open(encoding="utf-8") as f:
            return json.load(f)

    def set_status(self, status: str, failed_at: Optional[str] = None, error_type: Optional[str] = None,
                   error: Optional[str] = None) -> None:
        self._dump("status.json", {"status": status, "failed_at": failed_at,
                                   "error_type": error_type, "error": error})

    def record_turn(self, turn_id: str, conversation_entry: dict, retrieval_entry: Optional[dict],
                    write_entries: list[dict], state_snapshot: dict, turn_timings: dict,
                    hidden_state: Optional[np.ndarray] = None,
                    hidden_state_source: Optional[str] = None) -> None:
        self.conversation.append(conversation_entry)
        if retrieval_entry is not None:
            self.retrieval.append(retrieval_entry)
        self.writes.extend(write_entries)
        self.memory_state.append({"turn_id": turn_id, **state_snapshot})
        self.timings["per_turn"].append({"turn_id": turn_id, **turn_timings})
        if hidden_state is not None:
            path = self.run_dir / "hidden_states" / f"{turn_id}.npy"
            np.save(path, hidden_state)
            self._hs_manifest.append({"turn_id": turn_id, "path": str(path.relative_to(self.run_dir)),
                                      "dim": int(hidden_state.shape[0]), "source": hidden_state_source})
        for name, obj in (("conversation.json", self.conversation), ("retrieval.json", self.retrieval),
                          ("writes.json", self.writes), ("memory_state.json", self.memory_state),
                          ("timings.json", self.timings), ("hidden_states/manifest.json", self._hs_manifest)):
            self._dump(name, obj)

    def record_tool_replay(self, d: dict) -> None:
        self.tool_replay = d
        self._dump("tool_replay.json", d)

    def record_metrics(self, m: dict) -> None:
        self.metrics = m
        self._dump("metrics.json", m)

    def record_evaluation(self, e: dict) -> None:
        self.evaluation = e
        self._dump("evaluation.json", e)

    def finalize_timings(self, total_ms: float) -> None:
        self.timings["total_ms"] = total_ms
        self._dump("timings.json", self.timings)

    def _dump(self, filename: str, obj: Any) -> None:
        path = self.run_dir / filename
        path.parent.mkdir(parents=True, exist_ok=True)
        temp_path = path.with_name(path.name + ".tmp")
        with open(temp_path, "w", encoding="utf-8") as f:
            json.dump(obj, f, indent=2, default=_default)
            f.flush()
            os.fsync(f.fileno())
        os.replace(temp_path, path)


def _default(o: Any) -> Any:
    if hasattr(o, "__dataclass_fields__"):
        return asdict(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.integer):
        return int(o)
    raise TypeError(f"Object of type {type(o)} is not JSON serializable")
