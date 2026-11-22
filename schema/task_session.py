"""Canonical benchmark representation shared by every benchmark loader.

Each Turn carries a `role` so the runner is driven by per-turn settings, not
by benchmark identity:
    "turn"   legacy full loop: retrieve -> generate -> write (scored if it has ground truth)
    "ingest" memory write only (agent.observe); no reply, never scored
    "query"  retrieve -> generate -> scored; nothing is written back
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal, Optional

TaskType = Literal["factual_recall", "planning", "tool_use"]
RewardType = Literal["dense", "sparse", "implicit"]
Role = Literal["turn", "ingest", "query"]


@dataclass
class ToolReplayRecord:
    tool_call_id: str
    tool_name: str
    arguments: dict[str, Any]
    recorded_output: Any


@dataclass
class Turn:
    turn_id: str                       # stable across strategies; used in file names, so no ':' or '/'
    task_id: Optional[str]
    observation: str
    expected_answer: Optional[Any] = None
    ground_truth_evidence_turn_ids: list[str] = field(default_factory=list)
    available_tool_calls: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)
    role: Role = "turn"
    category: Optional[str] = None     # benchmark-specific label, e.g. "multi-hop"
    scored: Optional[bool] = None      # None -> decided by role (see is_scored)
    write_after: Optional[bool] = None # None -> decided by role (see writes_after)

    @property
    def is_scored(self) -> bool:
        if self.scored is not None:
            return self.scored
        if self.role == "ingest":
            return False
        if self.role == "query":
            return True
        # legacy "turn": scored only when there is something to score against
        return self.expected_answer is not None or "requirements" in self.metadata

    @property
    def writes_after(self) -> bool:
        if self.write_after is not None:
            return self.write_after
        return self.role == "turn"


@dataclass
class TaskSession:
    session_id: str
    benchmark: str
    task_type: TaskType
    reward_type: RewardType
    turns: list[Turn]
    tool_replays: dict[str, ToolReplayRecord] = field(default_factory=dict)
    artifacts: list[dict[str, Any]] = field(default_factory=list)
    ground_truth: Optional[Any] = None
    evidence: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    def validate(self) -> None:
        if not self.turns:
            raise ValueError(f"Session {self.session_id} has no turns")
        seen: set[str] = set()
        for t in self.turns:
            if t.turn_id in seen:
                raise ValueError(f"Duplicate turn_id {t.turn_id} in session {self.session_id}")
            seen.add(t.turn_id)
            if any(c in t.turn_id for c in ':/\\'):
                raise ValueError(f"turn_id {t.turn_id!r} contains a character unsafe for file names")
            for tc in t.available_tool_calls:
                if tc not in self.tool_replays:
                    raise ValueError(f"Turn {t.turn_id} references unknown tool_call_id {tc}")
        ingested: set[str] = set()
        for t in self.turns:
            if t.role == "query":
                if t.expected_answer is None and not t.metadata.get("allow_no_answer"):
                    raise ValueError(f"Query turn {t.turn_id} has no expected_answer")
                missing = [e for e in t.ground_truth_evidence_turn_ids if e not in ingested]
                if missing:
                    raise ValueError(
                        f"Query turn {t.turn_id} cites evidence {missing} that is not an earlier "
                        f"ingest turn of session {self.session_id}")
            if t.role in ("ingest", "turn"):
                ingested.add(t.turn_id)
