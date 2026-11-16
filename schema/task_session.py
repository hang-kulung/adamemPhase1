"""
Canonical benchmark representation.

Every benchmark loader (LoCoMo, LongMemEval, ToolSandbox, AgentBench, ...) must
convert its native format into a TaskSession. Agents and the runner never see
raw benchmark formats directly — this is the contract that keeps the three
memory agents' implementations independent of benchmark-specific parsing.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal, Optional


TaskType = Literal["factual_recall", "planning", "tool_use"]
RewardType = Literal["dense", "sparse", "implicit"]


@dataclass
class ToolReplayRecord:
    """A single recorded tool call + its ground-truth output, used at replay time."""
    tool_call_id: str
    tool_name: str
    arguments: dict[str, Any]
    recorded_output: Any


@dataclass
class Turn:
    """One turn in a session. Stable turn_id is required for lineage tracking
    (write -> later retrieval -> answer -> success), which the Write MLP and
    Importance Scorer labelers depend on.
    """
    turn_id: str                      # e.g. "turn_007" — MUST be stable across strategies
    task_id: Optional[str]            # which evaluated task (of the 10-14 in a session) this turn belongs to, if any
    observation: str                  # user message / environment observation shown to the agent
    expected_answer: Optional[Any] = None
    ground_truth_evidence_turn_ids: list[str] = field(default_factory=list)
    available_tool_calls: list[str] = field(default_factory=list)  # tool_call_ids replayable at this turn
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class TaskSession:
    """Canonical, benchmark-agnostic session. This is what agents actually run against."""
    session_id: str
    benchmark: str                    # "locomo" | "longmemeval" | "toolsandbox" | "agentbench" | ...
    task_type: TaskType
    reward_type: RewardType
    turns: list[Turn]
    tool_replays: dict[str, ToolReplayRecord] = field(default_factory=dict)  # keyed by tool_call_id
    artifacts: list[dict[str, Any]] = field(default_factory=list)  # PDFs, tables, API fixtures, etc (refs/paths)
    ground_truth: Optional[Any] = None
    evidence: list[str] = field(default_factory=list)  # turn_ids that constitute gold evidence, session-level
    metadata: dict[str, Any] = field(default_factory=dict)

    def validate(self) -> None:
        """Cheap structural checks — call this right after loading, before any run."""
        seen_ids = set()
        for t in self.turns:
            if t.turn_id in seen_ids:
                raise ValueError(f"Duplicate turn_id {t.turn_id} in session {self.session_id}")
            seen_ids.add(t.turn_id)
            for tc_id in t.available_tool_calls:
                if tc_id not in self.tool_replays:
                    raise ValueError(
                        f"Turn {t.turn_id} references tool_call_id {tc_id} "
                        f"with no matching entry in tool_replays"
                    )
        if not self.turns:
            raise ValueError(f"Session {self.session_id} has no turns")
