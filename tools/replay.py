"""
Deterministic tool replay (plan §7).

Agents never execute real tools. They call `ToolReplayer.call(tool_call_id)`,
which looks up the recorded output from the canonical TaskSession. This
guarantees identical tool behavior across RAG/Episodic/MEM1 runs of the same
session, and across seeds.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

from schema.task_session import TaskSession, ToolReplayRecord


class ToolReplayError(Exception):
    pass


@dataclass
class ToolReplayLog:
    calls: list[dict[str, Any]] = field(default_factory=list)


class ToolReplayer:
    def __init__(self, session: TaskSession, strict: bool = True):
        self.session = session
        self.strict = strict
        self.log = ToolReplayLog()

    def call(self, tool_call_id: str) -> Any:
        t0 = time.perf_counter()
        record: ToolReplayRecord | None = self.session.tool_replays.get(tool_call_id)
        if record is None:
            if self.strict:
                raise ToolReplayError(
                    f"No recorded replay for tool_call_id={tool_call_id!r} "
                    f"in session {self.session.session_id}. Refusing to fabricate "
                    f"a tool result (strict mode)."
                )
            return None
        latency_ms = (time.perf_counter() - t0) * 1000
        self.log.calls.append(
            {
                "tool_call_id": tool_call_id,
                "tool_name": record.tool_name,
                "arguments": record.arguments,
                "recorded_output": record.recorded_output,
                "call_order": len(self.log.calls) + 1,
                "replay_latency_ms": latency_ms,
            }
        )
        return record.recorded_output

    def as_dict(self) -> dict[str, Any]:
        return {"session_id": self.session.session_id, "calls": self.log.calls}
