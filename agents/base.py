"""
Common agent interface. RAGAgent, EpisodicAgent, and MEM1Agent implement this
independently — no shared memory logic — but the runner only ever talks to
this interface, so the experiment loop is identical regardless of strategy.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Optional

from schema.task_session import Turn


@dataclass
class RetrievalRecord:
    """What happened during one read() call — logged verbatim to retrieval.json."""
    turn_id: str
    query: str
    retrieved_items: list[dict[str, Any]]   # each: {memory_id, score, rank, content, ...strategy-specific}
    retrieval_latency_ms: float
    strategy_specific: dict[str, Any] = field(default_factory=dict)


@dataclass
class WriteRecord:
    """What happened during one write() call — logged verbatim to writes.json."""
    turn_id: str
    memory_id: str
    content: str
    destination: str            # "rag" | "episodic" | "mem1_is"
    write_time_ms: float
    strategy_specific: dict[str, Any] = field(default_factory=dict)


@dataclass
class GenerationRecord:
    """Everything needed to reconstruct a turn's model call, including the
    hidden state needed for Importance Scorer training later."""
    turn_id: str
    prompt: str
    response: str
    generation_latency_ms: float
    hidden_state_ref: Optional[str] = None  # path/id into hidden_states/*.npy manifest


class MemoryAgent(ABC):
    """Implemented independently by RAGAgent, EpisodicAgent, MEM1Agent.

    The runner calls these methods in a fixed order per turn:
        retrieve -> generate -> write

    Each agent is responsible for logging its own RetrievalRecord / WriteRecord
    via the ArtifactWriter it's given at construction time; the runner does not
    reach into agent internals.
    """

    strategy_name: str

    @abstractmethod
    def reset(self) -> None:
        """Clear all state. Called before every session run. No state may leak
        between sessions or between strategies — see plan §4/§8."""
        raise NotImplementedError

    @abstractmethod
    def retrieve(self, turn: Turn) -> tuple[str, RetrievalRecord]:
        """Return (retrieved_context_text, record). Must run even for MEM1
        (record its <IS> state as the 'retrieval', per plan §13)."""
        raise NotImplementedError

    @abstractmethod
    def generate(self, turn: Turn, retrieved_context: str) -> GenerationRecord:
        """Call the LLM backbone and produce a response for this turn."""
        raise NotImplementedError

    @abstractmethod
    def write(self, turn: Turn, generation: GenerationRecord) -> list[WriteRecord]:
        """Persist (or decide not to persist) content from this turn.
        May return an empty list (e.g. Phase 1 MEM1 always 'writes' its <IS>
        state — see plan §14 — RAG/Episodic in Phase 1 write unconditionally
        too, since the Importance Scorer / write-back gating does not exist
        yet in Phase 1, per plan Fixed Decisions table)."""
        raise NotImplementedError

    @abstractmethod
    def get_state_snapshot(self) -> dict[str, Any]:
        """Cheap-ish snapshot of current memory state for memory_state.json.
        For RAG: memory IDs + index metadata, not the full FAISS index.
        For Episodic: episode/reflection IDs + counts.
        For MEM1: the current <IS> string.
        """
        raise NotImplementedError
