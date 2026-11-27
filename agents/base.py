"""Common agent interface. The runner only talks to this interface.

Per turn (by role):
    turn   : retrieve -> generate -> write
    ingest : observe                      (memory write only, no reply)
    query  : retrieve -> generate         (no write: the memory state stays fixed)
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Optional

from schema.task_session import Turn


@dataclass
class RetrievalRecord:
    turn_id: str
    query: str
    retrieved_items: list[dict[str, Any]]   # each item should carry memory_id, score, rank, content, source_turn_ids
    retrieval_latency_ms: float
    strategy_specific: dict[str, Any] = field(default_factory=dict)


@dataclass
class WriteRecord:
    turn_id: str
    memory_id: str
    content: str
    destination: str            # "rag" | "episodic" | "mem1_is"
    write_time_ms: float
    strategy_specific: dict[str, Any] = field(default_factory=dict)


@dataclass
class GenerationRecord:
    turn_id: str
    prompt: str | list[dict[str, str]]
    response: str
    generation_latency_ms: float
    hidden_state_ref: Optional[str] = None
    strategy_specific: dict[str, Any] = field(default_factory=dict)


class MemoryAgent(ABC):
    strategy_name: str

    @abstractmethod
    def reset(self) -> None: ...

    @abstractmethod
    def retrieve(self, turn: Turn) -> tuple[str, RetrievalRecord]: ...

    @abstractmethod
    def generate(self, turn: Turn, retrieved_context: str) -> GenerationRecord: ...

    @abstractmethod
    def write(self, turn: Turn, generation: GenerationRecord) -> list[WriteRecord]: ...

    @abstractmethod
    def get_state_snapshot(self) -> dict[str, Any]: ...

    def observe(self, turn: Turn) -> tuple[list[WriteRecord], Optional[GenerationRecord]]:
        """Store an ingest turn. Returns (writes, generation); generation is None when
        the strategy made no LLM call (RAG, Episodic without a reflection)."""
        raise NotImplementedError(f"{type(self).__name__} does not support ingest turns")
