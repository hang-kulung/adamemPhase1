"""
MEM1-style consolidation agent. Maintains a single compact <IS>...</IS>
working-memory string, updated every turn, capped at is_state_max_tokens.
No external store — the 'retrieval' record for MEM1 is the <IS> state itself
(before/after), per plan §13.

Phase 1 note: uses the fallback public checkpoint by default (per config
`mem1.checkpoint: public`) since SFT/GRPO fine-tuning is a separate,
resource-gated stage (proposal §3.7 / plan's "fallback strategy").
"""
from __future__ import annotations

import time
from typing import Any

from agents.base import GenerationRecord, MemoryAgent, RetrievalRecord, WriteRecord
from llm.qwen_wrapper import LLMBackend
from schema.task_session import Turn


def _approx_token_count(text: str) -> int:
    # Cheap approximation (word count) — swap for a real tokenizer count
    # when running against the actual Qwen tokenizer.
    return len(text.split())


class MEM1Agent(MemoryAgent):
    strategy_name = "mem1"

    def __init__(self, llm: LLMBackend, is_state_max_tokens: int = 512, max_new_tokens: int = 512, temperature: float = 0.0):
        self.llm = llm
        self.is_state_max_tokens = is_state_max_tokens
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self._is_state: str = ""
        self.reset()

    def reset(self) -> None:
        self._is_state = ""

    def retrieve(self, turn: Turn) -> tuple[str, RetrievalRecord]:
        # MEM1 has no external retrieval step; it always "retrieves" its own
        # working state. Still recorded, per plan §13, because the Read MLP
        # training data needs a uniform notion of "what context was available"
        # across all three strategies.
        t0 = time.perf_counter()
        context = self._is_state
        latency_ms = (time.perf_counter() - t0) * 1000
        record = RetrievalRecord(
            turn_id=turn.turn_id,
            query=turn.observation,
            retrieved_items=[{"memory_id": "is_state", "score": 1.0, "rank": 1, "content": context}],
            retrieval_latency_ms=latency_ms,
            strategy_specific={"is_state_before": self._is_state, "is_state_tokens": _approx_token_count(self._is_state)},
        )
        return context, record

    def generate(self, turn: Turn, retrieved_context: str) -> GenerationRecord:
        state_text = retrieved_context.strip() or "(empty)"
        prompt = (
            "You keep a short private memory of the conversation.\n\n"
            f"Current memory: {state_text}\n"
            f"New message: {turn.observation}\n\n"
            "Reply in exactly this format and nothing else:\n"
            "<IS>updated memory containing every fact worth keeping</IS>\n"
            "<answer>your reply to the new message</answer>\n\n"
            "Example\n"
            "Current memory: (empty)\n"
            "New message: My dog is called Rex.\n"
            "<IS>User's dog is called Rex.</IS>\n"
            "<answer>Nice, Rex is a good name.</answer>"
        )
        gen = self.llm.generate(prompt, self.max_new_tokens, self.temperature)
        return GenerationRecord(
            turn_id=turn.turn_id,
            prompt=prompt,
            response=gen.response,
            generation_latency_ms=gen.generation_latency_ms,
        )

    def write(self, turn: Turn, generation: GenerationRecord) -> list[WriteRecord]:
        # "Write" for MEM1 = update <IS>. Always happens, unconditionally,
        # per plan §14 ("<IS> always updates ... no gate, no condition").
        t0 = time.perf_counter()
        is_before = self._is_state
        parsed = self._extract_is_block(generation.response) 

        if parsed is None:
            new_state = is_before          # keep the old state
            format_ok = False
        else:
            words = parsed.split()
            new_state = " ".join(words[-self.is_state_max_tokens:])   # keep newest, not oldest
            format_ok = True

        self._is_state = new_state
        latency_ms = (time.perf_counter() - t0) * 1000

        return [
            WriteRecord(
                turn_id=turn.turn_id,
                memory_id=f"is_state_turn_{turn.turn_id}",
                content=new_state,
                destination="mem1_is",
                write_time_ms=latency_ms,
                strategy_specific={"is_state_before": is_before, "is_state_after": new_state, "format_ok": format_ok},
            )
        ]

    @staticmethod
    def _extract_is_block(response: str) -> str:
        if "<IS>" in response and "</IS>" in response:
            return response.split("<IS>", 1)[1].split("</IS>", 1)[0].strip()
        # Fallback checkpoint may not format correctly (see proposal §3.7:
        # "collapse into generic summaries"). Keep the whole response as a
        # degraded working state rather than silently dropping information.
        return None

    def get_state_snapshot(self) -> dict[str, Any]:
        return {"is_state": self._is_state, "is_state_tokens": _approx_token_count(self._is_state)}
