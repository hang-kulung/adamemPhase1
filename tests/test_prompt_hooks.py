"""Golden LoCoMo prompt plus an opt-in MAB query instruction."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agents.episodic_v2.agent import EpisodicV2Agent
from agents.mem1.agent import MEM1Agent
from agents.prompts import query_prompt
from agents.rag.agent import RAGAgent, SimpleEmbedder
from llm.qwen_wrapper import MockBackend
from schema.task_session import Turn

LOCOMO_QUERY_GOLDEN = (
    'Answer the question using only the memory below. If the memory does not contain the answer, '
    'say "No information available". Answer in a few words.\n\n'
    'Memories:\nFact: 12\n\n'
    'Question: What is the value?\n'
    'Answer:'
)
FC_RULE = "If facts conflict, use the fact with the largest serial number; larger serial numbers are newer."


def _query(**metadata) -> Turn:
    return Turn("q0000", "task0", "What is the value?", expected_answer="12", role="query",
                metadata=metadata)


def test_default_shared_prompt_is_byte_identical_to_locomo_golden():
    assert query_prompt("Memories", " Fact: 12 ", "What is the value?") == LOCOMO_QUERY_GOLDEN

    llm, embedder = MockBackend(), SimpleEmbedder(16)
    agents = ((RAGAgent(llm, embedder), LOCOMO_QUERY_GOLDEN),
              (EpisodicV2Agent(llm, embedder), LOCOMO_QUERY_GOLDEN.replace("Memories:", "Episodic memory:")))
    for agent, golden in agents:
        assert agent.generate(_query(), " Fact: 12 ").prompt == golden


def test_benchmark_instruction_is_optional_and_inserted_before_memory():
    expected = LOCOMO_QUERY_GOLDEN.replace("Memories:", f"{FC_RULE}\n\nMemories:")
    assert query_prompt("Memories", "Fact: 12", "What is the value?", FC_RULE) == expected
    assert query_prompt("Memories", "Fact: 12", "What is the value?", "   ") == LOCOMO_QUERY_GOLDEN


def test_instruction_reaches_rag_episodic_and_mem1_queries():
    llm, embedder = MockBackend(), SimpleEmbedder(16)
    agents = (RAGAgent(llm, embedder), EpisodicV2Agent(llm, embedder), MEM1Agent(llm))
    for agent in agents:
        prompt = agent.generate(_query(query_instruction=FC_RULE), "Fact: 12").prompt
        assert prompt.count(FC_RULE) == 1
        assert prompt.index(FC_RULE) < prompt.index("Question:")


def test_mem1_default_query_prompt_remains_unchanged():
    prompt = MEM1Agent(MockBackend()).generate(_query(), "Fact: 12").prompt
    assert prompt == (
        'Answer the question using only the memory below. If the memory does not contain the answer, '
        'say "No information available". Answer in a few words.\n\n'
        'Memory: Fact: 12\n\nQuestion: What is the value?\n'
        'Reply in exactly this format: <answer>your answer</answer>'
    )


if __name__ == "__main__":
    tests = [value for name, value in globals().items() if name.startswith("test_")]
    for test in tests:
        test()
        print("ok  ", test.__name__)
    print("all prompt-hook checks passed")
