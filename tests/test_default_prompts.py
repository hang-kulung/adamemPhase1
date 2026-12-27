"""The default prompts of all four benchmarks are frozen byte for byte.

tests/fixtures/default_prompt_sha256.json was written from commit 666f102, before the MAB prompt
variants (benchmarks/prompts/) existed. A run without `benchmark.prompt_variant` must still send
exactly these prompts, for every benchmark, strategy, ingest turn and query turn. "episodic" is the
previous Episodic version; "episodic_v2" (what the runners use) was added when v2 was merged.

Regenerate only when a default prompt is changed on purpose:
    python tests/test_default_prompts.py --write
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from agents.episodic.agent import EpisodicAgent  # noqa: E402
from agents.episodic_v2.agent import EpisodicV2Agent  # noqa: E402
from agents.mem1.agent import MEM1Agent  # noqa: E402
from agents.rag.agent import RAGAgent, SimpleEmbedder  # noqa: E402
from benchmarks import ama_bench, memoryagentbench  # noqa: E402
from benchmarks.adamem import load_adamem  # noqa: E402
from benchmarks.locomo import build_all_windows  # noqa: E402
from llm.qwen_wrapper import GenerationResult, MockBackend  # noqa: E402

GOLDEN = ROOT / "tests" / "fixtures" / "default_prompt_sha256.json"
LOCOMO, ADAMEM = ROOT / "benchmarks/locomo/data/locomo10.json", ROOT / "benchmarks/adamem/data"
MAX_INGEST, MAX_QUERIES = 12, 3
STRATEGIES = ("rag", "episodic", "episodic_v2", "mem1")


class _Recorder(MockBackend):
    """Records every prompt; fixed replies in each agent's own format."""

    def __init__(self, strategy):
        self.strategy, self.prompts = strategy, []

    def generate(self, prompt, max_new_tokens, temperature, stop=None):
        self.prompts.append(prompt + "\x00" + repr(stop))
        reply = "<IS>fact 1</IS><output>x</output>" if self.strategy == "mem1" else "x</output>"
        return GenerationResult(reply, 1.0, 10, 2)


class _Whitespace:
    def encode(self, text, allowed_special=None):
        return text.split()


def _mab():
    row = {"context": "0. A is B.|1. C is D.|2. A is E.", "questions": ["What is A?"], "answers": [["E"]],
           "metadata": {"source": "factconsolidation_sh_6k", "qa_pair_ids": ["x"]}}
    return memoryagentbench._build_session(row, 0, "factconsolidation_sh_6k", "sh", 6000, 4, None,
                                           _Whitespace(), lambda text: text.split("|"))


def _ama():
    row = {"episode_id": 7, "task": "Task 7", "task_type": "spider2", "domain": "TEXT2SQL", "success": True,
           "num_turns": 3, "total_tokens": 10,
           "trajectory": [{"turn_idx": i, "action": f"run {i}", "observation": f"result {i}"} for i in range(3)],
           "qa_pairs": [{"question": f"Question {k}?", "answer": f"Answer {k}", "question_uuid": k, "type": k}
                        for k in "ABCD"]}
    return ama_bench._build_session(row, 123, set("ABCD"), "abc")


SESSIONS = {"mab": (None, _mab), "ama": (None, _ama),
            "locomo": (LOCOMO, lambda: build_all_windows(LOCOMO, 1, (1, 2, 3, 4), conv_ids=["conv-26"])[0]),
            "adamem": (ADAMEM, lambda: load_adamem(ADAMEM, "pilot")[0])}


def _digest(session, strategy) -> str:
    llm, emb = _Recorder(strategy), SimpleEmbedder(16)
    agent = {"rag": lambda: RAGAgent(llm, emb), "mem1": lambda: MEM1Agent(llm),
             "episodic": lambda: EpisodicAgent(llm, emb, benchmark=session.benchmark),
             # low threshold, so the few recorded turns include a reflection
             "episodic_v2": lambda: EpisodicV2Agent(llm, emb, reflection_importance_threshold=10)}[strategy]()
    for turn in [t for t in session.turns if t.role == "ingest"][:MAX_INGEST]:
        agent.observe(turn)
    for turn in [t for t in session.turns if t.role == "query"][:MAX_QUERIES]:
        agent.generate(turn, agent.retrieve(turn)[0])
    return hashlib.sha256("\x01".join(llm.prompts).encode("utf-8")).hexdigest()


@pytest.mark.parametrize("strategy", STRATEGIES)
@pytest.mark.parametrize("bench", list(SESSIONS))
def test_default_prompts_are_byte_identical(bench, strategy):
    data, build = SESSIONS[bench]
    if data is not None and not data.exists():
        pytest.skip(f"{data} not present")
    assert _digest(build(), strategy) == json.loads(GOLDEN.read_text())[f"{bench}/{strategy}"]


if __name__ == "__main__":
    digests = {f"{b}/{s}": _digest(build(), s) for b, (_, build) in SESSIONS.items() for s in STRATEGIES}
    if "--write" in sys.argv:
        GOLDEN.write_text(json.dumps(digests, indent=1) + "\n")
    print(json.dumps(digests, indent=1))
