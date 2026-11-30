#!/usr/bin/env python
"""Interactive inference with the RAG agent (plain base Qwen2.5-7B on Colab).

1. You enter memories (one per line), or load them with --memories-file. Each one is stored
   exactly as the agent stores an ingest turn (BGE embedding, id rag_D1_<n>).
2. You ask questions. For each one the agent retrieves its top-k memories, builds the prompt with
   its own code (RAG system prompt, <user>, <memories>, prefilled <output>), and the model's
   reply is printed exactly as returned.

    python scripts/infer_rag.py                       # interactive; needs the base model on Colab
    python scripts/infer_rag.py --switch-model        # load the base model on Colab first if needed
    python scripts/infer_rag.py --memories-file notes.txt --show-prompt
    python scripts/infer_rag.py --mock                # no Colab; fake model + hash embeddings

While asking questions: "+ some text" stores another memory, quit (or Ctrl-D) exits.
scripts/infer_episodic.py is the same for the Episodic agent.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from agents.rag.agent import SimpleEmbedder, build_embedder  # noqa: E402
from entrypoints.common import build_agent, build_llm  # noqa: E402
from llm.agent_models import load_agent_models  # noqa: E402
from schema.task_session import Turn  # noqa: E402


def _read(label: str) -> str:
    try:
        value = input(label)
    except EOFError:
        raise SystemExit(0)
    if value.strip().lower() in ("quit", "exit"):
        raise SystemExit(0)
    return value


class MemoryChat:
    def __init__(self, strategy: str, agent, show_prompt: bool):
        self.strategy, self.agent, self.show_prompt = strategy, agent, show_prompt
        self.n_memories = 0
        self.n_questions = 0

    def add_memory(self, text: str) -> None:
        self.n_memories += 1
        turn = Turn(f"D1_{self.n_memories}", None, text.strip(), role="ingest")
        writes, generation = self.agent.observe(turn)
        print(f"  stored {writes[0].memory_id}")
        if generation is not None and generation.strategy_specific.get("is_reflection_call"):
            details = generation.strategy_specific
            if details.get("reflection_stored"):
                print(f"  reflection {details['reflection_id']}: {details['parsed_output']}")
            else:
                print(f"  reflection not stored (model reply: {generation.response!r})")

    def ask(self, question: str) -> None:
        turn = Turn(f"q{self.n_questions:04d}", "interactive", question.strip(), role="query",
                    expected_answer=None)
        self.n_questions += 1
        context, _ = self.agent.retrieve(turn)
        generation = self.agent.generate(turn, context)
        if self.show_prompt:
            print("\n===== prompt sent to the model (the final <output> is prefilled) =====")
            print(generation.prompt + "<output>")
            print("===== end of prompt =====")
        else:
            print("\nretrieved memories:\n" + context)
        print("\n===== model output =====")
        print(generation.response)
        print("========================")
        d = generation.strategy_specific
        print(f"({generation.generation_latency_ms / 1000:.1f}s, closed_tag={d.get('closed_tag')}, "
              f"answer={d.get('parsed_output')!r})\n")


def interactive(strategy: str, description: str) -> None:
    ap = argparse.ArgumentParser(description=description, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--memories-file", type=Path, help="text file, one memory per line")
    ap.add_argument("--show-prompt", action="store_true", help="print the exact prompt sent")
    ap.add_argument("--switch-model", action="store_true", help="load the base model on Colab if another is loaded")
    ap.add_argument("--mock", action="store_true", help="fake model + hash embeddings, no Colab")
    ap.add_argument("--top-k", type=int, help="memories retrieved per question")
    ap.add_argument("--config", type=Path, help="default configs/agent_models.yaml")
    args = ap.parse_args()

    config = load_agent_models(args.config)
    if args.top_k:
        config["agents"][strategy]["top_k"] = args.top_k
    llm = build_llm(strategy, config, mock=args.mock, switch_model=args.switch_model)
    embedder = SimpleEmbedder(384) if args.mock else build_embedder(config["embedding"])
    chat = MemoryChat(strategy, build_agent(strategy, llm, embedder, config), args.show_prompt)

    if args.memories_file:
        for line in args.memories_file.read_text(encoding="utf-8").splitlines():
            if line.strip():
                chat.add_memory(line)
    print(f"{strategy} interactive inference. quit or Ctrl-D exits.")
    if not chat.n_memories:
        print("Enter memories, one per line. Press Enter on an empty line when done.")
        while (line := _read("memory> ")).strip():
            chat.add_memory(line)
    print('Ask questions. "+ text" stores another memory.')
    while True:
        line = _read("question> ")
        if line.startswith("+"):
            chat.add_memory(line[1:])
        elif line.strip():
            chat.ask(line)


if __name__ == "__main__":
    interactive("rag", __doc__)
