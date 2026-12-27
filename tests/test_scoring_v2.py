"""Strict scorer + rescore + analysis checks. Run from the repo root:  python tests/test_scoring_v2.py"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from agents.episodic_v2.agent import EpisodicV2Agent
from agents.mem1.agent import MEM1Agent
from agents.rag.agent import RAGAgent, SimpleEmbedder
from evaluator.locomo_metrics import score_locomo as S
from llm.qwen_wrapper import MockBackend
from runner.experiment_runner import run_phase1
from schema.task_session import TaskSession, Turn


def test_strict_cases():
    # (category, answer, gold, strict success, content_hit) - the first rows are real 0.5B outputs
    cases = [
        (2, "On July 6, 2023.", "5 July 2023", False, False),                       # wrong day used to pass at F1 0.57
        (2, "On July 6, 2023.", "The week before 6 July 2023", False, True),        # right anchor, missing qualifier
        (1, "October 20, 2023", "19 October 2023", False, False),
        (2, "The week before 6 July 2023", "The week before 6 July 2023", True, True),
        (2, "July 5th, 2023", "5 July 2023", True, True),
        (2, "2022", "2022", True, True),
        (2, "August 17, 2023", "2022", False, False),
        (4, '"Charlotte\'s Web"', '"Charlotte\'s Web"', True, True),
        (4, 'Her favourite was "Charlotte\'s Web" which she read often and loved so much as a girl.',
         '"Charlotte\'s Web"', False, True),                                         # correct but verbose -> FORMAT_ONLY
        (3, "No information available.", "Likely no; since this one went badly", False, False),
        (4, "On their road trip, Melanie's son got into an accident.", "He got into an accident", False, True),
    ]
    for cat, ans, gold, ok, content in cases:
        r = S(cat, ans, gold)
        assert (r["success"], r["content_hit"]) == (ok, content), (ans, gold, r)
    assert S(3, "No information available.", "Likely no; since")["f1"] == 0.0           # abstention gets no partial credit
    assert S(3, "No information available.", "Likely no; since")["f1_raw"] > 0.0
    assert S(5, "No information available", "")["success"] is True                      # adversarial rule unchanged


class _Biased(MockBackend):
    def generate(self, prompt, max_new_tokens, temperature, stop=None):
        r = super().generate(prompt, max_new_tokens, temperature, stop)
        # RAG prompt: its system example cites rag_ ids; the last <memories> block is the real one.
        if isinstance(prompt, str) and "[rag_" in prompt and "42" in prompt.rsplit("<memories>", 1)[-1]:
            r.response = "42</output>"
        return r


def test_rescore_and_analyze():
    llm, emb = _Biased(), SimpleEmbedder(32)
    turns = [Turn(f"D1_{i}", None, f"[d] A: note {i}" + (" the code is 42" if i == 2 else ""), role="ingest")
             for i in range(1, 5)]
    turns += [Turn(f"q000{j}", "x", "What is the code?", expected_answer="42", ground_truth_evidence_turn_ids=["D1_2"],
                   role="query", category="single-hop", metadata={"metric": "locomo_f1", "category_id": 4})
              for j in (1, 2, 3)]
    s = TaskSession("lm3", "locomo", "factual_recall", "dense", turns, metadata={"conv_id": "c3"})
    b = {"rag": lambda: RAGAgent(llm, emb), "episodic": lambda: EpisodicV2Agent(llm, emb, 2), "mem1": lambda: MEM1Agent(llm)}
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        run_phase1([s], [1], ["rag", "episodic", "mem1"], lambda x: b[x](), llm, root, {"model": {}}, "t")
        for script in ("rescore_locomo.py", "analyze_locomo.py"):
            r = subprocess.run([sys.executable, str(ROOT / "scripts" / script), str(root)], capture_output=True, text=True)
            assert r.returncode == 0, r.stderr
        res = json.load(open(root / "analysis_locomo.json"))
        assert res["strategies"][:2] == ["rag", "episodic"] and "mem1" in res["strategies"]     # MEM1 is in every table
        assert res["overall"]["rag"]["success"] == 1.0 and res["overall"]["mem1"]["success"] == 0.0
        pair = res["pairs"]["rag__episodic"]
        assert pair["only_a"] == 3 and pair["only_b"] == 0
        assert (root / "raw/locomo/lm3/rag/seed1/evaluation_v1.json").exists()                  # original kept
        assert "rag" in " ".join(res["strengths_weaknesses"]["rag"]["strengths"]) or res["overall"]["rag"]["f1"] == 1.0


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok  ", name)
    print("all v2 scoring checks passed")
