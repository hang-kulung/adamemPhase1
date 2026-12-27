#!/usr/bin/env python
"""Offline retrieval check: do RAG and Episodic put the gold evidence in the top k?

Runs the real RAGAgent/EpisodicV2Agent code against gold evidence turn ids. No LLM is used and
nothing is written to disk, so Episodic's two LLM outputs are STAND-INS:
    ratings     : "flat" gives every message 5; "length" gives longer messages more (1-10)
    reflections : the opening words of each source message
Numbers for Episodic are therefore approximate. This measures retrieval recall, not answer
accuracy. MEM1 has no retrieval step and therefore no row here.

    python scripts/eval_episodic_retrieval.py --dataset locomo --window-sessions 1
    python scripts/eval_episodic_retrieval.py --dataset adamem
"""
from __future__ import annotations

import argparse
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from agents.episodic_v2.agent import EpisodicV2Agent  # noqa: E402
from agents.rag.agent import RAGAgent  # noqa: E402
from benchmarks.adamem import load_adamem  # noqa: E402
from benchmarks.locomo import build_all_windows  # noqa: E402
from llm.qwen_wrapper import GenerationResult, MockBackend  # noqa: E402

NO_REFLECTION = 10 ** 9


class CachedEmbedder:
    def __init__(self, model_name: str):
        from sentence_transformers import SentenceTransformer
        self.model_name = model_name
        self.model = SentenceTransformer(model_name, device="cpu")
        self.dim = 384
        self._cache: dict[str, np.ndarray] = {}

    def warm(self, texts) -> None:
        texts = sorted(set(texts) - self._cache.keys())
        vectors = self.model.encode(texts, batch_size=64, normalize_embeddings=True, show_progress_bar=False)
        self._cache.update(zip(texts, vectors.astype(np.float32)))

    def encode(self, text: str) -> np.ndarray:
        if text not in self._cache:
            self._cache[text] = self.model.encode(text, normalize_embeddings=True).astype(np.float32)
        return self._cache[text]


class StandInLLM(MockBackend):
    """Replaces Qwen's ratings and summaries with fixed rules."""

    def __init__(self, rating: str):
        self.rating = rating

    def generate(self, prompt, max_new_tokens=0, temperature=0.0, stop=None):
        if prompt.endswith("<output>"):     # reflection; the last <records> block is the real one
            lines = prompt.rsplit("<records>\n", 1)[1].split("\n</records>", 1)[0].splitlines()
            words = [" ".join(line.split()[:12]) for line in lines if line.strip()]
            return GenerationResult(" ".join(" ".join(words).split()[:150]) + "</output>", 0.0)
        if self.rating == "flat":
            return GenerationResult("5", 0.0)
        n_words = len(prompt.split("\nMemory: ", 1)[1].split())
        return GenerationResult(str(min(10, max(1, n_words // 5))), 0.0)


def load_groups(args) -> list[tuple[str, list]]:
    """Return (group id, sessions sharing one ingest stream, shortest first)."""
    if args.dataset == "locomo":
        path = ROOT / "benchmarks/locomo/data/locomo10.json"
        return [(s.metadata["conv_id"], [s])
                for s in build_all_windows(path, args.window_sessions)]
    by_source = defaultdict(list)
    for s in load_adamem(ROOT / "benchmarks/adamem/data"):
        by_source[s.metadata["source_session_id"]].append(s)
    return [(g, sorted(ss, key=lambda s: s.metadata["num_ingest"]))
            for g, ss in sorted(by_source.items())]


def build_agents(embedder, top_k: int) -> dict:
    agents = {"rag": RAGAgent(MockBackend(), embedder, top_k=top_k)}
    for rating in ("flat", "length"):
        llm = StandInLLM(rating)
        agents[f"episodic, {rating}"] = EpisodicV2Agent(llm, embedder, top_k=top_k)
        agents[f"episodic, {rating}, no refl"] = EpisodicV2Agent(
            llm, embedder, reflection_importance_threshold=NO_REFLECTION, top_k=top_k)
    return agents


def evaluate(groups, embedder, top_k: int) -> list[dict]:
    results = []
    for group, sessions in groups:
        agents = build_agents(embedder, top_k)
        seen: list = []
        for session in sessions:
            ingest = [t for t in session.turns if t.role == "ingest"]
            ids = [t.turn_id for t in ingest]
            if ids[:len(seen)] != seen:
                raise ValueError(f"{session.session_id}: ingest stream is not a shared prefix")
            for turn in ingest[len(seen):]:
                for agent in agents.values():
                    agent.observe(turn)
            seen = ids
            position = {tid: i for i, tid in enumerate(ids)}
            for query in session.turns:
                gold = query.ground_truth_evidence_turn_ids
                if query.role != "query" or not gold:
                    continue
                row = {"group": group, "category": query.category,
                       "age": [min(2, 3 * position[g] // len(ids)) for g in gold]}
                for name, agent in agents.items():
                    items = agent.retrieve(query)[1].retrieved_items
                    shown = {t for i in items if not i.get("is_reflection") for t in i["source_turn_ids"]}
                    covered = {t for i in items for t in i["source_turn_ids"]}
                    row[name] = {"hits": [g in shown for g in gold],
                                 "covered": all(g in covered for g in gold),
                                 "reflections": sum(bool(i.get("is_reflection")) for i in items)}
                results.append(row)
    return results


def cluster_ci(diff: np.ndarray, groups: np.ndarray, draws: int = 2000) -> tuple[float, float]:
    names = sorted(set(groups))
    totals = np.array([diff[groups == g].sum() for g in names])
    counts = np.array([(groups == g).sum() for g in names])
    pick = np.random.default_rng(1337).integers(0, len(names), (draws, len(names)))
    return tuple(np.percentile(totals[pick].sum(1) / counts[pick].sum(1), [2.5, 97.5]))


def report(results: list[dict], names: list[str], top_k: int) -> None:
    groups = np.array([r["group"] for r in results])
    dev = np.isin(groups, sorted(set(groups))[::2])
    full = {n: np.array([all(r[n]["hits"]) for r in results], float) for n in names}
    print(f"questions={len(results)} groups={len(set(groups))}; all gold evidence in top {top_k}")
    print(f"{'strategy':28s}{'all':>7s}{'dev':>7s}{'test':>7s}{'old':>7s}{'mid':>7s}{'new':>7s}"
          f"{'+refl*':>8s}{'refl/q':>8s}   vs RAG [95% cluster CI]")
    for n in names:
        ages = [[h for r in results for h, a in zip(r[n]["hits"], r["age"]) if a == k] for k in range(3)]
        diff = full[n] - full["rag"]
        lo, hi = cluster_ci(diff, groups)
        values = [full[n].mean(), full[n][dev].mean(), full[n][~dev].mean(), *[np.mean(a) for a in ages]]
        print(f"{n:28s}" + "".join(f"{100 * v:7.1f}" for v in values)
              + f"{100 * np.mean([r[n]['covered'] for r in results]):8.1f}"
              + f"{np.mean([r[n]['reflections'] for r in results]):8.2f}"
              + f"   {100 * diff.mean():+.1f} [{100 * lo:+.1f}, {100 * hi:+.1f}]")
    print("* also counts evidence covered only by a shown reflection's sources (upper bound)")
    for cat in sorted({r["category"] for r in results}):
        mask = np.array([r["category"] == cat for r in results])
        print(f"  {cat} (n={mask.sum()}): " + ", ".join(f"{n}={100 * full[n][mask].mean():.1f}" for n in names))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", choices=["locomo", "adamem"], required=True)
    ap.add_argument("--window-sessions", type=int, default=1, help="LoCoMo sessions per window")
    ap.add_argument("--embedding-model", default="BAAI/bge-small-en-v1.5")
    ap.add_argument("--top-k", type=int, default=5)
    args = ap.parse_args()
    groups = load_groups(args)
    embedder = CachedEmbedder(args.embedding_model)
    embedder.warm(t.observation for _, ss in groups for s in ss for t in s.turns)
    results = evaluate(groups, embedder, args.top_k)
    print(f"dataset={args.dataset} window={args.window_sessions if args.dataset == 'locomo' else 'n/a'} "
          f"embedder={args.embedding_model} (no LLM; ratings and reflections are stand-ins)")
    report(results, list(build_agents(embedder, args.top_k)), args.top_k)


if __name__ == "__main__":
    main()
