"""Adaptive memory agent, Stage 2 (mix mode, gated stores). Dev sessions only.

Ingest: the Importance scorer gives class 0 (dropped), 1, or 2.
  - class 2 goes to both stores (rag and episodic);
  - class 1 goes to one store: episodic when the Write router gives p_epi above its threshold,
    otherwise RAG (no_router: RAG only);
  - class 0 goes to neither store;
  - no_scorer sends every ingest turn to both stores.
The MEM1 state is not generated here. The saved Phase 1 state of each ingest turn is read from
the turn metadata ('mem1_state') and used as text.

Query: the Read selector weights the stores. The rag and episodic lines are packed into
floor(budget * weight) tokens with exact Qwen2.5-7B counts. The full MEM1 state is always
included and is not budgeted. Routing decisions are logged per query and per ingest turn in
routing.json.
"""
from __future__ import annotations

import hashlib
import json
import time
from dataclasses import replace
from pathlib import Path
from typing import Any, Optional

import numpy as np

from agents import prompting
from agents.adaptive.budget import allocate, pack_lines
from agents.adaptive.components import Components, Settings
from agents.adaptive.features_read import FEATURES as READ_FEATURES, EpisodicItem, ReadInput
from agents.adaptive.features_write import FEATURES as WRITE_FEATURES, split_prefix
from agents.adaptive.importance import classify
from agents.adaptive.read_selector import CLASSES as READ_CLASSES
from agents.base import GenerationRecord, MemoryAgent, RetrievalRecord, WriteRecord
from agents.episodic_v2.agent import _minmax
from agents.rag.agent import NO_MEMORIES
from llm.qwen_wrapper import LLMBackend
from schema.task_session import Turn

CONFIGURATIONS = ("full", "no_scorer", "no_router", "no_selector")
STORES = ("rag", "epi", "mem1")
GATED = ("rag", "epi")
STATE_FILE = "adaptive_state.json"
VECTOR_FILE = "vectors.npz"
ROUTING_FILE = "routing.json"


def _bench(turn: Turn) -> str:
    bench = turn.metadata.get("benchmark")
    if not bench:
        raise ValueError(f"turn {turn.turn_id} has no metadata['benchmark']")
    return str(bench)


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class AdaptiveAgent(MemoryAgent):
    strategy_name = "adaptive"

    def __init__(self, parts: Components, settings: Settings, llm: LLMBackend,
                 configuration: str):
        if configuration not in CONFIGURATIONS:
            raise ValueError(f"configuration must be one of {CONFIGURATIONS}, got {configuration!r}")
        if tuple(READ_CLASSES) != STORES:
            raise ValueError(f"read selector classes {tuple(READ_CLASSES)} != {STORES}")
        self.parts = parts
        self.cfg = settings
        self.llm = llm
        self.configuration = configuration
        self.system_prompt = prompting.load_prompt(settings.system_prompt)
        self.reset()

    # --- lifecycle -----------------------------------------------------------
    def reset(self) -> None:
        self._order: list[str] = []            # ingested turn ids, in order
        self._raw: dict[str, str] = {}         # turn id -> observation (header kept)
        self._stripped: dict[str, str] = {}    # turn id -> observation without header
        self._question: set[str] = set()       # question turns (excluded from history)
        self._rag: list[dict] = []             # {turn_id, text, vec}
        self._epi: list[dict] = []             # {turn_id, text, vec, importance}
        self._state_after: dict[str, str] = {} # turn id -> MEM1 state after that ingest
        self._pending: dict[str, dict] = {}    # query turn id -> routing awaiting prompt size
        self._routing: dict[str, Any] = {"configuration": self.configuration,
                                         "ingest": [], "query": []}

    # --- ingest --------------------------------------------------------------
    def observe(self, turn: Turn):
        if turn.role != "ingest":
            raise ValueError(f"observe() takes ingest turns, got role {turn.role!r}")
        tid = turn.turn_id
        if tid in self._raw:
            raise ValueError(f"turn {tid} already ingested")
        state = turn.metadata.get("mem1_state")
        if state is None:
            raise ValueError(f"turn {tid} has no metadata['mem1_state'] (saved Phase 1 MEM1 state)")
        bench = _bench(turn)
        raw = turn.observation
        role, text, matched = split_prefix(self.cfg.prefix_patterns, bench, raw)
        is_question = bool(turn.metadata.get("is_question", False))

        history = [self._stripped[t] for t in self._order if t not in self._question]
        wf = self.parts.write_features.compute(role, text, history)
        x_w = np.array([[wf[n] for n in WRITE_FEATURES]], dtype=np.float64)
        score = float(np.asarray(
            self.parts.scorer.scores(self.parts.embedder.embed32([text]))).reshape(-1)[0])
        cls = int(np.asarray(classify(score, self.parts.t_low, self.parts.t_high)).reshape(-1)[0])
        p_epi = float(np.asarray(self.parts.router.p_epi(x_w)).reshape(-1)[0])
        to_epi = bool(np.asarray(self.parts.router.to_episodic(x_w)).reshape(-1)[0])

        cls_used = 2 if self.configuration == "no_scorer" else cls
        if cls_used == 2:
            dests = ["rag", "epi"]
        elif cls_used == 1:
            if self.configuration == "no_router":
                dests = ["rag"]
            else:
                dests = ["epi"] if to_epi else ["rag"]
        else:
            dests = []

        t0 = time.perf_counter()
        writes: list[WriteRecord] = []
        if dests:
            vec = np.array(self.parts.embedder.embed32([raw])[0], dtype=np.float32)
            for dest in dests:
                ms = (time.perf_counter() - t0) * 1000
                if dest == "rag":
                    self._rag.append({"turn_id": tid, "text": raw, "vec": vec})
                    writes.append(WriteRecord(tid, f"rag_{tid}", raw, "rag", ms,
                                              {"source_turn_id": tid, "class": cls_used}))
                else:
                    self._epi.append({"turn_id": tid, "text": raw, "vec": vec, "importance": score})
                    writes.append(WriteRecord(tid, f"epi_{tid}", raw, "episodic", ms,
                                              {"source_turn_id": tid, "class": cls_used}))

        self._state_after[tid] = state
        self._order.append(tid)
        self._raw[tid] = raw
        self._stripped[tid] = text
        if is_question:
            self._question.add(tid)

        self._routing["ingest"].append({
            "turn_id": tid, "role": role, "prefix_matched": bool(matched),
            "score": score, "class": cls, "class_used": cls_used,
            "p_epi": p_epi, "threshold": getattr(self.parts.router, "threshold", None),
            "destinations": list(dests), "is_question": is_question,
        })
        return writes, None

    # --- query ---------------------------------------------------------------
    def retrieve(self, turn: Turn) -> tuple[str, RetrievalRecord]:
        if turn.role != "query":
            raise ValueError(f"retrieve() takes query turns, got role {turn.role!r}")
        t0 = time.perf_counter()
        bench = _bench(turn)
        eval_id = turn.metadata.get("eval_turn_id")
        if eval_id is not None and eval_id not in self._raw:
            raise ValueError(f"eval turn {eval_id} was not ingested before {turn.turn_id}")

        hist_ids = [t for t in self._order if t not in self._question]
        if eval_id is not None:
            idx = self._order.index(eval_id)
            prev_id = self._order[idx - 1] if idx > 0 else None
        else:
            prev_id = self._order[-1] if self._order else None
        state_before = self._state_after[prev_id] if prev_id else ""

        qvec = np.asarray(self.parts.embedder.embed32([turn.observation])[0], dtype=np.float64)
        rag_hits = self._rag_hits(qvec)
        epi_hits = self._epi_hits(qvec)

        inp = ReadInput(
            bench=bench, query=turn.observation,
            history_ids=tuple(hist_ids),
            history_obs=tuple(self._raw[t] for t in hist_ids),
            rag_writes=tuple((r["turn_id"], r["text"]) for r in self._rag),
            episodic_items=tuple(EpisodicItem(f"epi_{h['turn_id']}", h["text"],
                                              (h["turn_id"],), False) for h in epi_hits),
            mem1_state=state_before,
            eval_turn_id=eval_id,
        )
        feats, _diag = self.parts.read_features.compute(inp)
        X = np.array([[feats[n] for n in READ_FEATURES]], dtype=np.float64)
        # Diagnostic only (not used for routing): what f16-f18 would be with the state after the
        # last ingest turn, i.e. without fix 1. Recorded per query; computed only when the texts differ.
        last_id = self._order[-1] if self._order else None
        state_now = self._state_after[last_id] if last_id else ""
        if state_now != state_before:
            feats_alt, _ = self.parts.read_features.compute(replace(inp, mem1_state=state_now))
        else:
            feats_alt = feats
        state_feats = ("f16_state_len", "f17_state_line", "f18_state_cov")
        fix1 = {"alt_state_turn": last_id,
                "alt_f16_18": {n: float(feats_alt[n]) for n in state_feats},
                "f16_18_changed": any(float(feats_alt[n]) != float(feats[n]) for n in state_feats)}
        if self.configuration == "no_selector":
            probs = np.full(len(STORES), 1.0 / len(STORES))
        else:
            probs = np.asarray(self.parts.selector.probabilities(X), dtype=np.float64).reshape(-1)
        weights = {s: float(p) for s, p in zip(STORES, probs)}
        budgets = allocate({s: weights[s] for s in GATED}, self.cfg.budget_tokens)
        count = self.parts.counter.count

        rag_lines = [f"{h['rank']}. [rag_{h['turn_id']} | turn {h['turn_id']}] {h['text']}"
                     for h in rag_hits]
        rag_kept, rag_used, rag_dropped = pack_lines(rag_lines, budgets["rag"], count)
        shown_turns = {h["turn_id"] for h in rag_hits[:len(rag_kept)]}

        epi_cands = [h for h in epi_hits if h["turn_id"] not in shown_turns]
        deduped = len(epi_hits) - len(epi_cands)
        # One numbering across both blocks: RAG lines are 1..k (kept lines form a prefix),
        # Episodic lines continue from k+1.
        epi_offset = len(rag_kept)
        epi_lines = [f"{epi_offset + k}. [epi_{h['turn_id']} | episode | turn {h['turn_id']}] {h['text']}"
                     for k, h in enumerate(epi_cands, 1)]
        epi_kept, epi_used, epi_dropped = pack_lines(epi_lines, budgets["epi"], count)

        # MEM1 state: the full saved text of the last ingest turn. Not budgeted.

        sections = []
        if rag_kept:
            sections.append("Raw notes (RAG):\n" + "\n".join(rag_kept))
        if epi_kept:
            sections.append("Episodic notes:\n" + "\n".join(epi_kept))
        if state_now.strip():
            sections.append("Current state (MEM1):\n" + state_now.strip())
        memories = "\n\n".join(sections) if sections else NO_MEMORIES

        rec = {
            "turn_id": turn.turn_id, "eval_turn_id": eval_id,
            "configuration": self.configuration,
            "weights": weights, "budget": budgets,
            "tokens_used": {"rag": rag_used, "epi": epi_used},
            "state_tokens": count(state_now) if state_now else 0,
            "lines_total": {"rag": len(rag_lines), "epi": len(epi_lines)},
            "lines_dropped": {"rag": rag_dropped, "epi": epi_dropped},
            "episodic_deduplicated": deduped,
            "feature_state_turn": prev_id,
            "feature_state_sha256": _sha(state_before),
            "mem1_state_turn": last_id,
            "mem1_state_sha256": _sha(state_now),
            "total_prompt_tokens": None,
            "read_features": {n: float(feats[n]) for n in READ_FEATURES},
            "fix1_counterfactual": fix1,
        }
        self._pending[turn.turn_id] = rec

        items = []
        for i, h in enumerate(rag_hits):
            items.append({"memory_id": f"rag_{h['turn_id']}", "store": "rag", "rank": h["rank"],
                          "score": h["score"], "kept": i < len(rag_kept),
                          "content": h["text"], "source_turn_ids": [h["turn_id"]]})
        kept_epi = {id(h) for h in epi_cands[:len(epi_kept)]}
        for h in epi_hits:
            items.append({"memory_id": f"epi_{h['turn_id']}", "store": "episodic", "rank": h["rank"],
                          "score": h["score"], "kept": id(h) in kept_epi,
                          "content": h["text"], "source_turn_ids": [h["turn_id"]]})
        record = RetrievalRecord(turn.turn_id, turn.observation, items,
                                 (time.perf_counter() - t0) * 1000, rec)
        return memories, record

    def generate(self, turn: Turn, retrieved_context: str) -> GenerationRecord:
        rec = self._pending.pop(turn.turn_id, None)
        if rec is None:
            raise RuntimeError(f"generate() for {turn.turn_id} called without retrieve()")
        system = prompting.system_with_rule(self.system_prompt,
                                            turn.metadata.get(prompting.BENCHMARK_RULE_KEY))
        prompt = prompting.render(system, [
            ("user", turn.observation.strip()),
            ("memories", retrieved_context.strip() or NO_MEMORIES)])
        g, response, diagnostics = prompting.generate_answer(
            self.llm, prompt, self.cfg.answer_max_new_tokens, self.cfg.temperature)
        rec["total_prompt_tokens"] = self.parts.counter.count(prompt)
        self._routing["query"].append(rec)
        return GenerationRecord(turn.turn_id, prompt, response, g.generation_latency_ms,
                                strategy_specific={**diagnostics, "routing": rec})

    def write(self, turn: Turn, generation: GenerationRecord) -> list[WriteRecord]:
        raise NotImplementedError("the adaptive agent writes only on ingest turns (observe)")

    # --- store lookups -------------------------------------------------------
    def _rag_hits(self, qvec: np.ndarray) -> list[dict]:
        if not self._rag:
            return []
        mat = np.stack([r["vec"] for r in self._rag]).astype(np.float64)
        sims = mat @ qvec
        order = np.argsort(-sims, kind="stable")[: self.cfg.top_k]
        return [{"rank": k, "turn_id": self._rag[i]["turn_id"], "text": self._rag[i]["text"],
                 "score": float(sims[i])} for k, i in enumerate(order, 1)]

    def _epi_hits(self, qvec: np.ndarray) -> list[dict]:
        if not self._epi:
            return []
        n = len(self._epi)
        mat = np.stack([e["vec"] for e in self._epi]).astype(np.float64)
        raw = {
            "recency": self.cfg.recency_decay ** np.arange(n - 1, -1, -1, dtype=np.float64),
            "relevance": mat @ qvec,
            "importance": np.array([e["importance"] for e in self._epi], dtype=np.float64),
        }
        scores = sum(w * _minmax(raw[k]) for k, w in self.cfg.episodic_weights.items())
        order = np.argsort(-scores, kind="stable")[: self.cfg.top_k]
        return [{"rank": k, "turn_id": self._epi[i]["turn_id"], "text": self._epi[i]["text"],
                 "score": float(scores[i])} for k, i in enumerate(order, 1)]

    # --- state ---------------------------------------------------------------
    def get_state_snapshot(self) -> dict[str, Any]:
        return {
            "configuration": self.configuration,
            "ingested_turns": len(self._order),
            "rag_turn_ids": [r["turn_id"] for r in self._rag],
            "episodic_turn_ids": [e["turn_id"] for e in self._epi],
            "mem1_state_turn": self._order[-1] if self._order else None,
        }

    def export_state(self, out_dir) -> None:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        dim = self.parts.embedder.dim
        rag_mat = np.stack([r["vec"] for r in self._rag]) if self._rag else np.zeros((0, dim), np.float32)
        epi_mat = np.stack([e["vec"] for e in self._epi]) if self._epi else np.zeros((0, dim), np.float32)
        np.savez(out / VECTOR_FILE, rag=rag_mat, epi=epi_mat)
        payload = {
            "configuration": self.configuration,
            "order": self._order,
            "raw": self._raw,
            "stripped": self._stripped,
            "question": sorted(self._question),
            "rag": [{"turn_id": r["turn_id"], "text": r["text"]} for r in self._rag],
            "epi": [{"turn_id": e["turn_id"], "text": e["text"], "importance": e["importance"]}
                    for e in self._epi],
            "state_after": self._state_after,
            "routing": self._routing,
        }
        (out / STATE_FILE).write_text(json.dumps(payload, ensure_ascii=False, indent=1),
                                      encoding="utf-8")
        (out / ROUTING_FILE).write_text(json.dumps(self._routing, ensure_ascii=False, indent=1),
                                        encoding="utf-8")

    def restore_state(self, in_dir) -> None:
        src = Path(in_dir)
        payload = json.loads((src / STATE_FILE).read_text(encoding="utf-8"))
        if payload["configuration"] != self.configuration:
            raise ValueError(f"checkpoint is for {payload['configuration']!r}, agent is {self.configuration!r}")
        self.reset()
        vecs = np.load(src / VECTOR_FILE)
        self._order = list(payload["order"])
        self._raw = dict(payload["raw"])
        self._stripped = dict(payload["stripped"])
        self._question = set(payload["question"])
        self._rag = [{"turn_id": r["turn_id"], "text": r["text"], "vec": vecs["rag"][i]}
                     for i, r in enumerate(payload["rag"])]
        self._epi = [{"turn_id": e["turn_id"], "text": e["text"], "vec": vecs["epi"][i],
                      "importance": float(e["importance"])}
                     for i, e in enumerate(payload["epi"])]
        self._state_after = dict(payload["state_after"])
        self._routing = payload["routing"]
