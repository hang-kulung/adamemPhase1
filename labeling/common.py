"""Shared helpers for the label generators. Everything here reads saved raw artifacts only
(no model calls). Lineage is computed from conversation order, so ingest turns (which have no
retrieval entry) are handled correctly."""
from __future__ import annotations

import csv
import json
import random
import re
from pathlib import Path
from typing import Any, Iterator, Optional

import numpy as np

FEATURE_NAMES = ["task_type_factual", "task_type_planning", "task_type_tool_use", "query_length_norm",
                 "turn_number_norm", "time_reference", "tool_keyword", "planning_keyword",
                 "recency_bias", "retrieval_confidence", "topic_drift", "proxy_reward"]
# These depend on a strategy's retrieval/outcome history, so they are not available to a
# strategy-independent label pass; they are written as 0.0 and must be backfilled before training.
PLACEHOLDER_FEATURES = ["recency_bias", "retrieval_confidence", "proxy_reward"]
QUERY_LEN_CAP = 64

_TIME = re.compile(r"\b(when|date|before|after|ago|yesterday|earlier|previously|since|last|first|"
                   r"year|month|week|day|today|tomorrow|recent|recently|ever)\b", re.I)
_TOOL = re.compile(r"\b(api|call|tool|search|query|execute|run|function)\b", re.I)
_PLAN = re.compile(r"\b(plan|step|sequence|then|next|schedule|order|itinerary)\b", re.I)
_WORD = re.compile(r"\w+")


def extract_features(task_type: str, text: str, position: int, total: int,
                     prev_text: Optional[str] = None) -> list[float]:
    toks = _WORD.findall(text.lower())
    drift = 0.0
    if prev_text:
        a, b = set(toks), set(_WORD.findall(prev_text.lower()))
        drift = 1.0 - (len(a & b) / len(a | b) if (a | b) else 0.0)   # lexical proxy, no embedding call
    return [float(task_type == "factual_recall"), float(task_type == "planning"), float(task_type == "tool_use"),
            min(len(toks) / QUERY_LEN_CAP, 1.0), position / max(total - 1, 1),
            float(bool(_TIME.search(text))), float(bool(_TOOL.search(text))), float(bool(_PLAN.search(text))),
            0.0, 0.0, drift, 0.0]


def load_json(path: Path, default: Any = None) -> Any:
    return json.load(open(path)) if path.exists() else default


def iter_runs(experiments_root: Path, strategies: Optional[tuple] = None) -> Iterator[dict[str, Any]]:
    """Yield one dict per EVALUATED run directory under experiments_root/raw."""
    for cfg_path in sorted((experiments_root / "raw").rglob("config.json")):
        run_dir = cfg_path.parent
        if (load_json(run_dir / "status.json", {}) or {}).get("status") != "EVALUATED":
            continue
        config = load_json(cfg_path)
        if strategies and config.get("strategy") not in strategies:
            continue
        meta = config.get("session_metadata", {}) or {}
        yield {"run_dir": run_dir, "config": config, "strategy": config["strategy"], "seed": config["seed"],
               "session_id": run_dir.parent.parent.name, "benchmark": run_dir.parent.parent.parent.name,
               "group_id": meta.get("conv_id", run_dir.parent.parent.name),
               "conversation": load_json(run_dir / "conversation.json", []),
               "retrieval": load_json(run_dir / "retrieval.json", []),
               "writes": load_json(run_dir / "writes.json", []),
               "evaluation": load_json(run_dir / "evaluation.json", {"turn_evals": []}),
               "hs_manifest": {m["turn_id"]: m for m in load_json(run_dir / "hidden_states" / "manifest.json", [])}}


def memory_lineage(run: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """For every memory written in a run: when it was written, whether/when it was retrieved at a
    LATER turn, and whether any such later scored turn was answered correctly. Also records whether
    its source turn is gold evidence for any question (a retrieval-independent importance signal)."""
    order = [c["turn_id"] for c in run["conversation"]]
    pos = {t: i for i, t in enumerate(order)}
    success = {e["turn_id"]: e["task_success"] for e in run["evaluation"]["turn_evals"]}
    retrieved = {r["turn_id"]: {it["memory_id"] for it in r["retrieved_items"]} for r in run["retrieval"]}
    gold_turns: dict[str, int] = {}
    evidence_of: dict[str, set] = {}
    for c in run["conversation"]:
        if c.get("role") == "query":
            evidence_of[c["turn_id"]] = set(c.get("evidence_turn_ids", []))
            for e in c.get("evidence_turn_ids", []):
                gold_turns[e] = gold_turns.get(e, 0) + 1
    out: dict[str, dict[str, Any]] = {}
    for w in run["writes"]:
        ss = w.get("strategy_specific", {})
        sources = ss.get("source_turn_ids") or ([ss["source_turn_id"]] if ss.get("source_turn_id") else [])
        later = [t for t in order[pos.get(w["turn_id"], len(order)) + 1:] if w["memory_id"] in retrieved.get(t, ())]
        out[w["memory_id"]] = {
            "written_turn_id": w["turn_id"], "content": w["content"], "destination": w["destination"],
            "is_reflection": bool(ss.get("is_reflection")), "source_turn_ids": sources,
            "retrieved_later_turns": later, "retrieval_count_later": len(later),
            "used_in_correct_answer": any(success.get(t) for t in later),
            # stricter than "retrieved at a turn that was answered correctly": the memory must also be
            # gold evidence for that very question (top-k retrieval also returns irrelevant memories)
            "evidence_used_correctly": any(success.get(t) and set(sources) & evidence_of.get(t, set())
                                           for t in later),
            "is_gold_evidence": any(s in gold_turns for s in sources),
            "num_questions_depending": sum(gold_turns.get(s, 0) for s in sources)}
    return out


def assign_splits(group_ids: list[str], seed: int = 1337, fractions=(0.6, 0.2, 0.2)) -> dict[str, str]:
    """Split by group (conversation), never by window or turn: windows of one conversation share
    personas and facts, so splitting them would leak."""
    ids = sorted(set(group_ids))
    random.Random(seed).shuffle(ids)
    n_train = max(1, round(len(ids) * fractions[0]))
    n_val = max(1 if len(ids) >= 3 else 0, round(len(ids) * fractions[1]))
    return {g: ("train" if i < n_train else "val" if i < n_train + n_val else "test") for i, g in enumerate(ids)}


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fields: list[str] = []
    for r in rows:
        for k in r:
            if k not in fields:
                fields.append(k)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def hidden_dim(experiments_root: Path) -> Optional[int]:
    p = next((experiments_root / "raw").rglob("*.npy"), None)
    return int(np.load(p).shape[0]) if p else None
