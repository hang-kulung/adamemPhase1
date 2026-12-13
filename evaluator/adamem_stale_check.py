"""Deterministic stale-memory check for AdaMem answers (no model) plus id-level retrieval diagnostics.

The check compares an answer with the facts that distinguish the current memory from the obsolete one it replaced.
It is a cross-check next to the judge, not a replacement: ambiguous or partial overlap is reported as "neither".
"""
from __future__ import annotations

import re
import unicodedata
from typing import Any, Iterable, Optional

_TOKEN_RX = re.compile(r"[a-z0-9]+(?:[.,][0-9]+)*%?")
_PAREN_RX = re.compile(r"\([^)]*\)")
_STOP = frozenset("""a an the of in on at to for and or is are was were be by with as it its that this these those
now currently still re check rechecked updated corrected revised after before from not no than only per""".split())
# A cue within the two tokens before a value says the value is being denied, replaced or quoted as old.
_RETRACT = frozenset("""not no never isn wasn aren non was were previously formerly originally earlier before old former
outdated replaced instead rather than longer from""".split())
_COVERAGE = 0.5
_WINDOW = 2
_GOLD_SPLIT = re.compile(r"\s+[—–-]+\s+|[;:]\s|\.\s")


def _tokens(text: str) -> list[str]:
    return _TOKEN_RX.findall(unicodedata.normalize("NFKC", text or "").lower())


def _value(content: str) -> str:
    head = _PAREN_RX.sub(" ", content or "")
    return head.split(" = ", 1)[1] if " = " in head else head


def _status(node: dict) -> Optional[str]:
    return node.get("status_at_evaluation", node.get("status"))


def _distinct(own: str, others: Iterable[str]) -> list[str]:
    other_tokens = {t for o in others for t in _tokens(o)}
    out = [t for t in dict.fromkeys(_tokens(own)) if t not in _STOP and t not in other_tokens]
    numeric = [t for t in out if any(c.isdigit() for c in t)]
    return numeric or out


def _asserted(answer_tokens: list[str]) -> set[str]:
    return {t for i, t in enumerate(answer_tokens)
            if not any(p in _RETRACT for p in answer_tokens[max(0, i - _WINDOW):i])}


def _covered(distinct: list[str], asserted: set[str]) -> bool:
    return bool(distinct) and sum(t in asserted for t in distinct) / len(distinct) >= _COVERAGE


def relevant_nodes(memory_nodes: list[dict], required_ids: Iterable[str],
                   distractor_ids: Iterable[str]) -> tuple[list[dict], list[dict]]:
    """Returns (obsolete nodes, current nodes) that matter for this task, from status at evaluation."""
    nodes = {n["memory_id"]: n for n in memory_nodes}
    req, dist = list(required_ids), list(distractor_ids)
    obsolete = {i for i in req + dist if i in nodes and _status(nodes[i]) == "obsolete"}
    for i in req:
        tgt = nodes.get(nodes[i].get("updates_memory_id")) if i in nodes else None
        if tgt and _status(tgt) == "obsolete":
            obsolete.add(tgt["memory_id"])
    current = {i for i in req if i in nodes and _status(nodes[i]) == "active"}
    current |= {n["memory_id"] for n in memory_nodes
                if n.get("updates_memory_id") in obsolete and _status(n) == "active"}
    order = [n["memory_id"] for n in memory_nodes]
    return ([nodes[i] for i in order if i in obsolete], [nodes[i] for i in order if i in current])


def _gold_head(gold: str) -> str:
    """The answer-bearing first clause of the gold (before a dash, colon, semicolon or sentence end)."""
    return _GOLD_SPLIT.split((gold or "").strip(), 1)[0]


def check_stale(answer: str, memory_nodes: list[dict], required_ids: Iterable[str],
                distractor_ids: Iterable[str] = (), gold: str = "") -> dict[str, Any]:
    obsolete, current = relevant_nodes(memory_nodes, required_ids, distractor_ids)
    base = {"status": "not_applicable", "matches_current": False, "matches_obsolete": False,
            "matched_current_ids": [], "matched_obsolete_ids": [],
            "obsolete_ids": [n["memory_id"] for n in obsolete], "current_ids": [n["memory_id"] for n in current]}
    if not obsolete:
        return {**base, "reason": "no_obsolete_memory"}
    cur_texts = [(n["memory_id"], _value(n["content"])) for n in current]
    node_current = [t for _, t in cur_texts]
    head = _gold_head(gold)
    if head:
        cur_texts.append(("gold", head))
    if not cur_texts:
        return {**base, "reason": "no_current_memory"}
    old_texts = [(n["memory_id"], _value(n["content"])) for n in obsolete]
    asserted = _asserted(_tokens(answer))
    cur_ids = [i for i, t in cur_texts if _covered(_distinct(t, [o for _, o in old_texts]), asserted)]
    # The gold may mention the old value ("JAL, switched from ANA"), so it only counts against old values when no node does.
    old_others = node_current or [c for _, c in cur_texts]
    old_ids = [i for i, t in old_texts if _covered(_distinct(t, old_others), asserted)]
    cur, old = bool(cur_ids), bool(old_ids)
    status = "both" if cur and old else "current" if cur else "obsolete" if old else "neither"
    return {**base, "status": status, "matches_current": cur, "matches_obsolete": old,
            "matched_current_ids": cur_ids, "matched_obsolete_ids": old_ids, "reason": None}


# --------------------------------------------------------------------------- retrieval diagnostics

def memory_turn_map(conversation: list[dict], memory_nodes: Optional[list[dict]] = None,
                    source_session_id: str = "") -> dict[str, str]:
    """memory id -> turn id that introduced it, from ingest turns' source_memory_ids (nodes as fallback)."""
    out: dict[str, str] = {}
    for t in conversation:
        for m in (t.get("turn_metadata") or {}).get("source_memory_ids") or []:
            out.setdefault(m, t["turn_id"])
    for n in memory_nodes or []:
        if n["memory_id"] not in out and n.get("introduced_turn") is not None:
            out[n["memory_id"]] = f"{source_session_id}_T{int(n['introduced_turn']):04d}"
    return out


def retrieval_diagnostics(source_session_id: str, memory_nodes: list[dict], required_ids: Iterable[str],
                          distractor_ids: Iterable[str], retrieved_items: list[dict],
                          memory_turns: dict[str, str]) -> dict[str, Any]:
    req, dist = list(required_ids), list(distractor_ids)
    direct, via_reflection = set(), set()
    for i in retrieved_items:
        (via_reflection if i.get("is_reflection") else direct).update(i.get("source_turn_ids") or [])
    known = bool(direct or via_reflection)
    nodes = {n["memory_id"]: n for n in memory_nodes}
    obsolete, _ = relevant_nodes(memory_nodes, req, dist)

    def turn_of(mid):
        return memory_turns.get(mid)

    def status_of(turn):
        return "direct" if turn in direct else "reflection" if turn in via_reflection else "missing"

    req_status = {m: status_of(turn_of(m)) for m in req}
    obs_rows = []
    for n in obsolete:
        upd = next((turn_of(c["memory_id"]) for c in memory_nodes if c.get("updates_memory_id") == n["memory_id"]), None)
        if upd is None and nodes[n["memory_id"]].get("updated_turn") is not None:
            upd = f"{source_session_id}_T{int(n['updated_turn']):04d}"
        obs_rows.append({"memory_id": n["memory_id"], "retrieved": status_of(turn_of(n["memory_id"])),
                         "update_turn": upd, "update_retrieved": status_of(upd) if upd else "unknown"})
    retrieved_obs = [r for r in obs_rows if r["retrieved"] != "missing"]
    if not known:
        stale = "unknown"
    elif not retrieved_obs:
        stale = "none"
    elif all(r["update_retrieved"] in ("direct", "reflection") for r in retrieved_obs):
        stale = "obsolete_with_update"
    else:
        stale = "obsolete_without_update"
    found = [m for m, s in req_status.items() if s != "missing"]
    return {
        "coverage_known": known,
        "required_total": len(req),
        "required_status": req_status,
        "required_recall": (len(found) / len(req)) if req and known else None,
        "required_via_reflection_only": [m for m, s in req_status.items() if s == "reflection"],
        "distractor_retrieved": [m for m in dist if status_of(turn_of(m)) != "missing"] if known else [],
        "obsolete": obs_rows,
        "obsolete_retrieved": [r["memory_id"] for r in retrieved_obs],
        "stale_in_context": stale,
    }
