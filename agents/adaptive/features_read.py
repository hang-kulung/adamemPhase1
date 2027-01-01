"""Read gate features f01..f20 (port of read_mlp/features.py, inference path).

Every input is the memory the agent holds before the query turn. For AdaMem the evaluation
turn and its stored episodic items are removed (no backfill), as in training.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass

import numpy as np

FEATURES = ["f01_q_len", "f02_time", "f03_count", "f04_update", "f05_doc_tool",
            "f06_multistep", "f07_hist_len", "f08_rag_top1", "f09_rag_mean",
            "f10_rag_gap", "f11_rag_age", "f12_rag_spread", "f13_epi_sim",
            "f14_overlap", "f15_refl_share", "f16_state_len", "f17_state_line",
            "f18_state_cov", "f19_rag_cov", "f20_recent_sim"]

# feature -> key under cfg["keywords"]
KEYWORD_KEYS = {"f02_time": "f02_time", "f03_count": "f03_count_compare",
                "f04_update": "f04_update", "f05_doc_tool": "f05_document_tool",
                "f06_multistep": "f06_multistep"}

_TURN_HEADER = re.compile(r"^\[turn \d+ \|[^\]]*\]\s*")
_BRACKET_HEADER = re.compile(r"^\[[^\]]*\]\s*")
_BRACKET_ANY = re.compile(r"\[[^\]]*\]\s*")


def _phrase_re(phrases):
    alts = sorted((re.escape(p).replace(r"\ ", r"\s+") for p in phrases), key=len, reverse=True)
    return re.compile(r"(?<![\w])(?:" + "|".join(alts) + r")(?![\w])", re.I)


def strip_header(text: str) -> str:
    return _TURN_HEADER.sub("", text)


def coverage_text(text: str, bench: str, is_state: bool = False) -> str:
    """Text used for f18/f19 only. LoCoMo drops bracketed date/speaker headers; AdaMem drops the
    "[turn N | role]" header of RAG text."""
    if bench == "locomo":
        return _BRACKET_ANY.sub("", text) if is_state else _BRACKET_HEADER.sub("", text)
    return text if is_state else strip_header(text)


def split_segments(state: str) -> list[str]:
    segs = []
    for line in state.split("\n"):
        for s in re.split(r"(?<=[.!?])\s+", line.strip()):
            if s.strip():
                segs.append(s.strip())
    return segs


class ReadKeywords:
    def __init__(self, cfg: dict):
        kw = cfg["keywords"]
        self.res = {f: _phrase_re(kw[k]) for f, k in KEYWORD_KEYS.items()}
        self.time_regex = [re.compile(p, re.I) for p in cfg["time_regex"]]

    def flags(self, query: str) -> dict:
        out = {f: int(bool(r.search(query))) for f, r in self.res.items()}
        if not out["f02_time"] and any(r.search(query) for r in self.time_regex):
            out["f02_time"] = 1
        return out


class ContentStems:
    def __init__(self, question_words: list[str]):
        from nltk.corpus import stopwords
        from nltk.stem import PorterStemmer

        self.stop = set(stopwords.words("english")) | set(question_words)
        self.stem = PorterStemmer().stem
        self._cache: dict[str, str] = {}

    def stems(self, text: str) -> set:
        text = re.sub(r"['’]s\b", "", text.lower())
        out = set()
        for w in re.findall(r"[a-z0-9]+", text):
            if w in self.stop:
                continue
            if w not in self._cache:
                self._cache[w] = self.stem(w)
            out.add(self._cache[w])
        return out


@dataclass(frozen=True)
class EpisodicItem:
    memory_id: str
    content: str
    source_turn_ids: tuple
    is_reflection: bool


@dataclass(frozen=True)
class ReadInput:
    bench: str                          # "adamem" or "locomo"
    query: str
    history_ids: tuple                  # turn ids of the history, oldest first
    history_obs: tuple                  # raw observations of the history (header kept)
    rag_writes: tuple                   # (source_turn_id, stored content) for every RAG write
    episodic_items: tuple               # EpisodicItem, stored retrieval for this query
    mem1_state: str                     # MEM1 state after the last history turn ("" if none)
    eval_turn_id: str | None = None     # AdaMem evaluation turn; its items are removed


def rag_topk(embedder, query_vec: np.ndarray, writes, k: int):
    """Top-k (source_turn_id, cosine, content) over the given (source, content) writes."""
    if not writes:
        return []
    sims = embedder.embed([c for _, c in writes]) @ query_vec
    order = np.argsort(-sims, kind="stable")[:k]
    return [(writes[i][0], float(sims[i]), writes[i][1]) for i in order]


class ReadFeatures:
    def __init__(self, cfg: dict, embedder):
        self.k = cfg["embedding"]["topk"]
        self.recent = cfg["embedding"]["recent_turns"]
        self.kw = ReadKeywords(cfg)
        self.cw = ContentStems(cfg["question_words"])
        self.emb = embedder

    def compute(self, x: ReadInput) -> tuple[dict, dict]:
        emb = self.emb
        hist_ids = list(x.history_ids)
        pos = {tid: i + 1 for i, tid in enumerate(hist_ids)}
        q = len(hist_ids) + 1
        qv = emb.embed([x.query])[0]
        f: dict[str, float] = {}

        f["f01_q_len"] = math.log1p(emb.n_tokens(x.query))
        f.update(self.kw.flags(x.query))
        f["f07_hist_len"] = math.log1p(emb.n_tokens("\n".join(x.history_obs)))
        qstems = self.cw.stems(x.query)

        def coverage(text: str) -> float:
            return len(qstems & self.cw.stems(text)) / len(qstems) if qstems else 0.0

        # RAG: recomputed over the history only
        hist = set(hist_ids)
        top = rag_topk(emb, qv, [(s, c) for s, c in x.rag_writes if s in hist], self.k)
        sims = [s for _, s, _ in top]
        ptop = [pos[t] for t, _, _ in top]
        if top:
            f["f08_rag_top1"] = sims[0]
            f["f09_rag_mean"] = float(np.mean(sims))
            f["f10_rag_gap"] = sims[0] - sims[-1]
            f["f11_rag_age"] = (q - ptop[0]) / q
            f["f12_rag_spread"] = (max(ptop) - min(ptop)) / q
            f["f19_rag_cov"] = coverage(" ".join(coverage_text(c, x.bench) for _, _, c in top))
        else:
            for n in ("f08_rag_top1", "f09_rag_mean", "f10_rag_gap", "f11_rag_age",
                      "f12_rag_spread", "f19_rag_cov"):
                f[n] = 0.0

        # Episodic: stored items minus any that touch the evaluation turn (no backfill)
        kept = [it for it in x.episodic_items
                if x.eval_turn_id is None or x.eval_turn_id not in it.source_turn_ids]
        if kept:
            f["f13_epi_sim"] = float((emb.embed([it.content for it in kept]) @ qv).mean())
            epi_src = {t for it in kept for t in it.source_turn_ids}
            f["f14_overlap"] = (sum(t in epi_src for t, _, _ in top) / len(top)) if top else 0.0
            f["f15_refl_share"] = sum(bool(it.is_reflection) for it in kept) / len(kept)
        else:
            f["f13_epi_sim"] = f["f14_overlap"] = f["f15_refl_share"] = 0.0

        # MEM1: state after the last history turn
        state = x.mem1_state or ""
        f["f16_state_len"] = math.log1p(emb.n_tokens(state)) if state.strip() else 0.0
        if state.strip():
            segs = split_segments(state)
            f["f17_state_line"] = float((emb.embed(segs) @ qv).max()) if segs else 0.0
            f["f18_state_cov"] = coverage(coverage_text(state, x.bench, is_state=True))
        else:
            f["f17_state_line"] = f["f18_state_cov"] = 0.0

        # Recent history
        recent = list(x.history_obs[-self.recent:])
        if recent:
            m = emb.embed(recent).mean(0)
            n = np.linalg.norm(m)
            f["f20_recent_sim"] = float(m / n @ qv) if n > 0 else 0.0
        else:
            f["f20_recent_sim"] = 0.0

        feats = {n: f[n] for n in FEATURES}
        diag = {"history_len": len(hist_ids), "rag_top": [(t, round(s, 4)) for t, s, _ in top],
                "epi_kept_n": len(kept),
                "empty": {"rag": not top, "episodic": not kept, "mem1_state": not state.strip()}}
        return feats, diag
