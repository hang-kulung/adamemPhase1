"""Write gate features w01..w16 (port of write_mlp/features.py, inference path).

Each turn is scored from its own text, its role and the earlier turns only.
"""
from __future__ import annotations

import math
import re

from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

FEATURES = ["w01_len", "w02_tool", "w03_assistant", "w04_question", "w05_time", "w06_number",
            "w07_update", "w08_preference", "w09_personal", "w10_plan", "w11_doc_tool",
            "w12_names", "w13_position", "w14_max_sim", "w15_recent_sim", "w16_new_words"]
FLAGS = FEATURES[1:11]

_WORD = re.compile(r"(?<!\w)[^\W\d_][\w'-]*")
_ALPHA = re.compile(r"(?<!\w)[a-z]+(?:'[a-z]+)*(?!\w)")
_I_FORMS = {"I", "I'm", "I'll", "I've", "I'd"}


def normalise(text: str) -> str:
    return text.replace("\u2019", "'").replace("\u2018", "'")


def split_prefix(prefix_patterns: dict, bench: str, stored: str):
    """(role, text, matched). role is None for LoCoMo, whose prefix holds a speaker name."""
    m = re.match(prefix_patterns[bench], stored)
    if not m:
        return None, stored, False
    role = m.group(0).split("|")[1].strip(" ]\n\t").split()[0] if bench == "adamem" else None
    return role, stored[m.end():], True


def _phrases(phrases):
    alts = sorted((re.escape(p).replace(r"\ ", r"\s+") for p in phrases), key=len, reverse=True)
    return re.compile(r"(?<!\w)(?:" + "|".join(alts) + r")(?!\w)", re.I)


class WriteKeywords:
    def __init__(self, cfg: dict):
        self.res = {f: [_phrases(words)] for f, words in cfg["keywords"].items()}
        self.res["w05_time"] += [re.compile(p, re.I) for p in cfg["time_regex"]]
        self.res["w06_number"] += [re.compile(r"\d|[$€£¥₹]")]
        self.caption = re.compile(cfg["flag_caption_pattern"], re.I)
        self.ignored = {f: _phrases(p) for f, p in cfg["ignored_phrases"].items()}

    def flags(self, text: str) -> dict:
        text = self.caption.sub(" ", normalise(text))
        out = {}
        for f, res in self.res.items():
            seen = self.ignored[f].sub(" ", text) if f in self.ignored else text
            out[f] = int(any(r.search(seen) for r in res))
        return out


def count_names(text: str) -> int:
    """Capitalised words that do not start a sentence or line, excluding "I" forms."""
    text = normalise(text)
    n = 0
    for m in _WORD.finditer(text):
        word = m.group(0)
        if not word[0].isupper() or word.rstrip("'-") in _I_FORMS:
            continue
        before = text[:m.start()].rstrip(" \t\"'([{*_#>-\u201c")
        if before and before[-1] not in ".!?\u2026\n":
            n += 1
    return n


def content_words(text: str) -> set:
    out = set()
    for token in _ALPHA.findall(normalise(text).lower()):
        if token.endswith("n't"):
            continue
        word = token.split("'")[0]
        if len(word) >= 3 and word not in ENGLISH_STOP_WORDS:
            out.add(word)
    return out


class WriteFeatures:
    def __init__(self, cfg: dict, embedder):
        self.kw = WriteKeywords(cfg)
        self.recent = cfg["embedding"]["recent_turns"]
        self.emb = embedder

    def compute(self, role, text: str, history: list[str]) -> dict:
        """history: texts of the earlier turns of the session, oldest first, without the
        excluded question turns."""
        words = [w for w in text.split() if any(c.isalnum() for c in w)]
        f = {"w01_len": math.log1p(len(words)),
             "w02_tool": int(role == "tool"),
             "w03_assistant": int(role == "assistant"),
             "w04_question": int("?" in text),
             **self.kw.flags(text),
             "w12_names": math.log1p(count_names(text)),
             "w13_position": math.log1p(len(history)),
             "w14_max_sim": 0.0,
             "w15_recent_sim": 0.0}
        if history:
            sims = self.emb.embed(history) @ self.emb.embed([text])[0]
            f["w14_max_sim"] = float(sims.max())
            f["w15_recent_sim"] = float(sims[-self.recent:].mean())
        new = content_words(text)
        seen = set().union(*map(content_words, history))
        f["w16_new_words"] = len(new - seen) / len(new) if new else 0.0
        return {name: f[name] for name in FEATURES}
