"""Shared LLM-judge mechanics (0-5 scores) computed offline from saved run folders.

Ported from the Selene judge bundles (benchmarks_bundles/*/evaluator/locomo_judge.py); the
benchmark modules (locomo, adamem, mab, ama) build items and prompts, this module runs them.

Run folders are only read. The judge never sees strategy names, memory ids, session ids or
paths: excerpts get anonymous aliases E1..En and requests are identified by a content hash.

Changes from the bundle:
  * every prompt is split into a static ``system`` part (instructions and few-shot examples)
    and the ``user`` part (the case); ``system + "\\n\\n" + user`` is the bundle's prompt
    byte for byte (``split_prompt``);
  * backends (llm_judge.backends) are interchangeable on one cache: the key holds the judge
    model, the prompt hashes and the case, not the backend, so API, Claude CLI and subagent
    answers fill the same cache; each record keeps its backend, model and usage;
  * a deferred backend (subagent handoff) exports the uncached requests and raises
    ``PendingResults`` instead of answering;
  * the parse function is supplied per benchmark (AMA answers yes/no).
"""
from __future__ import annotations

import ast
import hashlib
import json
import re
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Optional, Protocol

import yaml

PACKAGE = Path(__file__).resolve().parent
PROMPT_DIR = PACKAGE / "prompts"
CONFIG_DIR = PACKAGE / "configs"
RETRY_SUFFIX = "\n\nReturn only the JSON object, with no other text."
CALLS = ("answer", "ctx")
CASE_MARKERS = ("\n\n\n## Case to grade\n\n", "\n\n\n## Case to rate\n\n")


def sha256_file(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def read_json(path: Path, default=None):
    if not Path(path).exists():
        return default
    with Path(path).open(encoding="utf-8") as f:
        return json.load(f)


def as_list(x) -> list:
    if isinstance(x, str):
        try:
            return list(ast.literal_eval(x))
        except (ValueError, SyntaxError):
            return []
    return list(x or [])


def as_dict(x) -> dict:
    if isinstance(x, str):
        try:
            x = ast.literal_eval(x)
        except (ValueError, SyntaxError):
            return {}
    return x if isinstance(x, dict) else {}


def approx_tokens(text: str) -> int:
    # Word-count estimate; no judge tokenizer is loaded for budgeting.
    return int(len(text.split()) * 1.3) + 1


# --------------------------------------------------------------------------- settings / prompts

@dataclass
class Settings:
    data: dict[str, Any]
    path: Path
    sha256: str

    @classmethod
    def load(cls, path: Path) -> "Settings":
        path = Path(path)
        return cls(yaml.safe_load(path.read_text(encoding="utf-8")), path, sha256_file(path))

    @property
    def limits(self) -> dict[str, Any]:
        return self.data["limits"]


def answer_class(score: Optional[int], settings: Settings) -> Optional[str]:
    if score is None:
        return None
    c = settings.data["answer"]
    return "correct" if score >= c["correct_min"] else "partial" if score >= c["partial_min"] else "incorrect"


def ctx_class(score: Optional[int], settings: Settings) -> Optional[str]:
    if score is None:
        return None
    c = settings.data["context"]
    return "answerable" if score >= c["answerable_min"] else "partial" if score >= c["partial_min"] else "not_answerable"


@dataclass
class PromptSet:
    answer_text: str
    context_text: str
    fewshot: dict[str, Any]
    hashes: dict[str, str]
    version: str

    @classmethod
    def load(cls, answer_file: str, context_file: Optional[str], fewshot_file: Optional[str],
             directory: Path = PROMPT_DIR) -> "PromptSet":
        d = Path(directory)
        fs = json.loads((d / fewshot_file).read_text(encoding="utf-8")) if fewshot_file else {}
        ctx = (d / context_file).read_text(encoding="utf-8") if context_file else ""
        hashes = {"answer": sha256_file(d / answer_file),
                  "ctx": sha256_file(d / context_file) if context_file else "",
                  "fewshot": sha256_file(d / fewshot_file) if fewshot_file else ""}
        return cls((d / answer_file).read_text(encoding="utf-8"), ctx, fs, hashes,
                   fs.get("version", Path(answer_file).stem))


def split_prompt(prompt: str) -> tuple[str, str]:
    """(system, user): instructions + examples, and the case. Joined with a blank line they
    are the original prompt. Prompts without a case marker go entirely into ``user``."""
    for marker in CASE_MARKERS:
        i = prompt.rfind(marker)
        if i != -1:
            return prompt[:i], prompt[i + 2:]
    return "", prompt


# --------------------------------------------------------------------------- run discovery

@dataclass
class RunDir:
    session: str
    strategy: str
    seed: str
    path: Path


def find_frozen(base: Path, kind: str) -> Optional[list[str]]:
    candidates = [base] if kind == "root" else [base.parent.parent] if kind == "raw" else []
    for c in candidates:
        data = read_json(c / "agent_run_sessions.json")
        if data:
            return list(data["session_ids"])
    return None


def discover_runs(root: Path, raw_name: str,
                  strategies: Optional[Iterable[str]] = None) -> tuple[list[RunDir], list[dict]]:
    """Accepts a run root, its raw/<raw_name> directory, or one session folder.
    Returns (EVALUATED runs, excluded)."""
    root = Path(root)
    wanted = set(strategies) if strategies else None
    if (root / "raw" / raw_name).is_dir():
        base, kind = root / "raw" / raw_name, "root"
    elif any(root.glob("*/*/seed*")):
        base, kind = root, "raw"
    elif any(root.glob("*/seed*")):
        base, kind = root.parent, "session"
    else:
        return [], []
    frozen = find_frozen(root, kind)
    sessions = [root] if kind == "session" else sorted(p for p in base.iterdir() if p.is_dir())
    runs, excluded = [], []
    for sdir in sessions:
        if frozen is not None and sdir.name not in frozen:
            continue
        for strat_dir in sorted(p for p in sdir.iterdir() if p.is_dir()):
            if wanted and strat_dir.name not in wanted:
                continue
            for seed_dir in sorted(strat_dir.glob("seed*")):
                status = (read_json(seed_dir / "status.json", {}) or {}).get("status")
                if status == "EVALUATED":
                    runs.append(RunDir(sdir.name, strat_dir.name, seed_dir.name.replace("seed", ""), seed_dir))
                else:
                    excluded.append({"session": sdir.name, "strategy": strat_dir.name, "status": status})
    if frozen is not None and wanted:
        have = {(r.session, r.strategy) for r in runs} | {(e["session"], e["strategy"]) for e in excluded}
        present = {s for _, s in have}   # a root may hold only some strategies (MEM1 ran separately)
        for sid in frozen:
            for s in wanted & present:
                if (sid, s) not in have:
                    excluded.append({"session": sid, "strategy": s, "status": "missing"})
    return runs, excluded


class RunData:
    """Lazy read-only access to the files of one run."""

    def __init__(self, run: RunDir):
        self.run = run
        self._retrieval: Optional[dict] = None

    def retrieval(self, turn_id: str) -> dict:
        if self._retrieval is None:
            self._retrieval = {r["turn_id"]: r for r in read_json(self.run.path / "retrieval.json", []) or []}
        return self._retrieval.get(turn_id, {})


_ADAPTERS: dict[str, Callable[[RunData, str], list[dict]]] = {}


def register_context_adapter(*names: str):
    def deco(fn):
        for n in names:
            _ADAPTERS[n] = fn
        return fn
    return deco


@register_context_adapter("rag", "episodic")
def _retrieved_items_adapter(data: RunData, turn_id: str) -> list[dict]:
    items = sorted(data.retrieval(turn_id).get("retrieved_items", []), key=lambda i: int(i.get("rank", 0)))
    return [{"id": i["memory_id"], "rank": int(i.get("rank", n + 1)), "text": i.get("content", "")}
            for n, i in enumerate(items)]


@register_context_adapter("mem1")
def _mem1_state_adapter(data: RunData, turn_id: str) -> list[dict]:
    rec = data.retrieval(turn_id)
    items = rec.get("retrieved_items") or []
    text = items[0].get("content", "") if items else (rec.get("strategy_specific") or {}).get("is_state_before", "")
    return [{"id": "is_state", "rank": 1, "text": text or ""}]


def get_context(strategy: str, data: RunData, turn_id: str) -> list[dict]:
    if strategy not in _ADAPTERS:
        raise KeyError(f"no context adapter registered for strategy {strategy!r}")
    return _ADAPTERS[strategy](data, turn_id)


def select_context(context: list[dict], budget: int, count: Callable[[str], int] = approx_tokens):
    """Drop the lowest-ranked items first, never cutting inside an item. Rank 1 is always kept."""
    ordered = sorted(context, key=lambda i: i["rank"])
    used, total = [], 0
    for i in ordered:
        t = count(i["text"])
        if used and total + t > budget:
            break
        used.append(i)
        total += t
    return used, len(used) < len(ordered)


# --------------------------------------------------------------------------- parsing

_SCORE_RX = re.compile(r'["\']?score["\']?\s*[:=]\s*["\']?(\d+(?:\.\d+)?(?:\s*/\s*5)?)')
_RESULT_RX = re.compile(r"\*\*Result:\*\*\s*(\d+(?:\.\d+)?(?:\s*/\s*5)?)")
_FR_RX = re.compile(r'"fully_resolved"\s*:\s*(true|false|null)')
_REASON_RX = re.compile(r'"reason"\s*:\s*"((?:[^"\\]|\\.)*)')
_IDS_RX = re.compile(r'"supporting_ids"\s*:\s*\[([^\]]*)\]')


def first_object(text: str) -> Optional[str]:
    start = text.find("{")
    if start == -1:
        return None
    depth, in_s, esc = 0, False, False
    for i in range(start, len(text)):
        ch = text[i]
        if in_s:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_s = False
        elif ch == '"':
            in_s = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[start:i + 1]
    return None


def coerce_score(v: Any) -> Optional[int]:
    """Integer 0-5 from 4, "4", "4/5", 4.0; anything else (3.5, 6, bool) is None."""
    if isinstance(v, bool) or v is None:
        return None
    if isinstance(v, str):
        m = re.fullmatch(r"\s*(\d+(?:\.\d+)?)\s*(?:/\s*5)?\s*", v)
        if not m:
            return None
        v = float(m.group(1))
    if isinstance(v, (int, float)):
        if float(v) != int(v):
            return None
        v = int(v)
        return v if 0 <= v <= 5 else None
    return None


def _norm_alias(s: Any) -> str:
    return str(s).strip().strip("[]").strip()


def parse_judge_output(raw: str, call: str) -> dict[str, Any]:
    """Returns {"parse_status": ok|regex|failed, "score", ...}. Failed parses carry score None (missing)."""
    out: dict[str, Any] = {"parse_status": "failed", "score": None}
    obj = None
    blob = first_object(raw or "")
    if blob:
        try:
            obj = json.loads(blob)
        except json.JSONDecodeError:
            obj = None
    if isinstance(obj, dict) and "score" in obj:
        score = coerce_score(obj["score"])
        if score is None:
            return out
        out.update(parse_status="ok", score=score, reason=str(obj.get("reason", "")))
        if call == "answer":
            fr = obj.get("fully_resolved")
            out["fully_resolved"] = fr if isinstance(fr, bool) else None
        else:
            ids = obj.get("supporting_ids")
            out["supporting_ids"] = [_norm_alias(x) for x in ids] if isinstance(ids, list) else []
            out["quote"] = str(obj.get("quote", ""))
        return out
    m = _SCORE_RX.search(raw or "") or _RESULT_RX.search(raw or "")
    if not m:
        return out
    score = coerce_score(m.group(1))
    if score is None:
        return out
    rm = _REASON_RX.search(raw)
    out.update(parse_status="regex", score=score, reason=rm.group(1) if rm else "")
    if call == "answer":
        fm = _FR_RX.search(raw)
        out["fully_resolved"] = {"true": True, "false": False}.get(fm.group(1)) if fm else None
    else:
        im = _IDS_RX.search(raw)
        out["supporting_ids"] = re.findall(r"E\d+", im.group(1)) if im else []
    return out


def extract_bool_field(raw: str, name: str) -> Optional[bool]:
    """A boolean field from the judge's JSON (or by regex); the shared parser only reads LoCoMo fields."""
    blob = first_object(raw or "")
    if blob:
        try:
            v = json.loads(blob).get(name)
            if isinstance(v, bool):
                return v
            if isinstance(v, str) and v.strip().lower() in {"true", "false"}:
                return v.strip().lower() == "true"
        except (json.JSONDecodeError, AttributeError):
            pass
    m = re.search(rf'"{re.escape(name)}"\s*:\s*(true|false)', raw or "")
    return {"true": True, "false": False}[m.group(1)] if m else None


# --------------------------------------------------------------------------- judge protocol

@dataclass
class JudgeRequest:
    call: str
    prompt: str
    payload: dict[str, Any]
    max_new_tokens: int = 4096
    system: str = field(init=False)
    user: str = field(init=False)

    def __post_init__(self) -> None:
        self.system, self.user = split_prompt(self.prompt)


class Judge(Protocol):
    model_id: str        # canonical judge model, part of the cache key
    revision: str
    quantization: str
    backend: str         # api | claude_cli | subagent | mock

    def generate(self, requests: list[JudgeRequest]) -> list[Any]:
        """One reply per request: a str, or a dict {"text", "model", "usage"}."""


class PendingResults(Exception):
    """A deferred backend exported requests that still need answers (see backends.HandoffJudge)."""

    def __init__(self, pending: int, batches: list[str], directory: Path):
        super().__init__(f"{pending} judge requests pending in {len(batches)} batches under {directory}")
        self.pending, self.batches, self.directory = pending, batches, directory


# --------------------------------------------------------------------------- cache

class Cache:
    """Append-only JSONL keyed by request hash; failed parses are never stored."""

    def __init__(self, path: Optional[Path] = None):
        self.path = Path(path) if path else None
        self.data: dict[str, dict] = {}
        if self.path and self.path.exists():
            for line in self.path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    rec = json.loads(line)
                    self.data[rec["key"]] = rec

    def get(self, key: str) -> Optional[dict]:
        return self.data.get(key)

    def put_many(self, records: list[dict]) -> None:
        records = [r for r in records if r["key"] not in self.data]
        for r in records:
            self.data[r["key"]] = r
        if self.path and records:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as f:
                f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in records)
                f.flush()


def cache_key(judge: Judge, prompts: PromptSet, call: str, fields: dict[str, Any]) -> str:
    blob = json.dumps({"model": judge.model_id, "revision": judge.revision, "prompt": prompts.hashes[call],
                       "fewshot": prompts.hashes["fewshot"], "call": call, "input": fields},
                      sort_keys=True, ensure_ascii=False)
    return sha256_text(blob)


def shard_of(item_id: str, n: int) -> int:
    return int(hashlib.sha256(item_id.encode("utf-8")).hexdigest()[:8], 16) % n


def sample_items(items: list[dict], n: Optional[int], seed: str = "llm_judge") -> list[dict]:
    """A deterministic, roughly uniform subset of n items (ordered by a hash of item_id)."""
    if not n or n >= len(items):
        return items
    return sorted(items, key=lambda x: sha256_text(seed + x["item_id"]))[:n]


# --------------------------------------------------------------------------- judging

def _as_reply(r: Any) -> dict[str, Any]:
    return r if isinstance(r, dict) else {"text": "" if r is None else str(r)}


def run_requests(judge: Judge, reqs: list[tuple[str, JudgeRequest]], cache: Cache, batch_size: int,
                 progress: Optional[Callable[[int, int], None]] = None,
                 parse: Callable[[str, str], dict] = parse_judge_output,
                 retry_suffix: str = RETRY_SUFFIX) -> dict[str, dict]:
    """Executes uncached requests (sorted by prompt length), one retry on parse failure.
    Returns key -> {"parsed","raw","latency_s","cache_hit"} for every key.
    A deferred judge (``judge.deferred``) exports the uncached requests and raises PendingResults."""
    results: dict[str, dict] = {}
    todo, seen = [], set()
    for key, req in reqs:
        hit = cache.get(key)
        if hit:
            results[key] = {"parsed": parse(hit["raw"], req.call), "raw": hit["raw"],
                            "latency_s": hit.get("latency_s", 0.0), "cache_hit": True,
                            "backend": hit.get("backend")}
        elif key not in seen:
            seen.add(key)
            todo.append((key, req))
    todo.sort(key=lambda kr: len(kr[1].prompt))
    if todo and getattr(judge, "deferred", False):
        batches = judge.export(todo)
        raise PendingResults(len(todo), batches, judge.directory)
    done = 0
    for b in range(0, len(todo), batch_size):
        batch = todo[b:b + batch_size]
        t0 = time.perf_counter()
        replies = [_as_reply(r) for r in judge.generate([r for _, r in batch])]
        parsed = [parse(rep["text"], r.call) for rep, (_, r) in zip(replies, batch)]
        failed = [n for n, p in enumerate(parsed) if p["parse_status"] == "failed"]
        if failed:
            retry = [JudgeRequest(batch[n][1].call, batch[n][1].prompt + retry_suffix, batch[n][1].payload,
                                  batch[n][1].max_new_tokens) for n in failed]
            for n, rep in zip(failed, judge.generate(retry)):
                rep = _as_reply(rep)
                replies[n], parsed[n] = rep, parse(rep["text"], batch[n][1].call)
        dt = (time.perf_counter() - t0) / len(batch)
        records = []
        for (key, req), rep, p in zip(batch, replies, parsed):
            results[key] = {"parsed": p, "raw": rep["text"], "latency_s": dt, "cache_hit": False,
                            "backend": judge.backend}
            if p["parse_status"] != "failed":
                records.append({"key": key, "call": req.call, "raw": rep["text"], "latency_s": dt,
                                "backend": judge.backend, "model": rep.get("model") or judge.model_id,
                                "usage": rep.get("usage"), "at": time.strftime("%Y-%m-%dT%H:%M:%S")})
        cache.put_many(records)
        done += len(batch)
        if progress:
            progress(done, len(todo))
    return results


# --------------------------------------------------------------------------- outputs

def assert_outside(out_dir: Path, roots: Iterable[Path]) -> None:
    o = Path(out_dir).resolve()
    for r in roots:
        r = Path(r).resolve()
        if o == r or r in o.parents:
            raise ValueError(f"output directory {o} must be outside the run root {r}")


def histogram(values: Iterable[Optional[int]], top: int = 5) -> dict[str, int]:
    c = Counter(v for v in values if v is not None)
    return {str(k): c.get(k, 0) for k in range(top + 1)}


def build_run_info(results: list[dict], judge: Judge, prompts: PromptSet, settings: Settings,
                   command: str = "", extra: Optional[dict] = None, top: int = 5) -> dict[str, Any]:
    skipped = Counter(r["skip_reason"] for r in results if r["skip_reason"])
    failed = sum(1 for r in results for s in r["parse_status"].values() if s == "failed")
    cached = sum(1 for r in results for v in r["cache_hit"].values() if v)
    backends = Counter(b for r in results for b in (r.get("judge_backend") or {}).values() if b)
    return {"judge_model": judge.model_id, "model_revision": judge.revision, "quantization": judge.quantization,
            "backend": judge.backend, "answers_by_backend": dict(backends),
            "prompt_version": prompts.version, "prompt_hashes": prompts.hashes,
            "cutoffs_version": settings.data["version"], "cutoffs_sha256": settings.sha256,
            "command": command, "counts": {"items": len(results), "skipped_by_reason": dict(skipped),
                                           "cached_calls": cached, "parse_failed_calls": failed},
            "answer_score_histogram": histogram((r["answer_score"] for r in results), top),
            "ctx_score_histogram": histogram(r.get("ctx_score") for r in results), **(extra or {})}


def write_outputs(out_dir: Path, results: list[dict], run_info: dict[str, Any]) -> None:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "items.jsonl").open("w", encoding="utf-8") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in results)
    (out_dir / "run_info.json").write_text(json.dumps(run_info, indent=2, ensure_ascii=False), encoding="utf-8")
