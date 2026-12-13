"""LoCoMo LLM-judge pipeline (0-5 scores) computed offline from saved run folders.

Run folders are only read. Two calls per item: answer correctness and context support.
The judge never sees strategy names, memory ids or file paths (excerpts get anonymous aliases E1..En).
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

from evaluator.locomo_metrics import CATEGORY_NAMES, extract_answer, is_abstention, normalize_answer

ROOT = Path(__file__).resolve().parent.parent
PROMPT_DIR = Path(__file__).resolve().parent / "judge_prompts"
DEFAULT_CUTOFFS = ROOT / "configs" / "locomo_judge_cutoffs_v1.yaml"
RETRY_SUFFIX = "\n\nReturn only the JSON object, with no other text."
CALLS = ("answer", "ctx")
PROMPT_FILES = {"v1": ("locomo_answer_v1.md", "locomo_context_v1.md", "locomo_fewshot_v1.json"),
                "v2": ("locomo_answer_v2.md", "locomo_context_v2.md", "locomo_fewshot_v2.json"),
                "v3": ("locomo_answer_v2.md", "locomo_context_v3.md", "locomo_fewshot_v3.json")}


def sha256_file(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _read_json(path: Path, default=None):
    if not path.exists():
        return default
    with path.open(encoding="utf-8") as f:
        return json.load(f)


def _as_list(x) -> list:
    if isinstance(x, str):
        try:
            return list(ast.literal_eval(x))
        except (ValueError, SyntaxError):
            return []
    return list(x or [])


def _as_dict(x) -> dict:
    if isinstance(x, str):
        try:
            x = ast.literal_eval(x)
        except (ValueError, SyntaxError):
            return {}
    return x if isinstance(x, dict) else {}


def approx_tokens(text: str) -> int:
    # Word-count estimate; the judge tokenizer is not loaded for budgeting.
    return int(len(text.split()) * 1.3) + 1


# --------------------------------------------------------------------------- settings / prompts

@dataclass
class Settings:
    data: dict[str, Any]
    path: Path
    sha256: str

    @classmethod
    def load(cls, path: Path = DEFAULT_CUTOFFS) -> "Settings":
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
    def for_version(cls, version: str, directory: Path = PROMPT_DIR) -> "PromptSet":
        a, c, f = PROMPT_FILES[version]
        return cls.load(directory, a, c, f)

    @classmethod
    def load(cls, directory: Path = PROMPT_DIR, answer_file="locomo_answer_v1.md",
             context_file="locomo_context_v1.md", fewshot_file="locomo_fewshot_v1.json") -> "PromptSet":
        d = Path(directory)
        fs = json.loads((d / fewshot_file).read_text(encoding="utf-8"))
        return cls((d / answer_file).read_text(encoding="utf-8"), (d / context_file).read_text(encoding="utf-8"),
                   fs, {"answer": sha256_file(d / answer_file), "ctx": sha256_file(d / context_file),
                        "fewshot": sha256_file(d / fewshot_file)}, fs.get("version", "unversioned"))


# --------------------------------------------------------------------------- run discovery / items

@dataclass
class RunDir:
    session: str
    strategy: str
    seed: str
    path: Path


def _find_frozen(base: Path, kind: str) -> Optional[list[str]]:
    candidates = [base] if kind == "root" else [base.parent.parent] if kind == "raw" else []
    for c in candidates:
        data = _read_json(c / "agent_run_sessions.json")
        if data:
            return list(data["session_ids"])
    return None


def discover_runs(root: Path, strategies: Optional[Iterable[str]] = None) -> tuple[list[RunDir], list[dict]]:
    """Accepts a run root, a raw/locomo directory, or one session folder. Returns (complete runs, excluded)."""
    root = Path(root)
    wanted = set(strategies) if strategies else None
    if (root / "raw" / "locomo").is_dir():
        base, kind = root / "raw" / "locomo", "root"
    elif any(root.glob("*/*/seed*")):
        base, kind = root, "raw"
    elif any(root.glob("*/seed*")):
        base, kind = root.parent, "session"
    else:
        return [], []
    frozen = _find_frozen(root, kind)
    sessions = [root] if kind == "session" else sorted(p for p in base.iterdir() if p.is_dir())
    runs, excluded = [], []
    for sdir in sessions:
        if frozen is not None and sdir.name not in frozen:
            continue
        for strat_dir in sorted(p for p in sdir.iterdir() if p.is_dir()):
            if wanted and strat_dir.name not in wanted:
                continue
            for seed_dir in sorted(strat_dir.glob("seed*")):
                status = (_read_json(seed_dir / "status.json", {}) or {}).get("status")
                if status == "EVALUATED":
                    runs.append(RunDir(sdir.name, strat_dir.name, seed_dir.name.replace("seed", ""), seed_dir))
                else:
                    excluded.append({"session": sdir.name, "strategy": strat_dir.name, "status": status})
    if frozen is not None and wanted:
        have = {(r.session, r.strategy) for r in runs} | {(e["session"], e["strategy"]) for e in excluded}
        for sid in frozen:
            for s in wanted:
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
            self._retrieval = {r["turn_id"]: r for r in _read_json(self.run.path / "retrieval.json", []) or []}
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


def _session_date(cfg: dict) -> str:
    meta = cfg.get("session_metadata") or {}
    dates = meta.get("session_dates") or {}
    for s in meta.get("window_sessions") or []:
        if str(s) in dates:
            return dates[str(s)]
    return next(iter(dates.values()), "")


def _extracted(ev_details: dict, conv_turn: dict) -> str:
    ans = (ev_details or {}).get("extracted_answer")
    if ans is None:
        ans = (conv_turn.get("strategy_specific") or {}).get("parsed_output")
    if ans is None:
        ans = extract_answer(conv_turn.get("response") or "")
    return str(ans).strip()


def collect_items(roots, strategies: Optional[Iterable[str]] = None) -> list[dict]:
    items, _ = collect_items_report(roots, strategies)
    return items


def collect_items_report(roots, strategies: Optional[Iterable[str]] = None) -> tuple[list[dict], list[dict]]:
    roots = [roots] if isinstance(roots, (str, Path)) else list(roots)
    items, excluded = [], []
    for root in roots:
        runs, exc = discover_runs(Path(root), strategies)
        excluded += exc
        for run in runs:
            d = run.path
            cfg = _read_json(d / "config.json", {}) or {}
            conv = {c["turn_id"]: c for c in _read_json(d / "conversation.json", []) or []}
            data = RunData(run)
            for e in (_read_json(d / "evaluation.json", {"turn_evals": []}) or {})["turn_evals"]:
                if e.get("metric") != "locomo_f1":
                    continue
                tid, details = e["turn_id"], e.get("details") or {}
                c = conv.get(tid, {})
                answer = _extracted(details, c)
                gold = c.get("expected_answer")
                gold = details.get("gold_used", "") if gold is None else gold
                meta = _as_dict(c.get("turn_metadata"))
                cat = details.get("category_id", meta.get("category_id"))
                skip = ("no_answer" if not answer else
                        "abstain" if details.get("abstained", is_abstention(answer)) else None)
                items.append({
                    "item_id": f"locomo|{run.session}|{run.strategy}|{run.seed}|{tid}",
                    "session_id": run.session, "strategy": run.strategy, "seed": run.seed, "turn_id": tid,
                    "conv_id": (cfg.get("session_metadata") or {}).get("conv_id"),
                    "question": c.get("observation", ""), "gold": "" if gold is None else str(gold),
                    "extracted_answer": answer, "category_id": int(cat) if cat is not None else None,
                    "session_date": _session_date(cfg), "evidence_turn_ids": _as_list(c.get("evidence_turn_ids")),
                    "strict_success": details.get("success"), "strict_f1": details.get("f1"),
                    "context": get_context(run.strategy, data, tid), "skip_reason": skip})
    return items, excluded


# --------------------------------------------------------------------------- prompts

def _render_answer_case(question, gold, answer, category, session_date) -> str:
    cat = f"{category} ({CATEGORY_NAMES.get(category, 'unknown')})" if category is not None else "unknown"
    return (f"Category: {cat}\nSession date: {session_date}\nQuestion: {question}\n"
            f"Gold: {gold}\nCandidate answer: {answer}")


def build_answer_prompt(item: dict, prompts: PromptSet) -> str:
    parts = [prompts.answer_text.strip(), "\n## Examples"]
    for ex in prompts.fewshot["answer"]:
        parts.append(_render_answer_case(ex["question"], ex["gold"], ex["answer"], ex["category"], ex["session_date"])
                     + "\nJSON: " + json.dumps(ex["output"], ensure_ascii=False))
    parts.append("\n## Case to grade")
    parts.append(_render_answer_case(item["question"], item["gold"], item["extracted_answer"], item["category_id"],
                                     item["session_date"]) + "\nJSON:")
    return "\n\n".join(parts)


def _render_ctx_case(question, gold, session_date, excerpts: list[tuple[str, str]]) -> str:
    ex = "\n".join(f"[{a}] {t}" for a, t in excerpts) or "(no excerpts)"
    return f"Session date: {session_date}\nQuestion: {question}\nGold: {gold}\nExcerpts:\n{ex}"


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


def build_context_prompt(item: dict, prompts: PromptSet, budget: int,
                         count: Callable[[str], int] = approx_tokens) -> tuple[str, dict]:
    used, truncated = select_context(item["context"], budget, count)
    aliases = {f"E{n}": i["id"] for n, i in enumerate(used, 1)}
    excerpts = [(f"E{n}", i["text"]) for n, i in enumerate(used, 1)]
    parts = [prompts.context_text.strip(), "\n## Examples"]
    for ex in prompts.fewshot["context"]:
        parts.append(_render_ctx_case(ex["question"], ex["gold"], ex["session_date"],
                                      [(c["id"], c["text"]) for c in ex["context"]])
                     + "\nJSON: " + json.dumps(ex["output"], ensure_ascii=False))
    parts.append("\n## Case to rate")
    parts.append(_render_ctx_case(item["question"], item["gold"], item["session_date"], excerpts) + "\nJSON:")
    return "\n\n".join(parts), {"aliases": aliases, "excerpts": excerpts, "truncated": truncated, "n_used": len(used)}


# --------------------------------------------------------------------------- parsing

_SCORE_RX = re.compile(r'["\']?score["\']?\s*[:=]\s*["\']?(\d+(?:\.\d+)?(?:\s*/\s*5)?)')
_RESULT_RX = re.compile(r"\*\*Result:\*\*\s*(\d+(?:\.\d+)?(?:\s*/\s*5)?)")
_FR_RX = re.compile(r'"fully_resolved"\s*:\s*(true|false|null)')
_REASON_RX = re.compile(r'"reason"\s*:\s*"((?:[^"\\]|\\.)*)')
_IDS_RX = re.compile(r'"supporting_ids"\s*:\s*\[([^\]]*)\]')


def _first_object(text: str) -> Optional[str]:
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
    blob = _first_object(raw or "")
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


# --------------------------------------------------------------------------- judge protocol / mock

@dataclass
class JudgeRequest:
    call: str
    prompt: str
    payload: dict[str, Any]
    max_new_tokens: int


class Judge(Protocol):
    model_id: str
    revision: str
    quantization: str

    def generate(self, requests: list[JudgeRequest]) -> list[str]: ...


def _tokset(s: str) -> set[str]:
    return set(normalize_answer(s).split())


class MockJudge:
    """Deterministic stand-in: 5 if the normalized gold is contained, 2 on token overlap, else 0."""
    model_id, revision, quantization = "mock-judge", "mock", "none"

    def _score(self, gold: str, text: str) -> int:
        g = normalize_answer(gold)
        if g and g in normalize_answer(text):
            return 5
        return 2 if _tokset(gold) & _tokset(text) else 0

    def generate(self, requests: list[JudgeRequest]) -> list[str]:
        outs = []
        for r in requests:
            p = r.payload
            if r.call == "answer":
                outs.append(json.dumps({"score": self._score(p["gold"], p["answer"]), "fully_resolved": None,
                                        "reason": "mock"}))
            else:
                ids = [a for a, t in p["excerpts"] if self._score(p["gold"], t) > 0]
                score = self._score(p["gold"], " ".join(t for _, t in p["excerpts"]))
                outs.append(json.dumps({"score": score, "supporting_ids": ids, "reason": "mock"}))
        return outs


# --------------------------------------------------------------------------- cache / shards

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


def parse_shard(spec: str) -> tuple[int, int]:
    i, n = (int(x) for x in spec.split("/"))
    if not 0 <= i < n:
        raise ValueError(f"bad shard {spec!r}")
    return i, n


def select_shard(items: list[dict], shard: Optional[tuple[int, int]]) -> list[dict]:
    return items if shard is None else [x for x in items if shard_of(x["item_id"], shard[1]) == shard[0]]


# --------------------------------------------------------------------------- judging

def _run_requests(judge: Judge, reqs: list[tuple[str, JudgeRequest]], cache: Cache, prompts: PromptSet,
                  batch_size: int, progress: Optional[Callable[[int, int], None]]) -> dict[str, dict]:
    """Executes uncached requests (sorted by prompt length), one retry on parse failure.
    Returns key -> {"parsed","raw","latency_s","cache_hit"} for every key."""
    results: dict[str, dict] = {}
    todo = []
    for key, req in reqs:
        hit = cache.get(key)
        if hit:
            results[key] = {"parsed": hit["parsed"], "raw": hit["raw"], "latency_s": hit.get("latency_s", 0.0),
                            "cache_hit": True}
        elif key not in results:
            todo.append((key, req))
    todo.sort(key=lambda kr: len(kr[1].prompt))
    done = 0
    for b in range(0, len(todo), batch_size):
        batch = todo[b:b + batch_size]
        t0 = time.perf_counter()
        raws = judge.generate([r for _, r in batch])
        parsed = [parse_judge_output(raw, r.call) for raw, (_, r) in zip(raws, batch)]
        failed = [n for n, p in enumerate(parsed) if p["parse_status"] == "failed"]
        if failed:
            retry = [JudgeRequest(batch[n][1].call, batch[n][1].prompt + RETRY_SUFFIX, batch[n][1].payload,
                                  batch[n][1].max_new_tokens) for n in failed]
            for n, raw in zip(failed, judge.generate(retry)):
                p = parse_judge_output(raw, batch[n][1].call)
                raws[n], parsed[n] = raw, p
        dt = (time.perf_counter() - t0) / len(batch)
        records = []
        for (key, req), raw, p in zip(batch, raws, parsed):
            results[key] = {"parsed": p, "raw": raw, "latency_s": dt, "cache_hit": False}
            if p["parse_status"] != "failed":
                records.append({"key": key, "call": req.call, "parsed": p, "raw": raw, "latency_s": dt})
        cache.put_many(records)
        done += len(batch)
        if progress:
            progress(done, len(todo))
    return results


def judge_items(items: list[dict], judge: Judge, prompts: PromptSet, settings: Settings,
                cache: Optional[Cache] = None, batch_size: Optional[int] = None,
                progress: Optional[Callable[[int, int], None]] = None,
                calls: tuple[str, ...] = CALLS) -> list[dict]:
    cache = cache or Cache()
    batch_size = batch_size or settings.limits["default_batch_size"]
    budget = settings.limits["ctx_token_budget"]
    plan = []
    reqs: list[tuple[str, JudgeRequest]] = []
    for it in items:
        entry: dict[str, Any] = {"item": it}
        if "answer" in calls and not it["skip_reason"]:
            fields = {k: it[k] for k in ("question", "gold", "extracted_answer", "category_id", "session_date")}
            req = JudgeRequest("answer", build_answer_prompt(it, prompts),
                               {"gold": it["gold"], "answer": it["extracted_answer"]},
                               settings.limits["answer_max_new_tokens"])
            entry["a_key"] = cache_key(judge, prompts, "answer", fields)
            reqs.append((entry["a_key"], req))
        if "ctx" in calls:
            prompt, meta = build_context_prompt(it, prompts, budget)
            fields = {"question": it["question"], "gold": it["gold"], "session_date": it["session_date"],
                      "items": [(i["id"], i["text"]) for i in select_context(it["context"], budget)[0]],
                      "budget": budget}
            req = JudgeRequest("ctx", prompt, {"gold": it["gold"], "excerpts": meta["excerpts"]},
                               settings.limits["context_max_new_tokens"])
            entry["c_key"], entry["c_meta"] = cache_key(judge, prompts, "ctx", fields), meta
            reqs.append((entry["c_key"], req))
        plan.append(entry)
    res = _run_requests(judge, reqs, cache, prompts, batch_size, progress)

    out = []
    for e in plan:
        it = e["item"]
        rec = {k: v for k, v in it.items() if k != "context"}
        rec["n_ctx_items"] = len(it["context"])
        status, raw, lat, hit = {}, {}, {}, {}
        if "a_key" in e:
            r = res[e["a_key"]]
            p = r["parsed"]
            status["answer"], raw["answer"], lat["answer"], hit["answer"] = p["parse_status"], r["raw"], r["latency_s"], r["cache_hit"]
            score = p["score"]
            rec.update(answer_score=score, fully_resolved=p.get("fully_resolved"), answer_reason=p.get("reason"))
        else:
            skipped = bool(it["skip_reason"])
            status["answer"], raw["answer"], lat["answer"], hit["answer"] = ("skipped" if skipped else "not_run"), None, 0.0, False
            score = 0 if skipped else None
            rec.update(answer_score=score, fully_resolved=None, answer_reason=None)
        rec["answer_class"] = answer_class(score, settings)
        if "c_key" in e:
            r = res[e["c_key"]]
            p, meta = r["parsed"], e["c_meta"]
            status["ctx"], raw["ctx"], lat["ctx"], hit["ctx"] = p["parse_status"], r["raw"], r["latency_s"], r["cache_hit"]
            alias_map = meta["aliases"]
            rec.update(ctx_score=p["score"], ctx_class=ctx_class(p["score"], settings),
                       ctx_supporting_ids=[alias_map[a] for a in p.get("supporting_ids", []) if a in alias_map],
                       ctx_reason=p.get("reason"), ctx_quote=p.get("quote"), ctx_truncated=meta["truncated"],
                       n_ctx_items_used=meta["n_used"], ctx_excerpts=[list(x) for x in meta["excerpts"]])
        else:
            status["ctx"], raw["ctx"], lat["ctx"], hit["ctx"] = "not_run", None, 0.0, False
            rec.update(ctx_score=None, ctx_class=None, ctx_supporting_ids=[], ctx_reason=None, ctx_quote=None,
                       ctx_truncated=None, n_ctx_items_used=None, ctx_excerpts=[])
        rec.update(parse_status=status, raw_output=raw, latency_s=lat, cache_hit=hit)
        out.append(rec)
    return out


# --------------------------------------------------------------------------- outputs

def assert_outside(out_dir: Path, roots: Iterable[Path]) -> None:
    o = Path(out_dir).resolve()
    for r in roots:
        r = Path(r).resolve()
        if o == r or r in o.parents:
            raise ValueError(f"output directory {o} must be outside the run root {r}")


def histogram(values: Iterable[Optional[int]]) -> dict[str, int]:
    c = Counter(v for v in values if v is not None)
    return {str(k): c.get(k, 0) for k in range(6)}


def build_run_info(results: list[dict], judge: Judge, prompts: PromptSet, settings: Settings,
                   command: str = "", extra: Optional[dict] = None) -> dict[str, Any]:
    skipped = Counter(r["skip_reason"] for r in results if r["skip_reason"])
    failed = sum(1 for r in results for s in r["parse_status"].values() if s == "failed")
    cached = sum(1 for r in results for v in r["cache_hit"].values() if v)
    return {"judge_model": judge.model_id, "model_revision": judge.revision, "quantization": judge.quantization,
            "prompt_version": prompts.version, "prompt_hashes": prompts.hashes,
            "cutoffs_version": settings.data["version"], "cutoffs_sha256": settings.sha256,
            "command": command, "counts": {"items": len(results), "skipped_by_reason": dict(skipped),
                                           "cached_calls": cached, "parse_failed_calls": failed},
            "answer_score_histogram": histogram(r["answer_score"] for r in results),
            "ctx_score_histogram": histogram(r["ctx_score"] for r in results), **(extra or {})}


def write_outputs(out_dir: Path, results: list[dict], run_info: dict[str, Any]) -> None:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "items.jsonl").open("w", encoding="utf-8") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in results)
    (out_dir / "run_info.json").write_text(json.dumps(run_info, indent=2, ensure_ascii=False), encoding="utf-8")
