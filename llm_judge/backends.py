"""Judge backends. All answer the same requests (system part + case) and share one cache.

    api         Anthropic Messages API (``anthropic`` SDK), model claude-haiku-5-5.
    claude_cli  headless Claude Code: ``claude -p --model haiku`` once per request, our system
                prompt instead of Claude Code's, no tools, no MCP servers, no saved session, run
                from an empty directory (the setup of SFT_training_results/dataset_generation/lme/
                claude_cli_provider.py). Uses the CLI's own sign-in; no API key.
    handoff     file exchange for Claude Code subagents: uncached requests are written as batch
                files, a subagent (model haiku) answers each batch into a result file, the next
                run imports the results into the cache. See llm_judge/README.md.
    mock        deterministic stand-ins in each benchmark module (plumbing tests only).

The canonical judge model (``model_id``, in the cache key) is the same for all three real
backends, so their answers are interchangeable; each cache record keeps the backend that
produced it and the model the service reported.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Optional

from llm_judge import core

HAIKU = "claude-haiku-5-5"
CLI_ALIASES = {"haiku": HAIKU}


# --------------------------------------------------------------------------- API

class AnthropicJudge:
    backend = "api"
    quantization = "api"

    def __init__(self, model: str = HAIKU, effort: Optional[str] = "medium", max_tokens: int = 4096,
                 workers: int = 8, client: Any = None):
        self.model_id, self.revision = model, ""
        self.effort, self.max_tokens, self.workers = effort, max_tokens, workers
        if client is None:
            import anthropic   # only needed for this backend
            client = anthropic.Anthropic()
        self.client = client
        self.stats = {"calls": 0, "input": 0, "output": 0, "cache_read": 0, "cache_write": 0, "refusals": 0}
        self._lock = threading.Lock()

    def _one(self, req: core.JudgeRequest) -> dict:
        kwargs: dict[str, Any] = {
            "model": self.model_id, "max_tokens": self.max_tokens,
            "messages": [{"role": "user", "content": req.user.lstrip("\n")}]}
        if req.system:
            # instructions + few-shot examples are identical across a call type: cache them
            kwargs["system"] = [{"type": "text", "text": req.system, "cache_control": {"type": "ephemeral"}}]
        if self.effort:
            kwargs["output_config"] = {"effort": self.effort}
        resp = self.client.messages.create(**kwargs)
        u = resp.usage
        usage = {"input": getattr(u, "input_tokens", 0) or 0, "output": getattr(u, "output_tokens", 0) or 0,
                 "cache_read": getattr(u, "cache_read_input_tokens", 0) or 0,
                 "cache_write": getattr(u, "cache_creation_input_tokens", 0) or 0}
        with self._lock:
            self.stats["calls"] += 1
            for k, v in usage.items():
                self.stats[k] += v
            self.stats["refusals"] += resp.stop_reason == "refusal"
        if resp.stop_reason == "refusal":
            return {"text": "", "model": resp.model, "usage": usage}
        text = "".join(b.text for b in resp.content if getattr(b, "type", "") == "text")
        return {"text": text, "model": resp.model, "usage": usage}

    def generate(self, requests: list[core.JudgeRequest]) -> list[dict]:
        with ThreadPoolExecutor(max_workers=self.workers) as pool:
            return list(pool.map(self._one, requests))


# --------------------------------------------------------------------------- Claude CLI

class ClaudeCLIError(RuntimeError):
    """`claude -p` failed or reported an error."""


class ClaudeCLIUsageLimit(ClaudeCLIError):
    """The subscription's usage limit was reached: stop; finished batches are in the cache."""


LIMIT_WORDS = ("usage limit", "limit reached", "rate limit", "out of extra usage", "weekly limit")


def parse_cli_result(returncode: int, stdout: str, stderr: str) -> dict:
    try:
        d = json.loads(stdout)
    except json.JSONDecodeError:
        msg = (stdout or stderr or "").strip()[:300]
        if any(w in msg.lower() for w in LIMIT_WORDS):
            raise ClaudeCLIUsageLimit(msg)
        raise ClaudeCLIError(f"claude -p exit {returncode}, non-JSON output: {msg!r}")
    text = d.get("result") or ""
    if d.get("is_error") or d.get("subtype") != "success":
        msg = f"{d.get('subtype')} {d.get('api_error_status')}: {text[:300]}"
        if any(w in msg.lower() for w in LIMIT_WORDS) or d.get("api_error_status") == 429:
            raise ClaudeCLIUsageLimit(msg)
        raise ClaudeCLIError(msg)
    usage = d.get("usage") or {}
    models = list((d.get("modelUsage") or {}).keys())
    return {"text": text, "model": models[0] if models else None,
            "usage": {"input": usage.get("input_tokens", 0), "output": usage.get("output_tokens", 0),
                      "cache_read": usage.get("cache_read_input_tokens", 0),
                      "cache_write": usage.get("cache_creation_input_tokens", 0),
                      "cost_usd": d.get("total_cost_usd")}}


class ClaudeCLIJudge:
    backend = "claude_cli"
    quantization = "api"

    def __init__(self, model: str = "haiku", effort: Optional[str] = "medium", workers: int = 6,
                 timeout: float = 300.0, retries: int = 2, binary: Optional[str] = None,
                 cwd: Optional[Path] = None):
        self.cli_model = model
        self.model_id, self.revision = CLI_ALIASES.get(model, model), ""
        self.effort, self.workers, self.timeout, self.retries = effort, workers, timeout, retries
        self.binary = binary or shutil.which("claude")
        if not self.binary:
            raise ClaudeCLIError("the `claude` CLI is not on PATH")
        # Outside any project: Claude Code reads CLAUDE.md from every parent directory of its cwd.
        self.cwd = Path(cwd or os.environ.get("LLM_JUDGE_CLI_CWD", Path.home() / ".cache" / "llm_judge_cli_cwd"))
        self.cwd.mkdir(parents=True, exist_ok=True)
        self.stats = {"calls": 0, "errors": 0, "cost_usd": 0.0}
        self._lock = threading.Lock()

    def command(self, system: str) -> list[str]:
        cmd = [self.binary, "-p", "--model", self.cli_model, "--system-prompt", system or " ",
               "--tools", "", "--strict-mcp-config", "--no-session-persistence",
               "--setting-sources", "", "--output-format", "json"]
        return cmd + (["--effort", self.effort] if self.effort else [])

    def _one(self, req: core.JudgeRequest) -> dict:
        last: Optional[Exception] = None
        for attempt in range(self.retries + 1):
            try:
                proc = subprocess.run(self.command(req.system), input=req.user.lstrip("\n"), capture_output=True,
                                      text=True, timeout=self.timeout, cwd=self.cwd)
                out = parse_cli_result(proc.returncode, proc.stdout, proc.stderr)
                with self._lock:
                    self.stats["calls"] += 1
                    self.stats["cost_usd"] += out["usage"].get("cost_usd") or 0.0
                return out
            except ClaudeCLIUsageLimit:
                raise
            except (ClaudeCLIError, subprocess.TimeoutExpired) as exc:
                last = exc
                with self._lock:
                    self.stats["errors"] += 1
                time.sleep(2 * (attempt + 1))
        # an empty reply parses as failed: not cached, asked again on the next run
        return {"text": "", "model": None, "usage": {"error": str(last)[:200]}}

    def generate(self, requests: list[core.JudgeRequest]) -> list[dict]:
        with ThreadPoolExecutor(max_workers=self.workers) as pool:
            return list(pool.map(self._one, requests))


# --------------------------------------------------------------------------- subagent handoff

HANDOFF_README = """# Judge handoff batches

Each file in `batches/` holds judge requests for one call type. Every line is
`{"key": ..., "system": "<id>", "case": "..."}`; the instructions for the case are in
`systems/<id>.md` (the same for every line of a batch).

To answer a batch (a Claude Code subagent on model haiku does this):
1. Read `systems/<id>.md` once: these are your grading instructions and examples.
2. For every line of the batch, judge the case yourself, independently of the other lines,
   exactly as the instructions say. Do not write or run code, do not use outside files, and do
   not change, skip or reorder lines.
3. Write `results/<batch name>.jsonl` with one line per case, in the same order:
   `{"key": "<the line's key>", "output": "<your answer, exactly the text the instructions ask for>"}`
   (for JSON answers, `output` is that JSON object as a string).
4. Reply with only: `done <batch name> <number of lines>`.

The next `python -m llm_judge run ...` imports every result file into the cache and exports
whatever is still missing (including answers that could not be parsed).
"""

AGENT_PROMPT = """You are a grading assistant. Follow {readme} exactly.
Answer the batch {batch} using the instructions in {system}.
Write your results to {result}.
Judge every case yourself; do not write or run code. When finished, reply only: done {name} <lines>."""


class HandoffJudge:
    """Deferred backend: writes uncached requests to batch files for subagents to answer."""

    backend = "subagent"
    quantization = "api"
    deferred = True

    def __init__(self, directory: Path, model: str = HAIKU, batch_size: int = 20):
        self.directory = Path(directory).resolve()
        self.model_id, self.revision, self.batch_size = model, "", batch_size

    # -- import -------------------------------------------------------------
    def import_results(self, cache: core.Cache, parse) -> dict[str, int]:
        """Moves answers from results/*.jsonl into the cache; returns counts."""
        counts = {"imported": 0, "unparsed": 0, "unknown": 0, "files": 0}
        res_dir, batch_dir = self.directory / "results", self.directory / "batches"
        if not res_dir.is_dir():
            return counts
        calls: dict[str, str] = {}
        for bf in batch_dir.glob("*.jsonl"):
            for line in bf.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    rec = json.loads(line)
                    calls[rec["key"]] = rec["call"]
        done_dir = res_dir / "imported"
        for rf in sorted(res_dir.glob("*.jsonl")):
            records = []
            for line in rf.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    counts["unparsed"] += 1
                    continue
                key, out = rec.get("key"), rec.get("output")
                if key not in calls:
                    counts["unknown"] += 1
                    continue
                text = out if isinstance(out, str) else json.dumps(out, ensure_ascii=False)
                if parse(text, calls[key])["parse_status"] == "failed":
                    counts["unparsed"] += 1
                    continue
                records.append({"key": key, "call": calls[key], "raw": text, "latency_s": 0.0,
                                "backend": self.backend, "model": self.model_id, "usage": None,
                                "batch": rf.stem, "at": time.strftime("%Y-%m-%dT%H:%M:%S")})
            cache.put_many(records)
            counts["imported"] += len(records)
            counts["files"] += 1
            done_dir.mkdir(parents=True, exist_ok=True)
            rf.replace(done_dir / rf.name)
        return counts

    # -- export -------------------------------------------------------------
    def export(self, todo: list[tuple[str, core.JudgeRequest]]) -> list[str]:
        """Rewrites batches/ with the uncached requests, grouped by system part. Returns batch names."""
        batch_dir, sys_dir = self.directory / "batches", self.directory / "systems"
        for d in (batch_dir, sys_dir, self.directory / "results"):
            d.mkdir(parents=True, exist_ok=True)
        for old in batch_dir.glob("*.jsonl"):
            old.unlink()
        groups: dict[str, list[tuple[str, core.JudgeRequest]]] = {}
        for key, req in sorted(todo, key=lambda kr: kr[0]):
            sid = core.sha256_text(req.system)[:12]
            if not (sys_dir / f"{sid}.md").exists():
                (sys_dir / f"{sid}.md").write_text(req.system, encoding="utf-8")
            groups.setdefault(f"{req.call}_{sid}", []).append((key, req))
        names = []
        for group, rows in sorted(groups.items()):
            for n in range(0, len(rows), self.batch_size):
                name = f"{group}_{n // self.batch_size + 1:04d}"
                lines = [json.dumps({"key": k, "call": r.call, "system": core.sha256_text(r.system)[:12],
                                     "case": r.user.lstrip("\n")}, ensure_ascii=False)
                         for k, r in rows[n:n + self.batch_size]]
                (batch_dir / f"{name}.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
                names.append(name)
        (self.directory / "README.md").write_text(HANDOFF_README, encoding="utf-8")
        return names

    def agent_prompt(self, name: str) -> str:
        sid = name.rsplit("_", 1)[0].split("_", 1)[1]
        return AGENT_PROMPT.format(readme=self.directory / "README.md", batch=self.directory / "batches" / f"{name}.jsonl",
                                   system=self.directory / "systems" / f"{sid}.md",
                                   result=self.directory / "results" / f"{name}.jsonl", name=name)

    def generate(self, requests):   # pragma: no cover - never called for a deferred backend
        raise RuntimeError("HandoffJudge answers through files; see export()")
