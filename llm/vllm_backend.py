"""vLLM backend: the harness calls a vLLM OpenAI-compatible server (`/v1/completions`).

Used for MEM1 on Kaggle 2x T4 (configs/agent_models.yaml `serving: vllm`). The LoRA adapter is
merged into the fp16 base first (remote/merge_adapter.py), because vLLM's LoRA loader cannot load
the adapter's trained <tool_call> token rows. Decoding matches QwenBackend's raw prompt format:
the prompt is tokenized here without special tokens and sent as token ids (no chat template),
greedy at temperature 0, stop at <|endoftext|>, special tokens skipped, and the text is stripped.

Execution settings (environment, never part of config hashes):

    ADAMEM_VLLM_URL        server root, default http://127.0.0.1:8000
    ADAMEM_VLLM_MODEL      served model name (default: the only model the server lists)
    ADAMEM_VLLM_TOKENIZER  tokenizer path/name (default: the served model's root directory)
    ADAMEM_VLLM_TIMEOUT_S  per request, default 3600 (requests queue while the batch is full)
    ADAMEM_RESPONSE_CACHE  optional SQLite file; greedy responses are reused for identical requests

Identity: the merged model directory holds merge_meta.json (written by remote/merge_adapter.py)
with the adapter's SHA-256. The backend refuses to run unless it equals the spec's
adapter_sha256, so a run can only record the weights it actually used.

Response cache: AdaMem replays each source session once per task, so most MEM1 ingest prompts
repeat exactly (27,812 ingest steps -> 2,661 distinct prompts on the main subset). With greedy
decoding a repeated request has the same answer, so the first response is stored and reused.
Every reused generation is marked `cache_hit=True` and keeps the original token counts.

vLLM returns no hidden states: `supports_hidden_states = False`, and the runner records the
turn's hidden state as deferred.
"""
from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Optional, Sequence

from llm.qwen_wrapper import GenerationResult, HiddenStateResult, LLMBackend

DEFAULT_URL = "http://127.0.0.1:8000"


class VllmBackendError(RuntimeError):
    """The vLLM server is unreachable, holds other weights, or rejected a request."""


class _LockedTokenizer:
    """Serialises calls to a (Rust) fast tokenizer shared by many session threads, which can
    otherwise fail with "Already borrowed"."""

    def __init__(self, tokenizer):
        self._tok, self._lock = tokenizer, threading.Lock()
        self.eos_token_id = tokenizer.eos_token_id

    def __call__(self, *args, **kwargs):
        with self._lock:
            return self._tok(*args, **kwargs)

    def encode(self, *args, **kwargs):
        with self._lock:
            return self._tok.encode(*args, **kwargs)


class ResponseCache:
    """Thread-safe SQLite store of greedy responses keyed by request hash."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._db = sqlite3.connect(str(self.path), check_same_thread=False, timeout=60)
        self._db.execute("PRAGMA journal_mode=WAL")
        self._db.execute("CREATE TABLE IF NOT EXISTS responses (key TEXT PRIMARY KEY, value TEXT NOT NULL)")
        self._db.commit()

    def get(self, key: str) -> Optional[dict[str, Any]]:
        with self._lock:
            row = self._db.execute("SELECT value FROM responses WHERE key = ?", (key,)).fetchone()
        return json.loads(row[0]) if row else None

    def put(self, key: str, value: dict[str, Any]) -> None:
        with self._lock:
            self._db.execute("INSERT OR IGNORE INTO responses (key, value) VALUES (?, ?)", (key, json.dumps(value)))
            self._db.commit()

    def __len__(self) -> int:
        with self._lock:
            return int(self._db.execute("SELECT COUNT(*) FROM responses").fetchone()[0])


def _http_json(url: str, payload: Optional[dict[str, Any]], timeout_s: float, retries: int = 3) -> dict[str, Any]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"}
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))   # localhost: never a proxy
    last: Optional[Exception] = None
    for attempt in range(retries + 1):
        req = urllib.request.Request(url, data=data, headers=headers, method="POST" if data else "GET")
        try:
            with opener.open(req, timeout=timeout_s) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", "replace")
            if exc.code >= 500 and attempt < retries:
                last = VllmBackendError(f"HTTP {exc.code}: {body[:500]}")
                time.sleep(min(2 ** attempt * 2, 30))
                continue
            raise VllmBackendError(f"{url} -> HTTP {exc.code}: {body[:1000]}") from exc
        except (urllib.error.URLError, ConnectionError, TimeoutError, OSError) as exc:
            last = exc
            if attempt < retries:
                time.sleep(min(2 ** attempt * 2, 30))
    raise VllmBackendError(f"{url} failed after {retries + 1} attempts: {last}") from last


class VllmBackend(LLMBackend):
    supports_hidden_states = False
    hidden_dim = 0

    def __init__(self, spec: dict[str, Any], *, url: str, served_model: str, tokenizer: Any,
                 max_model_len: int, timeout_s: float = 3600.0, cache: Optional[ResponseCache] = None,
                 post=None):
        if spec.get("prompt_format", "raw") != "raw":
            raise VllmBackendError("the vLLM backend sends raw token-id prompts; prompt_format must be 'raw'")
        self.spec = dict(spec)
        self.url = url.rstrip("/")
        self.served_model = served_model
        self.tokenizer = _LockedTokenizer(tokenizer)
        self.max_model_len = int(max_model_len)
        self.timeout_s = float(timeout_s)
        self.cache = cache
        self._post = post or (lambda path, payload: _http_json(self.url + path, payload, self.timeout_s))
        self.eos_token_id = tokenizer.eos_token_id
        # What identifies the weights in cache keys: base + adapter hash + precision.
        self._identity = {k: self.spec.get(k) for k in ("hf_name", "adapter_sha256", "dtype", "quantization")}

    # --- construction from a run config ------------------------------------------------
    @classmethod
    def from_model_config(cls, model_cfg: dict[str, Any]) -> "VllmBackend":
        url = os.environ.get("ADAMEM_VLLM_URL", DEFAULT_URL).rstrip("/")
        timeout_s = float(os.environ.get("ADAMEM_VLLM_TIMEOUT_S", 3600))
        listing = _http_json(url + "/v1/models", None, 60)
        models = listing.get("data") or []
        wanted = os.environ.get("ADAMEM_VLLM_MODEL")
        entry = next((m for m in models if m.get("id") == wanted), None) if wanted else (
            models[0] if len(models) == 1 else None)
        if entry is None:
            raise VllmBackendError(f"cannot pick the served model (ADAMEM_VLLM_MODEL={wanted!r}; server lists "
                                   f"{[m.get('id') for m in models]})")
        root = entry.get("root") or entry["id"]
        check_merged_identity(root, model_cfg.get("adapter_sha256"))
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(os.environ.get("ADAMEM_VLLM_TOKENIZER") or root)
        cache_path = os.environ.get("ADAMEM_RESPONSE_CACHE")
        return cls(model_cfg, url=url, served_model=entry["id"], tokenizer=tokenizer,
                   max_model_len=int(entry.get("max_model_len") or 4096), timeout_s=timeout_s,
                   cache=ResponseCache(cache_path) if cache_path else None)

    # --- LLMBackend --------------------------------------------------------------------
    def generate(self, prompt, max_new_tokens, temperature, stop: Optional[Sequence[str]] = None):
        if not isinstance(prompt, str):
            raise TypeError("the vLLM backend expects the complete raw prompt as one string")
        t0 = time.perf_counter()
        ids = self.tokenizer(prompt, add_special_tokens=False)["input_ids"]
        room = self.max_model_len - len(ids)
        if room <= 0:
            raise VllmBackendError(f"prompt of {len(ids)} tokens does not fit max_model_len {self.max_model_len}")
        max_tokens = int(min(max_new_tokens, room))
        stop_list = list(stop) if stop else []
        key = None
        if self.cache is not None and temperature == 0.0:
            key = hashlib.sha256(json.dumps({"model": self._identity, "prompt": prompt, "max_tokens": max_tokens,
                                             "stop": stop_list}, sort_keys=True).encode("utf-8")).hexdigest()
            hit = self.cache.get(key)
            if hit is not None:
                return GenerationResult(hit["response"], (time.perf_counter() - t0) * 1000,
                                        hit.get("prompt_tokens"), hit.get("completion_tokens"),
                                        finish_reason=hit.get("finish_reason"), cache_hit=True)
        payload = {"model": self.served_model, "prompt": ids, "max_tokens": max_tokens,
                   "temperature": float(temperature), "n": 1, "stop_token_ids": [self.eos_token_id],
                   "skip_special_tokens": True}
        if stop_list:
            payload.update({"stop": stop_list, "include_stop_str_in_output": True})
        out = self._post("/v1/completions", payload)
        choice = out["choices"][0]
        usage = out.get("usage") or {}
        response = str(choice.get("text", "")).strip()     # as QwenBackend does for raw prompts
        result = GenerationResult(response, (time.perf_counter() - t0) * 1000,
                                  int(usage.get("prompt_tokens", len(ids))),
                                  usage.get("completion_tokens"), finish_reason=choice.get("finish_reason"))
        if key is not None:
            self.cache.put(key, {"response": response, "prompt_tokens": result.prompt_tokens,
                                 "completion_tokens": result.completion_tokens,
                                 "finish_reason": result.finish_reason})
        return result

    def extract_hidden_state(self, prompt, response, layer_index: int = -1) -> HiddenStateResult:
        raise VllmBackendError("the vLLM backend does not return hidden states (supports_hidden_states=False)")


def check_merged_identity(model_root: str, adapter_sha256: Optional[str]) -> dict[str, Any]:
    """Refuse a served model whose merge_meta.json names a different adapter than the spec."""
    meta_path = Path(model_root) / "merge_meta.json"
    if not meta_path.is_file():
        raise VllmBackendError(f"{meta_path} not found: serve a model made by remote/merge_adapter.py, so the "
                               "run can record which adapter it holds")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    if adapter_sha256 and meta.get("adapter_sha256") != adapter_sha256:
        raise VllmBackendError(f"the vLLM server holds a merge of adapter {str(meta.get('adapter_sha256'))[:12]}, "
                               f"but this run needs {adapter_sha256[:12]}")
    return meta
