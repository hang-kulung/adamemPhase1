"""Remote Qwen backend: the local harness calls a model server running elsewhere
(Google Colab GPU, reached over Tailscale) instead of loading weights locally.

The server (`remote/qwen_server.py`) wraps the SAME `QwenBackend` used for local
transformers runs, so generation (chat template, greedy decoding) and the
hidden-state recipe are unchanged; only the process that holds the weights moves.

Connection settings are execution settings, not experiment settings, so they are
read from the environment / project `.env` file and never enter config hashes:

    ADAMEM_REMOTE_URL        http://<tailscale-ip>:<port>   (required)
    ADAMEM_REMOTE_TOKEN      shared bearer token            (required)
    ADAMEM_REMOTE_TIMEOUT_S  per-request timeout, default 900
    ADAMEM_REMOTE_RETRIES    retries on connection errors, default 3
    ADAMEM_REMOTE_PROXY      optional HTTP proxy, e.g. http://127.0.0.1:1056 when the local
                             tailscaled runs with --tun=userspace-networking (no tailscale0
                             interface, e.g. ChromeOS/Crostini) and --outbound-http-proxy-listen

What the model IS (hf_name, adapter, quantization, prompt format, ...) is a model spec
(llm/model_spec.py) sent with every request. The server switches models only on /load;
a request for a model that is not loaded fails with HTTP 409.
"""
from __future__ import annotations

import base64
import json
import os
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Optional

import numpy as np

from llm.model_spec import ModelMismatchError, describe, normalize_model_spec, same_model
from llm.qwen_wrapper import GenerationResult, HiddenStateResult, LLMBackend

PROJECT_ROOT = Path(__file__).resolve().parent.parent
_ENV_LOADED = False


class RemoteBackendError(RuntimeError):
    """The remote model server is unreachable, misconfigured, or returned an error."""


def load_dotenv(path: Optional[Path] = None, override: bool = False) -> dict[str, str]:
    """Minimal KEY=VALUE .env reader (no extra dependency). Real environment
    variables win unless override=True. Returns the parsed values."""
    path = Path(path) if path else PROJECT_ROOT / ".env"
    values: dict[str, str] = {}
    if not path.is_file():
        return values
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip().removeprefix("export ").strip()
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "'\"":
            value = value[1:-1]
        elif " #" in value:
            value = value.split(" #", 1)[0].rstrip()
        values[key] = value
        if override or key not in os.environ:
            os.environ[key] = value
    return values


def _ensure_env() -> None:
    global _ENV_LOADED
    if not _ENV_LOADED:
        load_dotenv()
        _ENV_LOADED = True


class RemoteClient:
    """JSON-over-HTTP client for `remote/qwen_server.py`."""

    def __init__(self, url: Optional[str] = None, token: Optional[str] = None,
                 timeout_s: Optional[float] = None, retries: Optional[int] = None,
                 proxy: Optional[str] = None):
        _ensure_env()
        self.url = (url or os.environ.get("ADAMEM_REMOTE_URL", "")).rstrip("/")
        self.token = token if token is not None else os.environ.get("ADAMEM_REMOTE_TOKEN", "")
        self.timeout_s = float(timeout_s if timeout_s is not None
                               else os.environ.get("ADAMEM_REMOTE_TIMEOUT_S", 900))
        self.retries = int(retries if retries is not None else os.environ.get("ADAMEM_REMOTE_RETRIES", 3))
        if not self.url:
            raise RemoteBackendError("ADAMEM_REMOTE_URL is not set (see .env.example)")
        if not self.token:
            raise RemoteBackendError("ADAMEM_REMOTE_TOKEN is not set (see .env.example)")
        self.proxy = proxy if proxy is not None else os.environ.get("ADAMEM_REMOTE_PROXY", "")
        # An explicit proxy (or none) — never inherit unrelated system proxy variables
        # for tailnet traffic.
        handler = urllib.request.ProxyHandler({"http": self.proxy} if self.proxy else {})
        self._opener = urllib.request.build_opener(handler)

    def request(self, method: str, path: str, payload: Optional[dict[str, Any]] = None,
                timeout_s: Optional[float] = None) -> dict[str, Any]:
        data = json.dumps(payload).encode("utf-8") if payload is not None else None
        headers = {"Authorization": f"Bearer {self.token}", "Content-Type": "application/json"}
        last_exc: Optional[Exception] = None
        for attempt in range(self.retries + 1):
            req = urllib.request.Request(self.url + path, data=data, headers=headers, method=method)
            try:
                with self._opener.open(req, timeout=timeout_s or self.timeout_s) as resp:
                    return json.loads(resp.read().decode("utf-8"))
            except urllib.error.HTTPError as exc:
                body = exc.read().decode("utf-8", "replace")
                if exc.code in (502, 503, 504):
                    # qwen_server never sends these; they come from a proxy (e.g. tailscaled's)
                    # that could not reach the server, so treat them like a connection error.
                    last_exc = RemoteBackendError(f"HTTP {exc.code} from proxy (server unreachable)")
                    if attempt < self.retries:
                        time.sleep(min(2 ** attempt * 2, 30))
                    continue
                # The server answered: retrying will not change a 4xx/500 verdict.
                try:
                    detail = json.loads(body).get("error", body)
                except json.JSONDecodeError:
                    detail = body
                raise RemoteBackendError(f"{method} {path} -> HTTP {exc.code}: {detail}") from exc
            except (urllib.error.URLError, ConnectionError, TimeoutError, OSError) as exc:
                last_exc = exc
                if attempt < self.retries:
                    time.sleep(min(2 ** attempt * 2, 30))
        raise RemoteBackendError(f"{method} {self.url}{path} failed after {self.retries + 1} attempts: "
                                 f"{last_exc}") from last_exc

    def health(self) -> dict[str, Any]:
        return self.request("GET", "/health", timeout_s=30)


def model_spec_from_config(model_cfg: dict[str, Any]) -> dict[str, Any]:
    """The fields QwenBackend is constructed from; these identify the remote model."""
    spec = {
        "hf_name": model_cfg["hf_name"],
        "device": model_cfg.get("device", "cuda"),
        "dtype": model_cfg.get("dtype", "float16"),
        "quantization": model_cfg.get("quantization", "none"),
        "attn_implementation": model_cfg.get("attn_implementation", "sdpa"),
    }
    for key in ("name", "adapter_path", "adapter_sha256", "prompt_format"):
        if model_cfg.get(key) is not None:
            spec[key] = model_cfg[key]
    return spec


def _decode_vector(payload: dict[str, Any]) -> np.ndarray:
    raw = base64.b64decode(payload["vector_b64"])
    vec = np.frombuffer(raw, dtype=np.dtype(payload.get("dtype", "<f4"))).copy()
    if vec.shape != (payload["dim"],):
        raise RemoteBackendError(f"vector shape {vec.shape} != declared dim {payload['dim']}")
    return vec


def loaded_model(client: RemoteClient) -> Optional[dict[str, Any]]:
    """The spec of the model the server currently holds (None if none, or no auth)."""
    return client.health().get("loaded_model")


class RemoteQwenBackend(LLMBackend):
    """Drop-in LLMBackend whose generate/extract_hidden_state run on the server.

    switch=True : make `spec` the server's model (POST /load; a no-op if already loaded).
    switch=False: attach only if the server already holds `spec`, else ModelMismatchError.
    """

    def __init__(self, spec: dict[str, Any], client: Optional[RemoteClient] = None,
                 switch: bool = True):
        self.client = client or RemoteClient()
        self.spec = dict(spec)
        normalize_model_spec(self.spec)   # fail early on a malformed spec
        status = self.client.health()
        current = status.get("loaded_model")
        if current is not None and same_model(current, self.spec):
            self.hidden_dim = int(status["hidden_dim"])
            self.server_info = status
        elif switch:
            info = self.client.request("POST", "/load", {"model": self.spec})
            self.hidden_dim = int(info["hidden_dim"])
            self.server_info = info
        else:
            raise ModelMismatchError(f"the Colab server holds {describe(current)}, but this needs "
                                     f"{describe(self.spec)}; switch models first (--switch-model)")

    def generate(self, prompt, max_new_tokens, temperature, stop=None):
        out = self.client.request("POST", "/generate", {
            "model": self.spec, "prompt": prompt, "max_new_tokens": int(max_new_tokens),
            "temperature": float(temperature), "stop": list(stop) if stop else None})
        # Latency is the server-side model time, matching what a local backend
        # reports; network round-trip is deliberately excluded.
        return GenerationResult(out["response"], float(out["generation_latency_ms"]),
                                out.get("prompt_tokens"), out.get("completion_tokens"),
                                out.get("attention_kernel"))

    def extract_hidden_state(self, prompt, response, layer_index=-1):
        out = self.client.request("POST", "/hidden_state", {
            "model": self.spec, "prompt": prompt, "response": response, "layer_index": layer_index})
        vec = _decode_vector(out)
        if vec.shape[0] != self.hidden_dim:
            raise RemoteBackendError(f"hidden state dim {vec.shape[0]} != model hidden_dim {self.hidden_dim}")
        return HiddenStateResult(vec, float(out["extraction_latency_ms"]), int(out["layer_index"]))


class RemoteEmbedder:
    """Remote SentenceTransformer encoder; same normalize_embeddings=True contract as BGEEmbedder."""

    def __init__(self, model_name: str, client: Optional[RemoteClient] = None):
        self.client = client or RemoteClient()
        self.model_name = model_name
        info = self.client.request("POST", "/load_embedder", {"model_name": model_name})
        self.dim = int(info["dim"])

    def encode(self, text: str) -> np.ndarray:
        out = self.client.request("POST", "/embed", {"model_name": self.model_name, "text": text})
        vec = _decode_vector(out).astype(np.float32)
        if vec.shape[0] != self.dim:
            raise RemoteBackendError(f"embedding dim {vec.shape[0]} != {self.dim}")
        return vec
