#!/usr/bin/env python
"""AdaMem remote Qwen processor: an HTTP server that hosts the repository's own
`llm.qwen_wrapper.QwenBackend` (and the BGE SentenceTransformer encoder) on a GPU
machine such as Google Colab, so a local harness can drive it over Tailscale.

Standard library HTTP only; the model stack (torch, transformers, bitsandbytes,
sentence-transformers) is whatever the GPU host provides.

Endpoints (all JSON, all except /health require `Authorization: Bearer <token>`):
    GET  /health          server, GPU, and loaded-model info (token optional)
    POST /load            {"model": spec} -> {"hidden_dim", ...}; the ONLY way to switch models
    POST /generate        {"model", "prompt", "max_new_tokens", "temperature", "stop"}
    POST /hidden_state    {"model", "prompt", "response", "layer_index"}
    (/generate and /hidden_state answer 409 if `model` is not the loaded model; they never
     load or switch on their own, so a run can never silently use the wrong model.)
    POST /load_embedder   {"model_name"} -> {"dim"}
    POST /embed           {"model_name", "text"} -> normalized float32 vector

`spec` = llm.model_spec.SPEC_KEYS: name, hf_name, device, dtype, quantization,
attn_implementation, adapter_path (LoRA folder, relative to the repo root on this machine),
adapter_sha256 (verified after loading) and prompt_format ("raw" for the Phase 1 agents).
Only one LLM is resident at a time (a T4 cannot hold two 7B models); /load with a
different spec evicts the previous one and reloads from the local disk cache.
All model calls are serialized by a lock.

    ADAMEM_REMOTE_TOKEN=... python remote/qwen_server.py --host 127.0.0.1 --port 8765
"""
from __future__ import annotations

import argparse
import base64
import gc
import hmac
import json
import os
import platform
import sys
import threading
import time
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from llm.model_spec import ModelMismatchError, describe, normalize_model_spec, same_model  # noqa: E402


def _encode_vector(vec: np.ndarray) -> dict[str, Any]:
    arr = np.ascontiguousarray(np.asarray(vec, dtype="<f4").reshape(-1))
    return {"vector_b64": base64.b64encode(arr.tobytes()).decode("ascii"),
            "dtype": "<f4", "dim": int(arr.shape[0])}


def _default_llm_factory(spec: dict[str, Any]):
    from llm.qwen_wrapper import QwenBackend
    adapter = spec.get("adapter_path")
    if adapter and not Path(adapter).is_absolute():
        adapter = str(ROOT / adapter)
    return QwenBackend(model_name=spec["hf_name"], device=spec["device"], dtype=spec["dtype"],
                       quantization=spec["quantization"],
                       attn_implementation=spec.get("attn_implementation"),
                       adapter_path=adapter, adapter_sha256=spec.get("adapter_sha256"),
                       prompt_format=spec.get("prompt_format", "chat"))


def _default_embedder_factory(model_name: str):
    from sentence_transformers import SentenceTransformer
    device = os.environ.get("ADAMEM_EMBED_DEVICE") or ("cuda" if _cuda_available() else "cpu")
    model = SentenceTransformer(model_name, device=device)

    class _Enc:
        dim = model.get_sentence_embedding_dimension()

        def encode(self, text: str) -> np.ndarray:
            return model.encode(text, normalize_embeddings=True).astype(np.float32)
    return _Enc()


def _cuda_available() -> bool:
    try:
        import torch
        return bool(torch.cuda.is_available())
    except ImportError:
        return False


def _free_accelerator_memory() -> None:
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass


def _runtime_info() -> dict[str, Any]:
    info: dict[str, Any] = {"python": platform.python_version()}
    for mod in ("torch", "transformers", "bitsandbytes", "sentence_transformers", "peft"):
        try:
            info[mod] = __import__(mod).__version__
        except Exception:
            info[mod] = None
    try:
        import torch
        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            info["gpu"] = props.name
            info["gpu_total_mb"] = props.total_memory // (1024 * 1024)
            info["gpu_allocated_mb"] = torch.cuda.memory_allocated(0) // (1024 * 1024)
    except Exception:
        pass
    return info


class ModelHost:
    def __init__(self, llm_factory: Callable = _default_llm_factory,
                 embedder_factory: Callable = _default_embedder_factory):
        self.llm_factory = llm_factory
        self.embedder_factory = embedder_factory
        self.lock = threading.Lock()
        self._llm_key: Optional[str] = None
        self._llm = None
        self._llm_spec: Optional[dict[str, Any]] = None
        self._embedders: dict[str, Any] = {}
        self.started = time.time()
        self.requests_served = 0

    @staticmethod
    def normalize_spec(spec: Any) -> dict[str, Any]:
        return normalize_model_spec(spec)

    def load(self, spec: dict[str, Any]):
        """Make `spec` the resident model (evicting any other). Caller must hold self.lock."""
        spec = self.normalize_spec(spec)
        key = json.dumps(spec, sort_keys=True)
        if key != self._llm_key:
            if self._llm is not None:
                print(f"[server] evicting {describe(self._llm_spec)}", flush=True)
                self._llm = None
                self._llm_key = None
                self._llm_spec = None
                _free_accelerator_memory()
            print(f"[server] loading {describe(spec)}", flush=True)
            t0 = time.perf_counter()
            self._llm = self.llm_factory(spec)
            self._llm_key, self._llm_spec = key, spec
            print(f"[server] loaded in {time.perf_counter() - t0:.1f}s", flush=True)
        return self._llm

    def require(self, spec: dict[str, Any]):
        """Return the resident model if it is `spec`; never loads. Caller must hold self.lock."""
        spec = self.normalize_spec(spec)
        if self._llm is None or not same_model(spec, self._llm_spec):
            raise ModelMismatchError(f"requested {describe(spec)} but the server has "
                                     f"{describe(self._llm_spec)}; POST /load to switch")
        return self._llm

    # Backwards-compatible name used by --preload.
    llm = load

    def embedder(self, model_name: str):
        """Caller must hold self.lock."""
        if not model_name:
            raise ValueError("model_name is required")
        if model_name not in self._embedders:
            print(f"[server] loading embedder {model_name}", flush=True)
            self._embedders[model_name] = self.embedder_factory(model_name)
        return self._embedders[model_name]

    def status(self) -> dict[str, Any]:
        return {"status": "ok", "uptime_s": round(time.time() - self.started, 1),
                "requests_served": self.requests_served, "loaded_model": self._llm_spec,
                "loaded_model_description": describe(self._llm_spec),
                "hidden_dim": getattr(self._llm, "hidden_dim", None),
                "loaded_embedders": sorted(self._embedders), "busy": self.lock.locked(),
                "runtime": _runtime_info()}

    # --- endpoint handlers (payload -> response dict) -----------------------
    def handle(self, path: str, body: dict[str, Any]) -> dict[str, Any]:
        with self.lock:
            self.requests_served += 1
            if path == "/load":
                llm = self.load(body.get("model"))
                return {"hidden_dim": int(llm.hidden_dim), "model": self._llm_spec,
                        "runtime": _runtime_info()}
            if path == "/generate":
                llm = self.require(body.get("model"))
                res = llm.generate(body["prompt"], int(body["max_new_tokens"]),
                                   float(body.get("temperature", 0.0)), stop=body.get("stop") or None)
                return {"response": res.response, "generation_latency_ms": res.generation_latency_ms,
                        "prompt_tokens": res.prompt_tokens, "completion_tokens": res.completion_tokens,
                        "attention_kernel": res.attention_kernel}
            if path == "/hidden_state":
                llm = self.require(body.get("model"))
                res = llm.extract_hidden_state(body["prompt"], body["response"],
                                               int(body.get("layer_index", -1)))
                return {**_encode_vector(res.vector), "extraction_latency_ms": res.extraction_latency_ms,
                        "layer_index": res.layer_index, "attention_kernel": res.attention_kernel}
            if path == "/load_embedder":
                return {"dim": int(self.embedder(body.get("model_name")).dim)}
            if path == "/embed":
                vec = self.embedder(body.get("model_name")).encode(body["text"])
                return _encode_vector(vec)
        raise KeyError(path)


def make_handler(host: ModelHost, token: str):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt, *args):  # one compact line per request
            sys.stderr.write(f"[http] {self.address_string()} {fmt % args}\n")

        def _send(self, code: int, payload: dict[str, Any]) -> None:
            data = json.dumps(payload).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def _authorized(self) -> bool:
            supplied = self.headers.get("Authorization", "")
            return hmac.compare_digest(supplied.encode(), f"Bearer {token}".encode())

        def do_GET(self):
            if self.path != "/health":
                return self._send(404, {"error": f"unknown path {self.path}"})
            status = host.status()
            if not self._authorized():
                status = {"status": "ok", "auth": "token required for details"}
            self._send(200, status)

        def do_POST(self):
            if not self._authorized():
                return self._send(401, {"error": "missing or invalid bearer token"})
            try:
                length = int(self.headers.get("Content-Length", 0))
                body = json.loads(self.rfile.read(length) or b"{}")
                if not isinstance(body, dict):
                    raise ValueError("request body must be a JSON object")
                self._send(200, host.handle(self.path, body))
            except ModelMismatchError as exc:
                self._send(409, {"error": str(exc)})
            except KeyError as exc:
                code = 404 if str(exc).strip("'") == self.path else 400
                self._send(code, {"error": f"missing field or unknown path: {exc}"})
            except (ValueError, TypeError, json.JSONDecodeError) as exc:
                self._send(400, {"error": str(exc)})
            except Exception as exc:  # model/runtime failure: report, keep serving
                traceback.print_exc()
                self._send(500, {"error": f"{type(exc).__name__}: {exc}"})
    return Handler


def serve(host_addr: str, port: int, token: str, model_host: Optional[ModelHost] = None) -> ThreadingHTTPServer:
    if not token:
        raise SystemExit("ADAMEM_REMOTE_TOKEN (or --token) is required")
    server = ThreadingHTTPServer((host_addr, port), make_handler(model_host or ModelHost(), token))
    server.daemon_threads = True
    return server


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--host", default=os.environ.get("ADAMEM_SERVER_HOST", "127.0.0.1"))
    ap.add_argument("--port", type=int, default=int(os.environ.get("ADAMEM_REMOTE_PORT", 8765)))
    ap.add_argument("--token", default=os.environ.get("ADAMEM_REMOTE_TOKEN", ""))
    ap.add_argument("--preload", default=os.environ.get("ADAMEM_PRELOAD_SPEC", ""),
                    help="JSON model spec to load before serving")
    ap.add_argument("--preload-embedder", default=os.environ.get("ADAMEM_PRELOAD_EMBEDDER", ""))
    args = ap.parse_args()

    model_host = ModelHost()
    if args.preload:
        with model_host.lock:
            model_host.llm(json.loads(args.preload))
    if args.preload_embedder:
        with model_host.lock:
            model_host.embedder(args.preload_embedder)
    server = serve(args.host, args.port, args.token, model_host)
    print(f"[server] AdaMem Qwen processor listening on {args.host}:{args.port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
