"""Model spec: the fields that identify one servable model (base weights, optional LoRA
adapter, quantization, prompt format). Shared by the local client and the Colab server so
both sides compare specs the same way."""
from __future__ import annotations

from typing import Any, Mapping

SPEC_KEYS = ("name", "hf_name", "device", "dtype", "quantization", "attn_implementation",
             "adapter_path", "adapter_sha256", "prompt_format", "serving")
DEFAULTS = {"name": None, "device": "cuda", "dtype": "float16", "quantization": "none",
            "attn_implementation": "sdpa", "adapter_path": None, "adapter_sha256": None,
            "prompt_format": "chat", "serving": "transformers"}
# How the model is served: "transformers" = remote/qwen_server.py (QwenBackend, also local runs);
# "vllm" = a vLLM OpenAI-compatible server holding the adapter merged into the fp16 base
# (llm/vllm_backend.py; remote/merge_adapter.py makes the merged weights).
SERVINGS = ("transformers", "vllm")
# Fields that decide which weights/format are in memory. `name` is a label and the adapter
# path differs between machines, so neither is part of the identity.
IDENTITY_KEYS = ("hf_name", "dtype", "quantization", "adapter_sha256", "prompt_format")


class ModelMismatchError(RuntimeError):
    """The server holds a different model than the one requested."""


def normalize_model_spec(spec: Any) -> dict[str, Any]:
    if not isinstance(spec, Mapping) or not spec.get("hf_name"):
        raise ValueError("request needs a 'model' mapping with at least 'hf_name'")
    unknown = set(spec) - set(SPEC_KEYS)
    if unknown:
        raise ValueError(f"unknown model spec keys: {sorted(unknown)}")
    out = {key: spec.get(key, DEFAULTS.get(key)) for key in SPEC_KEYS}
    out["hf_name"] = str(out["hf_name"])
    if out["adapter_path"] and not out["adapter_sha256"]:
        raise ValueError("a model with an adapter needs adapter_sha256")
    if out["prompt_format"] not in ("raw", "chat"):
        raise ValueError(f"prompt_format must be 'raw' or 'chat', got {out['prompt_format']!r}")
    if out["serving"] not in SERVINGS:
        raise ValueError(f"serving must be one of {SERVINGS}, got {out['serving']!r}")
    return out


def same_model(a: Mapping[str, Any] | None, b: Mapping[str, Any] | None) -> bool:
    if not a or not b:
        return False
    a, b = normalize_model_spec(a), normalize_model_spec(b)
    return all(a[k] == b[k] for k in IDENTITY_KEYS)


def describe(spec: Mapping[str, Any] | None) -> str:
    if not spec:
        return "no model"
    label = spec.get("name") or spec.get("hf_name")
    adapter = f" + adapter {str(spec['adapter_sha256'])[:12]}" if spec.get("adapter_sha256") else " (no adapter)"
    return f"{label} [{spec.get('hf_name')}{adapter}, {spec.get('quantization')}, {spec.get('prompt_format')}]"
