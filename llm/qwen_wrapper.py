"""
Qwen2.5-7B wrapper.

Design decision (per plan discussion): generation and hidden-state extraction
are DECOUPLED into two calls instead of one, because:

  1. Sampling + KV-cache optimizations during `.generate()` make it awkward to
     get hidden states cleanly aligned to the exact sampled token sequence.
  2. Decoupling means the generation backend (e.g. MLX on the Mac, for speed)
     doesn't have to be the same as the hidden-state extraction backend
     (HF `transformers`, which has a mature hidden-state API). MLX does not
     currently expose a comparable hidden-state extraction path.

Flow per turn:
    1. generate(prompt) -> response_text          (fast path, any backend)
    2. extract_hidden_state(prompt, response_text) -> np.ndarray[4096]
       via ONE additional teacher-forced forward pass with
       output_hidden_states=True, mean-pooled over response-token positions
       of the final transformer layer.

`QwenBackend` is the real implementation (HF transformers, 4-bit via
bitsandbytes for RTX 3060 6GB fit). `MockBackend` implements the exact same
interface with no model weights / no network, so the rest of the pipeline
(agents, runner, logging, labeling) can be built and smoke-tested in
environments without GPU/model access — like this one.
"""
from __future__ import annotations

import hashlib
import inspect
import time
from abc import ABC, abstractmethod
from contextlib import nullcontext
from dataclasses import dataclass

import numpy as np


@dataclass
class GenerationResult:
    response: str
    generation_latency_ms: float


@dataclass
class HiddenStateResult:
    vector: np.ndarray          # shape (hidden_dim,)
    extraction_latency_ms: float
    layer_index: int


class LLMBackend(ABC):
    hidden_dim: int

    @abstractmethod
    def generate(self, prompt: str | list[dict[str, str]], max_new_tokens: int,
                 temperature: float) -> GenerationResult:
        ...

    @abstractmethod
    def extract_hidden_state(self, prompt: str | list[dict[str, str]], response: str,
                             layer_index: int = -1) -> HiddenStateResult:
        ...


class MockBackend(LLMBackend):
    """Deterministic, dependency-free stand-in for QwenBackend. Used for
    infra smoke tests (Stage A/B in the plan) so the pipeline can be
    validated without GPU or model access. NEVER used to produce real
    experiment data.
    """

    hidden_dim = 4096

    def generate(self, prompt: str | list[dict[str, str]], max_new_tokens: int,
                 temperature: float) -> GenerationResult:
        t0 = time.perf_counter()
        # Deterministic pseudo-response derived from prompt hash, so repeated
        # runs with the same seed/prompt are reproducible in tests.
        prompt_text = (prompt if isinstance(prompt, str) else
                       "\n".join(f"{m['role']}: {m['content']}" for m in prompt))
        h = hashlib.sha256(prompt_text.encode()).hexdigest()[:8]
        tail = prompt[-60:] if isinstance(prompt, str) else prompt[-1]["content"][-60:]
        response = f"[MOCK_RESPONSE_{h}] answer based on: {tail!r}"
        latency_ms = (time.perf_counter() - t0) * 1000
        return GenerationResult(response=response, generation_latency_ms=latency_ms)

    def extract_hidden_state(self, prompt: str, response: str, layer_index: int = -1) -> HiddenStateResult:
        t0 = time.perf_counter()
        prompt_text = (prompt if isinstance(prompt, str) else
                       "\n".join(f"{m['role']}: {m['content']}" for m in prompt))
        seed = int(hashlib.sha256((prompt_text + response).encode()).hexdigest()[:8], 16)
        rng = np.random.default_rng(seed)
        vector = rng.normal(size=(self.hidden_dim,)).astype(np.float32)
        latency_ms = (time.perf_counter() - t0) * 1000
        return HiddenStateResult(vector=vector, extraction_latency_ms=latency_ms, layer_index=layer_index)


class QwenBackend(LLMBackend):
    def __init__(self, model_name, device="cpu", dtype="float32", quantization="none",
                 attn_implementation=None):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self._torch = torch
        self.device = device
        torch_dtype = {"float32": torch.float32, "float16": torch.float16,
                       "bfloat16": torch.bfloat16}[dtype]

        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        kwargs = {"torch_dtype": torch_dtype}
        if attn_implementation:
            kwargs["attn_implementation"] = attn_implementation
        if quantization == "4bit":
            from transformers import BitsAndBytesConfig
            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16,
                bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True)
            kwargs["device_map"] = "auto"
        self.model = AutoModelForCausalLM.from_pretrained(model_name, **kwargs)
        if quantization != "4bit":
            self.model.to(device)
        self.model.eval()
        self.hidden_dim = self.model.config.hidden_size   # read, never hardcode
        self._supports_logits_to_keep = "logits_to_keep" in inspect.signature(self.model.forward).parameters
        self._adapter_disabled = False

    def _inference_context(self):
        if self._adapter_disabled:
            disable = getattr(self.model, "disable_adapter", None)
            if disable is None:
                raise RuntimeError("base-model routing expected a PEFT model with disable_adapter()")
            return disable()
        return nullcontext()

    def _apply_chat(self, prompt):
        messages = (prompt if isinstance(prompt, list)
                    else [{"role": "user", "content": prompt}])
        return self.tokenizer.apply_chat_template(
            messages,
            tokenize=False, add_generation_prompt=True)

    def generate(self, prompt, max_new_tokens, temperature):
        t0 = time.perf_counter()
        enc = self.tokenizer(self._apply_chat(prompt), return_tensors="pt").to(self.model.device)
        do_sample = temperature > 0.0
        gen_kwargs = dict(max_new_tokens=max_new_tokens, do_sample=do_sample,
                          pad_token_id=self.tokenizer.eos_token_id)
        # Avoid materializing vocabulary logits for every prompt position. This
        # matters for long-context prefill; generation only needs the final one.
        if self._supports_logits_to_keep:
            gen_kwargs["logits_to_keep"] = 1
        if do_sample:
            gen_kwargs["temperature"] = temperature
        with self._inference_context():
            with self._torch.no_grad():
                out = self.model.generate(**enc, **gen_kwargs)
        response = self.tokenizer.decode(
            out[0][enc["input_ids"].shape[1]:], skip_special_tokens=True)
        return GenerationResult(response, (time.perf_counter() - t0) * 1000)

    def extract_hidden_state(self, prompt, response, layer_index=-1):
        t0 = time.perf_counter()
        prompt_text = self._apply_chat(prompt)
        prompt_len = len(self.tokenizer(prompt_text)["input_ids"])
        enc = self.tokenizer(prompt_text + response, return_tensors="pt").to(self.model.device)
        with self._inference_context():
            with self._torch.no_grad():
                # Call the base transformer directly: the causal-LM wrapper would
                # also produce vocabulary logits, and output_hidden_states=True
                # would retain every layer across the full long prompt. The final
                # base-model output is the same final-layer representation used by
                # the old implementation, without those large intermediate lists.
                base_model = self.model.base_model
                out = base_model(**enc, output_hidden_states=False, use_cache=False)
        resp_hidden = out.last_hidden_state[0][prompt_len:]
        if resp_hidden.shape[0] == 0:
            resp_hidden = out.last_hidden_state[0, -1:]
        vec = resp_hidden.mean(dim=0).float().cpu().numpy()
        return HiddenStateResult(vec, (time.perf_counter() - t0) * 1000, layer_index)


def build_backend(config):
    m = config["model"]
    if m.get("generation_backend") == "mock":
        return MockBackend()
    if m.get("generation_backend") == "remote":
        # Same QwenBackend, hosted by remote/qwen_server.py; endpoint comes from .env.
        from llm.remote_backend import RemoteQwenBackend, model_spec_from_config
        return RemoteQwenBackend(model_spec_from_config(m))
    return QwenBackend(
        model_name=m["hf_name"],
        device=m.get("device", "cpu"),
        dtype=m.get("dtype", "float32"),
        quantization=m.get("quantization", "none"),
        # Qwen2 supports PyTorch SDPA, which avoids the large eager-attention
        # score tensor on long prompt prefill. This is an execution setting and
        # intentionally does not alter the frozen experiment config/hash.
        attn_implementation=m.get("attn_implementation", "sdpa"),
    )

# def build_backend(config: dict) -> LLMBackend:
#     """Factory: reads model.generation_backend / hidden_state_backend from the
#     frozen YAML config. Currently only supports both set to the same real
#     backend, or 'mock' for testing."""
#     backend_name = config.get("_backend_override", config["model"].get("generation_backend", "transformers"))
#     if backend_name == "mock":
#         return MockBackend()
#     if backend_name == "transformers":
#         return QwenBackend(model_name=f"Qwen/{config['model']['backbone']}")
#     raise ValueError(f"Unsupported backend: {backend_name}")
