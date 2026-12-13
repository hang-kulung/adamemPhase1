"""
Qwen2.5 backends.

Generation and hidden-state extraction are two separate calls:
    1. generate(prompt) -> response text            (greedy decoding)
    2. extract_hidden_state(prompt, response) -> vector
       one teacher-forced forward pass; mean of the final-layer states over the
       response tokens. The vector size is read from the model config.

Prompt formats:
    "raw"  - the prompt is already the complete model input (a string). It is tokenized
             as-is with no chat template and no added special tokens. Used by the Phase 1
             agents: MEM1 sends the SFT training layout, RAG/Episodic send tagged text.
    "chat" - legacy: the prompt (string or message list) goes through the tokenizer's chat
             template. Kept only for the older benchmark configs.

`QwenBackend` can load a PEFT/LoRA adapter on top of the base model (the fine-tuned MEM1
model). `MockBackend` has the same interface with no weights, for plumbing tests only.
"""
from __future__ import annotations

import contextlib
import hashlib
import inspect
import os
import time
from abc import ABC, abstractmethod
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Sequence

import numpy as np

ADAPTER_WEIGHTS_FILE = "adapter_model.safetensors"
MIN_PEFT_VERSION = (0, 22)   # trainable_token_indices (the trained <tool_call> rows) need peft >= 0.22
# Sequences longer than this many tokens (prompt, or prompt + response for hidden states) run
# attention on the memory-efficient SDPA kernel; see QwenBackend._run_attention.
LONG_SEQUENCE_TOKENS = int(os.environ.get("ADAMEM_LONG_SEQUENCE_TOKENS", 6144))


@dataclass
class GenerationResult:
    response: str
    generation_latency_ms: float
    prompt_tokens: Optional[int] = None
    completion_tokens: Optional[int] = None
    # Which attention kernel produced it (CUDA QwenBackend only, see QwenBackend._run_attention):
    # "default", "memory_efficient" (long sequence) or "memory_efficient_after_oom".
    attention_kernel: Optional[str] = None
    # Why generation ended (vLLM backend): "stop" (end-of-text or a stop string) or "length"
    # (the max_new_tokens cap). None where the backend does not report it.
    finish_reason: Optional[str] = None
    # True when the response came from the response cache (llm/vllm_backend.py): an identical
    # earlier request (same model, prompt and decoding settings, greedy) already produced it.
    cache_hit: bool = False


@dataclass
class HiddenStateResult:
    vector: np.ndarray          # shape (hidden_dim,)
    extraction_latency_ms: float
    layer_index: int
    attention_kernel: Optional[str] = None


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


class LLMBackend(ABC):
    hidden_dim: int
    # False for backends that cannot return hidden states (vLLM); the runner then records no
    # hidden state for the turn (hidden_state_source "deferred") instead of calling it.
    supports_hidden_states: bool = True

    @abstractmethod
    def generate(self, prompt: str | list[dict[str, str]], max_new_tokens: int,
                 temperature: float, stop: Optional[Sequence[str]] = None) -> GenerationResult:
        ...

    @abstractmethod
    def extract_hidden_state(self, prompt: str | list[dict[str, str]], response: str,
                             layer_index: int = -1) -> HiddenStateResult:
        ...


def _prompt_text(prompt: str | list[dict[str, str]]) -> str:
    return (prompt if isinstance(prompt, str) else
            "\n".join(f"{m['role']}: {m['content']}" for m in prompt))


class MockBackend(LLMBackend):
    """Deterministic, dependency-free stand-in for QwenBackend (plumbing tests only;
    never real experiment data). Replies follow the format the prompt asks for:
      * a prompt ending in "<output>" (RAG/Episodic)   -> "<answer text></output>"
      * a MEM1 contract prompt (has an <IS> block)      -> "<IS>...</IS><output>...</output>"
      * anything else                                   -> free text
    """

    hidden_dim = 4096

    def generate(self, prompt: str | list[dict[str, str]], max_new_tokens: int,
                 temperature: float, stop: Optional[Sequence[str]] = None) -> GenerationResult:
        t0 = time.perf_counter()
        prompt_text = _prompt_text(prompt)
        h = hashlib.sha256(prompt_text.encode()).hexdigest()[:8]
        if isinstance(prompt, str) and prompt.rstrip().endswith("<output>"):
            response = f"[MOCK_RESPONSE_{h}] mock answer</output>"
        elif isinstance(prompt, str) and prompt.startswith("<system>\n") and "\n<IS>\n" in prompt:
            response = f"<IS>[MOCK_STATE_{h}]</IS><output>[MOCK_RESPONSE_{h}]</output>"
        else:
            tail = prompt[-60:] if isinstance(prompt, str) else prompt[-1]["content"][-60:]
            response = f"[MOCK_RESPONSE_{h}] answer based on: {tail!r}"
        for marker in stop or ():
            if marker in response:
                response = response[:response.index(marker) + len(marker)]
        latency_ms = (time.perf_counter() - t0) * 1000
        return GenerationResult(response=response, generation_latency_ms=latency_ms,
                                prompt_tokens=len(prompt_text.split()),
                                completion_tokens=len(response.split()))

    def extract_hidden_state(self, prompt: str, response: str, layer_index: int = -1) -> HiddenStateResult:
        t0 = time.perf_counter()
        seed = int(hashlib.sha256((_prompt_text(prompt) + response).encode()).hexdigest()[:8], 16)
        rng = np.random.default_rng(seed)
        vector = rng.normal(size=(self.hidden_dim,)).astype(np.float32)
        latency_ms = (time.perf_counter() - t0) * 1000
        return HiddenStateResult(vector=vector, extraction_latency_ms=latency_ms, layer_index=layer_index)


class QwenBackend(LLMBackend):
    def __init__(self, model_name, device="cpu", dtype="float32", quantization="none",
                 attn_implementation=None, adapter_path: Optional[str] = None,
                 adapter_sha256: Optional[str] = None, prompt_format: str = "chat"):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        if prompt_format not in ("raw", "chat"):
            raise ValueError(f"prompt_format must be 'raw' or 'chat', got {prompt_format!r}")
        self._torch = torch
        self.device = device
        self.prompt_format = prompt_format
        torch_dtype = {"float32": torch.float32, "float16": torch.float16,
                       "bfloat16": torch.bfloat16}[dtype]

        self.adapter_path = str(adapter_path) if adapter_path else None
        self.adapter_sha256 = None
        if self.adapter_path:
            weights = Path(self.adapter_path) / ADAPTER_WEIGHTS_FILE
            if not weights.is_file():
                raise FileNotFoundError(f"adapter weights not found: {weights}")
            self.adapter_sha256 = file_sha256(weights)
            if adapter_sha256 and adapter_sha256 != self.adapter_sha256:
                raise ValueError(f"adapter {weights} has sha256 {self.adapter_sha256}, "
                                 f"expected {adapter_sha256}")
        # The fine-tuned model must use the tokenizer saved with its adapter.
        self.tokenizer = AutoTokenizer.from_pretrained(self.adapter_path or model_name, use_fast=True)
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        kwargs = {"torch_dtype": torch_dtype}
        if attn_implementation:
            kwargs["attn_implementation"] = attn_implementation
        if quantization == "4bit":
            from transformers import BitsAndBytesConfig
            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16,
                bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True)
            kwargs["device_map"] = "auto"
        model = AutoModelForCausalLM.from_pretrained(model_name, **kwargs)
        if quantization != "4bit":
            model.to(device)
        if self.adapter_path:
            import peft
            from peft import PeftModel
            version = tuple(int(x) for x in peft.__version__.split(".")[:2])
            if version < MIN_PEFT_VERSION:
                raise RuntimeError(f"peft {peft.__version__} is too old; the adapter needs >= 0.22")
            model = PeftModel.from_pretrained(model, self.adapter_path)  # never merged into 4-bit weights
        self.model = model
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

    def _run_attention(self, n_tokens: int, fn):
        """Run one forward computation over `n_tokens` (the prompt for generation; prompt +
        response for hidden states) and return (result, attention kernel used).

        For grouped-query models with no attention mask, transformers asks SDPA for
        `enable_gqa=True`. On GPUs without FlashAttention (the Colab/Kaggle T4, sm75) the only
        SDPA kernel that accepts that is the math one, which materialises the full
        heads x n x n attention matrix, so long prompts run out of memory (MAB contexts, long AMA
        observations). Rules, on CUDA only:
          - n > LONG_SEQUENCE_TOKENS: memory-efficient kernel ("memory_efficient");
          - otherwise the default kernel ("default"); if that runs out of GPU memory, the call is
            retried once on the memory-efficient kernel ("memory_efficient_after_oom").
        The memory-efficient path expands the key/value heads (repeat_kv) and computes the same
        attention up to float rounding. Every result produced before these rules existed
        (prompts <= 5,611 tokens, none out of memory) would take the default path unchanged."""
        on_cuda = getattr(self.model.device, "type", "cpu") == "cuda"
        if not on_cuda:
            return fn(), None
        if n_tokens > LONG_SEQUENCE_TOKENS:
            with self._memory_efficient_attention():
                return fn(), "memory_efficient"
        oom = getattr(self._torch, "OutOfMemoryError", None) or self._torch.cuda.OutOfMemoryError
        try:
            return fn(), "default"
        except oom:
            pass                           # leave the except block so the failed tensors are freed
        self._torch.cuda.empty_cache()
        with self._memory_efficient_attention():
            return fn(), "memory_efficient_after_oom"

    @contextlib.contextmanager
    def _memory_efficient_attention(self):
        """SDPA without enable_gqa (K/V heads expanded), restricted to the memory-efficient and
        flash kernels; see _run_attention."""
        from torch.nn.attention import SDPBackend, sdpa_kernel
        import transformers.integrations.sdpa_attention as sdpa_mod
        original = getattr(sdpa_mod, "use_gqa_in_sdpa", None)
        if original is not None:
            sdpa_mod.use_gqa_in_sdpa = lambda *args, **kwargs: False
        try:
            with sdpa_kernel([SDPBackend.EFFICIENT_ATTENTION, SDPBackend.FLASH_ATTENTION]):
                yield
        finally:
            if original is not None:
                sdpa_mod.use_gqa_in_sdpa = original

    def _apply_chat(self, prompt):
        if self.prompt_format == "raw":
            if not isinstance(prompt, str):
                raise TypeError("raw prompt format expects the complete input as one string")
            return prompt
        messages = (prompt if isinstance(prompt, list)
                    else [{"role": "user", "content": prompt}])
        return self.tokenizer.apply_chat_template(
            messages,
            tokenize=False, add_generation_prompt=True)

    def _encode(self, text: str, **kwargs):
        # Raw inputs carry every token themselves (the SFT data was tokenized this way).
        return self.tokenizer(text, add_special_tokens=self.prompt_format != "raw", **kwargs)

    def _transformer(self):
        """The decoder stack without the LM head. For a PEFT model the LoRA layers live inside
        it (they are injected in place), so the adapter stays active."""
        get_base = getattr(self.model, "get_base_model", None)
        causal_lm = get_base() if get_base is not None else self.model
        return causal_lm.model

    def generate(self, prompt, max_new_tokens, temperature, stop=None):
        t0 = time.perf_counter()
        enc = self._encode(self._apply_chat(prompt), return_tensors="pt").to(self.model.device)
        do_sample = temperature > 0.0
        gen_kwargs = dict(max_new_tokens=max_new_tokens, do_sample=do_sample,
                          eos_token_id=self.tokenizer.eos_token_id,
                          pad_token_id=self.tokenizer.pad_token_id)
        # Avoid materializing vocabulary logits for every prompt position. This
        # matters for long-context prefill; generation only needs the final one.
        if self._supports_logits_to_keep:
            gen_kwargs["logits_to_keep"] = 1
        if do_sample:
            gen_kwargs["temperature"] = temperature
        if stop:
            gen_kwargs["stop_strings"] = list(stop)
            gen_kwargs["tokenizer"] = self.tokenizer
        def run():
            with self._inference_context(), self._torch.no_grad():
                return self.model.generate(**enc, **gen_kwargs)
        out, kernel = self._run_attention(int(enc["input_ids"].shape[1]), run)
        prompt_len = enc["input_ids"].shape[1]
        new_tokens = out[0][prompt_len:]
        response = self.tokenizer.decode(new_tokens, skip_special_tokens=True)
        if self.prompt_format == "raw":
            response = response.strip()   # as in SFT mem1_runtime.Mem1Generator.generate
        return GenerationResult(response, (time.perf_counter() - t0) * 1000,
                                prompt_tokens=int(prompt_len), completion_tokens=int(new_tokens.shape[0]),
                                attention_kernel=kernel)

    def extract_hidden_state(self, prompt, response, layer_index=-1):
        t0 = time.perf_counter()
        prompt_text = self._apply_chat(prompt)
        prompt_len = len(self._encode(prompt_text)["input_ids"])
        enc = self._encode(prompt_text + response, return_tensors="pt").to(self.model.device)
        def run():
            with self._inference_context(), self._torch.no_grad():
                # Call the decoder stack directly: the causal-LM wrapper would also produce
                # vocabulary logits for every position.
                return self._transformer()(**enc, output_hidden_states=False, use_cache=False)
        out, kernel = self._run_attention(int(enc["input_ids"].shape[1]), run)
        resp_hidden = out.last_hidden_state[0][prompt_len:]
        if resp_hidden.shape[0] == 0:
            resp_hidden = out.last_hidden_state[0, -1:]
        vec = resp_hidden.mean(dim=0).float().cpu().numpy()
        return HiddenStateResult(vec, (time.perf_counter() - t0) * 1000, layer_index, attention_kernel=kernel)


def build_backend(config):
    m = config["model"]
    if m.get("generation_backend") == "mock":
        return MockBackend()
    if m.get("generation_backend") == "vllm":
        # A vLLM OpenAI-compatible server holding the merged model; endpoint from the environment.
        from llm.vllm_backend import VllmBackend
        return VllmBackend.from_model_config(m)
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
        adapter_path=m.get("adapter_path"),
        adapter_sha256=m.get("adapter_sha256"),
        prompt_format=m.get("prompt_format", "chat"),
    )
