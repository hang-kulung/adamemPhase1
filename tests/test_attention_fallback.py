"""QwenBackend._run_attention: kernel choice and the out-of-memory retry (no torch needed)."""
from contextlib import nullcontext
from types import SimpleNamespace

import pytest

from llm import qwen_wrapper
from llm.qwen_wrapper import QwenBackend


class FakeOOM(Exception):
    pass


def make_backend(device_type="cuda"):
    backend = object.__new__(QwenBackend)
    backend.model = SimpleNamespace(device=SimpleNamespace(type=device_type))
    backend.empty_cache_calls = 0

    def empty_cache():
        backend.empty_cache_calls += 1

    backend._torch = SimpleNamespace(OutOfMemoryError=FakeOOM, cuda=SimpleNamespace(empty_cache=empty_cache))
    backend.efficient_entered = 0

    def efficient():
        backend.efficient_entered += 1
        return nullcontext()

    backend._memory_efficient_attention = efficient
    return backend


def test_short_sequence_uses_default_kernel():
    b = make_backend()
    assert b._run_attention(100, lambda: "ok") == ("ok", "default")
    assert b.efficient_entered == 0


def test_long_sequence_uses_memory_efficient_kernel():
    b = make_backend()
    n = qwen_wrapper.LONG_SEQUENCE_TOKENS + 1
    assert b._run_attention(n, lambda: "ok") == ("ok", "memory_efficient")
    assert b.efficient_entered == 1


def test_out_of_memory_on_default_kernel_retries_once_memory_efficient():
    b = make_backend()
    calls = []

    def fn():
        calls.append(b.efficient_entered)
        if b.efficient_entered == 0:
            raise FakeOOM("CUDA out of memory")
        return "ok"

    assert b._run_attention(5000, fn) == ("ok", "memory_efficient_after_oom")
    assert calls == [0, 1] and b.empty_cache_calls == 1


def test_out_of_memory_on_memory_efficient_kernel_is_raised():
    b = make_backend()

    def fn():
        raise FakeOOM("CUDA out of memory")

    with pytest.raises(FakeOOM):
        b._run_attention(qwen_wrapper.LONG_SEQUENCE_TOKENS + 1, fn)
    with pytest.raises(FakeOOM):          # default kernel OOM, then the retry also OOM
        b._run_attention(100, fn)


def test_cpu_has_no_kernel_label():
    b = make_backend("cpu")
    assert b._run_attention(10**6, lambda: "ok") == ("ok", None)
