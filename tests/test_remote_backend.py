"""Remote backend protocol tests: the real server code runs in-process with
MockBackend, so no GPU, model download, or network beyond localhost is needed."""
from __future__ import annotations

import os
import sys
import threading
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from agents.rag.agent import SimpleEmbedder, build_embedder
from llm.qwen_wrapper import MockBackend, build_backend
from llm.remote_backend import (RemoteBackendError, RemoteClient, RemoteEmbedder, RemoteQwenBackend,
                                load_dotenv, model_spec_from_config)
from remote.qwen_server import ModelHost, serve

TOKEN = "test-token"
SPEC = {"hf_name": "Qwen/Qwen2.5-0.5B-Instruct", "device": "cpu", "dtype": "float32",
        "quantization": "none", "attn_implementation": "sdpa"}


@pytest.fixture(autouse=True)
def no_proxy_from_project_env(monkeypatch):
    # The project .env may route tailnet traffic through a proxy; the test server is on
    # localhost. A present-but-empty variable also stops load_dotenv from filling it in.
    monkeypatch.setenv("ADAMEM_REMOTE_PROXY", "")


@pytest.fixture()
def server():
    loads: list[dict] = []

    def llm_factory(spec):
        loads.append(spec)
        return MockBackend()

    host = ModelHost(llm_factory=llm_factory, embedder_factory=lambda name: SimpleEmbedder(384))
    srv = serve("127.0.0.1", 0, TOKEN, host)
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    url = f"http://127.0.0.1:{srv.server_address[1]}"
    yield url, loads
    srv.shutdown()
    srv.server_close()


def client(url, token=TOKEN):
    return RemoteClient(url=url, token=token, timeout_s=10, retries=0)


def test_generate_and_hidden_state_match_local_backend(server):
    url, loads = server
    remote, local = RemoteQwenBackend(SPEC, client(url)), MockBackend()
    assert remote.hidden_dim == local.hidden_dim
    for prompt in ("plain prompt", [{"role": "system", "content": "s"}, {"role": "user", "content": "u"}]):
        assert remote.generate(prompt, 16, 0.0).response == local.generate(prompt, 16, 0.0).response
        r = remote.extract_hidden_state(prompt, "an answer")
        assert r.vector.dtype == np.float32
        np.testing.assert_array_equal(r.vector, local.extract_hidden_state(prompt, "an answer").vector)
    assert len(loads) == 1, "same spec must not reload"


def test_new_spec_evicts_previous_model(server):
    url, loads = server
    RemoteQwenBackend(SPEC, client(url))
    RemoteQwenBackend({**SPEC, "hf_name": "Qwen/Qwen2.5-1.5B-Instruct"}, client(url))
    assert [s["hf_name"] for s in loads] == ["Qwen/Qwen2.5-0.5B-Instruct", "Qwen/Qwen2.5-1.5B-Instruct"]


def test_embedder_roundtrip(server):
    url, _ = server
    emb = RemoteEmbedder("BAAI/bge-small-en-v1.5", client(url))
    assert emb.dim == 384
    np.testing.assert_array_equal(emb.encode("hello"), SimpleEmbedder(384).encode("hello"))


def test_auth_and_errors(server):
    url, _ = server
    with pytest.raises(RemoteBackendError, match="401"):
        RemoteQwenBackend(SPEC, client(url, token="wrong"))
    assert client(url, token="wrong").health() == {"status": "ok", "auth": "token required for details"}
    assert client(url).health()["status"] == "ok"
    with pytest.raises(RemoteBackendError, match="409"):   # nothing loaded: never loads implicitly
        client(url).request("POST", "/generate", {"model": SPEC, "prompt": "x", "max_new_tokens": 1})
    RemoteQwenBackend(SPEC, client(url))
    with pytest.raises(RemoteBackendError, match="400"):
        client(url).request("POST", "/generate", {"model": SPEC})
    with pytest.raises(RemoteBackendError, match="400"):
        client(url).request("POST", "/load", {"model": {**SPEC, "bogus": 1}})
    with pytest.raises(RemoteBackendError, match="404"):
        client(url).request("POST", "/nope", {})


def test_proxy_gateway_errors_are_retried():
    """A 502 from an HTTP proxy (server unreachable) is retried, then reported as unreachable."""
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    hits = []

    class BadGateway(BaseHTTPRequestHandler):
        def do_GET(self):
            hits.append(self.path)
            self.send_response(502)
            self.send_header("Content-Length", "0")
            self.end_headers()

        def log_message(self, *args):
            pass

    srv = ThreadingHTTPServer(("127.0.0.1", 0), BadGateway)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        c = RemoteClient(url=f"http://127.0.0.1:{srv.server_address[1]}", token="x", timeout_s=5, retries=1)
        with pytest.raises(RemoteBackendError, match="failed after 2 attempts.*502 from proxy"):
            c.health()
        assert len(hits) == 2
    finally:
        srv.shutdown()
        srv.server_close()


def test_unreachable_server_raises():
    with pytest.raises(RemoteBackendError, match="failed after 1 attempts"):
        RemoteClient(url="http://127.0.0.1:9", token="x", timeout_s=2, retries=0).health()


def test_dotenv_and_config_dispatch(server, tmp_path, monkeypatch):
    url, _ = server
    env = tmp_path / ".env"
    env.write_text(f"# comment\nADAMEM_REMOTE_URL={url}\nexport ADAMEM_REMOTE_TOKEN='{TOKEN}'\n"
                   "ADAMEM_REMOTE_RETRIES=0 # inline\n")
    for k in ("ADAMEM_REMOTE_URL", "ADAMEM_REMOTE_TOKEN", "ADAMEM_REMOTE_RETRIES"):
        monkeypatch.delenv(k, raising=False)
    assert load_dotenv(env)["ADAMEM_REMOTE_TOKEN"] == TOKEN
    assert os.environ["ADAMEM_REMOTE_RETRIES"] == "0"
    monkeypatch.setenv("ADAMEM_REMOTE_URL", url)  # real env wins over .env
    assert load_dotenv(env) and os.environ["ADAMEM_REMOTE_URL"] == url

    backend = build_backend({"model": {**SPEC, "generation_backend": "remote"}})
    assert isinstance(backend, RemoteQwenBackend) and backend.spec == model_spec_from_config(SPEC)
    lazy = build_embedder({"model": "BAAI/bge-small-en-v1.5", "backend": "remote"})
    assert lazy._impl is None                         # no server call until the embedder is used
    assert lazy.dim == 384 and isinstance(lazy._impl, RemoteEmbedder)
    # --mock rewrites embedding.model to "hash"; that must still win over backend: remote.
    assert isinstance(build_embedder({"model": "hash", "backend": "remote"}), SimpleEmbedder)


ADAPTER_SPEC = {**SPEC, "name": "mem1_ft", "adapter_path": "weights/best_adapter",
                "adapter_sha256": "ab" * 32, "prompt_format": "raw"}
BASE_SPEC = {**SPEC, "name": "base", "prompt_format": "raw"}


def test_requests_for_another_model_are_refused_not_switched(server):
    url, loads = server
    RemoteQwenBackend(BASE_SPEC, client(url))
    with pytest.raises(RemoteBackendError, match="409"):
        client(url).request("POST", "/generate", {"model": ADAPTER_SPEC, "prompt": "x", "max_new_tokens": 1})
    with pytest.raises(RemoteBackendError, match="409"):
        client(url).request("POST", "/hidden_state", {"model": ADAPTER_SPEC, "prompt": "x", "response": "y"})
    assert [s["name"] for s in loads] == ["base"]


def test_validation_without_switch_and_explicit_switch(server):
    from llm.model_spec import ModelMismatchError
    url, loads = server
    RemoteQwenBackend(BASE_SPEC, client(url))
    with pytest.raises(ModelMismatchError, match="switch models first"):
        RemoteQwenBackend(ADAPTER_SPEC, client(url), switch=False)
    attached = RemoteQwenBackend(BASE_SPEC, client(url), switch=False)   # right model: attaches, no reload
    assert len(loads) == 1 and attached.generate("p<output>", 4, 0.0, stop=["</output>"]).response.endswith("</output>")
    RemoteQwenBackend(ADAPTER_SPEC, client(url), switch=True)            # explicit switch reloads
    assert [s["name"] for s in loads] == ["base", "mem1_ft"]
    health = client(url).health()
    assert health["loaded_model"]["adapter_sha256"] == "ab" * 32 and "mem1_ft" in health["loaded_model_description"]


def test_adapter_spec_needs_hash():
    from llm.model_spec import normalize_model_spec
    with pytest.raises(ValueError, match="adapter_sha256"):
        normalize_model_spec({**SPEC, "adapter_path": "weights/best_adapter"})
