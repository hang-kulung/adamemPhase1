"""Shared code for the per-agent entry points (entrypoints/mem1.py, rag.py, episodic.py).

Each entry point runs ONE agent on the model that agent needs:
    mem1     -> fine-tuned model (base Qwen2.5-7B + LoRA adapter)
    rag      -> plain base Qwen2.5-7B
    episodic -> plain base Qwen2.5-7B
(as configured in configs/agent_models.yaml). Before any model call it checks which model
the Colab server has loaded. If it is the wrong one it stops, unless switching is allowed
(`switch_model=True` / `--switch-model`), in which case the server reloads the right model.

Use from Python:
    from entrypoints import mem1
    mem1.check()                                  # which model is loaded vs needed
    mem1.run(sessions=[...], switch_model=True)   # TaskSession objects
    mem1.run(session_file="my_session.json")

Use from a terminal (from the repo root):
    python -m entrypoints.mem1 --check-model
    python -m entrypoints.mem1 --switch-model                    # built-in demo session
    python -m entrypoints.rag --session-file my_session.json
    python -m entrypoints.episodic --mock                        # no Colab, plumbing only
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from dataclasses import fields
from pathlib import Path
from typing import Any, Iterable, Optional, Sequence

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agents.base import MemoryAgent  # noqa: E402
from agents.episodic_v2.agent import VERSION as EPISODIC_VERSION  # noqa: E402
from agents.episodic_v2.agent import build_episodic_v2_agent, episodic_settings  # noqa: E402
from agents.episodic_v2.llm_cache import LLMCallCache  # noqa: E402
from agents.mem1.agent import MEM1Agent  # noqa: E402
from agents.mem1.contract import Mem1Contract  # noqa: E402
from agents.rag.agent import RAGAgent, SimpleEmbedder, build_embedder  # noqa: E402
from llm.agent_models import STRATEGIES, load_agent_models, spec_for_agent  # noqa: E402
from llm.model_spec import describe, same_model  # noqa: E402
from llm.qwen_wrapper import LLMBackend, MockBackend  # noqa: E402
from runner.experiment_runner import run_single  # noqa: E402
from schema.task_session import TaskSession, ToolReplayRecord, Turn  # noqa: E402

DEMO_SESSION = Path(__file__).resolve().parent / "demo_session.json"


# --- model check / switch --------------------------------------------------------------
def check_model(strategy: str, config_path: Optional[str | Path] = None) -> dict[str, Any]:
    """Compare the model loaded on the Colab server (or the vLLM server) with the one `strategy` needs."""
    from llm.remote_backend import RemoteClient
    config = load_agent_models(config_path)
    expected = spec_for_agent(config, strategy)
    if expected.get("serving") == "vllm":
        from llm.vllm_backend import VllmBackend, VllmBackendError
        try:
            VllmBackend.from_model_config(expected)
            match, detail = True, "vLLM server holds this merge"
        except VllmBackendError as exc:
            match, detail = False, str(exc)
        return {"strategy": strategy, "expected": expected, "loaded": None,
                "expected_description": describe(expected), "loaded_description": detail,
                "match": match, "server_busy": None}
    status = RemoteClient().health()
    loaded = status.get("loaded_model")
    return {"strategy": strategy, "expected": expected, "loaded": loaded,
            "expected_description": describe(expected), "loaded_description": describe(loaded),
            "match": same_model(loaded, expected), "server_busy": status.get("busy")}


def build_llm(strategy: str, config: dict[str, Any], *, mock: bool, switch_model: bool) -> LLMBackend:
    """Mock backend, or the Colab model after checking (or switching to) the right one."""
    if mock:
        return MockBackend()
    spec = spec_for_agent(config, strategy)
    if spec.get("serving") == "vllm":
        # Served by vLLM (merged fp16 weights, Kaggle 2x T4), not the Colab Transformers server:
        # nothing to switch; the backend refuses a server that holds another adapter.
        from llm.vllm_backend import VllmBackend
        backend = VllmBackend.from_model_config(spec)
        print(f"[{strategy}] model on vLLM: {describe(spec)}", flush=True)
        return backend
    from llm.remote_backend import RemoteQwenBackend
    backend = RemoteQwenBackend(spec, switch=switch_model)   # raises ModelMismatchError if wrong
    print(f"[{strategy}] model on Colab: {describe(spec)}", flush=True)
    return backend


def build_agent(strategy: str, llm: LLMBackend, embedder, config: dict[str, Any],
                benchmark: Optional[str] = None) -> MemoryAgent:
    a = config["agents"][strategy]
    if strategy == "mem1":
        contract_path = Path(a["contract_file"])
        contract = Mem1Contract.load(contract_path if contract_path.is_absolute() else ROOT / contract_path)
        return MEM1Agent(llm, a["is_state_max_tokens"], a["max_new_tokens"], a["temperature"],
                         contract=contract, benchmark=benchmark, model_key=a["model"],
                         query_max_new_tokens=a.get("query_max_new_tokens"),
                         ingest_framing=a.get("ingest_framing"))
    if strategy == "rag":
        return RAGAgent(llm, embedder, top_k=a["top_k"], max_new_tokens=a["max_new_tokens"],
                        temperature=a["temperature"], memory_order=a.get("memory_order", "rank"))
    if strategy == "episodic":
        return build_episodic_v2_agent(llm, embedder, episodic_settings(a), LLMCallCache(),
                                       a["max_new_tokens"], a["temperature"])
    raise ValueError(f"unknown strategy {strategy!r}; expected one of {STRATEGIES}")


# --- sessions ------------------------------------------------------------------------
def session_from_dict(data: dict[str, Any]) -> TaskSession:
    """Build a TaskSession from plain JSON (field names as in schema/task_session.py)."""
    turn_fields = {f.name for f in fields(Turn)}
    turns = []
    for t in data["turns"]:
        unknown = set(t) - turn_fields
        if unknown:
            raise ValueError(f"turn {t.get('turn_id')}: unknown fields {sorted(unknown)}")
        turns.append(Turn(**{"task_id": None, **t}))
    replays = {k: ToolReplayRecord(**v) for k, v in (data.get("tool_replays") or {}).items()}
    session = TaskSession(session_id=data["session_id"], benchmark=data.get("benchmark", "custom"),
                          task_type=data.get("task_type", "factual_recall"),
                          reward_type=data.get("reward_type", "dense"), turns=turns,
                          tool_replays=replays, metadata=data.get("metadata", {}))
    session.validate()
    return session


def load_sessions(path: str | Path) -> list[TaskSession]:
    """A JSON file holding one session object or a list of them."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return [session_from_dict(d) for d in (data if isinstance(data, list) else [data])]


# --- run -----------------------------------------------------------------------------
def run_agent(strategy: str, sessions: Optional[Sequence[TaskSession]] = None, *,
              session_file: Optional[str | Path] = None, seeds: Iterable[int] = (0,),
              mock: bool = False, switch_model: bool = False,
              output_dir: Optional[str | Path] = None, config_path: Optional[str | Path] = None,
              progress: bool = True) -> dict[str, Any]:
    """Run one agent over sessions (default: the built-in demo session).

    Writes outputs/agent_<strategy>[__mock]__<timestamp>/ (raw artifacts in the usual
    raw/<benchmark>/<session>/<strategy>/seed<seed>/ layout) and returns a summary."""
    if strategy not in STRATEGIES:
        raise ValueError(f"unknown strategy {strategy!r}")
    config = load_agent_models(config_path)
    if sessions is None:
        sessions = load_sessions(session_file or DEMO_SESSION)
    llm = build_llm(strategy, config, mock=mock, switch_model=switch_model)
    embedder = None
    if strategy in ("rag", "episodic"):
        embedder = SimpleEmbedder(384) if mock else build_embedder(config["embedding"])

    spec = None if mock else spec_for_agent(config, strategy)
    run_config = {"entrypoint": strategy, "agent_models": config, "agent": config["agents"][strategy],
                  "model": spec or {"generation_backend": "mock"}, "mock": mock,
                  "evaluation": {"judge_model": None}}
    if strategy == "episodic":
        run_config["_episodic_version"] = EPISODIC_VERSION
    config_hash = hashlib.sha256(json.dumps(run_config, sort_keys=True, default=str).encode()).hexdigest()[:8]
    stamp = time.strftime("%Y%m%d-%H%M%S")
    run_dir = Path(output_dir) if output_dir else (
        ROOT / "outputs" / "__".join([f"agent_{strategy}"] + (["mock"] if mock else []) + [stamp]))
    if run_dir.exists() and any(run_dir.iterdir()):
        raise FileExistsError(f"output folder {run_dir} already exists and is not empty")
    run_dir.mkdir(parents=True, exist_ok=True)

    results = []
    for session in sessions:
        for seed in seeds:
            result = run_single(session, strategy, seed,
                                lambda s, b=session.benchmark: build_agent(s, llm, embedder, config, b),
                                llm, run_dir, run_config, config_hash, progress=progress)
            results.append({"session_id": session.session_id, "seed": seed, **result})
            if progress:
                print(f"[{strategy}] {session.session_id} seed{seed}: {result['status']} "
                      f"success={result['task_success_rate']:.2f} accuracy={result['answer_accuracy']:.2f}",
                      flush=True)
    summary = {"strategy": strategy, "mock": mock, "model": describe(spec) if spec else "mock",
               "config_hash": config_hash, "run_dir": str(run_dir), "results": results,
               "command": " ".join(sys.argv), "finished_at": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    (run_dir / "run_info.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    if progress:
        print(f"[{strategy}] outputs: {run_dir}", flush=True)
    return summary


def cli(strategy: str, argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog=f"python -m entrypoints.{strategy}",
                                 description=f"Run the {strategy} agent on its Colab model.")
    ap.add_argument("--session-file", type=Path, help="TaskSession JSON (default: built-in demo session)")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--mock", action="store_true", help="mock model, hash embeddings; plumbing only")
    ap.add_argument("--switch-model", action="store_true",
                    help="if Colab holds another model, reload the one this agent needs")
    ap.add_argument("--check-model", action="store_true", help="only report loaded vs needed model")
    ap.add_argument("--output-dir", type=Path)
    ap.add_argument("--config", type=Path, help="agent/model config (default configs/agent_models.yaml)")
    args = ap.parse_args(argv)
    if args.check_model:
        status = check_model(strategy, args.config)
        print(f"needed : {status['expected_description']}\nloaded : {status['loaded_description']}\n"
              f"match  : {status['match']}")
        return 0 if status["match"] else 1
    run_agent(strategy, session_file=args.session_file, seeds=args.seeds, mock=args.mock,
              switch_model=args.switch_model, output_dir=args.output_dir, config_path=args.config)
    return 0
