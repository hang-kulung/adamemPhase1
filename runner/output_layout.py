"""Single-folder output layout: every run lives in its own timestamped folder under outputs/.

    outputs/<benchmark>__<variant>[__mock]__<YYYYMMDD-HHMMSS>/
        run_info.json                 what ran: benchmark, variant, config, hash, model, backend, times
        <benchmark manifest>.json     frozen session/window/context/episode selection
        raw/<benchmark>/<session>/<strategy>/seed<seed>/   authoritative per-run artifacts
        processed/                    per-session strategy comparisons
        datasets/{read_mlp,write_mlp,importance_scorer}/   model-free label datasets
        experiments.sqlite            derived SQLite index
        analysis_*.txt|json           model-free analysis (where the runner writes it)

`benchmark` is the short name (locomo, adamem, mab, ama). `variant` is the config file name
without the `phase1_` and benchmark prefixes, so configs/phase1_mab_remote_sample.yaml gives
`remote_sample`. The folder is chosen AFTER the config hash is computed, so the hash (and the
run IDs derived from it) never depends on the timestamp, and `--output-dir` can point a resumed
run back at an existing folder.
"""
from __future__ import annotations

import contextlib
import json
import sys
import time
from pathlib import Path
from typing import Any, Optional

try:
    import fcntl
except ImportError:  # non-POSIX: no locking (strategies are then run one at a time)
    fcntl = None

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUTPUTS_ROOT = "outputs"
SHORT_NAMES = {"locomo": "locomo", "adamem": "adamem", "memoryagentbench": "mab", "ama_bench": "ama"}


def benchmark_short(name: str) -> str:
    return SHORT_NAMES.get(name, name)


def variant_from_config(config_path: Path | str, benchmark: str) -> str:
    stem = Path(config_path).stem
    stem = stem.removeprefix("phase1_")
    for prefix in {benchmark_short(benchmark), benchmark}:
        if stem.startswith(prefix + "_"):
            return stem[len(prefix) + 1:]
        if stem == prefix:
            return "default"
    return stem


def run_folder_name(benchmark: str, variant: str, mock: bool, timestamp: Optional[str] = None) -> str:
    timestamp = timestamp or time.strftime("%Y%m%d-%H%M%S")
    parts = [benchmark_short(benchmark), variant] + (["mock"] if mock else []) + [timestamp]
    return "__".join(parts)


def assign_output_paths(config: dict[str, Any], config_path: Path | str, *, mock: bool,
                        output_dir: Optional[str] = None, root: Path = ROOT,
                        timestamp: Optional[str] = None) -> Path:
    """Fill config["paths"] with concrete locations inside one run folder and return it.

    Call this after hashing the config. `output_dir` (relative to the project root or absolute)
    selects an explicit folder, e.g. to resume a run; otherwise a new timestamped folder under
    `paths.outputs_root` (default `outputs/`) is used.
    """
    paths = config.setdefault("paths", {})
    outputs_root = paths.get("outputs_root", DEFAULT_OUTPUTS_ROOT)
    if output_dir:
        run_dir = Path(output_dir)
        run_dir = run_dir if run_dir.is_absolute() else root / run_dir
    else:
        name = run_folder_name(config["benchmark"]["name"],
                               variant_from_config(config_path, config["benchmark"]["name"]), mock, timestamp)
        run_dir = root / outputs_root / name
    run_dir = run_dir.resolve()
    config["paths"] = {"outputs_root": outputs_root, "run_dir": str(run_dir),
                       "experiments_root": str(run_dir), "datasets_root": str(run_dir / "datasets"),
                       "db_path": str(run_dir / "experiments.sqlite")}
    return run_dir


def write_run_info(run_dir: Path, config: dict[str, Any], config_path: Path | str, config_hash: str,
                   *, mock: bool, status: str, extra: Optional[dict[str, Any]] = None) -> None:
    """Create or update run_info.json; `status` is started, completed, or failed.

    Strategies may run in parallel into one folder (e.g. RAG and Episodic on two GPUs), so the
    read-modify-write is done under an exclusive file lock."""
    Path(run_dir).mkdir(parents=True, exist_ok=True)
    with _locked(Path(run_dir) / ".run_info.lock"):
        _write_run_info(run_dir, config, config_path, config_hash, mock=mock, status=status, extra=extra)


@contextlib.contextmanager
def _locked(lock_path: Path):
    with open(lock_path, "a") as handle:
        if fcntl is not None:
            fcntl.flock(handle, fcntl.LOCK_EX)
        try:
            yield
        finally:
            if fcntl is not None:
                fcntl.flock(handle, fcntl.LOCK_UN)


def _write_run_info(run_dir: Path, config: dict[str, Any], config_path: Path | str, config_hash: str,
                    *, mock: bool, status: str, extra: Optional[dict[str, Any]] = None) -> None:
    path = Path(run_dir) / "run_info.json"
    info: dict[str, Any] = {}
    if path.exists():
        try:
            info = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            info = {}
    now = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    model = config.get("model", {})
    info.update({
        "benchmark": config["benchmark"]["name"],
        "variant": variant_from_config(config_path, config["benchmark"]["name"]),
        "config_file": str(Path(config_path).resolve().relative_to(ROOT))
        if Path(config_path).resolve().is_relative_to(ROOT) else str(config_path),
        "config_hash": config_hash,
        "mock": mock,
        "model": {k: model.get(k) for k in ("hf_name", "generation_backend", "device", "dtype", "quantization")},
        "embedding": config.get("embedding", {}).get("model"),
        "models_file": config.get("models_file"),
        "strategies": config.get("strategies"),
        "seeds": config.get("pilot", {}).get("seeds"),
        "command": " ".join(sys.argv),
        "status": status,
    })
    info.setdefault("started_at", now)
    if status != "started":
        info["finished_at"] = now
    if extra:
        info.update(extra)
    # One entry per runner invocation's strategy set, so strategies added to the same folder
    # one at a time (each on its own model) keep their own record; the top level shows the last.
    key = ",".join(config.get("strategies") or [])
    run = info.setdefault("runs", {}).setdefault(key, {})
    run.update({k: info[k] for k in ("config_hash", "command", "status")})
    run["model"] = {k: model.get(k) for k in ("hf_name", "agent_model", "adapter_path", "adapter_sha256",
                                              "prompt_format", "quantization", "generation_backend",
                                              "max_new_tokens")
                    if model.get(k) is not None}
    if key == "mem1":   # MEM1 has its own budget; model.max_new_tokens is the RAG/Episodic one
        run["model"]["max_new_tokens"] = config.get("mem1", {}).get("max_new_tokens")
    run.setdefault("started_at", now)
    if status != "started":
        run["finished_at"] = now
    if extra:
        run.update(extra)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(info, indent=2), encoding="utf-8")
    tmp.replace(path)
