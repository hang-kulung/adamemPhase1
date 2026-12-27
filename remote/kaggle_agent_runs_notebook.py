# %% [markdown]
# # AdaMem Phase 1: agent benchmark runs (Kaggle, 2x T4)
#
# Generated into a notebook and pushed by `scripts/kaggle_agent_runs.py`; do not edit on Kaggle.
#
# * Inputs (private datasets): `adamem-phase1-bundle` (code, configs, benchmark data, adapters) and
#   `adamem-phase1-progress` (`plan.json` + the results of earlier sessions, for resume).
# * `plan.serving == "transformers"` (RAG + Episodic): one AdaMem Qwen server
#   (`remote/qwen_server.py`, base Qwen2.5-7B 4-bit + BGE) per GPU, on localhost. RAG runs against
#   GPU 0 and Episodic against GPU 1 in parallel.
# * `plan.serving == "vllm"` (MEM1): the plan's adapter is merged into the fp16 base
#   (`remote/merge_adapter.py`, parity-checked), then one vLLM OpenAI server holds it on both GPUs
#   (tensor parallel 2, prefix caching). The driver runs many sessions at once against it.
# * Every step goes through the normal driver `scripts/run_agent_benchmarks.py` (same code path as
#   the Colab runs).
# * Every step runs with resume: finished sessions are reused, interrupted ones continue from
#   their turn checkpoints. Work stops at `plan.stop_after_hours` so the outputs can be packed
#   before Kaggle's 12 h session limit; the next session (pushed by the local script) continues.
# * Output: `/kaggle/working/outputs_<run>.tar.gz` (the outputs/ folders of this stamp),
#   `run_summary.json` and `logs/`.

# %%
# 1. Inputs, plan and working folders
import json, os, secrets, shutil, signal, subprocess, sys, tarfile, threading, time
from pathlib import Path

T0 = time.time()
INPUT, WORK = Path("/kaggle/input"), Path("/kaggle/working")
REPO = Path("/tmp/adamem")            # code + outputs/ (kept out of /kaggle/working; only the tarball is saved)
LOGS = WORK / "logs"
LOGS.mkdir(parents=True, exist_ok=True)


def locate(marker: str, archive: str) -> Path:
    """Directory holding `marker`: either Kaggle already extracted the archive, or we extract it."""
    hits = sorted(INPUT.rglob(marker))
    if hits:
        return hits[0].parent
    archives = sorted(INPUT.rglob(archive))
    if not archives:
        raise SystemExit(f"neither {marker} nor {archive} found under {INPUT}")
    dest = Path("/tmp/extract") / archive.split(".")[0]
    dest.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archives[0]) as tar:
        tar.extractall(dest)
    return next(dest.rglob(marker)).parent


bundle = locate("BUNDLE_MARKER", "bundle.tar.gz")
progress = locate("PROGRESS_MARKER", "progress.tar.gz")
plan = json.loads((progress / "plan.json").read_text())
print("plan:", json.dumps(plan, indent=1))

if REPO.exists():
    shutil.rmtree(REPO)
shutil.copytree(bundle, REPO, symlinks=False)
(REPO / "outputs").mkdir(exist_ok=True)
restored = 0
if (progress / "outputs").is_dir():
    shutil.copytree(progress / "outputs", REPO / "outputs", dirs_exist_ok=True)
    restored = sum(1 for _ in (REPO / "outputs").rglob("status.json"))
print(f"code in {REPO}; restored {restored} earlier strategy runs")

# %%
# 2. Model stack, base model, tokenizers and data caches
def sh(cmd: str) -> None:
    print("$", cmd, flush=True)
    subprocess.run(cmd, shell=True, check=True)


SERVING = plan.get("serving", "transformers")
if SERVING == "vllm":   # merge needs transformers + peft (>= 0.22 for the tag-token rows); vLLM comes after
    sh(f"{sys.executable} -m pip install -q --upgrade transformers 'peft==0.22.0' accelerate safetensors "
       "tiktoken nltk pyarrow pyyaml")
else:
    sh(f"{sys.executable} -m pip install -q 'peft==0.22.0' bitsandbytes accelerate sentence-transformers "
       "tiktoken nltk pyarrow pyyaml")
from huggingface_hub import snapshot_download  # noqa: E402

t = time.time()
snapshot_download("Qwen/Qwen2.5-7B", allow_patterns=["*.json", "*.safetensors", "*.txt"])
# AMA selection measures episodes with this tokenizer (local_files_only in benchmarks/ama_bench.py).
snapshot_download("Qwen/Qwen2.5-0.5B-Instruct", allow_patterns=["*.json", "*.txt"])
import nltk, tiktoken  # noqa: E402,E401

nltk.download("punkt", quiet=True)
nltk.download("punkt_tab", quiet=True)
tiktoken.encoding_for_model("gpt-4o-mini")
print(f"model + caches ready in {time.time() - t:.0f}s")
GPUS = [l for l in subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True).stdout.splitlines()
        if l.startswith("GPU")]
print("\n".join(GPUS))
assert GPUS, "no GPU: push with --accelerator NvidiaTeslaT4"

MERGED = Path("/tmp/merged_mem1")     # ~15 GB, outside /kaggle/working (not saved)
if SERVING == "vllm":
    t = time.time()
    sh(f"cd {REPO} && {sys.executable} remote/merge_adapter.py --adapter {plan['adapter_path']} --out {MERGED} "
       f"2>&1 | grep -v -E 'it/s]|s/it]' | tee -a {LOGS}/merge.log")
    assert (MERGED / "merge_meta.json").is_file(), "merge failed; see logs/merge.log"
    print(f"merged in {time.time() - t:.0f}s:", (MERGED / "merge_meta.json").read_text())
    sh(f"{sys.executable} -m pip install -q {plan.get('vllm_pip', 'vllm')}")   # brings its own torch
    sh(f"{sys.executable} -c \"import vllm, torch, transformers; print('vllm', vllm.__version__, '| torch', "
       f"torch.__version__, '| transformers', transformers.__version__)\" | tee -a {LOGS}/versions.log")

# %%
# 3. One Qwen server per GPU (base model + BGE), localhost only
import urllib.request  # noqa: E402

sys.path.insert(0, str(REPO))
from llm.agent_models import load_agent_models, model_spec  # noqa: E402

TOKEN = secrets.token_urlsafe(24)
SPEC = json.dumps(model_spec(load_agent_models(REPO / "configs/agent_models.yaml"), plan["model"], REPO))
EMBEDDER = plan.get("embedder", "BAAI/bge-small-en-v1.5")
servers: dict[int, subprocess.Popen] = {}
VLLM_PORT, VLLM_NAME = 8000, "mem1"


def start_vllm(eager: bool = False) -> None:
    """One vLLM OpenAI server on all GPUs (settings as in the SFT closed-loop evaluation)."""
    old = servers.get(0)
    if old is not None and old.poll() is None:
        os.killpg(old.pid, signal.SIGKILL)
        time.sleep(10)
    cmd = [sys.executable, "-m", "vllm.entrypoints.openai.api_server", "--model", str(MERGED),
           "--served-model-name", VLLM_NAME, "--dtype", "float16", "--tensor-parallel-size", str(len(GPUS)),
           "--max-model-len", str(plan.get("max_model_len", 10240)),
           "--gpu-memory-utilization", str(plan.get("gpu_util", 0.92)), "--enable-prefix-caching",
           "--disable-custom-all-reduce", "--generation-config", "vllm", "--seed", "0",
           "--host", "127.0.0.1", "--port", str(VLLM_PORT)] + (["--enforce-eager"] if eager else [])
    servers[0] = subprocess.Popen(cmd, cwd=REPO, stdout=open(LOGS / "vllm_server.log", "a"),
                                  stderr=subprocess.STDOUT, start_new_session=True,
                                  env={**os.environ, "PYTHONUNBUFFERED": "1"})
    t = time.time()
    while True:
        if servers[0].poll() is not None:
            raise RuntimeError(f"vLLM server exited ({servers[0].returncode}); see logs/vllm_server.log")
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{VLLM_PORT}/v1/models", timeout=20) as r:
                info = json.loads(r.read())["data"][0]
            print(f"[vllm] ready in {time.time() - t:.0f}s: {info['id']} max_model_len={info.get('max_model_len')}"
                  f"{' (eager)' if eager else ''}", flush=True)
            return
        except Exception:
            if time.time() - t > 2400:
                raise RuntimeError("vLLM server not ready after 40 min")
            time.sleep(15)


def health(port: int) -> dict:
    req = urllib.request.Request(f"http://127.0.0.1:{port}/health", headers={"Authorization": f"Bearer {TOKEN}"})
    with urllib.request.urlopen(req, timeout=20) as r:
        return json.loads(r.read())


def start_server(gpu: int) -> None:
    port = 8765 + gpu
    old = servers.get(gpu)
    if old is not None and old.poll() is None:
        os.killpg(old.pid, signal.SIGKILL)
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu), "ADAMEM_REMOTE_TOKEN": TOKEN, "PYTHONUNBUFFERED": "1",
           "ADAMEM_PRELOAD_SPEC": SPEC, "ADAMEM_PRELOAD_EMBEDDER": EMBEDDER,
           "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"}   # less fragmentation on long prompts
    servers[gpu] = subprocess.Popen([sys.executable, "remote/qwen_server.py", "--host", "127.0.0.1", "--port", str(port)],
                                    cwd=REPO, env=env, stdout=open(LOGS / f"server_gpu{gpu}.log", "a"),
                                    stderr=subprocess.STDOUT, start_new_session=True)
    t = time.time()
    while True:
        if servers[gpu].poll() is not None:
            raise RuntimeError(f"server on GPU {gpu} exited ({servers[gpu].returncode}); see logs/server_gpu{gpu}.log")
        try:
            h = health(port)
            print(f"[server] GPU {gpu} port {port}: {h['loaded_model_description']} "
                  f"({time.time() - t:.0f}s, {h['runtime']['gpu_allocated_mb']} MB)", flush=True)
            return
        except Exception:
            if time.time() - t > 1800:
                raise RuntimeError(f"server on GPU {gpu} not healthy after 30 min")
            time.sleep(10)


if SERVING == "vllm":
    N_GPU = 1                   # one server on both GPUs; one worker thread drives it
    try:
        start_vllm()
    except RuntimeError as exc:  # CUDA-graph capture can fail on T4; eager mode is the fallback
        print(f"[vllm] {exc}; retrying with --enforce-eager", flush=True)
        start_vllm(eager=True)
    start_server = lambda gpu: start_vllm(eager=True)   # noqa: E731  (restart after a crash)
else:
    N_GPU = min(len(GPUS), len(plan["strategies"]))
    for g in range(N_GPU):      # one at a time: limits the host-RAM peak while weights load
        start_server(g)

# %%
# 4. Run the plan until done or until the stop time
STOP_AT = T0 + float(plan["stop_after_hours"]) * 3600
status_lock = threading.Lock()
events: list[str] = []


def log(msg: str) -> None:
    line = f"[{time.strftime('%H:%M:%S')} +{(time.time() - T0) / 3600:.2f}h] {msg}"
    with status_lock:
        events.append(line)
        print(line, flush=True)


def run_step(gpu: int, strategy: str, step: dict) -> str:
    """One driver call (one strategy, the step's benchmarks); restarts a dead server up to 3 times."""
    port = 8765 + gpu
    cmd = [sys.executable, "scripts/run_agent_benchmarks.py", "--stamp", plan["stamp"], "--strategies", strategy,
           "--benchmarks", *step["benchmarks"]] + (["--full"] if step.get("full") else []) \
        + (["--variant", step["variant"]] if step.get("variant") else []) \
        + (["--mem1-ingest", step["mem1_ingest"]] if step.get("mem1_ingest") else [])
    env = {**os.environ, "ADAMEM_REMOTE_URL": f"http://127.0.0.1:{port}", "ADAMEM_REMOTE_TOKEN": TOKEN,
           "ADAMEM_REMOTE_PROXY": "", "PYTHONUNBUFFERED": "1", "CUDA_VISIBLE_DEVICES": ""}
    if SERVING == "vllm":
        cmd += ["--workers", str(plan.get("workers", 32))]
        env.update({"ADAMEM_VLLM_URL": f"http://127.0.0.1:{VLLM_PORT}", "ADAMEM_VLLM_MODEL": VLLM_NAME,
                    "ADAMEM_VLLM_TIMEOUT_S": str(plan.get("vllm_timeout_s", 3600))})
    log_name = f"driver_{strategy}" + (f"_{step['mem1_ingest']}" if step.get("mem1_ingest") else "")
    for attempt in range(4):
        log(f"GPU {gpu} {strategy}: {' '.join(cmd[2:])} (attempt {attempt + 1})")
        with open(LOGS / f"{log_name}.log", "a") as out:
            proc = subprocess.Popen(cmd, cwd=REPO, env=env, stdout=out, stderr=subprocess.STDOUT, start_new_session=True)
            while proc.poll() is None:
                time.sleep(20)
                if time.time() > STOP_AT:
                    os.killpg(proc.pid, signal.SIGTERM)
                    time.sleep(15)
                    if proc.poll() is None:
                        os.killpg(proc.pid, signal.SIGKILL)
                    proc.wait()
                    log(f"GPU {gpu} {strategy}: stopped at the session time limit")
                    return "stopped"
                if servers[gpu].poll() is not None:
                    os.killpg(proc.pid, signal.SIGKILL)
                    proc.wait()
                    log(f"GPU {gpu} {strategy}: server died; restarting it and resuming the step")
                    break
            else:
                log(f"GPU {gpu} {strategy}: step finished (exit {proc.returncode})")
                return "ok" if proc.returncode == 0 else "failed"
        try:
            start_server(gpu)
        except Exception as exc:
            log(f"GPU {gpu}: server restart failed: {exc}")
            return "server_failed"
    return "server_failed"


def worker(gpu: int, strategies: list[str], steps: list[dict]) -> None:
    for step in steps:
        for strategy in strategies:
            if run_step(gpu, strategy, step) in ("stopped", "server_failed"):
                return


if SERVING == "vllm" and plan.get("parallel_steps"):
    # independent steps (e.g. the two MEM1 ingest framings) share the one vLLM server at once
    jobs = [(0, plan["strategies"], [step]) for step in plan["steps"]]
else:
    jobs = [(g, plan["strategies"][g::N_GPU], plan["steps"]) for g in range(N_GPU)]
print("jobs:", [(g, s, [st.get("mem1_ingest") or st["benchmarks"] for st in steps]) for g, s, steps in jobs])
try:
    threads = [threading.Thread(target=worker, args=job) for job in jobs]
    for th in threads:
        th.start()
    for th in threads:
        th.join()
finally:
    for proc in servers.values():
        if proc.poll() is None:
            os.killpg(proc.pid, signal.SIGKILL)

# %%
# 5. Summary and packed outputs
from runner.agent_runs import agent_variant  # noqa: E402
from runner.output_layout import run_folder_name  # noqa: E402

SHORT = {"adamem": "adamem", "ama": "ama_bench", "mab": "memoryagentbench", "locomo": "locomo"}
expected = []
for step in plan["steps"]:
    variant = agent_variant(bool(step.get("full")), step.get("mem1_ingest") if "mem1" in plan["strategies"] else None,
                            step.get("variant"))
    for b in step["benchmarks"]:
        folder = run_folder_name(SHORT[b], variant, False, plan["stamp"])
        expected += [(folder, s) for s in plan["strategies"]]
statuses = {}
for folder, strategy in expected:
    try:
        info = json.loads((REPO / "outputs" / folder / "run_info.json").read_text())
        statuses[f"{folder}:{strategy}"] = info.get("runs", {}).get(strategy, {}).get("status")
    except (OSError, json.JSONDecodeError):
        statuses[f"{folder}:{strategy}"] = None
all_done = all(v == "completed" for v in statuses.values())
summary = {"run_index": plan.get("run_index"), "stamp": plan["stamp"], "hours": round((time.time() - T0) / 3600, 2),
           "all_done": all_done, "statuses": statuses, "events": events}
(WORK / "run_summary.json").write_text(json.dumps(summary, indent=2))
print(json.dumps({k: v for k, v in summary.items() if k != "events"}, indent=1))

folders = sorted(p for p in (REPO / "outputs").iterdir() if p.is_dir() and p.name.endswith("__" + plan["stamp"]))
archive = WORK / f"outputs_run{plan.get('run_index', 0):02d}.tar.gz"
t = time.time()
with tarfile.open(archive, "w:gz", compresslevel=3) as tar:
    for p in folders:
        tar.add(p, arcname=f"outputs/{p.name}")
print(f"packed {len(folders)} folders into {archive.name}: {archive.stat().st_size / 1e9:.2f} GB in {time.time() - t:.0f}s")
