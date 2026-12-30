#!/usr/bin/env python
"""Run the agent benchmark runs on Kaggle (2x T4), download them, and keep restarting.

One Kaggle notebook (built from remote/kaggle_agent_runs_notebook.py) runs everything with resume:
  * RAG + Episodic (plans full, smoke): one Qwen server per GPU on localhost; RAG on GPU 0 and
    Episodic on GPU 1 through scripts/run_agent_benchmarks.py.
  * MEM1 (plans mem1-pilot, mem1-full): the run-4 adapter merged into the fp16 base and served by
    vLLM on both GPUs; the driver runs many sessions at once (--workers).
It stops at plan.stop_after_hours (before Kaggle's 12 h session limit) and saves
outputs_runNN.tar.gz. This script:

    ship      pack code + data + adapter into the private dataset <user>/adamem-phase1-bundle,
              write plan.json + resume state into <user>/adamem-phase1-progress, push the notebook
    status    kernel status and weekly GPU quota
    fetch     download the latest kernel output and merge it into outputs/
    resume    upload the resume state (from outputs/) and push the notebook again
    loop      ship (unless already shipped), then: wait -> fetch -> resume ... until every run is
              completed, the GPU quota is nearly used up, or a session fails twice in a row

    python scripts/kaggle_agent_runs.py loop                      # the full plan (new stamp)
    python scripts/kaggle_agent_runs.py loop --smoke              # LoCoMo conv-26 only, short check
    python scripts/kaggle_agent_runs.py ship --new --plan mem1-pilot
                                                                  # MEM1 pilot, both ingest framings
    python scripts/kaggle_agent_runs.py ship --new --plan mem1-full --mem1-ingest tool_result
    python scripts/kaggle_agent_runs.py ship --new --plan mab512-pilot
    python scripts/kaggle_agent_runs.py ship --new --plan mab512-pilot-mem1 --stamp <stamp of the line above>
                                                                  # MAB 512-token pilot, both prompt arms
    python scripts/kaggle_agent_runs.py ship --new --plan mab512-full
    python scripts/kaggle_agent_runs.py ship --new --plan mab512-full-mem1 --track mem1
                                                                  # MAB 512-token arm A1, all contexts, as two
                                                                  # notebooks at the same time
    python scripts/kaggle_agent_runs.py status [--track mem1]

`--track NAME` is a second, independent notebook: its own kernel, progress dataset and state file
(<name>-NAME, state_NAME.json); the code bundle is shared. Pass it to every command for that notebook.
Two tracks use different stamps, so fetching one never touches the folders of the other.

The resume state sent back to Kaggle is small: for a finished strategy run only status.json,
config.json and metrics.json (enough for the runner to reuse it); unfinished runs go in full so
they continue from their turn checkpoints. Downloaded results merge into
outputs/<benchmark>__<variant>__<stamp>/ exactly as the Colab runs did. State: remote/runs/kaggle/.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
STATE_DIR = ROOT / "remote" / "runs" / "kaggle"
STATE_PATH = STATE_DIR / "state.json"
NOTEBOOK_SRC = ROOT / "remote" / "kaggle_agent_runs_notebook.py"
KAGGLE = os.environ.get("KAGGLE_CLI") or shutil.which("kaggle") or str(Path.home() / "ClaudePython/bin/kaggle")
BUNDLE_SLUG, PROGRESS_SLUG, KERNEL_SLUG = "adamem-phase1-bundle", "adamem-phase1-progress", "adamem-phase1-agent-runs"
KERNEL_TITLE = "AdaMem Phase1 Agent Runs"
BUNDLE_STATE_PATH = STATE_PATH        # hash of the uploaded bundle, shared by all tracks


def use_track(name: str | None) -> None:
    global STATE_PATH, PROGRESS_SLUG, KERNEL_SLUG, KERNEL_TITLE
    if name:
        if not re.fullmatch(r"[a-z0-9]+", name):
            raise SystemExit("--track: lower-case letters and digits only")
        STATE_PATH = STATE_DIR / f"state_{name}.json"
        PROGRESS_SLUG, KERNEL_SLUG = f"{PROGRESS_SLUG}-{name}", f"{KERNEL_SLUG}-{name}"
        KERNEL_TITLE = f"{KERNEL_TITLE} {name}"


CODE_DIRS = ["agents", "benchmarks", "comparison", "configs", "db", "entrypoints", "evaluator", "labeling", "llm",
             "logging_", "remote", "runner", "schema", "scripts", "tools", "weights/best_adapter",
             "weights/best_adapter_run04"]
SKIP_PARTS = {"__pycache__", "runs", ".pytest_cache"}
SKIP_SUFFIXES = {".pyc", ".sqlite", ".ipynb"}
SKIP_NAMES = {"Accurate_Retrieval.parquet", "Long_Range_Understanding.parquet", "Test_Time_Learning.parquet",
              ".env", "remote.env"}   # unused MAB splits; never ship env files

FULL_PLAN = {"strategies": ["rag", "episodic"], "model": "qwen25_7b_base",
             "steps": [{"full": False, "benchmarks": ["adamem"]},                         # AdaMem pilot (pairs with MEM1)
                       {"full": True, "benchmarks": ["ama", "mab", "locomo", "adamem"]}],  # whole benchmarks
             "stop_after_hours": 11.0}
SMOKE_PLAN = {**FULL_PLAN, "steps": [{"full": False, "benchmarks": ["locomo"]}], "stop_after_hours": 1.0}
# MEM1 (SFT run 4) on vLLM: the adapter is merged into the fp16 base and served on both GPUs.
_MEM1 = {"strategies": ["mem1"], "model": "mem1_run04", "serving": "vllm",
         "adapter_path": "weights/best_adapter_run04", "workers": 48, "max_model_len": 10240,
         "gpu_util": 0.92, "vllm_pip": "vllm==0.35.0"}   # the version of the SFT closed-loop eval (T4-tested)
# Pilot: the Nov 30 MEM1 pilot subset (configs/phase1_<b>_agents.yaml) in both ingest framings,
# run side by side against the one server.
MEM1_PILOT_PLAN = {**_MEM1, "parallel_steps": True, "stop_after_hours": 4.0,
                   "steps": [{"full": False, "benchmarks": ["locomo", "mab", "ama", "adamem"], "mem1_ingest": f}
                             for f in ("tool_result", "user_observation")]}

# MAB with 512-token chunks (docs/MAB_CHUNK512_EVAL_PLAN.md), pilot session only: arm A1 (default
# prompt) then arm A2 (serial_rule_v1). RAG/Episodic and MEM1 need different servers, so they are two
# notebook sessions; `--stamp` puts MEM1 into the folders of the first one.
_MAB512_STEPS = [{"variant": v, "benchmarks": ["mab"]}
                 for v in ("agents_chunk512_pilot", "agents_chunk512_serial_pilot")]
MAB512_PILOT_PLAN = {**FULL_PLAN, "steps": _MAB512_STEPS, "stop_after_hours": 4.0}
MAB512_PILOT_MEM1_PLAN = {**_MEM1, "stop_after_hours": 3.0,
                          "steps": [{**step, "mem1_ingest": "tool_result"} for step in _MAB512_STEPS]}

# Arm A1 on all four contexts, as two notebooks at the same time. MEM1 took 2 h for the 12-chunk pilot
# session (~75 s per ingest at the cap, ~66 s per question); a 65-chunk session needs 3-4 h or more.
_MAB512_FULL = {"variant": "agents_chunk512", "benchmarks": ["mab"]}
MAB512_FULL_PLAN = {**FULL_PLAN, "steps": [_MAB512_FULL], "stop_after_hours": 6.0}
MAB512_FULL_MEM1_PLAN = {**_MEM1, "stop_after_hours": 11.0, "vllm_timeout_s": 900,
                         "steps": [{**_MAB512_FULL, "mem1_ingest": "tool_result"}]}

# Episodic v2 pilot: one sample per benchmark, each already run with the previous Episodic version.
EPI2_PILOT_PLAN = {**FULL_PLAN, "strategies": ["episodic"], "stop_after_hours": 2.5,
                   "steps": [{"full": False, "benchmarks": ["locomo", "ama"]},
                             {"variant": "agents_s005", "benchmarks": ["adamem"]},
                             {"variant": "agents_chunk512_pilot", "benchmarks": ["mab"]}]}

# The same four samples with the round 1 changes (configs/agent_models_epi2_r1.yaml).
EPI2_ROUND1_PLAN = {**EPI2_PILOT_PLAN, "steps": [{"variant": "agents_epi2_r1",
                                                  "benchmarks": ["locomo", "ama", "adamem", "mab"]}]}

# Round 2 on the same samples (configs/agent_models_epi2_r2.yaml). RAG runs too: it gets the same
# oldest-first order, and has no ratings, so RAG against its earlier run shows the effect of the order alone.
EPI2_ROUND2_PLAN = {**EPI2_PILOT_PLAN, "strategies": ["rag", "episodic"],
                    "steps": [{"variant": "agents_epi2_r2", "benchmarks": ["locomo", "ama", "adamem", "mab"]}]}


def mem1_full_plan(framing: str) -> dict:
    """Whole benchmarks, one framing (chosen from the pilot)."""
    return {**_MEM1, "stop_after_hours": 11.0,
            "steps": [{"full": True, "benchmarks": ["locomo", "ama", "mab", "adamem"], "mem1_ingest": framing}]}


def plan_for(args) -> dict:
    if args.plan == "mem1-full" and not args.mem1_ingest:
        raise SystemExit("--plan mem1-full needs --mem1-ingest tool_result|user_observation")
    return {"full": FULL_PLAN, "smoke": SMOKE_PLAN, "mem1-pilot": MEM1_PILOT_PLAN,
            "mab512-pilot": MAB512_PILOT_PLAN, "mab512-pilot-mem1": MAB512_PILOT_MEM1_PLAN,
            "epi2-pilot": EPI2_PILOT_PLAN, "epi2-round1": EPI2_ROUND1_PLAN,
            "epi2-round2": EPI2_ROUND2_PLAN, "mab512-full": MAB512_FULL_PLAN, "mab512-full-mem1": MAB512_FULL_MEM1_PLAN,
            "mem1-full": mem1_full_plan(args.mem1_ingest) if args.plan == "mem1-full" else None}[
        "smoke" if args.smoke else args.plan]


# --- helpers -------------------------------------------------------------------
def kaggle(*args: str, capture: bool = True, check: bool = True) -> str:
    proc = subprocess.run([KAGGLE, *args], capture_output=capture, text=True)
    if check and proc.returncode != 0:
        raise RuntimeError(f"kaggle {' '.join(args)} failed ({proc.returncode}): "
                           f"{(proc.stderr or '')[-1500:]}{(proc.stdout or '')[-1500:]}")
    return (proc.stdout or "") + (proc.stderr or "")


def say(msg: str) -> None:
    print(f"[kaggle {time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}", flush=True)


def username() -> str:
    if os.environ.get("KAGGLE_USERNAME"):
        return os.environ["KAGGLE_USERNAME"]
    m = re.search(r"username:\s*(\S+)", kaggle("config", "view"))
    if not m:
        raise SystemExit("cannot find the Kaggle username (kaggle config view)")
    return m.group(1)


def read_state() -> dict:
    return json.loads(STATE_PATH.read_text()) if STATE_PATH.exists() else {}


def write_state(state: dict) -> None:
    """Merge into the saved state (helpers update it from different copies of the dict)."""
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    merged = {**read_state(), **state}
    merged["datasets_created"] = sorted(set(read_state().get("datasets_created", []))
                                        | set(state.get("datasets_created", [])))
    STATE_PATH.write_text(json.dumps(merged, indent=2))


def dataset_exists(ref: str) -> bool:
    return kaggle("datasets", "status", ref, check=False).strip().lower() in ("ready", "pending", "running")


def wait_dataset(ref: str, version_before: int | None, timeout_s: int = 3600) -> None:
    t = time.time()
    while time.time() - t < timeout_s:
        out = kaggle("datasets", "status", ref, "--format", "json", check=False)
        try:
            info = json.loads(out[out.index("{"):])
        except ValueError:
            info = {"status": out.strip()}
        status = str(info.get("status", "")).lower()
        version = info.get("current_version_number") or info.get("currentVersionNumber")
        if "403" in status or "404" in status:     # a new dataset is invisible while it is processed
            time.sleep(30)
            continue
        if "ready" in status and (version_before is None or (version or 0) > version_before):
            say(f"dataset {ref} ready (version {version})")
            return
        if "error" in status:
            raise RuntimeError(f"dataset {ref} failed to process: {out.strip()}")
        time.sleep(20)
    raise RuntimeError(f"dataset {ref} not ready after {timeout_s}s")


def dataset_version(ref: str) -> int | None:
    out = kaggle("datasets", "status", ref, "--format", "json", check=False)
    try:
        info = json.loads(out[out.index("{"):])
        return info.get("current_version_number") or info.get("currentVersionNumber")
    except ValueError:
        return None


def publish_dataset(folder: Path, ref: str, title: str, message: str) -> None:
    (folder / "dataset-metadata.json").write_text(json.dumps(
        {"title": title, "id": ref, "licenses": [{"name": "other"}]}, indent=1))
    state = read_state()
    if dataset_exists(ref) or ref in state.get("datasets_created", []):
        before = dataset_version(ref)
        say(f"uploading new version of {ref}")
        kaggle("datasets", "version", "-p", str(folder), "-m", message, "-r", "skip", "-q")
        wait_dataset(ref, before)
    else:
        say(f"creating private dataset {ref}")
        out = kaggle("datasets", "create", "-p", str(folder), "-r", "skip", "-q", check=False)
        if "error" in out.lower() and "already in use" not in out:
            raise RuntimeError(f"dataset create failed: {out.strip()[-800:]}")
        state = read_state()
        state["datasets_created"] = sorted(set(state.get("datasets_created", [])) | {ref})
        write_state(state)
        wait_dataset(ref, None)


def add_tree(tar: tarfile.TarFile, src: Path, arc: str) -> None:
    for path in sorted(src.rglob("*")):
        rel = path.relative_to(src)
        if path.is_dir() or SKIP_PARTS & set(rel.parts) or path.suffix in SKIP_SUFFIXES or path.name in SKIP_NAMES:
            continue
        tar.add(path, arcname=f"{arc}/{rel}")


# --- bundle (code + data + adapter) ----------------------------------------------
def build_bundle(folder: Path) -> str:
    folder.mkdir(parents=True, exist_ok=True)
    archive = folder / "bundle.tar.gz"
    marker = folder / "BUNDLE_MARKER"
    marker.write_text("AdaMem Phase 1 code bundle\n")
    with tarfile.open(archive, "w:gz") as tar:
        tar.add(marker, arcname="adamem_bundle/BUNDLE_MARKER")
        for d in CODE_DIRS:
            add_tree(tar, ROOT / d, f"adamem_bundle/{d}")
    marker.unlink()
    # Digest over the archived file contents (not the gzip bytes, which carry timestamps).
    h = hashlib.sha256()
    with tarfile.open(archive) as tar:
        for m in sorted(tar.getmembers(), key=lambda m: m.name):
            if m.isfile():
                h.update(m.name.encode())
                h.update(tar.extractfile(m).read())
    say(f"bundle {archive.stat().st_size / 1e6:.0f} MB, sha256 {h.hexdigest()[:12]}")
    return h.hexdigest()


def ship_bundle(state: dict, user: str) -> None:
    folder = STATE_DIR / "bundle"
    shutil.rmtree(folder, ignore_errors=True)
    digest = build_bundle(folder)
    uploaded = json.loads(BUNDLE_STATE_PATH.read_text()) if BUNDLE_STATE_PATH.exists() else {}
    if uploaded.get("bundle_sha256") == digest:
        say("bundle unchanged; not re-uploading")
        return
    publish_dataset(folder, f"{user}/{BUNDLE_SLUG}", "adamem-phase1-bundle", "code/data/adapter update")
    state["bundle_sha256"] = digest
    write_state(state)
    if BUNDLE_STATE_PATH != STATE_PATH:
        BUNDLE_STATE_PATH.write_text(json.dumps({**uploaded, "bundle_sha256": digest}, indent=2))


# --- progress (plan + resume state) ----------------------------------------------
def stamp_folders(stamp: str) -> list[Path]:
    return sorted(p for p in (ROOT / "outputs").glob(f"*__{stamp}") if p.is_dir())


def add_resume_state(tar: tarfile.TarFile, folder: Path) -> tuple[int, int]:
    reused = partial = 0
    for path in sorted(folder.iterdir()):
        if path.is_file():
            tar.add(path, arcname=f"adamem_progress/outputs/{folder.name}/{path.name}")
    for sub in ("logs", "cache"):          # cache: MEM1 response cache, so resumed AdaMem tasks reuse it
        if (folder / sub).is_dir():
            tar.add(folder / sub, arcname=f"adamem_progress/outputs/{folder.name}/{sub}")
    for status_path in sorted(folder.glob("raw/*/*/*/seed*/status.json")):
        run = status_path.parent
        arc = f"adamem_progress/outputs/{folder.name}/{run.relative_to(folder)}"
        status = json.loads(status_path.read_text()).get("status")
        if status == "EVALUATED":
            for name in ("status.json", "config.json", "metrics.json"):
                tar.add(run / name, arcname=f"{arc}/{name}")
            reused += 1
        else:
            tar.add(run, arcname=arc)
            partial += 1
    return reused, partial


def ship_progress(state: dict, user: str) -> None:
    folder = STATE_DIR / "progress"
    shutil.rmtree(folder, ignore_errors=True)
    folder.mkdir(parents=True)
    plan = {**state["plan"], "stamp": state["stamp"], "run_index": state.get("run_index", 0) + 1}
    (folder / "plan.json").write_text(json.dumps(plan, indent=1))
    (folder / "PROGRESS_MARKER").write_text("AdaMem Phase 1 resume state\n")
    reused = partial = 0
    with tarfile.open(folder / "progress.tar.gz", "w:gz") as tar:
        tar.add(folder / "PROGRESS_MARKER", arcname="adamem_progress/PROGRESS_MARKER")
        tar.add(folder / "plan.json", arcname="adamem_progress/plan.json")
        for f in stamp_folders(state["stamp"]):
            r, p = add_resume_state(tar, f)
            reused, partial = reused + r, partial + p
    (folder / "PROGRESS_MARKER").unlink()
    say(f"resume state: {reused} finished runs (stubs), {partial} unfinished runs (full), "
        f"{(folder / 'progress.tar.gz').stat().st_size / 1e6:.1f} MB; run {plan['run_index']}")
    publish_dataset(folder, f"{user}/{PROGRESS_SLUG}", PROGRESS_SLUG, f"resume state run {plan['run_index']}")


# --- notebook + push -----------------------------------------------------------
def build_notebook(path: Path) -> None:
    """Percent-format script -> .ipynb (cells split on '# %%')."""
    cells = []
    for chunk in re.split(r"^# %%", NOTEBOOK_SRC.read_text(), flags=re.M)[1:]:
        header, _, body = chunk.partition("\n")
        if header.strip() == "[markdown]":
            text = "\n".join(l[2:] if l.startswith("# ") else l.lstrip("#") for l in body.strip().splitlines())
            cells.append({"cell_type": "markdown", "metadata": {}, "source": text.splitlines(True)})
        else:
            cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                          "source": body.strip("\n").splitlines(True)})
    nb = {"cells": cells, "nbformat": 4, "nbformat_minor": 5,
          "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
                       "language_info": {"name": "python"}}}
    path.write_text(json.dumps(nb, indent=1))


def push_kernel(state: dict, user: str) -> None:
    folder = STATE_DIR / "kernel"
    shutil.rmtree(folder, ignore_errors=True)
    folder.mkdir(parents=True)
    build_notebook(folder / "adamem_agent_runs.ipynb")
    (folder / "kernel-metadata.json").write_text(json.dumps({
        "id": f"{user}/{KERNEL_SLUG}", "title": KERNEL_TITLE, "code_file": "adamem_agent_runs.ipynb",
        "language": "python", "kernel_type": "notebook", "is_private": True, "enable_gpu": True,
        "enable_tpu": False, "enable_internet": True,
        "dataset_sources": [f"{user}/{BUNDLE_SLUG}", f"{user}/{PROGRESS_SLUG}"],
        "competition_sources": [], "kernel_sources": [], "model_sources": []}, indent=1))
    out = kaggle("kernels", "push", "-p", str(folder), "--accelerator", "NvidiaTeslaT4")
    say("pushed: " + " ".join(out.split())[-300:])
    state["run_index"] = state.get("run_index", 0) + 1
    state["pushed_at"] = time.time()
    state["fetched"] = False
    write_state(state)


def kernel_status(user: str) -> str:
    out = kaggle("kernels", "status", f"{user}/{KERNEL_SLUG}", check=False)
    m = re.search(r'status "?([A-Za-z_.]+)"?', out)
    return (m.group(1) if m else out.strip()).split(".")[-1].lower()


def gpu_quota_left() -> float | None:
    out = kaggle("quota", "-v", check=False)
    for line in out.splitlines():
        if line.startswith("GPU"):
            try:
                return float(line.split(",")[2].rstrip("h"))
            except (IndexError, ValueError):
                return None
    return None


# --- fetch + merge ---------------------------------------------------------------
def fetch(state: dict, user: str) -> dict | None:
    dest = STATE_DIR / "downloads" / f"{state['stamp']}_run{state['run_index']:02d}"
    shutil.rmtree(dest, ignore_errors=True)
    dest.mkdir(parents=True)
    say(f"downloading kernel output to {dest.relative_to(ROOT)}")
    kaggle("kernels", "output", f"{user}/{KERNEL_SLUG}", "-p", str(dest), "-o", "-q")
    summary_path = next(dest.rglob("run_summary.json"), None)
    summary = json.loads(summary_path.read_text()) if summary_path else None
    for archive in sorted(dest.rglob("outputs_run*.tar.gz")):
        staging = dest / "extract"
        with tarfile.open(archive) as tar:
            tar.extractall(staging, **({"filter": "data"} if hasattr(tarfile, "data_filter") else {}))
        merged = 0
        for folder in sorted((staging / "outputs").iterdir()):
            shutil.copytree(folder, ROOT / "outputs" / folder.name, dirs_exist_ok=True)
            merged += 1
        shutil.rmtree(staging)
        archive.unlink()          # merged; keep only logs + summary in downloads/
        say(f"merged {merged} folders from {archive.name} into outputs/")
    state["fetched"] = True
    write_state(state)
    if summary:
        say(f"run {summary.get('run_index')}: {summary.get('hours')} h, all_done={summary.get('all_done')}; "
            + ", ".join(f"{k}={v}" for k, v in summary.get("statuses", {}).items()))
    else:
        say("no run_summary.json in the output (the notebook failed before the end; see the downloaded log)")
    return summary


# --- commands --------------------------------------------------------------------
def cmd_ship(args, state: dict, user: str) -> None:
    if not state.get("stamp") or args.new:
        plan = plan_for(args)
        state = {"stamp": args.stamp or time.strftime("%Y%m%d-%H%M%S"), "plan": plan, "plan_name": args.plan,
                 "bundle_sha256": state.get("bundle_sha256"), "pushed_at": None,
                 # Same stamp again: keep counting, so fetch does not overwrite the earlier session's download.
                 "run_index": state.get("run_index", 0) if args.stamp and args.stamp == state.get("stamp") else 0,
                 "fetched": False}
        STATE_PATH.write_text(json.dumps({**read_state(), **state}, indent=2))   # replace, not merge, the plan
        say(f"new stamp {state['stamp']} ({'smoke' if args.smoke else args.plan} plan)")
    ship_bundle(state, user)
    ship_progress(state, user)
    push_kernel(state, user)


def cmd_resume(args, state: dict, user: str) -> None:
    ship_bundle(state, user)
    ship_progress(state, user)
    push_kernel(state, user)


TERMINAL = ("complete", "error", "cancelacknowledged", "cancelrequested", "cancelled")


def wait_kernel(user: str, poll_s: int, pushed_at: float) -> str:
    """Wait for the pushed version to finish. Right after a push the status can still show the
    previous version's end state, so a terminal status counts only once the new version has been
    seen queued/running, or 15 minutes after the push."""
    last, seen_active = None, False
    while True:
        status = kernel_status(user)
        if status != last:
            say(f"kernel status: {status}")
            last = status
        if status in ("queued", "running"):
            seen_active = True
        elif status in TERMINAL and (seen_active or time.time() - pushed_at > 900):
            return status
        time.sleep(poll_s if seen_active else 30)


def cmd_loop(args, state: dict, user: str) -> None:
    if not state.get("stamp") or args.new:
        cmd_ship(args, state, user)
        state = read_state()
    elif not state.get("pushed_at"):
        cmd_resume(args, state, user)
        state = read_state()
    failures = 0
    while True:
        status = wait_kernel(user, args.poll, state.get("pushed_at", 0))
        summary = fetch(state, user) if not state.get("fetched") else None
        state = read_state()
        if summary and summary.get("all_done"):
            say(f"ALL DONE: every planned run completed (stamp {state['stamp']})")
            return
        progressed = bool(summary) and status == "complete"
        failures = 0 if progressed else failures + 1
        if failures >= 2:
            say(f"STOP: two sessions in a row ended without progress (last status {status}); needs a look")
            return
        left = gpu_quota_left()
        say(f"GPU quota left: {left} h")
        if left is not None and left < args.min_quota:
            say(f"STOP: GPU quota below {args.min_quota} h; continue after the weekly refresh with "
                "`python scripts/kaggle_agent_runs.py loop`")
            return
        if left is not None and left < state["plan"]["stop_after_hours"] + 0.5:
            state["plan"] = {**state["plan"], "stop_after_hours": max(0.5, left - 0.75)}
            write_state(state)
            say(f"shortening the next session to {state['plan']['stop_after_hours']:.2f} h to fit the quota")
        cmd_resume(args, state, user)
        state = read_state()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=("ship", "status", "fetch", "resume", "loop"))
    ap.add_argument("--smoke", action="store_true", help="with a new stamp: LoCoMo conv-26 only (short check)")
    ap.add_argument("--plan", choices=("full", "smoke", "mem1-pilot", "mem1-full", "mab512-pilot",
                                           "mab512-pilot-mem1", "mab512-full", "mab512-full-mem1",
                                           "epi2-pilot", "epi2-round1", "epi2-round2"),
                    default="full",
                    help="with a new stamp: what to run (default: RAG + Episodic whole benchmarks)")
    ap.add_argument("--mem1-ingest", choices=("tool_result", "user_observation"),
                    help="ingest framing for --plan mem1-full")
    ap.add_argument("--new", action="store_true", help="start a new stamp even if one is in progress")
    ap.add_argument("--stamp", help="with --new: use this stamp, to add strategies to its folders (fetch them first)")
    ap.add_argument("--track", help="a second, independent notebook with its own state (e.g. mem1)")
    ap.add_argument("--poll", type=int, default=300, help="seconds between kernel status checks (loop)")
    ap.add_argument("--min-quota", type=float, default=1.5, help="stop when less GPU quota (hours) is left")
    args = ap.parse_args()
    if args.stamp and not args.new:
        ap.error("--stamp needs --new")
    use_track(args.track)
    user = username()
    state = read_state()
    if args.command == "status":
        say(f"state: stamp {state.get('stamp')}, run {state.get('run_index')}, fetched {state.get('fetched')}")
        say(f"kernel {user}/{KERNEL_SLUG}: {kernel_status(user)}; GPU quota left {gpu_quota_left()} h")
    elif args.command == "fetch":
        fetch(state, user)
    elif args.command == "ship":
        cmd_ship(args, state, user)
    elif args.command == "resume":
        cmd_resume(args, state, user)
    else:
        cmd_loop(args, state, user)


if __name__ == "__main__":
    main()
