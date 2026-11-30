#!/usr/bin/env python
"""Provision, reuse, time-limit and stop the Colab GPU hosting the AdaMem Qwen processor.

    python scripts/colab_remote.py up [--hours 8]   # start, or reuse the running VM
    python scripts/colab_remote.py status           # time left, live browser link, /health
    python scripts/colab_remote.py extend --hours 4 # new deadline = now + 4h
    python scripts/colab_remote.py down             # stop now (releases the VM)

One VM is meant to serve many benchmark runs: runs only read ADAMEM_REMOTE_URL from
.env and never provision. `up` is a no-op on a healthy VM, and restarts only the
notebook (model reloads from the VM's disk cache, no re-download) on an unhealthy one.

Every VM has a deadline (default COLAB_MAX_HOURS=8). Two independent timers enforce it:
  * a local watchdog process (`watchdog` subcommand) runs `colab stop` at the deadline;
  * a timer inside the VM kernel stops the server, leaves the tailnet and asks Colab to
    release the runtime, covering the case where this machine is asleep or off.
Stopping the runtime from the Colab web UI (Runtime -> Disconnect and delete runtime)
also works; the local watchdog then notices the session is gone and exits.

Secrets are uploaded in a short-lived remote.env file that the notebook deletes after
reading; they are never passed on a command line.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import secrets
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from llm.remote_backend import RemoteBackendError, RemoteClient, load_dotenv

ENV_PATH = ROOT / ".env"
NOTEBOOK = ROOT / "remote" / "Qwen_Processor_HF.ipynb"
# Code + config the server needs, plus the fine-tuned MEM1 adapter (weights/best_adapter, ~170 MB,
# uploaded once per VM). The base model is downloaded on the VM by the notebook.
ADAPTER_DIR = "weights/best_adapter"
UPLOADS = ["llm/__init__.py", "llm/qwen_wrapper.py", "llm/model_spec.py", "llm/agent_models.py",
           "remote/__init__.py", "remote/qwen_server.py", "configs/agent_models.yaml"] + sorted(
    str(f.relative_to(ROOT)) for f in (ROOT / ADAPTER_DIR).glob("*") if f.is_file())
REMOTE_REPO = "/content/adamem"
RUNS_DIR = Path(os.environ.get("ADAMEM_RUNS_DIR") or ROOT / "remote" / "runs")  # executed notebooks + state (gitignored)
STATE_PATH = RUNS_DIR / "session.json"
WATCHDOG_LOG = RUNS_DIR / "watchdog.log"
FORWARDED = ["TAILSCALE_AUTH_KEY", "ADAMEM_REMOTE_TOKEN", "ADAMEM_REMOTE_PORT", "ADAMEM_TAILSCALE_HOSTNAME",
             "ADAMEM_PRELOAD_MODEL", "ADAMEM_PRELOAD_SPEC", "ADAMEM_PRELOAD_EMBEDDER", "ADAMEM_SELF_TEST", "ADAMEM_DEADLINE_EPOCH"]


# --- small helpers -----------------------------------------------------------
def set_env_value(key: str, value: str, path: Path = ENV_PATH) -> None:
    """Replace or append KEY=value in .env, keeping every other line as is."""
    lines = path.read_text(encoding="utf-8").splitlines() if path.exists() else []
    pattern = re.compile(rf"^\s*(export\s+)?{re.escape(key)}\s*=")
    for i, line in enumerate(lines):
        if pattern.match(line):
            lines[i] = f"{key}={value}"
            break
    else:
        lines.append(f"{key}={value}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    os.chmod(path, 0o600)
    os.environ[key] = value


def session_name() -> str:
    return os.environ.get("COLAB_SESSION_NAME", "adamem-qwen")


def colab_cmd(*args: str) -> list[str]:
    cli = os.environ.get("COLAB_CLI") or shutil.which("colab") or str(Path.home() / "ClaudePython/bin/colab")
    return [cli, f"--auth={os.environ.get('COLAB_AUTH', 'adc')}", *args]


def run_colab(*args: str, capture: bool = False, check: bool = True, **kw) -> subprocess.CompletedProcess:
    if "input" not in kw:
        kw["stdin"] = subprocess.DEVNULL
    return subprocess.run(colab_cmd(*args), text=True, check=check, capture_output=capture, **kw)


def session_exists(name: str) -> bool:
    out = run_colab("sessions", capture=True, check=False)
    # `colab sessions` lists each session as "[name] <endpoint> | Hardware: ..."
    return re.search(rf"^\s*\[{re.escape(name)}\]", out.stdout + out.stderr, re.M) is not None


def server_healthy() -> bool:
    if not os.environ.get("ADAMEM_REMOTE_URL") or not os.environ.get("ADAMEM_REMOTE_TOKEN"):
        return False
    try:
        return "runtime" in RemoteClient(retries=0, timeout_s=15).health()
    except RemoteBackendError:
        return False


def read_state() -> dict:
    try:
        return json.loads(STATE_PATH.read_text())
    except (OSError, json.JSONDecodeError):
        return {}


def write_state(state: dict) -> None:
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    STATE_PATH.write_text(json.dumps(state, indent=1))


def fmt_left(deadline: float) -> str:
    left = max(0, int(deadline - time.time()))
    return f"{left // 3600}h{left % 3600 // 60:02d}m left (auto-stop at {time.strftime('%Y-%m-%d %H:%M', time.localtime(deadline))})"


def browser_link(name: str) -> str | None:
    out = run_colab("url", "-s", name, capture=True, check=False)
    return next((tok for tok in (out.stdout + out.stderr).split() if tok.startswith("https://")), None)


def print_browser_link(name: str) -> None:
    """The CLI VM is not a Drive notebook; this link attaches the Colab web UI to it."""
    link = browser_link(name)
    if link:
        print(f"[link] live VM in the Colab web UI:\n  {link}\n"
              "  (files: /content/adamem, server log: /content/qwen_server.log; "
              "stop manually: Runtime -> Disconnect and delete runtime)")


# --- watchdog ----------------------------------------------------------------
def watchdog_running(state: dict) -> bool:
    pid = state.get("watchdog_pid")
    if not pid:
        return False
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    cmdline = Path(f"/proc/{pid}/cmdline")
    return not cmdline.exists() or b"watchdog" in cmdline.read_bytes()


def ensure_watchdog() -> None:
    state = read_state()
    if watchdog_running(state):
        return
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    log = open(WATCHDOG_LOG, "a")
    proc = subprocess.Popen([sys.executable, str(Path(__file__).resolve()), "watchdog"], cwd=ROOT,
                            stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                            start_new_session=True)
    state["watchdog_pid"] = proc.pid
    write_state(state)
    print(f"[watchdog] local auto-stop watchdog started (pid {proc.pid}, log {WATCHDOG_LOG})")


def keepalive(name: str) -> None:
    """Run a no-op in the VM kernel. Benchmark traffic reaches the server process over
    Tailscale and is invisible to Colab, which can otherwise reclaim the runtime as idle."""
    try:
        out = run_colab("exec", "-s", name, input="None\n", capture=True, check=False, timeout=90)
        if out.returncode != 0:
            print(f"[watchdog] {time.ctime()} keepalive exec failed (exit {out.returncode})", flush=True)
    except subprocess.TimeoutExpired:
        print(f"[watchdog] {time.ctime()} keepalive exec timed out", flush=True)


def cmd_watchdog(args) -> None:
    """Detached loop: keep the VM kernel active, stop the session at its deadline, and exit
    once the session is gone (two consecutive misses, so one flaky listing is not fatal)."""
    signal.signal(signal.SIGHUP, signal.SIG_IGN)
    # First keepalive waits a full interval so it never races `up`'s own kernel connection.
    last_check, last_keepalive, misses = 0.0, time.time(), 0
    keepalive_s = float(os.environ.get("COLAB_KEEPALIVE_S", 240))
    while True:
        state = read_state()
        name, deadline = state.get("name"), state.get("deadline_epoch")
        if not name or not deadline or state.get("watchdog_pid") not in (None, os.getpid()):
            print(f"[watchdog] {time.ctime()} no session to watch / superseded; exiting", flush=True)
            return
        # Wall-clock comparison, so time spent suspended still counts toward the deadline.
        if time.time() >= deadline:
            print(f"[watchdog] {time.ctime()} deadline reached; stopping {name}", flush=True)
            run_colab("stop", "-s", name, check=False)
            state.update(stopped_epoch=time.time(), stopped_by="watchdog")
            state.pop("watchdog_pid", None)
            write_state(state)
            return
        if time.time() - last_check > 300:
            last_check = time.time()
            misses = 0 if session_exists(name) else misses + 1
            if misses >= 2:
                print(f"[watchdog] {time.ctime()} session {name} is gone (stopped elsewhere); exiting", flush=True)
                state.update(stopped_epoch=time.time(), stopped_by="external")
                state.pop("watchdog_pid", None)
                write_state(state)
                return
            if misses:
                last_check -= 240   # re-check in about a minute
        if (keepalive_s > 0 and time.time() - last_keepalive > keepalive_s
                and not state.get("provisioning")):   # `up` is talking to the kernel itself
            last_keepalive = time.time()
            keepalive(name)
        time.sleep(60)


def set_vm_deadline(name: str, deadline: float) -> None:
    """Re-arm the in-kernel timer defined by the notebook's auto-shutdown cell."""
    code = (f"_adamem_set_deadline({deadline!r}) if '_adamem_set_deadline' in globals() "
            "else print('VM timer not defined; rerun up')\n")
    run_colab("exec", "-s", name, input=code, check=False)


# --- commands ----------------------------------------------------------------
def cmd_up(args) -> None:
    name = session_name()
    if not os.environ.get("TAILSCALE_AUTH_KEY"):
        raise SystemExit("TAILSCALE_AUTH_KEY is empty in .env")
    if not os.environ.get("ADAMEM_REMOTE_TOKEN"):
        set_env_value("ADAMEM_REMOTE_TOKEN", secrets.token_urlsafe(32))
        print("[up] generated ADAMEM_REMOTE_TOKEN in .env")

    state = read_state()
    exists = session_exists(name)
    if exists and state.get("name") == name and server_healthy() and not args.restart:
        print(f"[up] reusing running VM {name}: server healthy at {os.environ['ADAMEM_REMOTE_URL']}")
        for key in ("stopped_epoch", "stopped_by"):
            state.pop(key, None)
        write_state(state)
        if args.hours is not None:
            cmd_extend(args)
        elif state.get("deadline_epoch"):
            print(f"[up] {fmt_left(state['deadline_epoch'])}")
        ensure_watchdog()
        print_browser_link(name)
        return

    hours = args.hours if args.hours is not None else float(os.environ.get("COLAB_MAX_HOURS", 8))
    if exists:
        print(f"[up] VM {name} exists but the server is not healthy; re-running the notebook "
              "(model loads from the VM disk cache)")
        deadline = state.get("deadline_epoch") if args.hours is None and state.get("name") == name else None
        deadline = deadline or time.time() + hours * 3600
    else:
        gpu = os.environ.get("COLAB_GPU", "T4")
        print(f"[up] creating Colab session {name} ({gpu or 'CPU'}), lifetime {hours:g}h", flush=True)
        run_colab("new", "-s", name, *(["--gpu", gpu] if gpu else []))
        deadline = time.time() + hours * 3600
    write_state({"name": name, "created_epoch": state.get("created_epoch") if exists else time.time(),
                 "deadline_epoch": deadline})
    os.environ["ADAMEM_DEADLINE_EPOCH"] = repr(deadline)
    ensure_watchdog()   # armed before the long notebook run, so a crash mid-setup is still bounded

    set_provisioning(True)
    try:
        provision_notebook(name, deadline)
    finally:
        set_provisioning(False)


def set_provisioning(flag: bool) -> None:
    state = read_state()
    if flag:
        state["provisioning"] = True
    else:
        state.pop("provisioning", None)
    write_state(state)


UPLOAD_CHUNK_BYTES = 32 * 1024 * 1024   # Colab's contents API rejects large single uploads (HTTP 400)


def upload_file(name: str, local: Path, remote: str) -> None:
    """Upload one file; files above UPLOAD_CHUNK_BYTES go up in parts that are joined on the VM
    and checked against the local SHA-256."""
    size = local.stat().st_size
    if size <= UPLOAD_CHUNK_BYTES:
        run_colab("upload", "-s", name, str(local), remote, capture=True)
        return
    digest = hashlib.sha256(local.read_bytes()).hexdigest()
    parts = []
    with tempfile.TemporaryDirectory(prefix="adamem_upload_") as tmp, local.open("rb") as f:
        index = 0
        while chunk := f.read(UPLOAD_CHUNK_BYTES):
            part = Path(tmp) / f"part{index:03d}"
            part.write_bytes(chunk)
            remote_part = f"{remote}.part{index:03d}"
            run_colab("upload", "-s", name, str(part), remote_part, capture=True)
            parts.append(remote_part)
            index += 1
    join = (f"import hashlib, os\nparts = {parts!r}\nwith open({remote!r}, 'wb') as out:\n"
            f"    for p in parts:\n        out.write(open(p, 'rb').read())\n        os.remove(p)\n"
            f"got = hashlib.sha256(open({remote!r}, 'rb').read()).hexdigest()\n"
            f"assert got == {digest!r}, f'sha256 mismatch after upload: {{got}}'\n"
            f"print('joined', {remote!r}, os.path.getsize({remote!r}), 'bytes, sha256 ok')\n")
    out = run_colab("exec", "-s", name, input=join, capture=True)
    print(f"[up] {local.relative_to(ROOT)}: {len(parts)} parts, {out.stdout.strip().splitlines()[-1]}",
          flush=True)


def provision_notebook(name: str, deadline: float) -> None:
    dirs = sorted({str(Path(REMOTE_REPO) / Path(f).parent) for f in UPLOADS})
    run_colab("exec", "-s", name, input=f"import os\nfor d in {dirs!r}: os.makedirs(d, exist_ok=True)\n")
    for rel in UPLOADS:
        upload_file(name, ROOT / rel, f"{REMOTE_REPO}/{rel}")
    print(f"[up] uploaded {len(UPLOADS)} repository files to {REMOTE_REPO}", flush=True)
    print_browser_link(name)

    with tempfile.TemporaryDirectory(prefix="adamem_colab_") as tmp:
        remote_env = Path(tmp) / "remote.env"
        remote_env.touch(mode=0o600)
        remote_env.write_text("".join(f"{k}={os.environ[k]}\n" for k in FORWARDED if os.environ.get(k)))
        run_colab("upload", "-s", name, str(remote_env), f"{REMOTE_REPO}/remote.env", capture=True)
        nb = Path(tmp) / NOTEBOOK.name
        shutil.copy(NOTEBOOK, nb)
        print("[up] running the Qwen processor notebook on the VM (first model download/load takes minutes)",
              flush=True)
        proc = subprocess.Popen(colab_cmd("exec", "-s", name, "-f", str(nb), "--timeout", "0"),
                                stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                text=True)
        url, bad_key = None, False
        for line in proc.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()
            m = re.search(r"ADAMEM_REMOTE_URL=(http://[\d.]+:\d+)", line)
            if m:
                url = m.group(1)
            bad_key = bad_key or "invalid key" in line
        returncode = proc.wait()
        executed = nb.with_name(nb.stem + "_output.ipynb")
        if executed.exists():
            saved = RUNS_DIR / f"Qwen_Processor_HF_{time.strftime('%Y%m%d_%H%M%S')}.ipynb"
            shutil.copy(executed, saved)
            print(f"[up] executed notebook with outputs saved to {saved}")
    if returncode != 0:
        if bad_key:
            print("[up] Tailscale rejected TAILSCALE_AUTH_KEY: create a new key (Reusable + Ephemeral) at "
                  "https://login.tailscale.com/admin/settings/keys, put it in .env, then rerun `up` "
                  "(the VM is kept, so the rerun is quick; run `down` if you stop here).")
        raise SystemExit(f"[up] notebook failed (exit {returncode}); inspect with: colab log -s {name}")
    if not url:
        raise SystemExit("[up] notebook finished but printed no ADAMEM_REMOTE_URL")
    set_env_value("ADAMEM_REMOTE_URL", url)
    print(f"[up] ADAMEM_REMOTE_URL={url} written to .env; {fmt_left(deadline)}")
    print("[up] verify with: python scripts/check_remote.py")


def cmd_extend(args) -> None:
    name, state = session_name(), read_state()
    if state.get("name") != name or not session_exists(name):
        raise SystemExit(f"[extend] no running session {name}; use `up`")
    hours = args.hours if args.hours is not None else float(os.environ.get("COLAB_MAX_HOURS", 8))
    state["deadline_epoch"] = time.time() + hours * 3600
    write_state(state)
    set_vm_deadline(name, state["deadline_epoch"])
    ensure_watchdog()
    print(f"[extend] {fmt_left(state['deadline_epoch'])}")


def cmd_status(args) -> None:
    name, state = session_name(), read_state()
    if not session_exists(name):
        print(f"[status] no running Colab session {name}"
              + (f" (last stopped by {state['stopped_by']})" if state.get("stopped_by") else ""))
        return
    run_colab("status", "-s", name, check=False)
    if state.get("deadline_epoch"):
        print(f"[status] {fmt_left(state['deadline_epoch'])}; local watchdog "
              f"{'running' if watchdog_running(state) else 'NOT running (run up to re-arm)'}")
    print_browser_link(name)
    try:
        print(json.dumps(RemoteClient(retries=0, timeout_s=15).health(), indent=1))
    except RemoteBackendError as exc:
        print(f"[status] remote server not reachable: {exc}")


def cmd_down(args) -> None:
    name, state = session_name(), read_state()
    run_colab("stop", "-s", name, check=False)
    if state.get("watchdog_pid") and watchdog_running(state):
        os.kill(state["watchdog_pid"], signal.SIGTERM)
    state.update(stopped_epoch=time.time(), stopped_by="down")
    state.pop("watchdog_pid", None)
    write_state(state)
    print(f"[down] stopped {name}.")


def main() -> None:
    load_dotenv(ENV_PATH)
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    up = sub.add_parser("up", help="start the VM, or reuse a healthy one")
    up.add_argument("--hours", type=float, help="lifetime from now (default COLAB_MAX_HOURS or 8)")
    up.add_argument("--restart", action="store_true", help="re-run the notebook even if the server is healthy")
    up.set_defaults(fn=cmd_up)
    ext = sub.add_parser("extend", help="set the deadline to now + --hours")
    ext.add_argument("--hours", type=float)
    ext.set_defaults(fn=cmd_extend)
    sub.add_parser("status").set_defaults(fn=cmd_status)
    sub.add_parser("down").set_defaults(fn=cmd_down)
    sub.add_parser("watchdog", help=argparse.SUPPRESS).set_defaults(fn=cmd_watchdog)
    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
