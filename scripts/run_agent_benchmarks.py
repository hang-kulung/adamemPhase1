#!/usr/bin/env python
"""Run the benchmarks on the Phase 1 agent models: every benchmark for one strategy, then the next.

The Colab server holds one model at a time, so the order is strategy -> benchmark:

    mem1     (fine-tuned model)  locomo, mab, ama, adamem
    rag      (base model)        locomo, mab, ama, adamem
    episodic (base model)        locomo, mab, ama, adamem

which loads the fine-tuned model once and the base model once. Each step is the normal benchmark
runner (scripts/run_<benchmark>.py --config configs/phase1_<benchmark>_agents.yaml
--strategy S --output-dir F --raw-only). All strategies of one benchmark go into the same folder,
laid out as in every earlier run:

    outputs/<benchmark>__agents[__mock]__<stamp>/raw/<benchmark>/<session>/<strategy>/seed<seed>/

Only the raw run folders are written (no comparisons, SQLite index or label datasets). Each
step's console output is saved to <folder>/logs/<strategy>.log.

    python scripts/run_agent_benchmarks.py                         # everything; needs the Colab server
    python scripts/run_agent_benchmarks.py --mock                  # plumbing only, no Colab
    python scripts/run_agent_benchmarks.py --strategies mem1 --benchmarks locomo
    python scripts/run_agent_benchmarks.py --stamp 20261201-101500 --strategies rag episodic
                                                                   # add strategies to earlier folders
    python scripts/run_agent_benchmarks.py --full --strategies rag episodic --benchmarks ama
                                                                   # whole benchmark (configs/phase1_<b>_agents_full.yaml,
                                                                   # folders outputs/<benchmark>__agents_full__<stamp>/)

A strategy already recorded as completed in a folder's run_info.json is skipped, and one that
was started but not completed (interrupted, or failed e.g. because Colab stopped the VM) is run
again with --resume, which reuses its finished sessions and turn checkpoints. So re-running with
the same --stamp continues where it stopped. A failed step is reported and the next one runs.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from runner.output_layout import run_folder_name  # noqa: E402

BENCHMARKS = {   # short name -> (runner, config, benchmark name used in folder names)
    "locomo": ("scripts/run_locomo.py", "configs/phase1_locomo_agents.yaml", "locomo"),
    "mab": ("scripts/run_mab.py", "configs/phase1_mab_agents.yaml", "memoryagentbench"),
    "ama": ("scripts/run_ama.py", "configs/phase1_ama_agents.yaml", "ama_bench"),
    "adamem": ("scripts/run_adamem.py", "configs/phase1_adamem_agents.yaml", "adamem"),
}
STRATEGIES = ("mem1", "rag", "episodic")


def run_status(folder: Path, strategy: str) -> str | None:
    """This strategy's status in the folder's run_info.json: None (never started), started,
    completed or failed."""
    try:
        info = json.loads((folder / "run_info.json").read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return info.get("runs", {}).get(strategy, {}).get("status")


def run_step(cmd: list[str], log_path: Path) -> int:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as log:
        log.write(f"\n$ {' '.join(cmd)}\n")
        proc = subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                text=True, bufsize=1)
        assert proc.stdout is not None
        for line in proc.stdout:
            sys.stdout.write(line)
            log.write(line)
        return proc.wait()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--strategies", nargs="+", choices=STRATEGIES, default=list(STRATEGIES))
    ap.add_argument("--benchmarks", nargs="+", choices=list(BENCHMARKS), default=list(BENCHMARKS))
    ap.add_argument("--stamp", help="timestamp of existing folders to add to (default: now)")
    ap.add_argument("--mock", action="store_true", help="mock model + hash embeddings; no Colab")
    ap.add_argument("--full", action="store_true",
                    help="whole benchmarks: configs/phase1_<benchmark>_agents_full.yaml, variant agents_full")
    args = ap.parse_args()

    stamp = args.stamp or time.strftime("%Y%m%d-%H%M%S")
    variant = "agents_full" if args.full else "agents"
    folders = {b: ROOT / "outputs" / run_folder_name(BENCHMARKS[b][2], variant, args.mock, stamp)
               for b in args.benchmarks}
    print(f"[agents] stamp {stamp}; order: " + " -> ".join(args.strategies), flush=True)
    results = []
    for strategy in args.strategies:
        for bench in args.benchmarks:
            runner, config, _ = BENCHMARKS[bench]
            if args.full:
                config = config.replace("_agents.yaml", "_agents_full.yaml")
            folder = folders[bench]
            label = f"{strategy}/{bench}"
            status = run_status(folder, strategy)
            if status == "completed":
                print(f"\n[agents] {label}: already completed in {folder.name}, skipped", flush=True)
                results.append((label, "skipped"))
                continue
            # An interrupted or failed earlier attempt is continued: finished sessions and turn
            # checkpoints are reused, the rest is run again.
            cmd = [sys.executable, runner, "--config", config, "--strategy", strategy,
                   "--output-dir", str(folder), "--raw-only"] + (["--mock"] if args.mock else []) \
                + (["--resume"] if status is not None else [])
            print(f"\n[agents] ===== {label} -> {folder.relative_to(ROOT)}", flush=True)
            t0 = time.time()
            code = run_step(cmd, folder / "logs" / f"{strategy}.log")
            status = "ok" if code == 0 else f"FAILED (exit {code})"
            results.append((label, f"{status}, {(time.time() - t0) / 60:.1f} min"))
            print(f"[agents] {label}: {status}", flush=True)

    print("\n[agents] summary")
    for label, status in results:
        print(f"  {label:<20} {status}")
    print("[agents] folders:\n  " + "\n  ".join(str(f.relative_to(ROOT)) for f in folders.values()))
    return 0 if all(not s.startswith("FAILED") for _, s in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
