#!/usr/bin/env python
"""How each benchmark runner interacts with the agents (agent-model setup), checked on every call.

For every benchmark config (default configs/phase1_<benchmark>_agents.yaml) it
  1. resolves, statically, the model each strategy would run on in a real run;
  2. runs the real runner in --mock mode once per strategy, MEM1 -> RAG -> Episodic, all into
     ONE folder with --raw-only (exactly what scripts/run_agent_benchmarks.py does), recording
     every model call: agent, call kind, max_new_tokens, stop strings, prompt;
  3. checks rules on every recorded call and on the run folder:
     - MEM1 system block = SFT prompt [+ "\\n\\n" + benchmark rule]; RAG/Episodic answer calls =
       their prompt file [+ "\\n\\n" + rule]; the rule appears nowhere else in the prompt;
       the rule is present exactly on the benchmarks that define one (MAB, AMA);
     - MEM1 ingest <user> is the fixed ingest text;
     - budgets: RAG/Episodic answers use model.max_new_tokens, MEM1 uses mem1.max_new_tokens;
     - folder: every session has all three strategies; run_info.json has one completed entry per
       strategy; no derived outputs (processed/, datasets/, experiments.sqlite);
     - AdaMem: no judge call, every evaluation marked judge_deferred;
  4. runs each benchmark's answer extraction on edge-case responses.

    python scripts/checks/check_benchmark_agent_io.py [--benchmarks locomo mab] [--configs mab=path]

Writes outputs/checks/benchmark_agent_io__<ts>.md (summary + rule results) and
outputs/checks/benchmark_agent_io__<ts>__prompts.md (one full sample prompt per agent/kind).
"""
from __future__ import annotations

import argparse
import inspect
import json
import runpy
import sys
import tempfile
import time
import traceback
from collections import defaultdict
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from agents import prompting  # noqa: E402
from agents.base import MemoryAgent  # noqa: E402
from agents.mem1.contract import Mem1Contract  # noqa: E402
from benchmarks.ama_bench import AMA_RULE  # noqa: E402
from benchmarks.memoryagentbench import _FC_RULE  # noqa: E402
from evaluator.adamem_metrics import _answer_text  # noqa: E402
from evaluator.locomo_metrics import extract_answer  # noqa: E402
from llm import qwen_wrapper  # noqa: E402
from llm.agent_models import load_agent_models, spec_for_agent  # noqa: E402
from llm.model_spec import describe  # noqa: E402

RUNNERS = {   # bench -> (runner, extra args, default config, raw benchmark dir, rule)
    "locomo": ("scripts/run_locomo.py", [], "configs/phase1_locomo_agents.yaml", "locomo", None),
    "mab": ("scripts/run_mab.py", [], "configs/phase1_mab_agents.yaml", "memoryagentbench", _FC_RULE),
    "ama": ("scripts/run_ama.py", [], "configs/phase1_ama_agents.yaml", "ama_bench", AMA_RULE),
    "adamem": ("scripts/run_adamem.py", [], "configs/phase1_adamem_agents.yaml", "adamem", None),
}
STRATEGIES = ("mem1", "rag", "episodic")
EDGE_CASES = {
    "RAG/Episodic, tag closed": "<output>Pepper</output>",
    "RAG/Episodic, tag never closed (budget ran out)": "<output>Pepper and then more text",
    "MEM1 valid answer": "<IS>Tom's dog is Pepper.</IS><output>Pepper</output>",
    "MEM1 tool call at query": '<IS>need lookup</IS><tool_call>{"name":"x","arguments":{}}</tool_call>',
    "MEM1 no <output> (IS only)": "<IS>Tom's dog is Pepper.</IS>",
}


def caller_of_generate() -> tuple[str, str]:
    for frame_info in inspect.stack()[2:]:
        local_self = frame_info.frame.f_locals.get("self")
        fn = frame_info.function
        if isinstance(local_self, MemoryAgent):
            if fn == "_reflect":
                return local_self.strategy_name, "reflection"
            if fn == "_store_turn":   # Episodic v2: importance rating of the stored message
                return local_self.strategy_name, "rating"
            if fn == "_generate":   # MEM1
                return local_self.strategy_name, frame_info.frame.f_locals.get("mode", "?")
            if fn in ("generate", "observe"):
                return local_self.strategy_name, "query" if fn == "generate" else "ingest"
        if fn in ("score_adamem", "llm_judge"):
            return "evaluator", "judge"
    return "unknown", "unknown"


def run_mock(bench: str, strategy: str, config: Path, folder: Path, tokenizer) -> tuple[list[dict], str | None]:
    script, extra, *_ = RUNNERS[bench]
    calls: list[dict] = []
    original = qwen_wrapper.MockBackend.generate

    def recording_generate(self, prompt, max_new_tokens, temperature, stop=None):
        who, kind = caller_of_generate()
        result = original(self, prompt, max_new_tokens, temperature, stop)
        text = prompt if isinstance(prompt, str) else json.dumps(prompt)
        tokens = len(tokenizer(text, add_special_tokens=False)["input_ids"]) if tokenizer else None
        calls.append({"who": who, "kind": kind, "max_new_tokens": max_new_tokens, "stop": stop,
                      "prompt": text, "prompt_tokens": tokens, "response": result.response})
        return result

    qwen_wrapper.MockBackend.generate = recording_generate
    argv, error = sys.argv, None
    sys.argv = [script, "--config", str(config), "--mock", "--strategy", strategy,
                "--output-dir", str(folder), "--raw-only", *extra]
    try:
        runpy.run_path(str(ROOT / script), run_name="__main__")
    except SystemExit as exc:
        if exc.code not in (0, None):
            error = f"SystemExit({exc.code})"
    except Exception as exc:  # noqa: BLE001 - report, keep checking
        error = f"{type(exc).__name__}: {exc}".splitlines()[0][:300]
        traceback.print_exc()
    finally:
        sys.argv = argv
        qwen_wrapper.MockBackend.generate = original
    return calls, error


class Rules:
    def __init__(self):
        self.counts = defaultdict(lambda: [0, 0])   # rule -> [passed, failed]
        self.examples = defaultdict(list)

    def check(self, rule: str, ok: bool, example: str = "") -> None:
        self.counts[rule][0 if ok else 1] += 1
        if not ok and len(self.examples[rule]) < 3:
            self.examples[rule].append(example)


def system_block(prompt: str) -> tuple[str, str]:
    head, _, rest = prompt.partition("</system>")
    return head.removeprefix("<system>\n").removesuffix("\n"), rest


def check_calls(bench: str, calls: list[dict], config: dict, rules: Rules) -> None:
    rule = RUNNERS[bench][4]
    contract = Mem1Contract.load(ROOT / "configs" / "mem1_contract.yaml")
    sft, ingest_user = contract.system_prompt(), contract.ingest_user_text()
    own = {"rag": prompting.load_prompt(ROOT / "agents/rag/prompts/system.md"),
           "episodic": prompting.load_prompt(ROOT / "agents/episodic/prompts/system.md")}
    answer_budget, mem1_budget = config["model"]["max_new_tokens"], config["mem1"]["max_new_tokens"]
    for i, c in enumerate(calls):
        ex = f"{bench} call {i} ({c['who']}/{c['kind']})"
        system, rest = system_block(c["prompt"])
        if c["who"] == "evaluator":
            rules.check("no judge call during agent runs (AdaMem judge deferred)", False, ex)
            continue
        if c["kind"] == "rating":
            rules.check("Episodic v2 rating prompt carries no benchmark rule and ends with 'Rating:'",
                        (not rule or rule not in c["prompt"]) and c["prompt"].endswith("\nRating:"), ex)
            continue
        if c["kind"] == "reflection":
            rules.check("reflection prompt carries no benchmark rule", not rule or rule not in c["prompt"], ex)
            continue
        base = sft if c["who"] == "mem1" else own.get(c["who"])
        expected = prompting.system_with_rule(base, rule)
        rules.check(f"system block = agent prompt{' + rule' if rule else ''} ({c['who']})", system == expected, ex)
        if rule:
            rules.check("rule appears only in the system block", rule not in rest, ex)
        if c["who"] == "mem1":
            rules.check("MEM1 budget = mem1.max_new_tokens", c["max_new_tokens"] == mem1_budget, ex)
            if c["kind"] == "ingest":
                user = rest.split("<user>\n", 1)[1].split("\n</user>", 1)[0] if "<user>\n" in rest else None
                rules.check("MEM1 ingest <user> = fixed ingest text", user == ingest_user, ex)
        else:
            rules.check("RAG/Episodic answer budget = model.max_new_tokens", c["max_new_tokens"] == answer_budget, ex)


def check_folder(bench: str, folder: Path, rules: Rules) -> dict:
    raw_bench = RUNNERS[bench][3]
    sessions = sorted(p for p in (folder / "raw" / raw_bench).glob("*") if p.is_dir())
    for s in sessions:
        have = {p.name for p in s.iterdir() if p.is_dir()}
        rules.check("every session has mem1, rag and episodic runs", have == set(STRATEGIES), f"{bench}/{s.name}: {sorted(have)}")
    info = json.loads((folder / "run_info.json").read_text())
    runs = info.get("runs", {})
    for strategy in STRATEGIES:
        rules.check("run_info.json: completed entry per strategy",
                    runs.get(strategy, {}).get("status") == "completed", f"{bench}/{strategy}: {runs.get(strategy)}")
    derived = [n for n in ("processed", "datasets", "experiments.sqlite") if (folder / n).exists()]
    rules.check("raw only: no processed/, datasets/, experiments.sqlite", not derived, f"{bench}: {derived}")
    evals, deferred = 0, 0
    for path in folder.glob("raw/*/*/*/seed*/evaluation.json"):
        for e in json.loads(path.read_text()).get("turn_evals", []):
            evals += 1
            deferred += bool((e.get("details") or {}).get("judge_deferred"))
    if bench == "adamem":
        rules.check("AdaMem: every evaluation marked judge_deferred", evals > 0 and deferred == evals,
                    f"{deferred}/{evals}")
    return {"sessions": len(sessions), "evaluations": evals,
            "files": sorted(p.name for p in folder.iterdir())}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--benchmarks", nargs="+", default=list(RUNNERS), choices=list(RUNNERS))
    ap.add_argument("--configs", nargs="*", default=[], help="bench=path overrides")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "outputs" / "checks")
    args = ap.parse_args()
    overrides = dict(item.split("=", 1) for item in args.configs)
    try:
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-7B")
    except Exception:  # noqa: BLE001
        tokenizer = None

    agent_models = load_agent_models()
    stamp = time.strftime("%Y%m%d-%H%M%S")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    rules = Rules()
    lines = ["# Benchmark ↔ agent interaction check (agent-model setup)", "",
             "Each benchmark runs MEM1 → RAG → Episodic in --mock mode into one folder with --raw-only "
             "(as scripts/run_agent_benchmarks.py does). Mock runs use the real loaders, agents and "
             "evaluators; prompts are exactly what the agents build.", "",
             "**Models in a real run** (configs/agent_models.yaml):", ""]
    for strategy in STRATEGIES:
        lines.append(f"- {strategy}: {describe(spec_for_agent(agent_models, strategy))}")
    lines.append("")
    samples = ["# Sample prompts per benchmark / agent / call kind (first call of each kind)", ""]
    with tempfile.TemporaryDirectory(prefix="bench_io_") as tmp:
        for bench in args.benchmarks:
            config_path = ROOT / overrides.get(bench, RUNNERS[bench][2])
            config = yaml.safe_load(config_path.read_text())
            folder = Path(tmp) / bench
            lines += [f"## {bench} — `{config_path.relative_to(ROOT)}`", "",
                      f"Benchmark rule: {('`' + RUNNERS[bench][4] + '`') if RUNNERS[bench][4] else 'none'}", ""]
            all_calls = []
            for strategy in STRATEGIES:
                calls, error = run_mock(bench, strategy, config_path, folder, tokenizer)
                rules.check("mock run completes", error is None, f"{bench}/{strategy}: {error}")
                all_calls += calls
            check_calls(bench, all_calls, config, rules)
            summary = check_folder(bench, folder, rules) if (folder / "run_info.json").exists() else {}
            lines += [f"Folder: {summary.get('sessions', 0)} sessions, {summary.get('evaluations', 0)} scored "
                      f"turns; top-level entries: {', '.join(summary.get('files', []))}", "",
                      "| agent | call kind | calls | max_new_tokens | stop | prompt tokens (max) |",
                      "|---|---|---|---|---|---|"]
            groups = defaultdict(list)
            for c in all_calls:
                groups[(c["who"], c["kind"])].append(c)
            for (who, kind), cs in sorted(groups.items()):
                toks = [c["prompt_tokens"] for c in cs if c["prompt_tokens"] is not None]
                lines.append(f"| {who} | {kind} | {len(cs)} | {sorted({c['max_new_tokens'] for c in cs})} | "
                             f"{cs[0]['stop']} | {max(toks) if toks else '-'} |")
                samples += [f"## {bench} / {who} / {kind}", "",
                            f"max_new_tokens={cs[0]['max_new_tokens']} stop={cs[0]['stop']} "
                            f"prompt_tokens={cs[0]['prompt_tokens']}", "", "```text",
                            cs[0]["prompt"] if len(cs[0]["prompt"]) < 6000 else
                            cs[0]["prompt"][:3000] + "\n[...]\n" + cs[0]["prompt"][-2500:], "```", ""]
            lines.append("")

    lines += ["## Rule results", "", "| rule | passed | failed | failing examples |", "|---|---|---|---|"]
    for rule, (ok, bad) in rules.counts.items():
        lines.append(f"| {rule} | {ok} | {bad} | {'; '.join(rules.examples[rule]) or '-'} |")
    lines += ["", "## Answer extraction on edge cases", "",
              "| response | LoCoMo/MAB/AMA extract | AdaMem extract |", "|---|---|---|"]
    for name, resp in EDGE_CASES.items():
        lines.append(f"| {name}: `{resp}` | `{extract_answer(resp)}` | `{_answer_text(resp)}` |")
    report = args.out_dir / f"benchmark_agent_io__{stamp}.md"
    report.write_text("\n".join(lines) + "\n", encoding="utf-8")
    (args.out_dir / f"benchmark_agent_io__{stamp}__prompts.md").write_text("\n".join(samples) + "\n", encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
