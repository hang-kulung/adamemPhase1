#!/usr/bin/env python
"""Offline MemoryAgentBench judge (0-5 scores) over saved run folders.

    python scripts/judge_mab.py --root full_benchmark_runs/<run> --strategies rag episodic [mem1] \
        --model AtlaAI/Selene-1-Mini-Llama-3.1-8B --quant 4bit --batch-size 2 \
        --ctx-budget-tokens 26000 [--shard 0/2] [--limit N] [--session <session_id>]
    python scripts/judge_mab.py ... --dry-run | --mock
    python scripts/judge_mab.py ... --merge
    python scripts/judge_mab.py ... --export-calibration 100
    python scripts/judge_mab.py ... --score-calibration labeled.csv

The script never writes inside the run roots. It reuses the LoCoMo judge mechanics and
wires ``mab_diagnostics.make_diagnoser`` into item collection so the answer call sees the
deterministic older conflicting values.

Standalone on Kaggle: copy scripts/judge_mab.py, scripts/judge_locomo.py, evaluator/
(locomo_judge.py, mab_judge.py, mab_diagnostics.py, judge_stats.py, locomo_metrics.py,
mab_metrics.py, judge_prompts/) and configs/mab_judge_cutoffs_v1.yaml next to a copy of
the run root.
"""
from __future__ import annotations

import argparse
import csv
import inspect
import json
import random
import statistics
import sys
import time
from collections import Counter, defaultdict
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Optional

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import judge_locomo as jl  # noqa: E402
from evaluator import judge_stats as stats  # noqa: E402
from evaluator import locomo_judge as lj  # noqa: E402
from evaluator import mab_diagnostics as md  # noqa: E402
from evaluator import mab_judge as mj  # noqa: E402

SELENE = jl.SELENE

# Rough single-T4 scale from the finished LoCoMo v3 run (answer 4.5 s/call; context
# 4.8 s per ~3k prompt tokens). Clearly only an estimate.
ANSWER_BASE_SECONDS = 4.5
CTX_BASE_SECONDS = 4.8
CTX_BASE_TOKENS = 3000


def _disable_sdpa_gqa() -> None:
    """Make Transformers repeat the KV heads instead of passing ``enable_gqa=True`` to SDPA.

    The memory-efficient SDPA kernel on the Kaggle T4 build rejects ``enable_gqa`` with
    "No available kernel". Repeating 8 KV heads to 32 is cheap and keeps the long prefill on
    the efficient kernel; single-token decode keeps the default (cheap) path.
    """
    try:
        from transformers.integrations import sdpa_attention
    except Exception:
        return
    if not hasattr(sdpa_attention, "use_gqa_in_sdpa"):
        return
    if getattr(sdpa_attention.use_gqa_in_sdpa, "_mab_disabled", False):
        return

    def use_gqa_in_sdpa(attention_mask, key, value):
        return False

    use_gqa_in_sdpa._mab_disabled = True
    sdpa_attention.use_gqa_in_sdpa = use_gqa_in_sdpa


class MabSeleneJudge(jl.SeleneJudge):
    """Selene judge with the long-context SDPA attention kernel.

    The shared ``SeleneJudge`` does not set ``attn_implementation``; MAB's 32k call-2
    prompts are long enough that the memory-efficient kernel matters on a T4.
    """

    def __init__(self, model_id: str, quant: str = "4bit", revision: Optional[str] = None):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
        _disable_sdpa_gqa()
        self._torch = torch
        self.model_id, self.quantization = model_id, quant
        self.tok = AutoTokenizer.from_pretrained(model_id, revision=revision)
        self.tok.padding_side = "left"
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        kwargs: dict[str, Any] = {"device_map": "auto", "revision": revision,
                                  "attn_implementation": "sdpa"}
        if quant == "4bit":
            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.float16)
        else:
            kwargs["torch_dtype"] = torch.float16
        self.model = AutoModelForCausalLM.from_pretrained(model_id, **kwargs).eval()
        self.revision = (revision or self._resolved_revision(model_id)
                         or getattr(self.model.config, "_commit_hash", None) or "unknown")
        self.stats = {"generated_tokens": 0, "prompt_tokens": 0, "seconds": 0.0, "batches": 0}
        self._forward_params = inspect.signature(self.model.forward).parameters

    # ``model.generate`` always builds an attention mask, even for a single unpadded sequence.
    # With a mask, SDPA cannot use ``is_causal=True``/``enable_gqa`` and falls back to the math
    # kernel, materialising a [heads, seq, seq] score tensor (~7.5 GiB at 7.7k tokens, ~15 GiB
    # for a batch of two). This greedy loop passes ``attention_mask=None`` and keeps only the
    # last logits, so SDPA uses its memory-efficient path on a 16 GiB T4.
    def generate(self, requests: list[jl.JudgeRequest]) -> list[str]:
        return [self._generate_one(request) for request in requests]

    def _generate_one(self, request: jl.JudgeRequest) -> str:
        start = time.perf_counter()
        text = self.tok.apply_chat_template([{"role": "user", "content": request.prompt}],
                                            tokenize=False, add_generation_prompt=True)
        enc = self.tok(text, return_tensors="pt", add_special_tokens=False).to(self.model.device)
        input_ids = enc["input_ids"]
        eos_token_id = self.tok.eos_token_id
        if isinstance(eos_token_id, (list, tuple)):
            eos_token_id = eos_token_id[0]
        new_tokens: list[int] = []
        past = None
        sdp_kernel = getattr(self._torch.backends.cuda, "sdp_kernel", None)
        efficient = (sdp_kernel(enable_flash=False, enable_math=False, enable_mem_efficient=True)
                     if sdp_kernel else nullcontext())
        with self._torch.no_grad():
            while len(new_tokens) < request.max_new_tokens:
                past_len = 0 if past is None else int(
                    past.get_seq_length() if hasattr(past, "get_seq_length") else past[0][0].shape[-2])
                forward_kwargs: dict[str, Any] = {
                    "input_ids": input_ids, "attention_mask": None,
                    "past_key_values": past, "use_cache": True}
                if "cache_position" in self._forward_params:
                    forward_kwargs["cache_position"] = self._torch.arange(
                        past_len, past_len + input_ids.shape[1], device=input_ids.device)
                if "logits_to_keep" in self._forward_params:
                    forward_kwargs["logits_to_keep"] = 1
                prefill = past is None and input_ids.shape[1] > 1
                use_efficient = prefill and not getattr(self, "_efficient_failed", False)
                try:
                    with (efficient if use_efficient else nullcontext()):
                        out = self.model(**forward_kwargs)
                except RuntimeError as exc:
                    if not use_efficient or "No available kernel" not in str(exc):
                        raise
                    self._efficient_failed = True
                    print("[judge] efficient SDPA rejected the prefill; using the math kernel", flush=True)
                    self._torch.cuda.empty_cache()
                    out = self.model(**forward_kwargs)
                past = out.past_key_values
                next_id = int(self._torch.argmax(out.logits[:, -1, :], dim=-1))
                new_tokens.append(next_id)
                if next_id == eos_token_id:
                    break
                input_ids = self._torch.tensor([[next_id]], device=input_ids.device)
        self.stats["generated_tokens"] += len(new_tokens)
        self.stats["prompt_tokens"] += int(enc["input_ids"].numel())
        self.stats["seconds"] += time.perf_counter() - start
        self.stats["batches"] += 1
        return self.tok.decode(new_tokens, skip_special_tokens=True)


# --------------------------------------------------------------------------- dry run

def dry_run(items: list[dict], excluded: list[dict], prompts: lj.PromptSet,
            settings: lj.Settings, strategies: list[str]) -> dict[str, Any]:
    per_strategy: dict[str, Optional[dict]] = {}
    per_session: dict[str, dict] = defaultdict(dict)
    budget = settings.limits["ctx_token_budget"]
    for strategy in strategies:
        subset = [item for item in items if item["strategy"] == strategy]
        if not subset:
            per_strategy[strategy] = None
            continue
        answer_tokens, ctx_tokens = [], []
        answer_calls = ctx_calls = dropped = over_budget = 0
        for item in subset:
            session = per_session[item["session_id"]].setdefault(
                strategy, {"items": 0, "answer_calls": 0, "ctx_calls": 0, "skipped": {}})
            session["items"] += 1
            if item["skip_reason"]:
                session["skipped"][item["skip_reason"]] = session["skipped"].get(item["skip_reason"], 0) + 1
            if not item["skip_reason"]:
                answer_calls += 1
                session["answer_calls"] += 1
                answer_tokens.append(lj.approx_tokens(mj.build_answer_prompt(item, prompts)))
            if item["skip_reason"] != "no_answer":
                ctx_calls += 1
                session["ctx_calls"] += 1
                prompt, meta = mj.build_context_prompt(item, prompts, budget)
                ctx_tokens.append(lj.approx_tokens(prompt))
                dropped += int(meta["truncated"])
                over_budget += int(meta["over_budget"])
        per_strategy[strategy] = {
            "items": len(subset), "sessions": len({item["session_id"] for item in subset}),
            "skipped": dict(Counter(item["skip_reason"] for item in subset if item["skip_reason"])),
            "answer_calls": answer_calls, "ctx_calls": ctx_calls,
            "ctx_truncated_items_dropped": dropped, "ctx_over_budget": over_budget,
            "answer_prompt_tokens": {"mean": statistics.mean(answer_tokens) if answer_tokens else None,
                                     "max": max(answer_tokens, default=None), "sum": sum(answer_tokens)},
            "ctx_prompt_tokens": {"mean": statistics.mean(ctx_tokens) if ctx_tokens else None,
                                  "max": max(ctx_tokens, default=None), "sum": sum(ctx_tokens)},
        }
    total_calls = sum(v["answer_calls"] + v["ctx_calls"] for v in per_strategy.values() if v)
    ctx_token_sum = sum((v["ctx_prompt_tokens"]["sum"] or 0) for v in per_strategy.values() if v)
    estimate = (sum(v["answer_calls"] for v in per_strategy.values() if v) * ANSWER_BASE_SECONDS
                + CTX_BASE_SECONDS * ctx_token_sum / CTX_BASE_TOKENS)
    return {"per_strategy": per_strategy, "per_session": dict(per_session),
            "total_calls": total_calls, "excluded_runs": len(excluded),
            "ctx_budget_tokens": budget,
            "estimated_gpu_seconds": estimate,
            "token_estimate": "words*1.3 (no tokenizer loaded)",
            "estimate_basis": ("rough single-T4 scale from LoCoMo v3: answer 4.5 s/call, "
                               "context 4.8 s per ~3k prompt tokens; not a measurement")}


def print_dry_run(d: dict) -> None:
    def fmt(value):
        return "n/a" if value is None else f"{value:.0f}"
    print("[dry-run] no model loaded, nothing written")
    for strategy, value in d["per_strategy"].items():
        if value is None:
            print(f"  {strategy}: n/a: no run")
            continue
        print(f"  {strategy}: items={value['items']} sessions={value['sessions']} skipped={value['skipped']} "
              f"calls(answer/ctx)={value['answer_calls']}/{value['ctx_calls']} "
              f"ctx_items_dropped={value['ctx_truncated_items_dropped']} ctx_over_budget={value['ctx_over_budget']}\n"
              f"      answer prompt tokens mean={fmt(value['answer_prompt_tokens']['mean'])} "
              f"max={value['answer_prompt_tokens']['max']}"
              f" | ctx prompt tokens mean={fmt(value['ctx_prompt_tokens']['mean'])} "
              f"max={value['ctx_prompt_tokens']['max']} (budget {d['ctx_budget_tokens']})")
        for session, per in sorted(d["per_session"].items()):
            if strategy in per:
                entry = per[strategy]
                print(f"      {session}: items={entry['items']} answer={entry['answer_calls']} "
                      f"ctx={entry['ctx_calls']} skipped={entry['skipped']}")
    print(f"  total judge calls: {d['total_calls']}  excluded runs: {d['excluded_runs']}  ({d['token_estimate']})")
    print(f"  estimated GPU time: {d['estimated_gpu_seconds']:.0f} s "
          f"({d['estimated_gpu_seconds'] / 3600:.1f} h) on one T4; {d['estimate_basis']}")


# --------------------------------------------------------------------------- merge / calibration

def merge_shards(out_dir: Path) -> dict:
    info = jl.merge_shards(out_dir)
    recs = jl.load_judged(out_dir)
    info["ctx_skipped_by_reason"] = dict(Counter(r.get("ctx_skip_reason") for r in recs if r.get("ctx_skip_reason")))
    info["ctx_truncated_counts"] = dict(Counter(r.get("ctx_truncated") for r in recs if r.get("ctx_truncated")))
    (out_dir / "run_info.json").write_text(json.dumps(info, indent=2, ensure_ascii=False), encoding="utf-8")
    return info


def _outdated_text(record: dict) -> str:
    values = record.get("outdated_values")
    if isinstance(values, dict):
        values = list(values.values())
    return "; ".join(str(value) for value in (values or []) if value)


def _is_counterfactual_candidate(record: dict) -> bool:
    return (not record.get("skip_reason")
            and record.get("conflict_status") == "determined"
            and record.get("answer_status") in ("outdated", "neither", "both"))


def export_calibration(out_dir: Path, n: int, seed: int) -> Path:
    records = jl.load_judged(out_dir)
    normal: dict[tuple, list[dict]] = defaultdict(list)
    special: dict[tuple, list[dict]] = defaultdict(list)
    for record in records:
        if record.get("answer_score") is None:
            continue
        band = jl._band(record)
        normal[(record.get("subset"), str(record.get("context_len")), record["strategy"], band)].append(record)
        if record.get("skip_reason") == "abstain":
            special[("abstained", record["strategy"], band)].append(record)
        if _is_counterfactual_candidate(record):
            special[("counterfactual", record["strategy"], band)].append(record)
    rng = random.Random(seed)
    for bucket in list(normal.values()) + list(special.values()):
        rng.shuffle(bucket)

    picked: list[dict] = []
    seen: set[str] = set()
    limit = min(n, len(records))

    def take(bucket: list[dict]) -> bool:
        while bucket:
            record = bucket.pop()
            if record["item_id"] not in seen:
                picked.append(record)
                seen.add(record["item_id"])
                return True
        return False

    # Guarantee special coverage when such items exist and there is room.
    for key in sorted(special, key=str):
        if len(picked) >= limit:
            break
        take(special[key])
    keys = sorted(normal, key=str)
    while len(picked) < limit:
        progressed = False
        for key in keys:
            if len(picked) >= limit:
                break
            if take(normal[key]):
                progressed = True
        if not progressed:
            break
    rng.shuffle(picked)

    cal = out_dir / "calibration"
    cal.mkdir(parents=True, exist_ok=True)
    with (cal / f"calibration_{n}.csv").open("w", newline="", encoding="utf-8") as labeled, \
            (cal / "calibration_key.csv").open("w", newline="", encoding="utf-8") as key_file:
        writer, key_writer = csv.writer(labeled), csv.writer(key_file)
        writer.writerow(["cal_id", "question", "gold", "answer", "subset", "context_len",
                         "outdated_values", "context", "human_score", "human_ctx_score"])
        key_writer.writerow(["cal_id", "item_id", "strategy", "session_id", "subset", "context_len",
                             "judge_answer_score", "judge_ctx_score", "substring_exact_match", "exact_match",
                             "success", "abstained", "answer_status", "conflict_status",
                             "gold_fact_serial", "outdated_serials"])
        for index, record in enumerate(picked, 1):
            cal_id = f"c{index:04d}"
            context = "\n".join(f"[{alias}] {text}" for alias, text in record.get("ctx_excerpts", []))
            writer.writerow([cal_id, record.get("question", ""), record.get("gold", ""),
                             record.get("extracted_answer", ""), record.get("subset", ""),
                             record.get("context_len", ""), _outdated_text(record), context, "", ""])
            key_writer.writerow([cal_id, record["item_id"], record["strategy"], record.get("session_id", ""),
                                 record.get("subset", ""), record.get("context_len", ""),
                                 record.get("answer_score"), record.get("ctx_score"),
                                 record.get("substring_exact_match"), record.get("exact_match"),
                                 record.get("success"), record.get("abstained"),
                                 record.get("answer_status"), record.get("conflict_status"),
                                 record.get("gold_fact_serial"), json.dumps(record.get("outdated_serials", []))])
    return cal / f"calibration_{n}.csv"


def _binary_stats(human: list[int], judge: list[int], model: list[int], labels=(0, 1)) -> dict:
    return {
        "human_vs_model": {"agreement": stats.agreement(human, model)["exact"],
                           "kappa": stats.weighted_kappa(human, model, labels)},
        "judge_vs_model": {"agreement": stats.agreement(judge, model)["exact"],
                           "kappa": stats.weighted_kappa(judge, model, labels)},
    }


def score_calibration(labeled: Path, key_path: Path, settings: lj.Settings) -> tuple[dict, str]:
    key = {row["cal_id"]: row for row in csv.DictReader(key_path.open(encoding="utf-8"))}
    rows = list(csv.DictReader(labeled.open(encoding="utf-8")))
    report: dict[str, Any] = {}
    lines = [f"calibration: {len(rows)} rows in {labeled.name}"]
    fmt = lambda value: "n/a" if value is None else f"{value:.3f}"

    for name, human_col, judge_col, cls in (
            ("answer", "human_score", "judge_answer_score", lj.answer_class),
            ("context", "human_ctx_score", "judge_ctx_score", lj.ctx_class)):
        pairs = []
        for row in rows:
            human = jl._int(row[human_col])
            judge = jl._opt_int(key[row["cal_id"]][judge_col])
            if human is not None and judge is not None:
                pairs.append((row, human, judge))
        human_scores = [pair[1] for pair in pairs]
        judge_scores = [pair[2] for pair in pairs]
        agreement = stats.agreement(human_scores, judge_scores)
        rep = {**agreement, "qwk": stats.weighted_kappa(human_scores, judge_scores),
               "spearman": stats.spearman(human_scores, judge_scores),
               "confusion_human_rows_judge_cols": stats.confusion(human_scores, judge_scores) if pairs else None,
               "class_agreement": (sum(cls(h, settings) == cls(j, settings)
                                       for h, j in zip(human_scores, judge_scores)) / len(human_scores)
                                   if human_scores else None)}
        by_subset: dict[str, dict] = {}
        for subset in sorted({pair[0].get("subset", "") for pair in pairs}):
            sub = [(h, j) for row, h, j in pairs if row.get("subset", "") == subset]
            by_subset[subset or "unknown"] = {
                "n": len(sub),
                "exact": stats.agreement([h for h, _ in sub], [j for _, j in sub])["exact"]}
        rep["by_subset"] = by_subset
        if name == "answer":
            det = [(human, judge, key[row["cal_id"]]) for row, human, judge in pairs
                   if key[row["cal_id"]]["substring_exact_match"] in ("True", "False", "true", "false")]
            if det:
                threshold = settings.data["answer"]["correct_min"]
                humans = [int(human >= threshold) for human, _, _ in det]
                judges = [int(judge >= threshold) for _, judge, _ in det]
                substring = [int(str(k["substring_exact_match"]).lower() == "true") for _, _, k in det]
                success = [int(str(k["success"]).lower() == "true") for _, _, k in det]
                exact = [int(str(k["exact_match"]).lower() == "true") for _, _, k in det]
                rep["vs_mab_match"] = {
                    "n": len(det),
                    **_binary_stats(humans, judges, substring),
                    "human_vs_success": _binary_stats(humans, judges, success)["human_vs_model"],
                    "judge_vs_success": _binary_stats(humans, judges, success)["judge_vs_model"],
                    "substring_vs_success_agreement": stats.agreement(substring, success)["exact"],
                    "substring_vs_exact_agreement": stats.agreement(substring, exact)["exact"],
                    "exact_match_rate": sum(exact) / len(exact) if exact else None,
                }
            biggest = sorted(pairs, key=lambda pair: -abs(pair[1] - pair[2]))[:10]
            rep["largest_disagreements"] = [
                {"cal_id": row["cal_id"], "subset": row.get("subset"), "question": row.get("question"),
                 "gold": row.get("gold"), "answer": row.get("answer"),
                 "human": human, "judge": judge} for row, human, judge in biggest]
        report[name] = rep
        lines.append(f"[{name}] n={agreement['n']} exact={fmt(agreement['exact'])} "
                     f"within_one={fmt(agreement['within_one'])} qwk={fmt(rep['qwk'])} "
                     f"spearman={fmt(rep['spearman'])} class_agreement={fmt(rep['class_agreement'])}")
        lines.append("  by subset (n, exact): " + ", ".join(
            f"{subset}={value['n']}/{fmt(value['exact'])}" for subset, value in by_subset.items()))
        if pairs:
            lines.append("  confusion (rows=human 0..5, cols=judge 0..5):")
            lines += ["   " + " ".join(f"{value:3d}" for value in row)
                      for row in rep["confusion_human_rows_judge_cols"]]
        if name == "answer" and "vs_mab_match" in rep:
            vs = rep["vs_mab_match"]
            lines.append(f"  vs mab_match_v1, n={vs['n']}: "
                         f"human_vs_substring agreement={fmt(vs['human_vs_model']['agreement'])} "
                         f"kappa={fmt(vs['human_vs_model']['kappa'])} | "
                         f"judge_vs_substring agreement={fmt(vs['judge_vs_model']['agreement'])} "
                         f"kappa={fmt(vs['judge_vs_model']['kappa'])} | "
                         f"substring_vs_exact={fmt(vs['substring_vs_exact_agreement'])}")
            lines.append("  largest disagreements:")
            lines += [f"   {item['cal_id']} [{item['subset']}]: human={item['human']} judge={item['judge']} | "
                      f"Q: {item['question']} | gold: {item['gold']} | answer: {item['answer']}"
                      for item in rep["largest_disagreements"]]
    return report, "\n".join(lines)


# --------------------------------------------------------------------------- main

def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", action="append", required=True, type=Path,
                        help="run root, raw/memoryagentbench dir or session folder")
    parser.add_argument("--strategies", nargs="+", default=["rag", "episodic", "mem1"])
    parser.add_argument("--out", type=Path, default=None, help="default: <first root parent>/_judge_outputs")
    parser.add_argument("--judge-dir", type=Path, default=None,
                        help="use this judge output folder instead of the derived name")
    parser.add_argument("--model", default=SELENE)
    parser.add_argument("--revision", default=None)
    parser.add_argument("--quant", choices=["4bit", "fp16"], default="4bit")
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--ctx-budget-tokens", type=int, default=None)
    parser.add_argument("--shard", default=None, help="i/n")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--session", action="append", default=None, metavar="SESSION_ID")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--mock", action="store_true")
    parser.add_argument("--merge", action="store_true")
    parser.add_argument("--export-calibration", type=int, default=None, metavar="N")
    parser.add_argument("--score-calibration", type=Path, default=None, metavar="labeled.csv")
    parser.add_argument("--calibration-key", type=Path, default=None)
    parser.add_argument("--calibration-seed", type=int, default=1337)
    parser.add_argument("--prompts", choices=sorted(mj.PROMPT_FILES), default="v1", help="judge prompt version")
    parser.add_argument("--calls", choices=["both", "answer", "ctx"], default="both",
                        help="which judge calls to run")
    parser.add_argument("--cutoffs", type=Path, default=mj.DEFAULT_CUTOFFS)
    args = parser.parse_args(argv)

    settings = mj.Settings.load(args.cutoffs)
    if args.ctx_budget_tokens is not None:
        settings.data["limits"]["ctx_token_budget"] = args.ctx_budget_tokens
    prompts = mj.load_prompts(args.prompts)
    tag = "mock-judge" if args.mock else jl._tag(args.model)
    base = args.out if args.out else args.root[0].parent / "_judge_outputs"
    out_dir = base / f"mab_judge_{tag}_{prompts.version}"
    if args.judge_dir:
        out_dir = args.judge_dir
    lj.assert_outside(out_dir, args.root)

    if args.merge:
        info = merge_shards(out_dir)
        print(f"[merge] {info['counts']['items']} items -> {out_dir / 'items.jsonl'}")
        return 0
    if args.export_calibration:
        print(f"[calibration] wrote {export_calibration(out_dir, args.export_calibration, args.calibration_seed)}")
        return 0
    if args.score_calibration:
        report, text = score_calibration(
            args.score_calibration,
            args.calibration_key or out_dir / "calibration" / "calibration_key.csv", settings)
        (out_dir / "calibration").mkdir(parents=True, exist_ok=True)
        (out_dir / "calibration" / "calibration_report.json").write_text(
            json.dumps(report, indent=2), encoding="utf-8")
        (out_dir / "calibration" / "calibration_report.txt").write_text(text, encoding="utf-8")
        print(text)
        return 0

    items, excluded = mj.collect_items_report(args.root, args.strategies, diagnose=md.make_diagnoser)
    duplicates = [item_id for item_id, count in Counter(item["item_id"] for item in items).items() if count > 1]
    if duplicates:
        raise SystemExit(f"duplicate item ids across --root values: {duplicates[:3]}")
    if args.session:
        wanted = set(args.session)
        items = [item for item in items if item["session_id"] in wanted]
        if not items:
            raise SystemExit(f"no items for sessions {sorted(wanted)}")
    shard = lj.parse_shard(args.shard) if args.shard else None
    items = lj.select_shard(items, shard)
    if args.limit:
        items = items[:args.limit]
    if args.dry_run:
        print_dry_run(dry_run(items, excluded, prompts, settings, args.strategies))
        return 0
    if not items:
        raise SystemExit("no items to judge")

    judge = mj.MabMockJudge() if args.mock else MabSeleneJudge(args.model, args.quant, args.revision)
    suffix = f".shard{shard[0]}of{shard[1]}" if shard else ""
    cache = lj.Cache(out_dir / f"cache{suffix}.jsonl")
    started = time.perf_counter()

    def progress(done: int, total: int) -> None:
        stats_obj = getattr(judge, "stats", None)
        rate = (f" {stats_obj['generated_tokens'] / stats_obj['seconds']:.1f} tok/s"
                if stats_obj and stats_obj["seconds"] else "")
        print(f"[judge] {done}/{total} calls {time.perf_counter() - started:.0f}s{rate}",
              file=sys.stderr, flush=True)

    calls = mj.CALLS if args.calls == "both" else (args.calls,)
    results = mj.judge_items(items, judge, prompts, settings, cache, args.batch_size, progress,
                             calls, budget=settings.limits["ctx_token_budget"])
    extra = {
        "roots": [str(root) for root in args.root], "shard": args.shard, "limit": args.limit,
        "sessions": args.session, "strategies": args.strategies, "excluded": excluded,
        "excluded_runs": len(excluded), "ctx_budget_tokens": settings.limits["ctx_token_budget"],
        "ctx_skipped_by_reason": dict(Counter(r.get("ctx_skip_reason") for r in results if r.get("ctx_skip_reason"))),
        "ctx_truncated_counts": dict(Counter(r.get("ctx_truncated") for r in results if r.get("ctx_truncated"))),
        "seconds": round(time.perf_counter() - started, 1),
        "judge_stats": getattr(judge, "stats", None),
        "gpu": judge.gpu_info() if hasattr(judge, "gpu_info") else [],
    }
    info = lj.build_run_info(results, judge, prompts, settings, " ".join(sys.argv), extra)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"items{suffix}.jsonl").write_text(
        "".join(json.dumps(record, ensure_ascii=False) + "\n" for record in results), encoding="utf-8")
    (out_dir / f"run_info{suffix}.json").write_text(
        json.dumps(info, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[judge] {len(results)} items -> {out_dir}  answer hist={info['answer_score_histogram']} "
          f"ctx hist={info['ctx_score_histogram']} parse_failed={info['counts']['parse_failed_calls']} "
          f"ctx_truncated={info.get('ctx_truncated_counts', {})}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
