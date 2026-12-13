#!/usr/bin/env python
"""Offline LoCoMo judge (0-5 scores) over saved run folders. Never writes inside the run roots.

    python scripts/judge_locomo.py --root full_benchmark_runs/<run> --strategies rag episodic \
        --model AtlaAI/Selene-1-Mini-Llama-3.1-8B --quant 4bit --batch-size 8 [--shard 0/2] [--limit N]
    python scripts/judge_locomo.py ... --dry-run | --mock
    python scripts/judge_locomo.py ... --merge
    python scripts/judge_locomo.py ... --export-calibration 100
    python scripts/judge_locomo.py ... --score-calibration labeled.csv

Standalone on Kaggle: copy scripts/judge_locomo.py, evaluator/ and configs/locomo_judge_cutoffs_v1.yaml next to a copy of
the results folder; needs torch, transformers, bitsandbytes, accelerate, pyyaml (nltk is optional).
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import re
import statistics
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Optional

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from evaluator import judge_stats as stats  # noqa: E402
from evaluator import locomo_judge as lj  # noqa: E402

SELENE = "AtlaAI/Selene-1-Mini-Llama-3.1-8B"


class SeleneJudge:
    """HF causal-LM judge, greedy decoding, left-padded batches, Llama-3 chat template from the tokenizer."""

    def __init__(self, model_id: str, quant: str = "4bit", revision: Optional[str] = None):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
        self._torch = torch
        self.model_id, self.quantization = model_id, quant
        self.tok = AutoTokenizer.from_pretrained(model_id, revision=revision)
        self.tok.padding_side = "left"
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        kwargs: dict[str, Any] = {"device_map": "auto", "revision": revision}
        if quant == "4bit":
            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.float16)
        else:
            kwargs["torch_dtype"] = torch.float16
        self.model = AutoModelForCausalLM.from_pretrained(model_id, **kwargs).eval()
        self.revision = revision or self._resolved_revision(model_id) or getattr(self.model.config, "_commit_hash", None) or "unknown"
        self.stats = {"generated_tokens": 0, "prompt_tokens": 0, "seconds": 0.0, "batches": 0}

    @staticmethod
    def _resolved_revision(model_id: str) -> Optional[str]:
        # The cached snapshot folder is named after the commit hash of the files actually loaded.
        try:
            from huggingface_hub import snapshot_download
            return Path(snapshot_download(model_id, local_files_only=True)).name
        except Exception:
            return None

    def gpu_info(self) -> list[str]:
        t = self._torch
        return [t.cuda.get_device_name(i) for i in range(t.cuda.device_count())] if t.cuda.is_available() else []

    def generate(self, requests: list[lj.JudgeRequest]) -> list[str]:
        t0 = time.perf_counter()
        texts = [self.tok.apply_chat_template([{"role": "user", "content": r.prompt}], tokenize=False,
                                              add_generation_prompt=True) for r in requests]
        enc = self.tok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to(self.model.device)
        with self._torch.no_grad():
            out = self.model.generate(**enc, max_new_tokens=max(r.max_new_tokens for r in requests),
                                      do_sample=False, pad_token_id=self.tok.pad_token_id)
        new = out[:, enc["input_ids"].shape[1]:]
        self.stats["generated_tokens"] += int((new != self.tok.pad_token_id).sum())
        self.stats["prompt_tokens"] += int(enc["attention_mask"].sum())
        self.stats["seconds"] += time.perf_counter() - t0
        self.stats["batches"] += 1
        return self.tok.batch_decode(new, skip_special_tokens=True)


# --------------------------------------------------------------------------- dry run

def dry_run(items: list[dict], excluded: list[dict], prompts: lj.PromptSet, settings: lj.Settings,
            strategies: list[str]) -> dict[str, Any]:
    per: dict[str, dict] = {}
    budget = settings.limits["ctx_token_budget"]
    for s in strategies:
        sub = [i for i in items if i["strategy"] == s]
        if not sub:
            per[s] = None
            continue
        a_tok, c_tok, trunc = [], [], 0
        for i in sub:
            if not i["skip_reason"]:
                a_tok.append(lj.approx_tokens(lj.build_answer_prompt(i, prompts)))
            p, meta = lj.build_context_prompt(i, prompts, budget)
            c_tok.append(lj.approx_tokens(p))
            trunc += meta["truncated"]
        per[s] = {"sessions": len({i["session_id"] for i in sub}), "items": len(sub),
                  "skipped": dict(Counter(i["skip_reason"] for i in sub if i["skip_reason"])),
                  "answer_calls": len(a_tok), "ctx_calls": len(c_tok), "ctx_truncated": trunc,
                  "answer_prompt_tokens": {"mean": statistics.mean(a_tok) if a_tok else None, "max": max(a_tok, default=None)},
                  "ctx_prompt_tokens": {"mean": statistics.mean(c_tok), "max": max(c_tok)}}
    total = sum(v["answer_calls"] + v["ctx_calls"] for v in per.values() if v)
    return {"per_strategy": per, "total_calls": total, "excluded_runs": len(excluded),
            "token_estimate": "words*1.3 (no tokenizer loaded)"}


def print_dry_run(d: dict) -> None:
    print("[dry-run] no model loaded, nothing written")
    for s, v in d["per_strategy"].items():
        print(f"  {s}: n/a: no run" if v is None else
              f"  {s}: sessions={v['sessions']} items={v['items']} skipped={v['skipped']} calls(answer/ctx)="
              f"{v['answer_calls']}/{v['ctx_calls']} ctx_truncated={v['ctx_truncated']}\n"
              f"      answer prompt tokens mean={v['answer_prompt_tokens']['mean']:.0f} max={v['answer_prompt_tokens']['max']}"
              f" | ctx prompt tokens mean={v['ctx_prompt_tokens']['mean']:.0f} max={v['ctx_prompt_tokens']['max']}")
    print(f"  total judge calls: {d['total_calls']}  excluded runs: {d['excluded_runs']}  ({d['token_estimate']})")


# --------------------------------------------------------------------------- merge / calibration

def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def load_judged(out_dir: Path) -> list[dict]:
    files = sorted(out_dir.glob("items.shard*.jsonl")) or [out_dir / "items.jsonl"]
    seen: dict[str, dict] = {}
    for f in files:
        for r in _read_jsonl(f):
            seen[r["item_id"]] = r
    return [seen[k] for k in sorted(seen)]


def merge_shards(out_dir: Path) -> dict:
    shards = sorted(out_dir.glob("run_info.shard*.json"))
    if not shards:
        raise SystemExit(f"no shard files in {out_dir}")
    recs = load_judged(out_dir)
    info = json.loads(shards[0].read_text(encoding="utf-8"))
    info.pop("shard", None)
    info["counts"] = {"items": len(recs), "skipped_by_reason": dict(Counter(r["skip_reason"] for r in recs if r["skip_reason"])),
                      "cached_calls": sum(v for r in recs for v in r["cache_hit"].values()),
                      "parse_failed_calls": sum(s == "failed" for r in recs for s in r["parse_status"].values())}
    info["answer_score_histogram"] = lj.histogram(r["answer_score"] for r in recs)
    info["ctx_score_histogram"] = lj.histogram(r["ctx_score"] for r in recs)
    info["merged_shards"] = [p.name for p in shards]
    lj.write_outputs(out_dir, recs, info)
    return info


def _band(r: dict) -> str:
    s = r.get("answer_score")
    return "missing" if s is None else "0-1" if s <= 1 else "2-3" if s <= 3 else "4-5"


def export_calibration(out_dir: Path, n: int, seed: int) -> Path:
    recs = load_judged(out_dir)
    strata: dict[tuple, list[dict]] = defaultdict(list)
    for r in recs:
        strata[(r["category_id"], r["strategy"], _band(r))].append(r)
    rng = random.Random(seed)
    for k in strata:
        rng.shuffle(strata[k])
    keys, picked = sorted(strata, key=str), []
    while len(picked) < min(n, len(recs)):
        for k in keys:
            if strata[k] and len(picked) < n:
                picked.append(strata[k].pop())
    rng.shuffle(picked)
    cal = out_dir / "calibration"
    cal.mkdir(parents=True, exist_ok=True)
    with (cal / f"calibration_{n}.csv").open("w", newline="", encoding="utf-8") as f, \
            (cal / "calibration_key.csv").open("w", newline="", encoding="utf-8") as g:
        w = csv.writer(f)
        w.writerow(["cal_id", "question", "gold", "answer", "session_date", "context", "human_score", "human_ctx_score"])
        k = csv.writer(g)
        k.writerow(["cal_id", "item_id", "strategy", "category_id", "judge_answer_score", "judge_ctx_score",
                    "strict_success", "strict_f1"])
        for n_, r in enumerate(picked, 1):
            cid = f"c{n_:04d}"
            ctx = "\n".join(f"[{a}] {t}" for a, t in r.get("ctx_excerpts", []))
            w.writerow([cid, r["question"], r["gold"], r["extracted_answer"], r["session_date"], ctx, "", ""])
            k.writerow([cid, r["item_id"], r["strategy"], r["category_id"], r["answer_score"], r["ctx_score"],
                        r["strict_success"], r["strict_f1"]])
    return cal / f"calibration_{n}.csv"


def _int(s: str) -> Optional[int]:
    s = (s or "").strip()
    return int(s) if re.fullmatch(r"[0-5]", s) else None


def _opt_int(s) -> Optional[int]:
    return None if s in (None, "", "None") else int(float(s))


def score_calibration(labeled: Path, key_path: Path, settings: lj.Settings) -> tuple[dict, str]:
    key = {r["cal_id"]: r for r in csv.DictReader(key_path.open(encoding="utf-8"))}
    rows = list(csv.DictReader(labeled.open(encoding="utf-8")))
    report: dict[str, Any] = {}
    lines = [f"calibration: {len(rows)} rows in {labeled.name}"]
    for name, col, jcol, cls in (("answer", "human_score", "judge_answer_score", lj.answer_class),
                                 ("context", "human_ctx_score", "judge_ctx_score", lj.ctx_class)):
        pairs = []
        for r in rows:
            h, j = _int(r[col]), _opt_int(key[r["cal_id"]][jcol])
            if h is not None and j is not None:
                pairs.append((r, h, j))
        hs, js = [p[1] for p in pairs], [p[2] for p in pairs]
        ag = stats.agreement(hs, js)
        rep = {**ag, "qwk": stats.weighted_kappa(hs, js), "spearman": stats.spearman(hs, js),
               "confusion_human_rows_judge_cols": stats.confusion(hs, js) if pairs else None,
               "class_agreement": (sum(cls(h, settings) == cls(j, settings) for h, j in zip(hs, js)) / len(hs)) if hs else None}
        if name == "answer":
            strict = [(h, key[r["cal_id"]]) for r, h, _ in pairs if key[r["cal_id"]]["strict_success"] not in ("", "None")]
            hb = [int(h >= settings.data["answer"]["correct_min"]) for h, _ in strict]
            sb = [int(k["strict_success"] == "True") for _, k in strict]
            f1 = [(h, float(k["strict_f1"])) for h, k in strict if k["strict_f1"] not in ("", "None")]
            rep["vs_strict"] = {"n": len(strict), "binary_agreement": stats.agreement(hb, sb)["exact"],
                                "binary_kappa": stats.weighted_kappa(hb, sb, (0, 1)),
                                "spearman_human_vs_strict_f1": stats.spearman([h for h, _ in f1], [x for _, x in f1])}
            big = sorted(pairs, key=lambda p: -abs(p[1] - p[2]))[:10]
            rep["largest_disagreements"] = [{"cal_id": p[0]["cal_id"], "question": p[0]["question"], "gold": p[0]["gold"],
                                             "answer": p[0]["answer"], "human": p[1], "judge": p[2]} for p in big]
        report[name] = rep
        f = lambda x: "n/a" if x is None else f"{x:.3f}"
        lines.append(f"[{name}] n={ag['n']} exact={f(ag['exact'])} within_one={f(ag['within_one'])} qwk={f(rep['qwk'])} "
                     f"spearman={f(rep['spearman'])} class_agreement={f(rep['class_agreement'])}")
        if pairs:
            lines.append("  confusion (rows=human 0..5, cols=judge 0..5):")
            lines += ["   " + " ".join(f"{v:3d}" for v in row) for row in rep["confusion_human_rows_judge_cols"]]
        if name == "answer":
            vs = rep["vs_strict"]
            lines.append(f"  vs strict scorer: n={vs['n']} binary_agreement={f(vs['binary_agreement'])} "
                         f"kappa={f(vs['binary_kappa'])} spearman(F1)={f(vs['spearman_human_vs_strict_f1'])}")
            lines.append("  largest disagreements:")
            lines += [f"   {d['cal_id']}: human={d['human']} judge={d['judge']} | Q: {d['question']} | gold: {d['gold']} | "
                      f"answer: {d['answer']}" for d in rep["largest_disagreements"]]
    return report, "\n".join(lines)


# --------------------------------------------------------------------------- main

def _tag(model: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "-", model.split("/")[-1]).lower()


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", action="append", required=True, type=Path, help="run root, raw/locomo dir or session folder")
    ap.add_argument("--strategies", nargs="+", default=["rag", "episodic", "mem1"])
    ap.add_argument("--out", type=Path, default=None, help="default: <first root parent>/_judge_outputs")
    ap.add_argument("--model", default=SELENE)
    ap.add_argument("--revision", default=None)
    ap.add_argument("--quant", choices=["4bit", "fp16"], default="4bit")
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--shard", default=None, help="i/n")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--mock", action="store_true")
    ap.add_argument("--merge", action="store_true")
    ap.add_argument("--export-calibration", type=int, default=None, metavar="N")
    ap.add_argument("--score-calibration", type=Path, default=None, metavar="labeled.csv")
    ap.add_argument("--calibration-key", type=Path, default=None)
    ap.add_argument("--calibration-seed", type=int, default=1337)
    ap.add_argument("--prompts", choices=sorted(lj.PROMPT_FILES), default="v3", help="judge prompt version")
    ap.add_argument("--calls", choices=["both", "answer", "ctx"], default="both", help="which judge calls to run")
    ap.add_argument("--cutoffs", type=Path, default=lj.DEFAULT_CUTOFFS)
    args = ap.parse_args(argv)

    settings, prompts = lj.Settings.load(args.cutoffs), lj.PromptSet.for_version(args.prompts)
    tag = "mock-judge" if args.mock else _tag(args.model)
    base = args.out if args.out else args.root[0].parent / "_judge_outputs"
    out_dir = base / f"locomo_judge_{tag}_{prompts.version}"
    lj.assert_outside(out_dir, args.root)

    if args.merge:
        info = merge_shards(out_dir)
        print(f"[merge] {info['counts']['items']} items -> {out_dir / 'items.jsonl'}")
        return 0
    if args.export_calibration:
        print(f"[calibration] wrote {export_calibration(out_dir, args.export_calibration, args.calibration_seed)}")
        return 0
    if args.score_calibration:
        report, text = score_calibration(args.score_calibration,
                                         args.calibration_key or out_dir / "calibration" / "calibration_key.csv", settings)
        (out_dir / "calibration").mkdir(parents=True, exist_ok=True)
        (out_dir / "calibration" / "calibration_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        (out_dir / "calibration" / "calibration_report.txt").write_text(text, encoding="utf-8")
        print(text)
        return 0

    items, excluded = lj.collect_items_report(args.root, args.strategies)
    shard = lj.parse_shard(args.shard) if args.shard else None
    items = lj.select_shard(items, shard)
    if args.limit:
        items = items[:args.limit]
    if args.dry_run:
        print_dry_run(dry_run(items, excluded, prompts, settings, args.strategies))
        return 0
    if not items:
        raise SystemExit("no items to judge")

    judge = lj.MockJudge() if args.mock else SeleneJudge(args.model, args.quant, args.revision)
    suffix = f".shard{shard[0]}of{shard[1]}" if shard else ""
    cache = lj.Cache(out_dir / f"cache{suffix}.jsonl")
    t0 = time.perf_counter()

    def progress(done: int, total: int) -> None:
        st = getattr(judge, "stats", None)
        tps = f" {st['generated_tokens'] / st['seconds']:.1f} tok/s" if st and st["seconds"] else ""
        print(f"[judge] {done}/{total} calls {time.perf_counter() - t0:.0f}s{tps}", file=sys.stderr, flush=True)

    results = lj.judge_items(items, judge, prompts, settings, cache, args.batch_size, progress,
                             lj.CALLS if args.calls == "both" else (args.calls,))
    extra = {"roots": [str(r) for r in args.root], "shard": args.shard, "limit": args.limit,
             "strategies": args.strategies, "excluded_runs": len(excluded),
             "seconds": round(time.perf_counter() - t0, 1), "judge_stats": getattr(judge, "stats", None),
             "gpu": judge.gpu_info() if hasattr(judge, "gpu_info") else []}
    info = lj.build_run_info(results, judge, prompts, settings, " ".join(sys.argv), extra)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"items{suffix}.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in results),
                                                  encoding="utf-8")
    (out_dir / f"run_info{suffix}.json").write_text(json.dumps(info, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[judge] {len(results)} items -> {out_dir}  answer hist={info['answer_score_histogram']} "
          f"ctx hist={info['ctx_score_histogram']} parse_failed={info['counts']['parse_failed_calls']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
