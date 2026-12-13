"""Merge a MEM1 LoRA adapter (incl. its trained <tool_call> token rows) into the fp16 base for vLLM.

    python remote/merge_adapter.py --adapter weights/best_adapter_run04 --out /tmp/merged_run04

vLLM's LoRA loader does not support PEFT `trainable_token_indices` (the adapter also trains the
<tool_call>/</tool_call> rows of embed_tokens and lm_head), so the adapter is folded into the base
weights instead. Ported from SFT_training_results/eval_closed_loop/merge_adapter.py, plus the
adapter's SHA-256 in merge_meta.json, which llm/vllm_backend.py checks before every run.

Check before saving: on a contract-format probe prompt, the merged model's logits must match the
unmerged PeftModel (greedy next-token agreement >= 0.98, max |logit diff| printed). Run it in its
own process: it frees the GPUs when it exits, before the vLLM server starts.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

PROBE = ("<system>\nYou are a tool-using agent.\n</system>\n\n<user>\nI moved to Lisbon last week.\n</user>\n\n"
         "<tools>\n{\"tools\":[]}\n</tools>\n\n<context>\n{\"current_datetime\":\"2023/05/26 (Fri) 16:15\"}\n"
         "</context>\n\n<IS>\n\n</IS>")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="Qwen/Qwen2.5-7B")
    ap.add_argument("--adapter", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--gpu-mem-gib", default="13.5")
    args = ap.parse_args()
    out = args.out
    adapter_sha = sha256(args.adapter / "adapter_model.safetensors")
    meta_path = out / "merge_meta.json"
    if meta_path.is_file() and json.loads(meta_path.read_text()).get("adapter_sha256") == adapter_sha:
        print(f"{out} already holds this adapter merged ({adapter_sha[:12]}); nothing to do")
        return

    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0 = time.time()
    n_gpu = torch.cuda.device_count()
    kw = {"device_map": "balanced", "max_memory": {i: f"{args.gpu_mem_gib}GiB" for i in range(n_gpu)}} if n_gpu else {}
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float16, **kw)
    tok = AutoTokenizer.from_pretrained(str(args.adapter))
    model = PeftModel.from_pretrained(model, str(args.adapter))
    model.eval()
    ids = tok(PROBE, return_tensors="pt", add_special_tokens=False).input_ids.to(next(model.parameters()).device)
    with torch.no_grad():
        before = model(ids).logits.float().cpu()
    merged = model.merge_and_unload()
    with torch.no_grad():
        after = merged(ids).logits.float().cpu()
    diff = (before - after).abs().max().item()
    agree = (before.argmax(-1) == after.argmax(-1)).float().mean().item()
    print(f"merge check: max |logit diff| {diff:.4f} (logit scale {before.abs().max().item():.1f}), "
          f"greedy-token agreement {agree:.4f}", flush=True)
    if agree < 0.98:
        raise SystemExit("merged model disagrees with the adapter model; not saving")
    out.mkdir(parents=True, exist_ok=True)
    merged.save_pretrained(str(out), safe_serialization=True, max_shard_size="4GB")
    tok.save_pretrained(str(out))
    meta_path.write_text(json.dumps({"adapter": str(args.adapter), "adapter_sha256": adapter_sha, "base": args.model,
                                     "dtype": "float16", "max_logit_diff": diff, "greedy_agreement": agree,
                                     "seconds": round(time.time() - t0)}, indent=2))
    print(f"saved merged model to {out} in {time.time() - t0:.0f}s (adapter {adapter_sha[:12]})", flush=True)


if __name__ == "__main__":
    main()
