#!/usr/bin/env python
"""Check whether a Hugging Face model's special-token rows look trained.

Reads only the needed rows of `embed_tokens` and `lm_head` from the model's
safetensors shards using HTTP range requests (no full download, no torch).

A row that was never trained keeps its tiny initialisation, so its L2 norm sits far
below the norm of ordinary vocabulary rows; vocabulary padding rows (ids past the
tokenizer) show what "untrained" looks like for the same model.

    python scripts/checks/check_special_token_rows.py --repo Qwen/Qwen2.5-7B

Writes outputs/checks/special_token_rows__<repo>__<timestamp>.md
"""
from __future__ import annotations

import argparse
import json
import struct
import time
import urllib.request
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]

# Qwen2.5 special tokens worth checking; names are for the report only.
DEFAULT_TOKENS = {
    151643: "<|endoftext|>", 151644: "<|im_start|>", 151645: "<|im_end|>",
    151646: "<|object_ref_start|>", 151647: "<|object_ref_end|>", 151648: "<|box_start|>",
    151649: "<|box_end|>", 151650: "<|quad_start|>", 151651: "<|quad_end|>",
    151652: "<|vision_start|>", 151653: "<|vision_end|>", 151654: "<|vision_pad|>",
    151655: "<|image_pad|>", 151656: "<|video_pad|>", 151657: "<tool_call>",
    151658: "</tool_call>", 151659: "<|fim_prefix|>", 151660: "<|fim_middle|>",
    151661: "<|fim_suffix|>", 151662: "<|fim_pad|>", 151663: "<|repo_name|>",
    151664: "<|file_sep|>",
}
DTYPES = {"BF16": 2, "F16": 2, "F32": 4}


def _get(url: str, start: int | None = None, end: int | None = None) -> bytes:
    headers = {"User-Agent": "adamem-checks"}
    if start is not None:
        headers["Range"] = f"bytes={start}-{end}"
    with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=120) as r:
        return r.read()


def _to_float(raw: bytes, dtype: str) -> np.ndarray:
    if dtype == "BF16":
        return (np.frombuffer(raw, dtype="<u2").astype(np.uint32) << 16).view(np.float32)
    if dtype == "F16":
        return np.frombuffer(raw, dtype="<f2").astype(np.float32)
    return np.frombuffer(raw, dtype="<f4").astype(np.float32)


class TensorReader:
    def __init__(self, base_url: str, shard: str, name: str):
        self.url = f"{base_url}/{shard}"
        header_len = struct.unpack("<Q", _get(self.url, 0, 7))[0]
        header = json.loads(_get(self.url, 8, 8 + header_len - 1))
        meta = header[name]
        self.dtype, self.shape = meta["dtype"], meta["shape"]
        self.data_start = 8 + header_len + meta["data_offsets"][0]
        self.row_bytes = self.shape[1] * DTYPES[self.dtype]

    def rows(self, first: int, count: int) -> np.ndarray:
        start = self.data_start + first * self.row_bytes
        raw = _get(self.url, start, start + count * self.row_bytes - 1)
        return _to_float(raw, self.dtype).reshape(count, self.shape[1])


def analyse(reader: TensorReader, tokens: dict[int, str], normal_first: int, normal_count: int) -> dict:
    normal = np.linalg.norm(reader.rows(normal_first, normal_count), axis=1)
    lo, hi = min(tokens), max(tokens)
    special = reader.rows(lo, hi - lo + 1)
    vocab = reader.shape[0]
    pad_count = min(16, vocab - (hi + 1))
    pad = np.linalg.norm(reader.rows(hi + 1, pad_count), axis=1) if pad_count > 0 else np.array([])
    p1, p50 = float(np.percentile(normal, 1)), float(np.median(normal))
    pad_ref = float(np.median(pad)) if pad.size else None
    rows = []
    for tid, name in sorted(tokens.items()):
        n = float(np.linalg.norm(special[tid - lo]))
        # Untrained = tiny norm, or the same norm as the untrained padding rows.
        same_as_pad = pad_ref is not None and abs(n - pad_ref) <= 0.01 * max(pad_ref, 1e-6)
        rows.append({"id": tid, "name": name, "norm": n, "ratio_to_median": n / p50,
                     "looks_trained": n >= 0.5 * p1 and not same_as_pad})
    return {"shape": reader.shape, "dtype": reader.dtype, "normal_median": p50, "normal_p1": p1,
            "normal_range": (float(normal.min()), float(normal.max())),
            "pad_norms": [float(x) for x in pad], "rows": rows}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo", default="Qwen/Qwen2.5-7B")
    ap.add_argument("--revision", default="main")
    ap.add_argument("--normal-first", type=int, default=1000, help="first ordinary token id sampled")
    ap.add_argument("--normal-count", type=int, default=400)
    ap.add_argument("--out-dir", type=Path, default=ROOT / "outputs" / "checks")
    args = ap.parse_args()

    base_url = f"https://huggingface.co/{args.repo}/resolve/{args.revision}"
    index = json.loads(_get(f"{base_url}/model.safetensors.index.json"))["weight_map"]
    results = {}
    for tensor in ("model.embed_tokens.weight", "lm_head.weight"):
        if tensor not in index:
            results[tensor] = None  # tied embeddings
            continue
        reader = TensorReader(base_url, index[tensor], tensor)
        results[tensor] = analyse(reader, DEFAULT_TOKENS, args.normal_first, args.normal_count)

    stamp = time.strftime("%Y%m%d-%H%M%S")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    out = args.out_dir / f"special_token_rows__{args.repo.replace('/', '_')}__{stamp}.md"
    lines = [f"# Special-token row check: {args.repo} ({args.revision})", "",
             "Rule: a row 'looks trained' when its L2 norm is at least half the 1st-percentile norm of "
             f"{args.normal_count} ordinary token rows (ids {args.normal_first}-"
             f"{args.normal_first + args.normal_count - 1}) and differs from the norm of the vocabulary padding rows "
             "(which are never trained).", ""]
    for tensor, res in results.items():
        lines.append(f"## {tensor}")
        if res is None:
            lines += ["Not present (tied to embed_tokens).", ""]
            continue
        lines += [f"shape {res['shape']}, dtype {res['dtype']}; ordinary rows: median norm "
                  f"{res['normal_median']:.3f}, 1st pct {res['normal_p1']:.3f}, range "
                  f"{res['normal_range'][0]:.3f}-{res['normal_range'][1]:.3f}",
                  f"padding rows (untrained reference): "
                  f"{', '.join(f'{x:.3f}' for x in res['pad_norms']) or 'none'}", "",
                  "| id | token | norm | norm / median | looks trained |", "|---|---|---|---|---|"]
        lines += [f"| {r['id']} | `{r['name']}` | {r['norm']:.3f} | {r['ratio_to_median']:.2f} | "
                  f"{'yes' if r['looks_trained'] else '**NO**'} |" for r in res["rows"]]
        lines.append("")
    out.write_text("\n".join(lines), encoding="utf-8")
    print(out)


if __name__ == "__main__":
    main()
