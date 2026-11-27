#!/usr/bin/env python
"""Download the public benchmark data into the gitignored benchmarks/*/data folders.

    python scripts/download_data.py              # LoCoMo, MemoryAgentBench, AMA-Bench
    python scripts/download_data.py --only mab

Sources (MAB pinned to the revision the loader was built against):
  LoCoMo  snap-research/locomo GitHub, data/locomo10.json
  MAB     HF dataset ai-hyz/MemoryAgentBench @ 7ea0669..., Conflict_Resolution split
          (the original upstream Parquet file)
  AMA     HF dataset AMA-bench/AMA-bench, test/open_end_qa_set.jsonl
          (SHA-256 checked against the published checksum)
Also caches the Qwen2.5-0.5B-Instruct tokenizer that AMA episode selection uses.
The custom AdaMem benchmark data is private and is not downloaded here.
Existing files are left untouched.
"""
from __future__ import annotations

import argparse
import hashlib
import shutil
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MAB_REVISION = "7ea066982b140a19337e17e60d45d4076e042faf"
AMA_SHA256 = "45c36052e1520d87ad9de4114f71c9df42d4aac9cf158c0c353e800b653d65ff"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fetch_locomo() -> Path:
    dst = ROOT / "benchmarks/locomo/data/locomo10.json"
    if not dst.exists():
        dst.parent.mkdir(parents=True, exist_ok=True)
        url = "https://raw.githubusercontent.com/snap-research/locomo/main/data/locomo10.json"
        with urllib.request.urlopen(url, timeout=120) as resp, open(dst, "wb") as out:
            shutil.copyfileobj(resp, out)
    return dst


def fetch_mab() -> Path:
    from huggingface_hub import hf_hub_download
    dst = ROOT / "benchmarks/memoryagentbench/data/Conflict_Resolution.parquet"
    if not dst.exists():
        dst.parent.mkdir(parents=True, exist_ok=True)
        src = hf_hub_download("ai-hyz/MemoryAgentBench", "data/Conflict_Resolution-00000-of-00001.parquet",
                              repo_type="dataset", revision=MAB_REVISION)
        shutil.copy(src, dst)
    return dst


def fetch_ama() -> Path:
    from huggingface_hub import hf_hub_download
    from transformers import AutoTokenizer
    dst = ROOT / "benchmarks/ama_bench/data/test/open_end_qa_set.jsonl"
    if not dst.exists():
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(hf_hub_download("AMA-bench/AMA-bench", "test/open_end_qa_set.jsonl", repo_type="dataset"), dst)
    if sha256(dst) != AMA_SHA256:
        raise SystemExit(f"{dst} SHA-256 does not match the documented checksum {AMA_SHA256}")
    AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct")  # cached for AMA token-cap selection
    return dst


FETCHERS = {"locomo": fetch_locomo, "mab": fetch_mab, "ama": fetch_ama}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=sorted(FETCHERS), action="append")
    args = ap.parse_args()
    for name in args.only or FETCHERS:
        path = FETCHERS[name]()
        print(f"{name:7s} {path.relative_to(ROOT)}  sha256={sha256(path)[:16]}...")
    if not (ROOT / "benchmarks/adamem/data").exists():
        print("adamem  benchmarks/adamem/data is missing: the custom AdaMem data is private; copy it in by hand")


if __name__ == "__main__":
    main()
