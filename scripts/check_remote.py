#!/usr/bin/env python
"""Verify the local harness can use the remote Qwen processor configured in .env.

    python scripts/check_remote.py                                   # model from the LoCoMo remote config
    python scripts/check_remote.py --config configs/<remote>.yaml

Checks, in order: /health reachability over Tailscale and auth; model load with the
config's exact spec; a deterministic greedy generation (run twice, must match);
hidden-state extraction (shape == hidden_dim, finite); the remote embedder
(unit norm, related > unrelated similarity). Exits non-zero on the first failure.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from llm.remote_backend import RemoteClient, RemoteEmbedder, RemoteQwenBackend, model_spec_from_config


def step(name: str):
    print(f"[check] {name} ...", flush=True)
    return time.perf_counter()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/phase1_locomo_remote_sample.yaml")
    args = ap.parse_args()
    config = yaml.safe_load(open(ROOT / args.config))
    if config["model"].get("generation_backend") != "remote":
        raise SystemExit(f"{args.config} does not use generation_backend: remote")

    client = RemoteClient()
    t = step(f"health at {client.url}")
    health = client.health()
    if "runtime" not in health:
        raise SystemExit(f"server reachable but token rejected: {health}")
    rt = health["runtime"]
    print(f"        ok in {time.perf_counter() - t:.2f}s: gpu={rt.get('gpu')} torch={rt.get('torch')} "
          f"transformers={rt.get('transformers')} loaded={health.get('loaded_model')}")

    spec = model_spec_from_config(config["model"])
    t = step(f"load {spec}")
    llm = RemoteQwenBackend(spec, client)
    print(f"        ok in {time.perf_counter() - t:.1f}s: hidden_dim={llm.hidden_dim}")

    prompt = "Caroline moved to Boston in May 2023. Question: Where did Caroline move? Answer in a few words."
    t = step("greedy generation x2")
    a, b = llm.generate(prompt, 24, 0.0), llm.generate(prompt, 24, 0.0)
    print(f"        response={a.response!r} model_latency={a.generation_latency_ms:.0f}ms "
          f"round_trip={time.perf_counter() - t:.1f}s")
    if a.response != b.response:
        raise SystemExit(f"greedy generation is not deterministic: {a.response!r} != {b.response!r}")
    if not a.response.strip():
        raise SystemExit("empty generation")

    t = step("hidden-state extraction")
    hs = llm.extract_hidden_state(prompt, a.response).vector
    if hs.shape != (llm.hidden_dim,) or not np.isfinite(hs).all():
        raise SystemExit(f"bad hidden state: shape={hs.shape} finite={np.isfinite(hs).all()}")
    print(f"        ok: shape={hs.shape} norm={np.linalg.norm(hs):.2f}")

    emb_cfg = config["embedding"]
    if emb_cfg.get("backend") == "remote":
        t = step(f"embedder {emb_cfg['model']}")
        emb = RemoteEmbedder(emb_cfg["model"], client)
        q, pos, neg = (emb.encode(x) for x in ("Where did Caroline move?", "Caroline moved to Boston.",
                                               "The stock market fell sharply on Tuesday."))
        norms = [float(np.linalg.norm(v)) for v in (q, pos, neg)]
        print(f"        dim={emb.dim} norms={[round(n, 4) for n in norms]} "
              f"sim(related)={q @ pos:.3f} sim(unrelated)={q @ neg:.3f}")
        if emb.dim != emb_cfg.get("dim", emb.dim) or not all(abs(n - 1) < 1e-3 for n in norms) or q @ pos <= q @ neg:
            raise SystemExit("embedder check failed")
    print(json.dumps({"remote_check": "PASSED", "url": client.url, "model": spec,
                      "gpu": rt.get("gpu")}, indent=1))


if __name__ == "__main__":
    main()
