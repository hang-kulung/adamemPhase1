#!/usr/bin/env python
"""Optionally score saved AMA responses with a configured binary LLM judge.

This writes a separate sidecar and never changes the proxy evaluation artifacts.
Set `evaluation.judge.enabled: true` and `kind` in a copied run config to use it.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import urllib.error
import urllib.request
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from evaluator.ama_judge import build_ama_judge_prompt, parse_ama_judgment
from llm.qwen_wrapper import build_backend


def _read_json(path: Path):
    with path.open(encoding="utf-8") as f:
        return json.load(f)


def _query_api(prompt: str, judge_cfg: dict) -> tuple[str, str]:
    endpoint_cfg = judge_cfg.get("config") or {}
    api_key_env = endpoint_cfg.get("api_key_env", "OPENAI_API_KEY")
    api_key = os.environ.get(api_key_env)
    if not api_key:
        raise RuntimeError(f"API judge key is unavailable; set environment variable {api_key_env}")
    base_url = endpoint_cfg.get("base_url", "https://api.openai.com/v1").rstrip("/")
    model = endpoint_cfg.get("model")
    if not model:
        raise ValueError("evaluation.judge.config.model is required for kind='api'")
    payload = json.dumps({
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0,
        "max_tokens": 2048,
    }).encode("utf-8")
    request = urllib.request.Request(
        f"{base_url}/chat/completions", data=payload,
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        method="POST")
    try:
        with urllib.request.urlopen(request, timeout=endpoint_cfg.get("timeout_seconds", 120)) as response:
            obj = json.loads(response.read().decode("utf-8"))
    except (urllib.error.URLError, TimeoutError) as exc:
        raise RuntimeError(f"API judge request failed: {exc}") from exc
    return str(obj["choices"][0]["message"]["content"]), model


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path, help="one completed raw AMA strategy run directory")
    parser.add_argument("--config", required=True, type=Path, help="copied run YAML with judge enabled")
    parser.add_argument("--output", type=Path, default=None,
                        help="sidecar output path (defaults inside run_dir; never overwrites evaluation.json)")
    args = parser.parse_args()

    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    judge_cfg = (config.get("evaluation") or {}).get("judge") or {"enabled": False, "kind": "none"}
    if not judge_cfg.get("enabled", False) or judge_cfg.get("kind", "none") == "none":
        parser.error("AMA judge is disabled; explicitly enable evaluation.judge in a copied config first")
    kind = judge_cfg.get("kind")
    if kind not in {"local_same_model", "api"}:
        parser.error("evaluation.judge.kind must be 'none', 'local_same_model', or 'api'")
    if kind == "local_same_model" and (config.get("model") or {}).get("generation_backend") == "mock":
        parser.error("a mock backend cannot provide an LLM judge")

    conv_path = args.run_dir / "conversation.json"
    status = _read_json(args.run_dir / "status.json")
    if status.get("status") != "EVALUATED":
        parser.error(f"run is not EVALUATED: {status.get('status')}")
    conversations = _read_json(conv_path)
    queries = [c for c in conversations
               if c.get("role") == "query" and (c.get("turn_metadata") or {}).get("metric") == "ama_match"]
    if not queries:
        parser.error("run contains no AMA query responses")

    llm = build_backend(config) if kind == "local_same_model" else None
    model_name = (config.get("model") or {}).get("hf_name", "unknown") if llm else (
        (judge_cfg.get("config") or {}).get("model", "unknown"))
    first_ingest = next((c for c in conversations if c.get("role") == "ingest"), {})
    first_text = first_ingest.get("observation", "")
    task_match = re.match(r"Task: (.*?)\n\nStep ", first_text, flags=re.DOTALL)
    task_description = task_match.group(1) if task_match else ""
    records = []
    for item in queries:
        metadata = item.get("turn_metadata") or {}
        prompt = build_ama_judge_prompt(
            item.get("observation", ""), str(item.get("expected_answer", "")),
            item.get("response", ""), task_type=metadata.get("task_type", ""),
            episode_id=str(metadata.get("episode_id", "")),
            task_description=metadata.get("task", task_description))
        if kind == "local_same_model":
            raw = llm.generate(prompt, max_new_tokens=2048, temperature=0.0).response
        else:
            raw, model_name = _query_api(prompt, judge_cfg)
        verdict = parse_ama_judgment(raw)
        if verdict is None:
            raise ValueError(f"Judge response for {item['turn_id']} did not contain an unambiguous yes/no")
        records.append({"turn_id": item["turn_id"], "question": item.get("observation"),
                        "reference_answer": item.get("expected_answer"),
                        "predicted_answer": item.get("response"), "score": int(verdict),
                        "raw_judge_response": raw, "judge_prompt": prompt})

    output = args.output or args.run_dir / f"ama_judge_scores_{kind}.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps({
        "benchmark": "ama_bench", "judge_kind": kind, "judge_name": model_name,
        "judge_enabled": True, "scoring_version": "ama_judge_v1",
        "num_scored": len(records), "accuracy": sum(r["score"] for r in records) / len(records),
        "scores": records,
    }, indent=2), encoding="utf-8")
    print(f"[ama-judge] {len(records)} queries scored; accuracy={sum(r['score'] for r in records) / len(records):.3f}")
    print(f"[ama-judge] sidecar written to {output}")


if __name__ == "__main__":
    main()
