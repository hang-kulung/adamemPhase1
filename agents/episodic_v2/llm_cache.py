"""Saved replies for Episodic v2's memory-building LLM calls (importance ratings and reflections).

The runner builds one cache and hands it to every EpisodicV2Agent it creates, so an identical
message is rated once even when many sessions share a conversation. Replies are keyed by model
identity, exact prompt, and token limit, and are only valid for greedy decoding, which is why the
agent always makes these calls at temperature 0. Without a path (mock runs, unit tests) nothing is
written to disk.
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any, Optional

from llm.qwen_wrapper import LLMBackend


class LLMCallCache:
    def __init__(self, path: Optional[str | Path] = None, model_id: str = ""):
        self.path = Path(path) if path else None
        self.model_id = model_id
        self.calls = {"rating": 0, "reflection": 0}    # sent to the LLM
        self.reused = {"rating": 0, "reflection": 0}   # answered from saved replies
        self._replies: dict[str, str] = {}
        self._needs_newline = False
        if self.path and self.path.is_file():
            text = self.path.read_text(encoding="utf-8")
            self._needs_newline = bool(text) and not text.endswith("\n")
            for line in text.splitlines():
                try:
                    entry = json.loads(line)
                    self._replies[entry["key"]] = entry["response"]
                except (json.JSONDecodeError, KeyError, TypeError):
                    continue   # a line cut off by an interrupted run is simply asked again

    def generate(self, llm: LLMBackend, kind: str, prompt: str | list[dict[str, str]],
                 max_new_tokens: int) -> tuple[str, float, bool]:
        """Return (response, generation latency in ms, whether the reply was reused)."""
        key = hashlib.sha256(json.dumps([self.model_id, prompt, max_new_tokens],
                                        ensure_ascii=False).encode()).hexdigest()
        if key in self._replies:
            self.reused[kind] += 1
            return self._replies[key], 0.0, True
        result = llm.generate(prompt, max_new_tokens, 0.0)
        self.calls[kind] += 1
        self._replies[key] = result.response
        if self.path:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            line = json.dumps({"key": key, "kind": kind, "response": result.response}) + "\n"
            with self.path.open("a", encoding="utf-8") as f:
                f.write("\n" + line if self._needs_newline else line)
            self._needs_newline = False
        return result.response, result.generation_latency_ms, False

    def summary(self) -> str:
        return ", ".join(f"{kind}: {self.calls[kind]} LLM calls, {self.reused[kind]} reused"
                         for kind in self.calls)


def _episodic_model(config: dict[str, Any]) -> dict[str, Any]:
    """Whatever determines the replies of the model that serves Episodic."""
    registry = config.get("_model_registry")
    if not registry:
        entry, extra = config["model"], {}
    else:
        key = registry["agent_model_keys"]["episodic"]
        models = registry["models_file_content"]["models"]
        entry = {**models.get("base", {}), **models[key]}
        extra = {"artifact": registry["model_artifacts"][key]}
    name = entry.get("path_or_hf_name") or entry["hf_name"]
    return {"name": name, "dtype": entry.get("dtype"), "quantization": entry.get("quantization"),
            "generation_backend": entry.get("generation_backend"), **extra}


def open_cache(config: dict[str, Any], project_root: str | Path) -> LLMCallCache:
    """Cache shared by all real runs of the same model; in memory only for mock runs."""
    model = _episodic_model(config)
    if "mock" in (config["model"].get("generation_backend"), model.pop("generation_backend")):
        return LLMCallCache()
    model_id = json.dumps(model, sort_keys=True)
    slug = re.sub(r"[^A-Za-z0-9.]+", "-", str(model["name"])).strip("-")
    name = f"{slug}__{hashlib.sha256(model_id.encode()).hexdigest()[:8]}.jsonl"
    outputs_root = config.get("paths", {}).get("outputs_root", "outputs")
    return LLMCallCache(Path(project_root) / outputs_root / "episodic_cache" / name, model_id)
