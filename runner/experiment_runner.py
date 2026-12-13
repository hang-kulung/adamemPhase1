"""Experiment runner. Loop order: session -> seed -> strategy, with a fresh reset() per run.

Behaviour is driven by Turn.role, not by benchmark:
    ingest : agent.observe(turn); hidden state of the utterance; never scored
    query  : retrieve -> generate -> hidden state of the response -> score; NO write-back
    turn   : retrieve -> (tool replay) -> generate -> hidden state -> write -> score if scorable

Hidden states: a backend with `supports_hidden_states = False` (vLLM) records none; the turn's
hidden_state_source is then "deferred".

Parallel sessions (execution setting, environment): ADAMEM_SESSION_WORKERS=N > 1 runs N session
groups at once in threads, for a backend that batches concurrent requests (vLLM). Sessions with the
same metadata["source_session_id"] (AdaMem tasks replaying one conversation) form one group and run
in order, so a response cache can reuse their shared prefix. Every session's run is unchanged and
independent (own agent, folder and checkpoints); only the wall-clock order differs.
"""
from __future__ import annotations

import json
import os
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np

from agents.base import MemoryAgent
from comparison.compare import compare_strategies
from evaluator.evaluator import efficiency_metrics, evaluate_turn, retrieval_metrics
from llm.qwen_wrapper import LLMBackend
from logging_.artifact_writer import ArtifactWriter
from schema.task_session import TaskSession
from tools.replay import ToolReplayer


def experiment_id(benchmark: str, session_id: str, strategy: str, seed: int, config_hash: str) -> str:
    return f"{benchmark}__{session_id}__{strategy}__seed{seed}__{config_hash}"


def _ordered_unique(xs: list[str]) -> list[str]:
    seen, out = set(), []
    for x in xs:
        if x not in seen:
            seen.add(x); out.append(x)
    return out


def _mean_flag(turn_evals: list[dict], key: str):
    vals = [float((e.get("details") or {})[key]) for e in turn_evals if key in (e.get("details") or {})]
    return sum(vals) / len(vals) if vals else None


def _aggregate(turn_evals: list[dict], writes: list[dict], timings: dict) -> dict[str, Any]:
    n = len(turn_evals)
    by_cat: dict[str, list[dict]] = defaultdict(list)
    for e in turn_evals:
        by_cat[e.get("category") or "uncategorized"].append(e)
    recalls = [e["retrieval"]["recall"] for e in turn_evals if e.get("retrieval") and e["retrieval"]["recall"] is not None]
    fmt = [w["strategy_specific"]["format_ok"] for w in writes if "format_ok" in w.get("strategy_specific", {})]
    m = {
        "task_success_rate": sum(e["task_success"] for e in turn_evals) / n if n else 0.0,
        "answer_accuracy": sum(e["answer_accuracy"] for e in turn_evals) / n if n else 0.0,
        "num_scored_turns": n,
        "by_category": {c: {"n": len(v), "success_rate": sum(x["task_success"] for x in v) / len(v),
                            "mean_score": sum(x["answer_accuracy"] for x in v) / len(v)} for c, v in by_cat.items()},
        "retrieval_recall_mean": sum(recalls) / len(recalls) if recalls else None,
        # v2 diagnostics (present when the evaluator is locomo_f1); lenient = the old F1>=0.5 verdict
        "success_lenient_rate": _mean_flag(turn_evals, "success_lenient"),
        "content_hit_rate": _mean_flag(turn_evals, "content_hit"),
        "abstain_rate": _mean_flag(turn_evals, "abstained"),
        "mean_answer_tokens": _mean_flag(turn_evals, "answer_tokens"),
        "scoring_version": next((e["details"]["scoring_version"] for e in turn_evals
                                 if (e.get("details") or {}).get("scoring_version")), None),
        "format_ok_rate": sum(fmt) / len(fmt) if fmt else None,
        "num_writes": len(writes),
    }
    m.update(efficiency_metrics(timings))
    return m


def run_single(session: TaskSession, strategy: str, seed: int, agent_builder: Callable[[str], MemoryAgent],
               llm: LLMBackend, experiments_root: Path, config: dict[str, Any], config_hash: str,
               tool_strict: bool = True, hs_cache: Optional[dict] = None,
               resume: bool = False, progress: bool = False,
               judge_llm: Optional[LLMBackend] = None) -> dict[str, Any]:
    exp_id = experiment_id(session.benchmark, session.session_id, strategy, seed, config_hash)
    run_dir = experiments_root / "raw" / session.benchmark / session.session_id / strategy / f"seed{seed}"
    status_path = run_dir / "status.json"
    if resume and status_path.exists():
        with status_path.open(encoding="utf-8") as f:
            existing_status = json.load(f)
        if existing_status.get("status") == "EVALUATED":
            config_path = run_dir / "config.json"
            old_config = json.load(config_path.open(encoding="utf-8")) if config_path.exists() else {}
            if old_config.get("experiment_id") != exp_id:
                raise RuntimeError(f"Cannot resume {run_dir}: its config does not match this run")
            metrics = json.load((run_dir / "metrics.json").open(encoding="utf-8"))
            if progress:
                print(f"[resume] reuse evaluated {session.session_id}/{strategy}/seed{seed}", flush=True)
            return {"experiment_id": exp_id, "run_dir": str(run_dir), "status": "EVALUATED",
                    "task_success_rate": metrics["task_success_rate"],
                    "answer_accuracy": metrics["answer_accuracy"],
                    "num_scored_turns": metrics["num_scored_turns"]}
    config_path = run_dir / "config.json"
    if resume and config_path.exists():
        old_config = json.load(config_path.open(encoding="utf-8"))
        if old_config.get("experiment_id") != exp_id:
            raise RuntimeError(f"Cannot resume {run_dir}: its config does not match this run")
        if progress:
            print(f"[resume] restart interrupted strategy run {session.session_id}/{strategy}/seed{seed} "
                  "from its first turn", flush=True)
    checkpoints = []
    checkpoint_root = run_dir / "checkpoints"
    if resume:
        for turn in session.turns:
            checkpoint_dir = checkpoint_root / turn.turn_id
            marker, payload_path = checkpoint_dir / "complete.json", checkpoint_dir / "turn.json"
            if not marker.is_file() or not payload_path.is_file():
                break
            try:
                payload = json.loads(payload_path.read_text(encoding="utf-8"))
                if payload.get("turn_id") != turn.turn_id:
                    break
            except (OSError, json.JSONDecodeError):
                break
            checkpoints.append((turn, checkpoint_dir, payload))
    can_resume_turn = bool(checkpoints)
    last_checkpoint = checkpoints[-1][1] if checkpoints else None
    if resume and status_path.exists() and not can_resume_turn:
        old_conversation = run_dir / "conversation.json"
        if old_conversation.exists() and old_conversation.stat().st_size and progress:
            print(f"[resume] no complete turn checkpoint for {session.session_id}/{strategy}; "
                  "restarting this strategy from its first turn", flush=True)
    writer = ArtifactWriter(run_dir)
    turn_evals: list[dict[str, Any]] = []
    completed_turn_ids = set()
    for turn, checkpoint_dir, payload in checkpoints:
        hidden_state = None
        hidden_path = checkpoint_dir / "hidden_state.npy"
        if hidden_path.is_file():
            hidden_state = np.load(hidden_path)
        writer.record_turn(turn.turn_id, payload["conversation"], payload.get("retrieval"),
                           payload.get("writes", []), payload["state_snapshot"], payload["timings"],
                           hidden_state, payload.get("hidden_state_source"))
        if payload.get("evaluation") is not None:
            turn_evals.append(payload["evaluation"])
            writer.record_evaluation({"turn_evals": turn_evals})
        completed_turn_ids.add(turn.turn_id)
    if can_resume_turn and progress:
        print(f"[resume] recovered {len(checkpoints)} turn checkpoints for "
              f"{session.session_id}/{strategy}", flush=True)
    writer.write_config({**config, "experiment_id": exp_id, "seed": seed, "strategy": strategy,
                         "session_metadata": session.metadata})
    writer.set_status("RUNNING")
    judge_model = config.get("evaluation", {}).get("judge_model")
    if not judge_model or judge_model == "same_as_agent":
        registry_metadata = config.get("_model_registry") or {}
        registry_content = registry_metadata.get("models_file_content") or {}
        judge_key = (registry_content.get("judge")
                     if registry_content else None)
        judge_spec = (registry_content.get("models", {}).get(judge_key, {})
                      if judge_key else {})
        judge_model = (judge_spec.get("hf_name") or judge_spec.get("path_or_hf_name")
                       or config.get("model", {}).get("hf_name")
                       or config.get("model", {}).get("backbone", "unknown"))
    eval_params = {"success_f1": config.get("evaluation", {}).get("success_f1", 0.5),
                   "judge_model": judge_model}

    agent = agent_builder(strategy)
    agent.reset()
    hs_supported = getattr(llm, "supports_hidden_states", True)
    if can_resume_turn:
        agent.restore_state(last_checkpoint)
    replayer = ToolReplayer(session, strict=tool_strict)
    run_t0 = time.perf_counter()
    current_turn_id: Optional[str] = None

    try:
        for turn in session.turns:
            if turn.turn_id in completed_turn_ids:
                continue
            current_turn_id = turn.turn_id
            t0 = time.perf_counter()
            retrieval_entry = None
            generation = None
            write_records: list = []
            hidden_state, hs_source = None, None
            eval_result = None
            retr = None
            t_ret = t_gen = 0.0

            if turn.role == "ingest":
                key = turn.metadata.get("hidden_state_cache_key", (session.session_id, turn.turn_id))
                if not hs_supported:
                    hs_source = "deferred"
                elif hs_cache is not None and key in hs_cache:
                    hidden_state = hs_cache[key]
                    hs_source = "observation"
                else:
                    hidden_state = llm.extract_hidden_state("", turn.observation).vector
                    if hs_cache is not None:
                        hs_cache[key] = hidden_state
                    hs_source = "observation"
                write_records, generation = agent.observe(turn)
                if generation is not None:
                    t_gen = generation.generation_latency_ms
            else:
                context, retrieval_record = agent.retrieve(turn)
                retrieval_entry = asdict(retrieval_record)
                t_ret = retrieval_record.retrieval_latency_ms
                parts = [f"[tool_result {tc}]: {replayer.call(tc)}" for tc in turn.available_tool_calls]
                if parts:
                    context = context + "\n" + "\n".join(parts)
                generation = agent.generate(turn, context)
                t_gen = generation.generation_latency_ms
                if hs_supported:
                    hidden_state = llm.extract_hidden_state(generation.prompt, generation.response).vector
                    hs_source = "response"
                else:
                    hs_source = "deferred"
                if turn.writes_after:
                    write_records = agent.write(turn, generation)

            state_snapshot = agent.get_state_snapshot()

            if turn.is_scored and generation is not None:
                eval_result = evaluate_turn(session, turn, generation.response, judge_llm or llm, eval_params)
                if retrieval_entry is not None and turn.ground_truth_evidence_turn_ids:
                    src = _ordered_unique([t for it in retrieval_entry["retrieved_items"]
                                           for t in it.get("source_turn_ids", [])])
                    if src:  # MEM1 has no external store, so retrieval metrics do not apply
                        retr = retrieval_metrics(src, turn.ground_truth_evidence_turn_ids)
                eval_entry = {
                    "turn_id": turn.turn_id, "task_id": turn.task_id, "role": turn.role,
                    "category": turn.category, "task_success": eval_result.task_success,
                    "answer_accuracy": eval_result.answer_accuracy, "metric": turn.metadata.get("metric"),
                    "details": eval_result.details, "judge": eval_result.judge, "retrieval": retr}
            else:
                eval_entry = None

            conversation_entry = {
                "turn_id": turn.turn_id, "role": turn.role, "observation": turn.observation,
                "prompt": generation.prompt if generation else "",
                "response": generation.response if generation else "",
                "expected_answer": turn.expected_answer, "task_id": turn.task_id,
                "task_type": session.task_type, "category": turn.category,
                "turn_metadata": turn.metadata,
                "evidence_turn_ids": turn.ground_truth_evidence_turn_ids,
                "success": eval_result.task_success if eval_result else None,
                "score": eval_result.answer_accuracy if eval_result else None}
            if generation is not None and generation.strategy_specific:
                conversation_entry["strategy_specific"] = generation.strategy_specific
            timings = {"retrieval_latency_ms": t_ret, "generation_latency_ms": t_gen,
                       "write_latency_ms": sum(w.write_time_ms for w in write_records),
                       "total_turn_ms": (time.perf_counter() - t0) * 1000}
            # Save agent state and a complete turn payload before publishing its
            # commit marker. Resume treats the contiguous marked checkpoints as
            # the source of truth and rebuilds aggregate artifacts from them.
            checkpoint_dir = run_dir / "checkpoints" / turn.turn_id
            checkpoint_dir.mkdir(parents=True, exist_ok=True)
            if hasattr(agent, "export_state"):
                agent.export_state(checkpoint_dir)
            if hidden_state is not None:
                hidden_tmp = checkpoint_dir / "hidden_state.npy.tmp"
                with hidden_tmp.open("wb") as f:
                    np.save(f, hidden_state)
                    f.flush()
                    os.fsync(f.fileno())
                os.replace(hidden_tmp, checkpoint_dir / "hidden_state.npy")
            payload = {"turn_id": turn.turn_id, "conversation": conversation_entry,
                       "retrieval": retrieval_entry, "writes": [asdict(w) for w in write_records],
                       "state_snapshot": state_snapshot, "timings": timings,
                       "hidden_state_source": hs_source, "evaluation": eval_entry}
            payload_path = checkpoint_dir / "turn.json"
            payload_tmp = payload_path.with_name(payload_path.name + ".tmp")
            with payload_tmp.open("w", encoding="utf-8") as f:
                json.dump(payload, f, indent=2)
                f.flush()
                os.fsync(f.fileno())
            os.replace(payload_tmp, payload_path)
            marker = checkpoint_dir / "complete.json"
            marker_tmp = marker.with_name(marker.name + ".tmp")
            with marker_tmp.open("w", encoding="utf-8") as f:
                json.dump({"turn_id": turn.turn_id}, f)
                f.flush()
                os.fsync(f.fileno())
            os.replace(marker_tmp, marker)
            writer.record_turn(turn.turn_id, conversation_entry, retrieval_entry,
                               [asdict(w) for w in write_records], state_snapshot, timings,
                               hidden_state, hs_source)
            if eval_entry is not None:
                turn_evals.append(eval_entry)
            writer.record_evaluation({"turn_evals": turn_evals})
            if progress:
                print(f"[checkpoint] {session.session_id}/{strategy}/seed{seed}: "
                      f"saved {turn.turn_id} ({turn.role})", flush=True)

        writer.record_tool_replay(replayer.as_dict())
        if config.get("logging", {}).get("export_memory_state", True) and hasattr(agent, "export_state"):
            agent.export_state(run_dir / "memory_dump")
        accumulated_ms = sum(float(t.get("total_turn_ms", 0.0)) for t in writer.timings["per_turn"])
        writer.finalize_timings(accumulated_ms or (time.perf_counter() - run_t0) * 1000)
        metrics = _aggregate(turn_evals, writer.writes, writer.timings)
        writer.record_metrics(metrics)
        writer.record_evaluation({"turn_evals": turn_evals})
        writer.set_status("EVALUATED")
        return {"experiment_id": exp_id, "run_dir": str(run_dir), "status": "EVALUATED",
                "task_success_rate": metrics["task_success_rate"],
                "answer_accuracy": metrics["answer_accuracy"], "num_scored_turns": metrics["num_scored_turns"]}

    except Exception as e:  # noqa: BLE001 - any failure must be logged, not lost
        writer.finalize_timings((time.perf_counter() - run_t0) * 1000)
        writer.set_status("FAILED", failed_at=current_turn_id, error_type=type(e).__name__, error=str(e))
        return {"experiment_id": exp_id, "run_dir": str(run_dir), "status": "FAILED",
                "task_success_rate": 0.0, "answer_accuracy": 0.0, "num_scored_turns": 0, "error": str(e)}


def run_phase1(sessions: list[TaskSession], seeds: list[int], strategies: list[str],
               agent_builder: Callable[[str], MemoryAgent], llm: LLMBackend, experiments_root: Path,
               config: dict[str, Any], config_hash: str, tool_strict: bool = True,
               write_comparisons: bool = True, resume: bool = False,
               progress: bool = False, judge_llm: Optional[LLMBackend] = None) -> list[dict[str, Any]]:
    comparisons = []
    hs_cache: dict = {}  # custom task episodes share source conversation turns
    workers = session_workers()
    if workers > 1:
        return _run_phase1_parallel(sessions, seeds, strategies, agent_builder, llm, experiments_root,
                                    config, config_hash, tool_strict, write_comparisons, resume, progress,
                                    judge_llm, hs_cache, workers)
    for session in sessions:
        session.validate()
        for seed in seeds:
            results = {s: run_single(session, s, seed, agent_builder, llm, experiments_root, config,
                                     config_hash, tool_strict, hs_cache, resume, progress, judge_llm)
                       for s in strategies}
            comparison = compare_strategies(f"{session.session_id}__seed{seed}", results)
            if write_comparisons:
                path = experiments_root / "processed" / session.benchmark / f"{session.session_id}__seed{seed}__comparison.json"
                path.parent.mkdir(parents=True, exist_ok=True)
                with open(path, "w") as f:
                    json.dump(comparison, f, indent=2)
            comparisons.append(comparison)
    return comparisons


SESSION_WORKERS_ENV = "ADAMEM_SESSION_WORKERS"


def session_workers() -> int:
    raw = os.environ.get(SESSION_WORKERS_ENV, "").strip()
    try:
        return max(1, int(raw)) if raw else 1
    except ValueError as exc:
        raise ValueError(f"{SESSION_WORKERS_ENV}={raw!r} is not an integer") from exc


def session_group_key(session: TaskSession) -> str:
    return str(session.metadata.get("source_session_id") or session.session_id)


def _run_phase1_parallel(sessions, seeds, strategies, agent_builder, llm, experiments_root, config, config_hash,
                         tool_strict, write_comparisons, resume, progress, judge_llm, hs_cache, workers):
    """run_phase1 with session groups in a thread pool (see the module docstring)."""
    groups: dict[str, list[TaskSession]] = {}
    for session in sessions:
        session.validate()
        groups.setdefault(session_group_key(session), []).append(session)

    def run_group(group: list[TaskSession]) -> dict[tuple[str, int], dict[str, Any]]:
        out = {}
        for session in group:
            for seed in seeds:
                out[(session.session_id, seed)] = {
                    s: run_single(session, s, seed, agent_builder, llm, experiments_root, config, config_hash,
                                  tool_strict, hs_cache, resume, progress, judge_llm) for s in strategies}
        return out

    if progress:
        print(f"[parallel] {len(sessions)} sessions in {len(groups)} groups, {workers} workers", flush=True)
    results: dict[tuple[str, int], dict[str, Any]] = {}
    with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="session") as pool:
        for part in pool.map(run_group, groups.values()):
            results.update(part)
    comparisons = []
    for session in sessions:
        for seed in seeds:
            comparison = compare_strategies(f"{session.session_id}__seed{seed}", results[(session.session_id, seed)])
            if write_comparisons:
                path = experiments_root / "processed" / session.benchmark / f"{session.session_id}__seed{seed}__comparison.json"
                path.parent.mkdir(parents=True, exist_ok=True)
                with open(path, "w") as f:
                    json.dump(comparison, f, indent=2)
            comparisons.append(comparison)
    return comparisons
