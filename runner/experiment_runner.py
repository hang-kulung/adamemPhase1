"""
Experiment runner (plan §8, §31-§33).

Loop order: for session -> for seed -> for strategy -> run.
(Seed nested inside session, strategies share the seed within a given
(session, seed) pair — this is the fix agreed on for the seed-handling gap.)

Each (session, seed, strategy) run is fully isolated: reset() is called on
every agent before every run, and no state/results are passed between agents
(plan §8's explicit prohibition).
"""
from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Callable

from agents.base import MemoryAgent
from comparison.compare import compare_strategies
from evaluator.evaluator import efficiency_metrics, evaluate_turn, retrieval_metrics
from llm.qwen_wrapper import LLMBackend
from logging_.artifact_writer import ArtifactWriter
from schema.task_session import TaskSession
from tools.replay import ToolReplayer


def experiment_id(benchmark: str, session_id: str, strategy: str, seed: int, config_hash: str) -> str:
    return f"{benchmark}__{session_id}__{strategy}__seed{seed}__{config_hash}"


def run_single(
    session: TaskSession,
    strategy: str,
    seed: int,
    agent_builder: Callable[[str], MemoryAgent],
    llm: LLMBackend,
    experiments_root: Path,
    config: dict[str, Any],
    config_hash: str,
    tool_strict: bool = True,
) -> dict[str, Any]:
    """Runs one (session, seed, strategy) combination end-to-end. Returns a
    small summary dict (also written to metrics.json/evaluation.json on disk).
    """
    exp_id = experiment_id(session.benchmark, session.session_id, strategy, seed, config_hash)
    run_dir = experiments_root / "raw" / session.benchmark / session.session_id / strategy / f"seed{seed}"
    writer = ArtifactWriter(run_dir)
    writer.write_config({**config, "experiment_id": exp_id, "seed": seed, "strategy": strategy})
    writer.set_status("RUNNING")

    agent = agent_builder(strategy)
    agent.reset()
    replayer = ToolReplayer(session, strict=tool_strict)

    run_t0 = time.perf_counter()
    turn_evals: list[dict[str, Any]] = []

    try:
        for turn in session.turns:
            turn_t0 = time.perf_counter()

            retrieved_context, retrieval_record = agent.retrieve(turn)
            t_retrieve = time.perf_counter()

            # Tool replay is runner-driven (not agent-driven): every strategy
            # sees identical tool outputs for identical turns, so tool
            # behavior can never differ across RAG/Episodic/MEM1 runs of the
            # same session (plan §7 determinism requirement). Agents stay
            # tool-agnostic; the runner injects recorded outputs into context.
            tool_context_parts = []
            for tool_call_id in turn.available_tool_calls:
                tool_output = replayer.call(tool_call_id)
                tool_context_parts.append(f"[tool_result {tool_call_id}]: {tool_output}")
            if tool_context_parts:
                retrieved_context = retrieved_context + "\n" + "\n".join(tool_context_parts)

            generation = agent.generate(turn, retrieved_context)
            t_generate = time.perf_counter()

            hidden_state = None
            try:
                hs_result = llm.extract_hidden_state(generation.prompt, generation.response)
                hidden_state = hs_result.vector
            except NotImplementedError:
                pass  # backend may not support extraction (shouldn't happen for configured backends)

            write_records = agent.write(turn, generation)
            t_write = time.perf_counter()

            state_snapshot = agent.get_state_snapshot()

            eval_result = None
            if turn.expected_answer is not None or turn.task_id is not None:
                eval_result = evaluate_turn(session, turn.turn_id, generation.response, llm)
                turn_evals.append(
                    {
                        "turn_id": turn.turn_id,
                        "task_id": turn.task_id,
                        "task_success": eval_result.task_success,
                        "answer_accuracy": eval_result.answer_accuracy,
                        "judge": eval_result.judge,
                    }
                )

            conversation_entry = {
                "turn_id": turn.turn_id,
                "observation": turn.observation,
                "prompt": generation.prompt,
                "response": generation.response,
                "expected_answer": turn.expected_answer,
                "task_id": turn.task_id,
                "task_type": session.task_type,
                "success": eval_result.task_success if eval_result else None,
            }

            turn_timings = {
                "retrieval_latency_ms": retrieval_record.retrieval_latency_ms,
                "generation_latency_ms": generation.generation_latency_ms,
                "write_latency_ms": sum(w.write_time_ms for w in write_records),
                "total_turn_ms": (time.perf_counter() - turn_t0) * 1000,
            }

            writer.record_turn(
                turn_id=turn.turn_id,
                conversation_entry=conversation_entry,
                retrieval_entry=vars(retrieval_record) if hasattr(retrieval_record, "__dict__") else retrieval_record,
                write_entries=[vars(w) for w in write_records],
                state_snapshot=state_snapshot,
                turn_timings=turn_timings,
                hidden_state=hidden_state,
            )

        writer.record_tool_replay(replayer.as_dict())

        task_success_rate = (
            sum(e["task_success"] for e in turn_evals) / len(turn_evals) if turn_evals else 0.0
        )
        avg_accuracy = sum(e["answer_accuracy"] for e in turn_evals) / len(turn_evals) if turn_evals else 0.0

        metrics = {
            "task_success_rate": task_success_rate,
            "answer_accuracy": avg_accuracy,
            **efficiency_metrics(writer.timings),
            "num_retrievals": len(writer.retrieval),
            "num_writes": len(writer.writes),
        }
        writer.record_metrics(metrics)
        writer.record_evaluation({"turn_evals": turn_evals})
        writer.finalize_timings((time.perf_counter() - run_t0) * 1000)
        writer.set_status("EVALUATED")

        return {
            "experiment_id": exp_id,
            "run_dir": str(run_dir),
            "task_success": task_success_rate >= 0.5,  # session-level pass/fail for comparison engine
            "answer_accuracy": avg_accuracy,
            "status": "EVALUATED",
        }

    except Exception as e:  # noqa: BLE001 — deliberately broad: we want ANY failure logged, not silently lost
        writer.set_status("FAILED", failed_at=turn.turn_id if "turn" in dir() else None, error_type=type(e).__name__)
        writer.finalize_timings((time.perf_counter() - run_t0) * 1000)
        return {
            "experiment_id": exp_id,
            "run_dir": str(run_dir),
            "task_success": False,
            "answer_accuracy": 0.0,
            "status": "FAILED",
            "error": str(e),
        }


def run_phase1(
    sessions: list[TaskSession],
    seeds: list[int],
    strategies: list[str],
    agent_builder: Callable[[str], MemoryAgent],
    llm: LLMBackend,
    experiments_root: Path,
    config: dict[str, Any],
    config_hash: str,
    tool_strict: bool = True,
) -> list[dict[str, Any]]:
    """Top-level Phase 1 loop: session -> seed -> strategy. Never passes state
    between strategies (each agent_builder(strategy) call + reset() is a
    fresh instance)."""
    comparisons = []

    for session in sessions:
        session.validate()

        for seed in seeds:
            results_by_strategy: dict[str, dict[str, Any]] = {}

            for strategy in strategies:
                result = run_single(
                    session=session,
                    strategy=strategy,
                    seed=seed,
                    agent_builder=agent_builder,
                    llm=llm,
                    experiments_root=experiments_root,
                    config=config,
                    config_hash=config_hash,
                    tool_strict=tool_strict,
                )
                results_by_strategy[strategy] = result

            comparison = compare_strategies(f"{session.session_id}__seed{seed}", results_by_strategy)
            comparisons.append(comparison)

            comp_path = experiments_root / "processed" / session.benchmark / f"{session.session_id}__seed{seed}__comparison.json"
            comp_path.parent.mkdir(parents=True, exist_ok=True)
            import json
            with open(comp_path, "w") as f:
                json.dump(comparison, f, indent=2)

    return comparisons
