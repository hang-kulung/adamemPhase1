import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.compare_episodic_importance import collect_run, join_runs


def _write_run(root: Path, strategy: str, session: str, question: str, success: bool,
               f1: float = 0.0, evidence_available: bool = True):
    run_dir = root / "raw" / "locomo" / session / strategy / "seed1337"
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "status.json").write_text(json.dumps({"status": "EVALUATED"}), encoding="utf-8")
    (run_dir / "config.json").write_text(json.dumps({"strategy": strategy}), encoding="utf-8")
    (run_dir / "conversation.json").write_text(json.dumps([
        {"turn_id": "D1_1", "role": "ingest", "observation": "fact"},
        {"turn_id": question, "role": "query", "evidence_turn_ids": ["D1_1"]},
    ]), encoding="utf-8")
    (run_dir / "retrieval.json").write_text(json.dumps([
        {"turn_id": question, "retrieved_items": (
            [{"source_turn_ids": ["D1_1"], "is_reflection": False}] if evidence_available else []
        )}
    ]), encoding="utf-8")
    (run_dir / "writes.json").write_text(json.dumps([
        {"memory_id": "epi_D1_1", "strategy_specific": {"importance": 5.5,
                                                        "is_reflection": False}}
    ]), encoding="utf-8")
    (run_dir / "evaluation.json").write_text(json.dumps({"turn_evals": [{
        "turn_id": question,
        "metric": "locomo_f1",
        "task_success": success,
        "answer_accuracy": f1,
        "details": {"f1": f1, "abstained": False},
    }]}), encoding="utf-8")
    (run_dir / "metrics.json").write_text(json.dumps({"total_ms": 1.0}), encoding="utf-8")


def test_collect_run_filters_strategy_and_joins_exact_keys():
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        _write_run(root, "rag", "locomo_session_a", "q0001", True, 0.8, True)
        _write_run(root, "episodic", "locomo_session_a", "q0001", False, 0.4, True)

        rag = collect_run(root, "rag")
        episodic = collect_run(root, "episodic")
        assert set(rag) == {("locomo_session_a", "1337", "q0001")}
        assert set(episodic) == {("locomo_session_a", "1337", "q0001")}
        assert rag[next(iter(rag))]["strategy"] == "rag"
        assert episodic[next(iter(episodic))]["strategy"] == "episodic"

        result, baseline = join_runs(root, root, "heuristic")
        assert len(result["paired"]) == 1
        assert result["paired"][0][0]["success"] is True
        assert result["paired"][0][1]["success"] is False


def test_join_ignores_missing_opposite_strategy():
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        _write_run(root, "rag", "locomo_session_a", "q0001", True)
        result, baseline = join_runs(root, root, "constant")
        assert len(result["paired"]) == 0
