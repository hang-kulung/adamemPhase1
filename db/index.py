"""
SQLite index over raw artifacts. NOT the source of truth (plan §29) — it's a
queryable index rebuilt from the raw JSON files, so it can always be dropped
and regenerated. Enables queries like:
    "find every ToolSandbox session where MEM1 failed"
    "find all sessions where Episodic beat RAG"
"""
from __future__ import annotations

import json
import sqlite3
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS experiments (
    experiment_id TEXT PRIMARY KEY,
    benchmark TEXT,
    session_id TEXT,
    strategy TEXT,
    seed INTEGER,
    model TEXT,
    checkpoint TEXT,
    status TEXT,
    task_success_rate REAL,
    answer_accuracy REAL,
    total_ms REAL,
    winner TEXT,
    artifact_path TEXT
);
"""


def build_index(experiments_root: Path, db_path: Path) -> None:
    conn = sqlite3.connect(db_path)
    conn.execute("DROP TABLE IF EXISTS experiments")
    conn.executescript(SCHEMA)

    comparisons = {}
    for comp_path in (experiments_root / "processed").rglob("*__comparison.json"):
        with open(comp_path) as f:
            comp = json.load(f)
        comparisons[comp["session_id"]] = comp["winner"]

    for config_path in (experiments_root / "raw").rglob("config.json"):
        run_dir = config_path.parent
        with open(config_path) as f:
            config = json.load(f)

        status_path = run_dir / "status.json"
        status = "UNKNOWN"
        if status_path.exists():
            with open(status_path) as f:
                status = json.load(f).get("status", "UNKNOWN")

        metrics = {}
        metrics_path = run_dir / "metrics.json"
        if metrics_path.exists():
            with open(metrics_path) as f:
                metrics = json.load(f)

        session_id = run_dir.parent.parent.name
        seed = config.get("seed")
        session_seed_key = f"{session_id}__seed{seed}"

        conn.execute(
            "INSERT OR REPLACE INTO experiments VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (
                config.get("experiment_id"),
                run_dir.parent.parent.parent.name,  # benchmark
                session_id,
                config.get("strategy"),
                seed,
                config.get("model", {}).get("backbone"),
                config.get("mem1", {}).get("checkpoint"),
                status,
                metrics.get("task_success_rate"),
                metrics.get("answer_accuracy"),
                metrics.get("total_ms"),
                comparisons.get(session_seed_key),
                str(run_dir),
            ),
        )
    conn.commit()
    conn.close()
