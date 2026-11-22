"""SQLite index over raw artifacts (rebuildable query layer, not the source of truth)."""
from __future__ import annotations

import json
import sqlite3
from pathlib import Path

SCHEMA = """CREATE TABLE IF NOT EXISTS experiments (
    experiment_id TEXT PRIMARY KEY, benchmark TEXT, session_id TEXT, group_id TEXT, strategy TEXT,
    seed INTEGER, model TEXT, status TEXT, task_success_rate REAL, answer_accuracy REAL,
    num_scored_turns INTEGER, retrieval_recall_mean REAL, format_ok_rate REAL, total_ms REAL,
    winner TEXT, artifact_path TEXT)"""


def build_index(experiments_root: Path, db_path: Path) -> None:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path)
    conn.execute("DROP TABLE IF EXISTS experiments")
    conn.execute(SCHEMA)
    winners = {}
    for p in (experiments_root / "processed").rglob("*__comparison.json"):
        c = json.load(open(p))
        winners[c["session_id"]] = c["winner"]
    for cfg_path in (experiments_root / "raw").rglob("config.json"):
        d = cfg_path.parent
        cfg = json.load(open(cfg_path))
        load = lambda n: json.load(open(d / n)) if (d / n).exists() else {}
        status, m = load("status.json").get("status", "UNKNOWN"), load("metrics.json")
        sid = d.parent.parent.name
        conn.execute("INSERT OR REPLACE INTO experiments VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)", (
            cfg.get("experiment_id"), d.parent.parent.parent.name, sid,
            (cfg.get("session_metadata") or {}).get("conv_id"), cfg.get("strategy"), cfg.get("seed"),
            cfg.get("model", {}).get("backbone"), status, m.get("task_success_rate"), m.get("answer_accuracy"),
            m.get("num_scored_turns"), m.get("retrieval_recall_mean"), m.get("format_ok_rate"),
            m.get("total_ms"), winners.get(f"{sid}__seed{cfg.get('seed')}"), str(d)))
    conn.commit()
    conn.close()
