"""LoCoMo loader (snap-research/locomo, data/locomo10.json) -> canonical TaskSession objects.

A TaskSession is a window of W consecutive LoCoMo sessions:
    ingest turns : every dialogue line of the window, in order, as "[date] Speaker: text"
                   (+ " [shares an image: <caption>]" for image turns)
    query turns  : the questions whose gold evidence lies entirely inside the window
Questions whose evidence reaches outside the window are skipped (this removes most multi-hop
questions at W=1; see skipped_questions in the session metadata).

Category ids as they occur in the data (checked against the file and the official scorer):
    1 multi-hop, 2 temporal, 3 open-domain, 4 single-hop, 5 adversarial
"""
from __future__ import annotations

import hashlib
import json
import random
import re
from pathlib import Path
from typing import Optional, Sequence

from evaluator.locomo_metrics import CATEGORY_NAMES
from schema.task_session import TaskSession, Turn

_EVIDENCE = re.compile(r"D:?(\d+):(\d+)")
_SESSION_KEY = re.compile(r"session_(\d+)")


def sha256_file(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def turn_id_for(session_no: int, turn_no: int) -> str:
    return f"D{session_no}_{turn_no}"


def parse_evidence(evidence: Sequence[str]) -> list[tuple[int, int]]:
    """'D2:8' -> (2, 8). Also handles malformed entries seen in the data, such as
    'D8:6; D9:17', 'D:11:26' and 'D9:1 D4:4 D4:6'. Returns unique pairs in order."""
    out: list[tuple[int, int]] = []
    for e in evidence:
        for s, t in _EVIDENCE.findall(str(e)):
            pair = (int(s), int(t))
            if pair not in out:
                out.append(pair)
    return out


def format_turn(turn: dict, date: str) -> str:
    text = f"[{date}] {turn['speaker']}: {turn.get('text', '').strip()}"
    caption = turn.get("blip_caption")
    if caption:
        text += f" [shares an image: {caption.strip()}]"
    return text


def _session_numbers(conversation: dict) -> list[int]:
    nums = [int(m.group(1)) for k in conversation if (m := _SESSION_KEY.fullmatch(k))]
    return sorted(nums)


def build_window(sample: dict, start: int, end: int, categories: Sequence[int],
                 data_sha256: Optional[str] = None) -> TaskSession:
    conv = sample["conversation"]
    sample_id = sample["sample_id"]
    window = list(range(start, end + 1))
    session_id = f"locomo_{sample_id}_s{start:02d}" if start == end else f"locomo_{sample_id}_s{start:02d}-{end:02d}"

    turns: list[Turn] = []
    dates: dict[int, str] = {}
    for sno in window:
        date = conv.get(f"session_{sno}_date_time", "unknown date")
        dates[sno] = date
        for tno, raw in enumerate(conv[f"session_{sno}"], start=1):
            dia = raw["dia_id"]
            if dia != f"D{sno}:{tno}":
                raise ValueError(f"{sample_id}: dia_id {dia!r} does not match position D{sno}:{tno}")
            turns.append(Turn(turn_id=turn_id_for(sno, tno), task_id=None, observation=format_turn(raw, date),
                              role="ingest", metadata={"dia_id": dia, "speaker": raw["speaker"],
                                                       "session_no": sno, "session_date": date,
                                                       "has_image": bool(raw.get("blip_caption"))}))
    ingest_ids = {t.turn_id for t in turns}
    wset = set(window)

    skipped = {"excluded_category": 0, "no_evidence": 0, "outside_window": 0, "bad_evidence": 0}
    by_cat: dict[str, int] = {}
    gold_all: list[str] = []
    for qi, qa in enumerate(sample["qa"]):
        cat = int(qa["category"])
        if cat not in categories:
            skipped["excluded_category"] += 1
            continue
        pairs = parse_evidence(qa.get("evidence", []))
        if not pairs:
            skipped["no_evidence"] += 1
            continue
        if not all(s in wset for s, _ in pairs):
            skipped["outside_window"] += 1
            continue
        ev_ids = [turn_id_for(s, t) for s, t in pairs]
        if not all(e in ingest_ids for e in ev_ids):
            skipped["bad_evidence"] += 1
            continue
        qid = f"q{qi:04d}"
        meta = {"metric": "locomo_f1", "category_id": cat, "qa_index": qi, "sample_id": sample_id}
        if cat == 5:
            meta.update(adversarial_answer=qa.get("adversarial_answer"), allow_no_answer=True)
            expected = None
        else:
            expected = str(qa["answer"])
        turns.append(Turn(turn_id=qid, task_id=f"{session_id}_{qid}", observation=qa["question"],
                          expected_answer=expected, ground_truth_evidence_turn_ids=ev_ids,
                          metadata=meta, role="query", category=CATEGORY_NAMES[cat]))
        by_cat[CATEGORY_NAMES[cat]] = by_cat.get(CATEGORY_NAMES[cat], 0) + 1
        gold_all.extend(e for e in ev_ids if e not in gold_all)

    n_q = sum(by_cat.values())
    return TaskSession(
        session_id=session_id, benchmark="locomo", task_type="factual_recall", reward_type="dense",
        turns=turns, evidence=gold_all,
        metadata={"conv_id": sample_id, "window_sessions": window, "session_dates": dates,
                  "speakers": [conv["speaker_a"], conv["speaker_b"]], "num_ingest": len(ingest_ids),
                  "num_queries": n_q, "queries_by_category": by_cat, "skipped_questions": skipped,
                  "categories_included": list(categories), "data_sha256": data_sha256})


def build_all_windows(path: Path, window_sessions: int = 1, categories: Sequence[int] = (1, 2, 3, 4),
                      conv_ids: Optional[Sequence[str]] = None) -> list[TaskSession]:
    path = Path(path)
    data = json.load(open(path))
    digest = sha256_file(path)
    out: list[TaskSession] = []
    for sample in data:
        if conv_ids and sample["sample_id"] not in conv_ids:
            continue
        nums = _session_numbers(sample["conversation"])
        for i in range(0, len(nums), window_sessions):
            chunk = nums[i:i + window_sessions]
            out.append(build_window(sample, chunk[0], chunk[-1], categories, digest))
    return out


def load_locomo(path: Path, window_sessions: int = 1, categories: Sequence[int] = (1, 2, 3, 4),
                conv_ids: Optional[Sequence[str]] = None, num_windows: Optional[int] = None,
                min_questions: int = 1, seed: int = 1337,
                session_ids: Optional[Sequence[str]] = None) -> list[TaskSession]:
    """Build windows, keep those with >= min_questions queries, then either take the explicit
    `session_ids` or sample `num_windows` of them with a fixed seed (deterministic)."""
    windows = [w for w in build_all_windows(path, window_sessions, categories, conv_ids)
               if w.metadata["num_queries"] >= min_questions]
    if session_ids:
        wanted = set(session_ids)
        picked = [w for w in windows if w.session_id in wanted]
        missing = wanted - {w.session_id for w in picked}
        if missing:
            raise ValueError(f"Unknown or too-small windows: {sorted(missing)}")
        return picked
    if num_windows is not None and num_windows < len(windows):
        ids = sorted(w.session_id for w in windows)
        chosen = set(random.Random(seed).sample(ids, num_windows))
        windows = [w for w in windows if w.session_id in chosen]
    return windows


def write_manifest(sessions: Sequence[TaskSession], path: Path, params: dict) -> None:
    """Freeze the window selection so every later run uses exactly the same sessions."""
    manifest = {"params": params, "num_sessions": len(sessions),
                "sessions": [{"session_id": s.session_id, "conv_id": s.metadata["conv_id"],
                              "num_ingest": s.metadata["num_ingest"], "num_queries": s.metadata["num_queries"],
                              "queries_by_category": s.metadata["queries_by_category"]} for s in sessions]}
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(manifest, f, indent=2)
