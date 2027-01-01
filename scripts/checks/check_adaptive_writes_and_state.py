"""Check Stage 2 store contents and MEM1 state for every adaptive run under a run root.

Writes (W): the memories actually held by the RAG and episodic stores at the end of each run
(memory_dump/adaptive_state.json), split by importance class, checked against the plan:
  - no_scorer: every ingest turn is in BOTH stores.
  - full and no_selector: class 2 in BOTH; class 1 in exactly one store (the router gate);
    class 0 in neither.
  - no_router: class 2 in BOTH; class 1 in RAG only; class 0 in neither.
Reflections do not exist in Stage 2 stores. writes.json is cross-checked against the stores.

MEM1 (M): the state the agent used is the saved Phase 1 MEM1 state for that turn
(mem1/<seed>/memory_state.json of the Phase 1 run), compared as text. The state is not budgeted,
the Read features use the state before the evaluation turn, and the query prompt contains the
full state.

Writes a report to outputs/checks/adaptive_writes_and_state__<YYYYMMDD-HHMMSS>.md.
Exit code 0 means every rule passed; 2 means at least one failed.

    python scripts/checks/check_adaptive_writes_and_state.py outputs/adaptive_stage2/full_dev
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIG = REPO_ROOT / "configs" / "adaptive" / "stage2_mix.yaml"
EXAMPLES = 3
LABEL = {(True, True): "both", (True, False): "rag only",
         (False, True): "episodic only", (False, False): "neither"}

RULES = [
    ("W1_no_scorer_both_stores", "no_scorer: every ingest turn in RAG and episodic"),
    ("W2_class2_both_stores", "full, no_selector, no_router: class 2 in RAG and episodic"),
    ("W3_class1_one_store", "full, no_selector: class 1 in exactly one store, chosen by the router gate"),
    ("W4_no_router_class1_rag_only", "no_router: class 1 in RAG only"),
    ("W5_class0_neither", "class 0 in neither store"),
    ("W6_store_matches_routing_log", "store membership equals the destinations logged in routing.json"),
    ("W7_writes_json_matches_store", "writes.json store writes equal store membership"),
    ("M1_state_is_saved_phase1", "state after each ingest turn equals the saved Phase 1 MEM1 state text"),
    ("M2_no_mem1_budget", "query budget has only rag and epi (floor of w x 800)"),
    ("M3_state_not_budgeted", "no mem1 entry in tokens_used or lines_dropped"),
    ("M4_features_use_saved_state", "Read features get the saved state of the turn before the evaluation turn"),
    ("M5_prompt_has_full_state", "query prompt contains the full saved state text"),
    ("M6_prompt_state_logged", "logged prompt state is the last ingest turn with matching sha256"),
    ("M7_feature_state_turn_id", "feature state turn id is the turn before the evaluation turn in ingest order (last ingest when no evaluation turn)"),
    ("M8_prompt_state_includes_eval", "prompt state turn is the last ingest turn and is not before the evaluation turn"),
    ("M9_fix1_counterfactual", "fix 1 record: alternative state is the last ingest turn; changed flag is False when the texts are equal"),
    ("P1_prompt_has_sentence", "adaptive query prompt contains the three-parts sentence about <memories>"),
    ("P2_prompt_files", "adaptive prompt = Phase 1 prompt plus the sentence; Phase 1 prompt equals git HEAD and lacks the sentence"),
    ("N1_memory_numbers_consecutive", "memory lines are numbered 1..N across the RAG and episodic blocks, RAG first"),
]

SENTENCE = ("It may contain three parts: raw notes, episodic notes, and a current state summary "
            "of the whole conversation, whose lines have no id.")
PHASE1_PROMPT = "agents/rag/prompts/system.md"
MEM_LINE = re.compile(r"^(\d+)\. \[(rag|epi)_", re.M)
MEM_BLOCK = re.compile(r"^<memories>\n(.*?)\n</memories>", re.S | re.M)


def sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def logged_dests(rec: dict) -> list[str]:
    """Destinations of an ingest record. Legacy records (one 'destination' label) are mapped."""
    if "destinations" in rec:
        return list(rec["destinations"])
    return {"rag": ["rag"], "epi": ["epi"], "dropped": []}.get(rec.get("destination"), ["?"])


class SavedStates:
    """Saved Phase 1 MEM1 states per session (turn id -> state text), loaded once per session."""

    def __init__(self, runs_root: str, seed_dir: str):
        self.root = Path(runs_root)
        self.seed_dir = seed_dir
        self.cache: dict[tuple[str, str], dict[str, str]] = {}

    def get(self, bench: str, session: str) -> dict[str, str]:
        key = (bench, session)
        if key not in self.cache:
            path = (self.root / f"{bench}_agents_full" / "raw" / bench / session
                    / "mem1" / self.seed_dir / "memory_state.json")
            rows = json.loads(path.read_text(encoding="utf-8"))
            self.cache[key] = {r["turn_id"]: r["is_state"] for r in rows}
        return self.cache[key]


class Report:
    def __init__(self):
        self.fails: Counter = Counter()
        self.examples: dict = defaultdict(list)
        self.held: dict = defaultdict(Counter)      # (cfg, class) -> Counter(label)
        self.totals: dict = defaultdict(Counter)    # cfg -> Counter(rag, epi entries)
        self.runs = 0
        self.ingest = 0
        self.query = 0

    def fail(self, rule: str, where: str) -> None:
        self.fails[rule] += 1
        if len(self.examples[rule]) < EXAMPLES:
            self.examples[rule].append(where)


def check_run(dump: Path, states: SavedStates, rep: Report) -> None:
    seed = dump.parent                    # .../<session>/<config>/seed1337
    cfg_dir = seed.parent
    session = cfg_dir.parent.name
    bench = cfg_dir.parent.parent.name
    routing = json.loads((dump / "routing.json").read_text(encoding="utf-8"))
    store = json.loads((dump / "adaptive_state.json").read_text(encoding="utf-8"))
    writes = json.loads((seed / "writes.json").read_text(encoding="utf-8"))
    cfg = routing["configuration"]
    where_run = f"{bench}/{session}/{cfg_dir.name}"
    rep.runs += 1

    rag_ids = {r["turn_id"] for r in store["rag"]}
    epi_ids = {e["turn_id"] for e in store["epi"]}
    rep.totals[cfg]["rag"] += len(rag_ids)
    rep.totals[cfg]["epi"] += len(epi_ids)

    wset: dict[str, set[str]] = defaultdict(set)
    for w in writes:
        if w.get("destination") in ("rag", "episodic"):
            wset[w["turn_id"]].add("epi" if w["destination"] == "episodic" else "rag")

    saved = states.get(bench, session)
    order = [r["turn_id"] for r in routing["ingest"]]

    # --- writes -----------------------------------------------------------------
    for rec in routing["ingest"]:
        rep.ingest += 1
        tid = rec["turn_id"]
        where = f"{where_run} {tid}"
        in_rag, in_epi = tid in rag_ids, tid in epi_ids
        c = rec["class"]
        rep.held[(cfg, c)][LABEL[(in_rag, in_epi)]] += 1

        if cfg == "no_scorer":
            want, rule = (True, True), "W1_no_scorer_both_stores"
        elif c == 0:
            want, rule = (False, False), "W5_class0_neither"
        elif c == 2:
            want, rule = (True, True), "W2_class2_both_stores"
        elif cfg == "no_router":
            want, rule = (True, False), "W4_no_router_class1_rag_only"
        else:
            want = (False, True) if rec["p_epi"] > rec["threshold"] else (True, False)
            rule = "W3_class1_one_store"
        if (in_rag, in_epi) != want:
            rep.fail(rule, where)

        store_set = {s for s, on in (("rag", in_rag), ("epi", in_epi)) if on}
        if set(logged_dests(rec)) != store_set:
            rep.fail("W6_store_matches_routing_log", where)
        if wset.get(tid, set()) != store_set:
            rep.fail("W7_writes_json_matches_store", where)

        # --- MEM1 state of each ingest turn ------------------------------------
        if store.get("state_after", {}).get(tid) != saved.get(tid):
            rep.fail("M1_state_is_saved_phase1", where)

    # --- MEM1 and features on each query ----------------------------------------
    if routing["query"]:
        conv = json.loads((seed / "conversation.json").read_text(encoding="utf-8"))
        prompts = {r["turn_id"]: r.get("prompt", "") for r in conv if r.get("role") == "query"}
    else:
        prompts = {}
    last = order[-1] if order else None
    last_text = saved.get(last, "") if last else ""

    for q in routing["query"]:
        rep.query += 1
        where = f"{where_run} {q['turn_id']}"
        if set(q.get("budget", {})) != {"rag", "epi"}:
            rep.fail("M2_no_mem1_budget", where)
        if "mem1" in q.get("tokens_used", {}) or "mem1" in q.get("lines_dropped", {}):
            rep.fail("M3_state_not_budgeted", where)

        eval_id = q.get("eval_turn_id")
        if eval_id is not None and eval_id in order:
            idx = order.index(eval_id)
            prev = order[idx - 1] if idx > 0 else None
        else:
            prev = last
        prev_text = saved.get(prev, "") if prev else ""
        if q.get("feature_state_turn") != prev or q.get("feature_state_sha256") != sha(prev_text):
            rep.fail("M4_features_use_saved_state", where)

        if last_text.strip() not in prompts.get(q["turn_id"], ""):
            rep.fail("M5_prompt_has_full_state", where)
        if q.get("mem1_state_turn") != last or q.get("mem1_state_sha256") != sha(last_text):
            rep.fail("M6_prompt_state_logged", where)

        # M7: feature state turn by turn id only (independent of the saved text)
        if eval_id is None:
            exp_prev = last
        elif eval_id in order:
            i_eval = order.index(eval_id)
            exp_prev = order[i_eval - 1] if i_eval > 0 else None
        else:
            exp_prev = "<eval turn not ingested>"
        if q.get("feature_state_turn") != exp_prev:
            rep.fail("M7_feature_state_turn_id", where)

        # M8: prompt state is at or after the evaluation turn
        ms = q.get("mem1_state_turn")
        if ms not in order or (eval_id is not None and (eval_id not in order or order.index(ms) < order.index(eval_id))):
            rep.fail("M8_prompt_state_includes_eval", where)

        # M9: fix 1 counterfactual record
        f1 = q.get("fix1_counterfactual") or {}
        if (f1.get("alt_state_turn") != ms or not isinstance(f1.get("f16_18_changed"), bool)
                or set(f1.get("alt_f16_18", {})) != {"f16_state_len", "f17_state_line", "f18_state_cov"}
                or (saved.get(prev, "") == last_text and f1.get("f16_18_changed"))):
            rep.fail("M9_fix1_counterfactual", where)

        # P1 and N1: prompt sentence and memory numbering
        prompt = prompts.get(q["turn_id"], "")
        if SENTENCE not in prompt:
            rep.fail("P1_prompt_has_sentence", where)
        if not check_numbering(prompt):
            rep.fail("N1_memory_numbers_consecutive", where)


def check_numbering(prompt: str) -> bool:
    """Numbered memory lines run 1..N with no gaps, RAG lines first, then episodic lines.

    The system prompt contains an example <memories> block, so the real block is the last match.
    """
    blocks = list(MEM_BLOCK.finditer(prompt))
    if not blocks:
        return False
    block = blocks[-1].group(1)
    found = MEM_LINE.findall(block)
    if not found:
        return True                        # NO_MEMORIES text: nothing to number
    nums = [int(n) for n, _ in found]
    kinds = [k for _, k in found]
    if nums != list(range(1, len(nums) + 1)):
        return False
    return kinds == sorted(kinds, key=lambda k: k != "rag")


def check_prompt_files(cfg_yaml: dict, rep: Report) -> None:
    """P2: the adaptive prompt is the Phase 1 prompt plus the sentence; Phase 1 prompt untouched."""
    adaptive = (REPO_ROOT / cfg_yaml["system_prompt"]).read_text(encoding="utf-8")
    phase1 = (REPO_ROOT / PHASE1_PROMPT).read_text(encoding="utf-8")
    head = subprocess.run(["git", "show", f"HEAD:{PHASE1_PROMPT}"], cwd=REPO_ROOT,
                          capture_output=True, text=True).stdout
    ok = (adaptive.count(SENTENCE) == 1 and adaptive.replace(" " + SENTENCE, "") == phase1
          and phase1 == head and SENTENCE not in phase1)
    if not ok:
        rep.fail("P2_prompt_files", f"{cfg_yaml['system_prompt']} vs {PHASE1_PROMPT}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("run_root", type=Path)
    ap.add_argument("--config", type=Path, default=CONFIG)
    args = ap.parse_args(argv)
    root = args.run_root if args.run_root.is_absolute() else REPO_ROOT / args.run_root
    cfg_yaml = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    states = SavedStates(cfg_yaml["data"]["runs_root"], cfg_yaml["data"]["seed_dir"])

    dumps = sorted(root.rglob("memory_dump/adaptive_state.json"))
    if not dumps:
        print(f"no adaptive_state.json under {root}", file=sys.stderr)
        return 1

    rep = Report()
    check_prompt_files(cfg_yaml, rep)
    for f in dumps:
        check_run(f.parent, states, rep)

    status = "PASS" if not rep.fails else "FAIL"
    try:
        shown_root = root.relative_to(REPO_ROOT)
    except ValueError:
        shown_root = root
    lines = [
        f"Status: **{status}**", "",
        f"# Adaptive writes and MEM1 state check: {shown_root}", "",
        f"- strategy runs: {rep.runs}",
        f"- ingest records: {rep.ingest}",
        f"- query records: {rep.query}",
        "- memory unit: a turn held in a store (no reflections exist in Stage 2 stores)",
        "- MEM1 reference: saved Phase 1 mem1/seed1337/memory_state.json (text compared)",
        "",
        "## Turns held per configuration and importance class (store contents)",
        "",
        "| configuration | class | turns | both | rag only | episodic only | neither |",
        "|---|---|---|---|---|---|---|",
    ]
    for (cfg, c) in sorted(rep.held):
        h = rep.held[(cfg, c)]
        total = sum(h.values())
        lines.append(f"| {cfg} | {c} | {total} | {h['both']} | {h['rag only']} | "
                     f"{h['episodic only']} | {h['neither']} |")
    lines += ["", "## Store entries at end of run (summed over runs)", "",
              "| configuration | RAG entries | episodic entries |", "|---|---|---|"]
    for cfg in sorted(rep.totals):
        lines.append(f"| {cfg} | {rep.totals[cfg]['rag']} | {rep.totals[cfg]['epi']} |")
    lines += ["", "## Rule results", "", "| rule | failures | meaning |", "|---|---|---|"]
    for rule, meaning in RULES:
        lines.append(f"| {rule} | {rep.fails.get(rule, 0)} | {meaning} |")
    if rep.fails:
        lines += ["", "## Example failures (up to 3 per rule)", ""]
        for rule, _ in RULES:
            if rep.examples.get(rule):
                lines.append(f"- {rule}: " + ", ".join(rep.examples[rule]))

    out_dir = REPO_ROOT / "outputs" / "checks"
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    out = out_dir / f"adaptive_writes_and_state__{stamp}.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"{status}: wrote {out.relative_to(REPO_ROOT)}")
    return 0 if not rep.fails else 2


if __name__ == "__main__":
    raise SystemExit(main())
