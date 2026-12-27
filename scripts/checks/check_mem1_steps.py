"""Per-step MEM1 diagnostics for saved runs: state size, output length, finish reason, time, failures.

    python scripts/checks/check_mem1_steps.py RUN_ROOT [RUN_ROOT ...] [--session S]

Reads raw/<benchmark>/<session>/mem1/seed*/checkpoints/*/turn.json; writes outputs/checks/mem1_steps__<stamp>.md.
"""
import argparse, json, statistics as st, time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def find(o, key):
    if isinstance(o, dict):
        if key in o and not isinstance(o[key], (dict, list)):
            return o[key]
        for v in o.values():
            r = find(v, key)
            if r is not None:
                return r
    return None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("roots", nargs="+", type=Path)
    ap.add_argument("--session")
    a = ap.parse_args()
    out = [f"# MEM1 step diagnostics ({time.strftime('%Y-%m-%d %H:%M')})", ""]
    for root in a.roots:
        for sess in sorted(root.glob("raw/*/*/mem1/seed*")):
            if a.session and sess.parts[-3] != a.session:
                continue
            ing, qs = [], []
            for f in sorted((sess / "checkpoints").glob("*/turn.json")):
                t = json.loads(f.read_text())
                conv = t["conversation"]
                (ing if conv.get("role") == "ingest" else qs).append((f.parent.name, t))
            out += [f"## {root.name} / {sess.parts[-3]}", "", f"{len(ing)} ingest, {len(qs)} query steps", "",
                    "| ingest | s | state tokens |", "|---|---|---|"]
            for n, t in ing:
                out.append(f"| {n} | {t['timings']['total_turn_ms']/1000:.0f} | "
                           f"{(t.get('state_snapshot') or {}).get('is_state_tokens')} |")
            if qs:
                sec = [t["timings"]["generation_latency_ms"] / 1000 for _, t in qs]
                tok = [t["conversation"]["strategy_specific"].get("completion_tokens") or 0 for _, t in qs]
                cap = [t["conversation"]["strategy_specific"].get("max_new_tokens") for _, t in qs]
                fin = Counter(str(find(t["conversation"], "finish_reason")) for _, t in qs)
                out += ["", f"- query seconds: median {st.median(sec):.0f}, max {max(sec):.0f}, total {sum(sec)/60:.0f} min",
                        f"- query output tokens: median {st.median(tok):.0f}, max {max(tok)}, "
                        f"at the cap: {sum(x >= c for x, c in zip(tok, cap) if c)}/{len(qs)}",
                        f"- speed {sum(tok)/max(sum(sec), 1e-9):.1f} tokens/s; finish reasons {dict(fin)}",
                        f"- format_ok: {dict(Counter(str(find(t, 'format_ok')) for _, t in qs))}"]
            out.append("")
    p = ROOT / "outputs/checks" / f"mem1_steps__{time.strftime('%Y%m%d-%H%M%S')}.md"
    p.write_text("\n".join(out) + "\n")
    print(p.relative_to(ROOT)); print("\n".join(out))


if __name__ == "__main__":
    main()
