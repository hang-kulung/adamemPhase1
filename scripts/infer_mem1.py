#!/usr/bin/env python
"""Interactive inference with the MEM1 agent's model (fine-tuned Qwen2.5-7B + LoRA on Colab).

You type the <IS> state, the <context> JSON and the <user> message. The prompt is built by the
same code the MEM1 agent uses (Mem1Contract.render: SFT system prompt and exact SFT layout, with
<tools> = {"tools":[]}), sent to the model, and the model's reply is printed exactly as returned
(<IS>...</IS><output>...</output> or <tool_call>...).

    python scripts/infer_mem1.py                        # interactive; needs the MEM1 model on Colab
    python scripts/infer_mem1.py --switch-model         # load the MEM1 model on Colab first if needed
    python scripts/infer_mem1.py --show-prompt          # also print the exact prompt sent
    python scripts/infer_mem1.py --is "User lives in Oslo." --context '{"time":"09:00"}' \\
                                 --user "Where do I live?"          # one turn, no prompts
    python scripts/infer_mem1.py --mock                 # no Colab; fake model (plumbing only)

At each prompt, press Enter to keep the value shown in [brackets]; the <IS> default is the state
from the model's previous reply. Type "\\n" for a line break. Type quit (or Ctrl-D) to exit.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from agents.mem1.contract import ContractError, Mem1Contract  # noqa: E402
from entrypoints.common import build_llm  # noqa: E402
from llm.agent_models import load_agent_models  # noqa: E402


def ask(label: str, default: str | None = None) -> str:
    shown = f" [{default if len(default) <= 60 else default[:57] + '...'}]" if default is not None else ""
    try:
        value = input(f"{label}{shown}: ")
    except EOFError:
        raise SystemExit(0)
    if value.strip().lower() in ("quit", "exit"):
        raise SystemExit(0)
    if value == "" and default is not None:
        return default
    return value.replace("\\n", "\n")


def run_turn(contract: Mem1Contract, llm, is_text: str, context: object, user: str,
             max_new_tokens: int, temperature: float, show_prompt: bool) -> str:
    prompt = contract.render({"user": user, "context": context, "previous_state": is_text}, mode="query")
    if show_prompt:
        print("\n===== prompt sent to the model =====")
        print(prompt)
        print("===== end of prompt =====")
    result = llm.generate(prompt, max_new_tokens, temperature)
    print("\n===== model output =====")
    print(result.response)
    print("========================")
    tokens = f"{result.prompt_tokens} prompt + {result.completion_tokens} generated tokens" \
        if result.prompt_tokens is not None else ""
    print(f"({result.generation_latency_ms / 1000:.1f}s{', ' + tokens if tokens else ''})\n")
    return result.response


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--is", dest="is_text", help="<IS> content (one-shot mode)")
    ap.add_argument("--context", help="<context> JSON (one-shot mode; default {})")
    ap.add_argument("--user", help="<user> message; given => run one turn and exit")
    ap.add_argument("--show-prompt", action="store_true", help="print the exact prompt sent")
    ap.add_argument("--switch-model", action="store_true", help="load the MEM1 model on Colab if another is loaded")
    ap.add_argument("--mock", action="store_true", help="fake model, no Colab (plumbing only)")
    ap.add_argument("--max-new-tokens", type=int)
    ap.add_argument("--config", type=Path, help="default configs/agent_models.yaml")
    args = ap.parse_args()

    config = load_agent_models(args.config)
    settings = config["agents"]["mem1"]
    contract_path = Path(settings["contract_file"])
    contract = Mem1Contract.load(contract_path if contract_path.is_absolute() else ROOT / contract_path)
    llm = build_llm("mem1", config, mock=args.mock, switch_model=args.switch_model)
    max_new = args.max_new_tokens or settings["max_new_tokens"]

    if args.user is not None:
        run_turn(contract, llm, (args.is_text or "").replace("\\n", "\n"),
                 json.loads(args.context or "{}"), args.user.replace("\\n", "\n"),
                 max_new, settings["temperature"], args.show_prompt)
        return

    print("MEM1 interactive inference. Enter keeps the [default]; quit or Ctrl-D exits.\n")
    is_text, context_text = "", "{}"
    while True:
        is_text = ask("<IS>", is_text)
        while True:
            context_text = ask("<context> (JSON)", context_text)
            try:
                context = json.loads(context_text)
                break
            except json.JSONDecodeError as exc:
                print(f"  not valid JSON ({exc}); try again, e.g. {{}} or {{\"time\": \"09:00\"}}")
        user = ""
        while not user.strip():
            user = ask("<user>")
        try:
            response = run_turn(contract, llm, is_text, context, user, max_new,
                                settings["temperature"], args.show_prompt)
        except ContractError as exc:
            print(f"  could not build the prompt: {exc}\n")
            continue
        new_state = contract.validate(response)["parsed_is"]
        if new_state:
            is_text = new_state   # offered as the next default


if __name__ == "__main__":
    main()
