# MEM1 contract and tuned-model setup

## Binding design decisions

The user-approved decisions are reproduced verbatim from the setup plan:

1. **[user]** Change the Phase 1 MEM1 interface so it matches the fine-tuned model's contract.
2. **[user]** RAG and Episodic use the **base** Qwen2.5-7B; MEM1 uses the **fine-tuned** Qwen2.5-7B. I will state this explicitly in the report as a design choice (memory structure and weights vary together).
3. **[user]** MEM1's task-anchored memory is a design property. In Phase 1 the questions arrive after ingestion; I accept this as a MEM1 weakness. **Do not add any "remember everything" or retention-boosting instruction**, in any prompt file or profile.
5. **[user, new]** Models are chosen **by config file**, and **one contract definition file plus prompt files** govern the XML tags (`<user>`, `<tools>`, `<context>`, `<IS>`, `<tool_result>`, `<tool_call>`, `<output>`). The same definition must work for **both the base and the fine-tuned model**, so MEM1 can run on either by changing only the config.

The model identity selected by the user is the exact base model `Qwen/Qwen2.5-7B` (no Instruct or other variant). The contract version is **v1.1**. These are evaluation configurations; this repository does not contain tuned weights yet.

## Contract files and profiles

- [`configs/mem1_contract.yaml`](../configs/mem1_contract.yaml) is the single machine-readable contract for input tags, ordering, schemas, output tags, validation rules, observation slots, and policies.
- [`agents/mem1/prompts/instruction_tuned.md`](../agents/mem1/prompts/instruction_tuned.md) is the tuned profile's system message. It contains the user-provided tool-agent protocol, including its mandatory `<IS>` plus one `<tool_call>` or `<output>` format.
- [`agents/mem1/prompts/instruction_base.md`](../agents/mem1/prompts/instruction_base.md) is the format-only system message for the non-tuned model profile. It gives the same contract instructions without retention-boosting language.
- [`agents/mem1/prompts/ingest_user.txt`](../agents/mem1/prompts/ingest_user.txt) supplies the neutral ingest request, “Process the new information.” AMA task text replaces this neutral text where the loader provides it.
- [`agents/mem1/contract.py`](../agents/mem1/contract.py) builds inputs, parses continuations, and validates the generated structure. Both profiles use the same input body and parser.

The tuned profile text is maintained verbatim in `instruction_tuned.md`. Its required response-format section says:

```text
Every response must contain exactly:
1. One updated <IS>...</IS> first.
2. Exactly one section after </IS>:
  - <tool_call>...</tool_call> when a tool is needed.
  - <output>...</output> when complete or unable to proceed.
```

The base profile text is maintained verbatim in `instruction_base.md`; it requests the same v1.1 structure and JSON shape. Do not silently change either profile: any prompt change affects format-compliance results and should be recorded with the run.

## Benchmark input mapping and behavior

| Benchmark | Ingest mapping |
|---|---|
| LoCoMo | dialogue observation in `<context>` |
| MemoryAgentBench | each upstream 4096-token chunk in `<context>` |
| Custom AdaMem | dialogue observations in `<context>`; tool-speaker output in JSON `<tool_result>` |
| AMA-Bench | task text in `<user>`; serialized action/observation in JSON `<tool_result>` |

The selected action policy is **folded**: action text remains inside its observation. Inputs include `<tools>` with an empty `tools` array by default. `<tool_result>` uses MCP-style JSON with a text content block and required `isError: false` unless configured otherwise.

On ingest, the model's `<tool_call>` is logged and ignored; it is never executed. A single nonempty `<IS>` updates memory. Missing, empty, duplicate, or otherwise unextractable state keeps the previous state. On a query, `<output>` is the answer, the generated `<IS>` is logged and discarded, and a generated `<tool_call>` is a format failure with no retry or execution. Legacy `<answer>` extraction remains supported as a fallback for existing results.

## Registry and switching models

The four isolated configurations reference [`configs/mem1_models.yaml`](../configs/mem1_models.yaml):

- `configs/phase1_locomo_mem1_7b.yaml`
- `configs/phase1_adamem_mem1_7b.yaml`
- `configs/phase1_mab_mem1_7b.yaml`
- `configs/phase1_ama_mem1_7b.yaml`

RAG, Episodic, hidden-state extraction, and the judge route to `base`; MEM1 routes to `mem1_tuned`. The adapter path is intentionally still `REPLACE_WITH_MEM1_TUNED_ADAPTER_PATH_OR_HF_ID`, so a real tuned run fails fast until the user supplies the weights. Do not change the model to an Instruct variant to work around this placeholder.

To select the base model for MEM1, edit only the registry's model/profile selections:

```yaml
agents:
  mem1: base
mem1:
  interface: contract_v1_1
  contract_file: configs/mem1_contract.yaml
  prompt_profile: base_instructed
```

To select the tuned adapter, use `agents.mem1: mem1_tuned` and `prompt_profile: tuned`, then replace its placeholder with the supplied adapter location. The contract file remains shared. A model/profile choice is captured in the registry metadata and MEM1 strategy-specific artifacts.

## Artifact fields

Contract-mode conversation/write artifacts retain the full message prompt and raw continuation and add `strategy_specific` fields for the parsed state/output/tool-call JSON, strict and lenient flags, tag counts/order/JSON checks, stray or query tool-call detection, retry policy (`retry_used: false`), model key, prompt profile, state token count, prompt/context token counts, truncation/length status, and state before/after/update status. Query state is not committed. The complete field set is defined by `MEM1Agent._contract_diagnostics` and the runner's generation/write logging.

## Pre-flight and run commands

The mock pre-flight report is in [`mem1_preflight.md`](mem1_preflight.md) and [`mem1_preflight.json`](mem1_preflight.json). Its 100% format results are from a scripted compliant responder and verify only the harness, not the 7B model. The mock report exercised all four benchmark loaders and four input variants. The real-model gate has not run; the tuned weights are unavailable and no real-model run was started in this phase.

Mock integration commands use separate `_mock` outputs and do not load the 7B weights:

```bash
python scripts/run_locomo.py --config configs/phase1_locomo_mem1_7b.yaml --mock
python scripts/run_adamem.py --config configs/phase1_adamem_mem1_7b.yaml --mock
python scripts/run_mab.py --config configs/phase1_mab_mem1_7b.yaml --mock
python scripts/run_ama.py --config configs/phase1_ama_mem1_7b.yaml --mock
```

These commands completed in mock mode: LoCoMo **9/9**, custom AdaMem **75/75**, MAB **12/12**, and AMA **60/60** strategy runs were `EVALUATED`. A structural scan found 82, 719, 62, and 678 MEM1 contract records respectively; each contained the raw generated continuation in `response`, `format_ok`, `model_key: mem1_tuned`, and `prompt_profile: tuned`. The standard `MockBackend` emits unformatted placeholder text, so these runs exercise failure logging and runner integration; their answer scores and format rates are not model-quality results. All output roots end in `_mock` and are separate from the corresponding real-run roots.

Run the pre-flight itself with:

```bash
python scripts/preflight_mem1.py --models-file configs/mem1_models.yaml --profile tuned --mock
```

Real runs must wait for the tuned checkpoint to be configured and the per-benchmark pre-flight gate to pass. These mock commands test execution and artifact shape only.
