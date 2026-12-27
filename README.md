# AdaMem Phase 1

A pilot-scale research harness that compares three LLM memory strategies (**Flat RAG**,
**Episodic memory with reflection**, and **MEM1**) on four benchmarks (**LoCoMo**, a custom
**AdaMem** benchmark, **MemoryAgentBench**, and **AMA-Bench**). It runs every strategy on the
same frozen sessions, saves every prompt, response, retrieval and hidden state, scores answers
with each benchmark's own evaluator, and derives model-free training datasets for the later
Read-MLP, Write-Back-MLP and Importance-Scorer phases.

Real model inference runs on a **Google Colab T4 GPU** reached over **Tailscale**. The harness,
data and all results stay on your machine.

**Phase 1 agents and models** (`configs/agent_models.yaml`):

| Agent | Model | System prompt | Input / answer format |
|---|---|---|---|
| MEM1 | **fine-tuned**: base `Qwen/Qwen2.5-7B` + our LoRA adapter, SFT run 4 (`weights/best_adapter_run04`), merged into fp16 and served by vLLM on Kaggle 2× T4 ([2.12](#212-whole-benchmark-runs-on-kaggle-2-t4)); run 3 (`weights/best_adapter`, 4-bit) for the earlier runs | the SFT training prompt (`agents/mem1/prompts/instruction_tuned.md`) | exact SFT layout; reply `<IS>…</IS><output>…</output>` |
| RAG | plain base `Qwen/Qwen2.5-7B`, 4-bit NF4 | `agents/rag/prompts/system.md` | tagged text, answer written into a prefilled `<output>` |
| Episodic | plain base `Qwen/Qwen2.5-7B` | `agents/episodic/prompts/system.md` | same as RAG |

Only one model is loaded at a time; each agent has its own entry point that checks (and on
request switches) the model on Colab. See [2.5](#25-run-the-agents-and-the-benchmarks).

> Status: the three agents, their prompts and the two-model Colab server are implemented; one
> demo session has been run on the real models. The benchmarks run on the same agent models
> through `configs/phase1_<benchmark>_agents.yaml` and `scripts/run_agent_benchmarks.py`
> (tested with mock models; no real benchmark run yet). The older `*_remote_*` benchmark configs
> still describe the Instruct-model setup. See [Current state](#6-current-state).

---

## Contents

1. [Setup](#1-setup)
2. [Real runs on a remote Colab GPU over Tailscale](#2-real-runs-on-a-remote-colab-gpu-over-tailscale)
3. [Project overview](#3-project-overview)
4. [Architecture and implementation](#4-architecture-and-implementation)
5. [Benchmarks](#5-benchmarks)
6. [Current state](#6-current-state)
7. [Known issues and limitations](#7-known-issues-and-limitations)
8. [Future additions](#8-future-additions)

---

## 1. Setup

### 1.1 Requirements

- Linux or macOS with Python 3.11 or 3.12. The local machine needs **no GPU and no torch**.
- [`uv`](https://docs.astral.sh/uv/) (or plain `venv` + `pip`).
- For real runs: a Google account with Colab, the `colab` CLI, `gcloud`, and Tailscale (section 2).

### 1.2 Local environment

```bash
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python -r requirements.txt
source .venv/bin/activate        # every command below assumes this venv
```

`requirements.txt` is the lightweight local set (numpy, pyyaml, pytest, pyarrow, tiktoken, nltk,
transformers for the tokenizer only, huggingface_hub). Install torch and sentence-transformers only
if you want to run models on this machine instead of Colab (section 2.10).

### 1.3 Benchmark data

Benchmark data is gitignored (`benchmarks/*/data`). Download the public sets:

```bash
python scripts/download_data.py            # or: --only locomo|mab|ama
```

| Benchmark | Source | Local path |
|---|---|---|
| LoCoMo | GitHub `snap-research/locomo` | `benchmarks/locomo/data/locomo10.json` |
| MemoryAgentBench | HF `ai-hyz/MemoryAgentBench` @ `7ea0669…` (Conflict_Resolution) | `benchmarks/memoryagentbench/data/Conflict_Resolution.parquet` |
| AMA-Bench | HF `AMA-bench/AMA-bench` (`test/open_end_qa_set.jsonl`, SHA-256 checked) | `benchmarks/ama_bench/data/test/open_end_qa_set.jsonl` |
| Custom AdaMem | **Private**, so copy it in by hand | `benchmarks/adamem/data/` (format in [5.1](#51-custom-adamem-data-format)) |

### 1.4 Verify the install (no model needed)

```bash
python -m pytest -q -p no:cacheprovider            # unit + integration tests
python -m entrypoints.mem1 --mock                    # one agent on the built-in demo session
python -m entrypoints.rag --mock
python -m entrypoints.episodic --mock
python scripts/run_locomo.py --mock --num-windows 1  # benchmark plumbing smoke runs
python scripts/run_mab.py    --mock --num-contexts 1
python scripts/run_ama.py    --mock --num-episodes 1
python scripts/run_adamem.py --mock --subset pilot   # needs the private AdaMem data
```

Expected now: every test passes except the three in `tests/test_adamem.py`, which need the
private AdaMem data. `--mock` swaps in a deterministic fake LLM and hash embeddings, and the run
folder name gets `__mock` (section 2.6). **Mock results only validate plumbing and are never
performance evidence.**

---

## 2. Real runs on a remote Colab GPU over Tailscale

### 2.1 How it works

```text
 this machine (harness, data, results)                 Google Colab T4 VM
 ┌──────────────────────────────────────┐   Tailscale  ┌────────────────────────────────────┐
 │ scripts/run_*.py                     │   (tailnet)  │ remote/qwen_server.py              │
 │  └ RemoteQwenBackend / RemoteEmbedder├─────────────►│  ├ llm.qwen_wrapper.QwenBackend    │
 │    (llm/remote_backend.py, .env)     │  HTTP+token  │  │  generate / hidden states       │
 │ outputs/<run folders> (local)        │              │  └ BGE SentenceTransformer         │
 └──────────────────────────────────────┘              └────────────────────────────────────┘
```

The VM runs the repository's **own** `QwenBackend`, so tokenization, greedy decoding and the
hidden-state recipe are identical to a local transformers run. Only where the weights live
changes. Hidden states are extracted on every turn for the importance labels, so the server must
be a transformers backend.

The Phase 1 agents use `prompt_format: raw`: the client renders the complete model input and the
server tokenizes it as-is, with **no chat template**. That matters because the base model's chat
tokens (`<|im_start|>`, `<|im_end|>`) are untrained, as measured by
`scripts/checks/check_special_token_rows.py`.

**Two models, one at a time.** The fine-tuned MEM1 model and the plain base model share the same
base weights. The notebook downloads them once and `up` uploads the adapter, so switching only
reloads from the VM's disk (about 1–2 minutes). The server switches **only** on an explicit
`/load`; a request for a model that is not loaded fails with HTTP 409, so a run can never
silently use the wrong model.

- **What runs** (model id, adapter, dtype, quantization, embedder) is in YAML: for the agent entry
  points `configs/agent_models.yaml`, for benchmark runs the frozen benchmark config. Either way
  it is part of the config hash. Configs choose the remote path with `model.generation_backend: remote` and
  `embedding.backend: remote`.
- **Where it runs** (URL, token, proxy, Tailscale key, Colab session) is in `.env`, which is
  gitignored and never hashed.

### 2.2 One-time setup

**a) Colab CLI and credentials**

```bash
uv tool install google-colab-cli          # or: pip install google-colab-cli
gcloud auth application-default login \
  --scopes=openid,https://www.googleapis.com/auth/cloud-platform,https://www.googleapis.com/auth/userinfo.email,https://www.googleapis.com/auth/colaboratory
colab --auth=adc sessions                 # should answer without a 401
```

A free Colab account can only get a **T4** GPU. 7B models therefore run in 4-bit NF4 with fp16
compute.

**b) Tailscale.** Both machines must be on the **same tailnet**.

1. Check which tailnet this machine is on: `tailscale status --json | grep MagicDNSSuffix`.
2. In **that** tailnet's admin console, open <https://login.tailscale.com/admin/settings/keys> →
   *Generate auth key*, and turn on **Reusable**, **Ephemeral**, and **Pre-approved** (if device
   approval is enabled). Expiry can be up to 90 days.
3. If you use custom ACLs or a tagged key, the policy must let this machine reach the VM on TCP **8765**.
4. **Userspace Tailscale on this machine** (for example ChromeOS Linux): if
   `ip addr show tailscale0` says the device does not exist, tailscaled runs with
   `--tun=userspace-networking`. `tailscale ping` still works, but ordinary programs cannot reach
   `100.x` addresses. Point the client at tailscaled's HTTP proxy with
   `ADAMEM_REMOTE_PROXY=http://127.0.0.1:1056` (the `--outbound-http-proxy-listen` address in
   `/etc/default/tailscaled`).

**c) `.env`**

```bash
cp .env.example .env      # then fill TAILSCALE_AUTH_KEY (and ADAMEM_REMOTE_PROXY if needed)
```

| Variable | Purpose |
|---|---|
| `TAILSCALE_AUTH_KEY` | Key the Colab VM uses to join your tailnet (required) |
| `ADAMEM_REMOTE_TOKEN` | Shared bearer token. Generated by `up` if empty |
| `ADAMEM_REMOTE_URL` | `http://<vm-tailscale-ip>:8765`. Written by `up` |
| `ADAMEM_REMOTE_PROXY` | HTTP proxy for tailnet traffic (userspace Tailscale only) |
| `ADAMEM_REMOTE_TIMEOUT_S`, `ADAMEM_REMOTE_RETRIES` | Per-request timeout (900 s) and retries on connection errors (3) |
| `COLAB_CLI`, `COLAB_AUTH`, `COLAB_SESSION_NAME`, `COLAB_GPU` | Colab CLI path, `adc`, session name `adamem-qwen`, `T4` |
| `COLAB_MAX_HOURS` | Auto-stop lifetime after `up` (default **8**) |
| `COLAB_KEEPALIVE_S` | Seconds between kernel keepalives sent by the watchdog (default 240; 0 disables) |
| `ADAMEM_PRELOAD_MODEL` | Model key from `configs/agent_models.yaml` loaded before the server reports healthy (default `mem1_qwen25_7b_lora`; `none` = no preload) |
| `ADAMEM_PRELOAD_EMBEDDER` | SentenceTransformer loaded before serving (BGE, for RAG/Episodic) |
| `ADAMEM_PRELOAD_SPEC` | Legacy JSON model spec, used only when `ADAMEM_PRELOAD_MODEL=none` |

### 2.3 Start (or reuse) the GPU server

```bash
python scripts/colab_remote.py up            # optional: --hours 8, --restart
```

On first use, `up` does the following:

1. Creates the T4 VM.
2. Uploads the server code (`llm/qwen_wrapper.py`, `llm/model_spec.py`, `llm/agent_models.py`,
   `remote/qwen_server.py`), `configs/agent_models.yaml`, the LoRA adapter folder
   `weights/best_adapter/` (about 170 MB; files over 32 MB go up in parts that are joined and
   SHA-256-checked on the VM, because Colab rejects large single uploads), and a short-lived
   `remote.env` holding the secrets.
   The notebook deletes `remote.env` after reading it.
3. Runs `remote/Qwen_Processor_HF.ipynb` on the VM. The notebook installs Tailscale, joins the
   tailnet, installs `peft==0.22.0` and bitsandbytes, downloads base `Qwen/Qwen2.5-7B`, starts the
   server with the `ADAMEM_PRELOAD_MODEL` model loaded, and arms the auto-shutdown timer.
4. Writes `ADAMEM_REMOTE_URL` into `.env`.

The first start downloads the base model (about 15 GB) and takes about 10 minutes.

**One VM serves many runs.** Benchmark runs only read `ADAMEM_REMOTE_URL` and never provision.
Running `up` again is instant while the server is healthy. On an unhealthy server, `up` re-runs
the notebook, which reloads the model from the VM's disk cache in about a minute, with no
re-download.

### 2.4 Verify the connection

```bash
python scripts/check_remote.py
```

This checks, in order: health over Tailscale and the token; the agent model the server already
holds (or `--model <key>` to switch to one); a greedy generation run twice (the outputs must
match); hidden-state shape; and BGE embeddings (unit norm, with a related text scoring above an
unrelated one). It ends with `"remote_check": "PASSED"`.

### 2.5 Run the agents and the benchmarks

**Agent entry points.** Each agent has its own entry point (`entrypoints/mem1.py`, `rag.py`,
`episodic.py`). Each one can be called from Python or run from the terminal. Before any model
call it checks which model Colab holds, and it stops if that is the wrong one unless switching is
allowed.

```bash
python -m entrypoints.mem1 --check-model           # loaded vs needed model; exit 1 on mismatch
python -m entrypoints.mem1 --switch-model          # MEM1 on the fine-tuned model (demo session)
python -m entrypoints.rag --switch-model           # switches Colab to the plain base model
python -m entrypoints.episodic                     # same base model: no switch needed
python -m entrypoints.rag --session-file my_session.json --seeds 0 1
python -m entrypoints.episodic --mock              # no Colab: mock model + hash embeddings
```

```python
from entrypoints import mem1, rag
mem1.check()                                       # {"match": ..., "loaded_description": ...}
mem1.run(sessions=my_task_sessions, switch_model=True)
rag.run(session_file="my_session.json")
```

- Without `--session-file`, an entry point runs the built-in demo conversation
  (`entrypoints/demo_session.json`, 8 messages and 3 questions).
- A session file is JSON with `session_id` and `turns` (one object or a list of them). Turn
  fields are the `Turn` fields in `schema/task_session.py`.
- Results go to `outputs/agent_<strategy>[__mock]__<timestamp>/`, in the same `raw/` layout as
  benchmark runs, plus `run_info.json`.
- Run the agents grouped by model to avoid reloads: MEM1 first, then RAG and Episodic.

**Interactive inference** (talk to one agent's model yourself):

```bash
python scripts/infer_mem1.py [--show-prompt] [--switch-model]   # you type <IS>, <context> JSON, <user>
python scripts/infer_rag.py  [--memories-file notes.txt]         # you type memories, then questions
python scripts/infer_episodic.py                                 # same, with ratings and triggered reflections
```

- `infer_mem1.py` builds the prompt with the MEM1 agent's own renderer (SFT system prompt and
  layout, `<tools>` = `{"tools":[]}`) and prints the model's raw reply (`<IS>…</IS><output>…</output>`).
  Press Enter to keep the value shown in brackets; the `<IS>` default is the previous reply's state.
  For one turn without prompts: `--is "…" --context '{…}' --user "…"`.
- `infer_rag.py` / `infer_episodic.py` store each memory exactly as an ingest turn, then answer
  each question with the agent's retrieval and prompt, and print the raw `<output>…</output>`.
  `+ text` adds a memory while asking.
- All three check the Colab model like the entry points and accept `--mock`.

**Benchmarks on the agent models.** `scripts/run_agent_benchmarks.py` runs every benchmark for
MEM1 (fine-tuned model), then for RAG, then for Episodic (base model), so Colab loads each model
once. Each step is a normal benchmark runner with `configs/phase1_<benchmark>_agents.yaml`,
`--strategy`, `--raw-only` and a shared `--output-dir`:

```bash
python scripts/run_agent_benchmarks.py --mock                   # plumbing only, no Colab
python scripts/run_agent_benchmarks.py                          # all 4 benchmarks x 3 strategies
python scripts/run_agent_benchmarks.py --strategies mem1 --benchmarks locomo ama
python scripts/run_agent_benchmarks.py --stamp <YYYYMMDD-HHMMSS> --strategies rag episodic
                                                                # add strategies to earlier folders
# one step by hand (what the driver runs):
python scripts/run_locomo.py --config configs/phase1_locomo_agents.yaml --strategy mem1 \
    --output-dir outputs/locomo__agents__<stamp> --raw-only
```

- Results: one folder per benchmark, `outputs/<benchmark>__agents[__mock]__<stamp>/`, with all
  three strategies under `raw/<benchmark>/<session>/<strategy>/seed<seed>/`, a manifest,
  `agent_run_sessions.json` (every strategy must select the same sessions), `logs/<strategy>.log`
  and `run_info.json` (`runs.<strategy>` records each strategy's model, adapter hash, budget,
  config hash and status).
- `--raw-only`: no comparisons, SQLite index or label datasets; build them later from `raw/`.
- A strategy already completed in a folder is skipped, so re-running with the same `--stamp`
  continues. A failed step is reported and the driver moves on.
- `model: {source: agent_models}` in a config makes the runner take the model for `--strategy`
  from `configs/agent_models.yaml` (`runner/agent_runs.py`); such configs need `--strategy`.
- Budgets: RAG/Episodic answers 256 new tokens (they stop at `</output>`), MEM1 1024 (stops at
  end-of-text), Episodic reflections 200.
- Benchmark rules (MAB conflict rule, AMA answer-detail rule) go into every agent's system block,
  after its own system prompt (section 4.3).
- AdaMem: `evaluation.judge_model: deferred` skips the LLM judge during the run; the saved
  success is the deterministic match, marked `judge_deferred`, until a separate judge pass.
- Hidden states come from the model of the strategy being run (MEM1: fine-tuned; RAG/Episodic:
  base), so they are not comparable across strategies yet.

**Older benchmark configs** (all strategies on one Instruct model, chat template):

```bash
# Older setup: all strategies on Qwen2.5-7B-Instruct 4-bit (remote)
python scripts/run_locomo.py --config configs/phase1_locomo_remote_sample.yaml
python scripts/run_mab.py    --config configs/phase1_mab_remote_sample.yaml
python scripts/run_ama.py    --config configs/phase1_ama_remote_sample.yaml

# Older setup: MEM1 with the SFT prompt on untuned Qwen2.5-7B-Instruct
python scripts/run_locomo.py --config configs/phase1_locomo_remote_tunedprompt.yaml
python scripts/run_mab.py    --config configs/phase1_mab_remote_tunedprompt.yaml
python scripts/run_ama.py    --config configs/phase1_ama_remote_tunedprompt.yaml

# Offline analysis (no model calls); pass the run folder printed at the end of the run
python scripts/analyze_locomo.py outputs/locomo__remote_tunedprompt__<timestamp>
python scripts/analyze_mab.py    outputs/mab__remote_tunedprompt__<timestamp>
python scripts/analyze_ama.py    outputs/ama__remote_tunedprompt__<timestamp>
```

Each run prints its folder at the start (`run folder: …`) and the end (`outputs: …`).

### 2.6 Where results go

Every run writes to **one folder** under `outputs/` (gitignored). The folder name identifies the
benchmark, the config variant, mock or real, and the start time:

```text
outputs/<benchmark>__<variant>[__mock]__<YYYYMMDD-HHMMSS>/
```

- `<benchmark>` is `locomo`, `adamem`, `mab` or `ama`.
- `<variant>` is the config file name without `phase1_` and the benchmark prefix, so
  `configs/phase1_mab_remote_tunedprompt.yaml` gives `remote_tunedprompt`.
- `__mock` is added for `--mock` runs.

For example: `outputs/locomo__remote_tunedprompt__20261127-170512/`. The MEM1 pre-flight writes
to `outputs/mem1_preflight__<profile>[__mock]__<timestamp>/` in the same way.

Inside a run folder:

```text
run_info.json            benchmark, variant, config file, config hash, model/backend, command,
                         status (started | completed | failed), start/finish time
<benchmark>_*_manifest.json   frozen selection of windows / contexts / episodes / tasks
raw/<benchmark>/<session>/<strategy>/seed<seed>/   authoritative per-run artifacts (section 4.2)
processed/               per-session strategy comparisons and winners
datasets/                read_mlp/, write_mlp/, importance_scorer/ label datasets
experiments.sqlite       derived SQLite index over raw/
analysis_*.txt|json|csv  written by the analyze scripts (AdaMem writes it during the run)
```

Rules for run folders:

- A new run always gets a new folder, so runs never overwrite each other.
- Analysis scripts take the folder and find `datasets/` and `experiments.sqlite` inside it.
- The config hash is computed before the folder is chosen, so the run IDs inside do not depend
  on the timestamp. To continue an interrupted MAB run, point back at its folder:
  `run_mab.py --config <same config> --resume --output-dir outputs/<folder>`.
- `--output-dir` also works on the other runners, to choose a specific folder.
- To list runs and their status:
  `for d in outputs/*/; do echo "$d $(python -c "import json;print(json.load(open('$d/run_info.json'))['status'])")"; done`

### 2.7 Where to check the Colab session

| What | Where |
|---|---|
| Time left, health, loaded model, GPU memory | `python scripts/colab_remote.py status` |
| **Live VM in the browser** | the `[link]` URL printed by `up` and `status`. It attaches the Colab web UI to the running VM |
| Server log / uploaded files on the VM | `/content/qwen_server.log`, `/content/adamem/` (file panel on the live link) |
| Executed notebook with all cell outputs | `remote/runs/Qwen_Processor_HF_<timestamp>.ipynb` (local, gitignored) |
| Local auto-stop watchdog | `remote/runs/watchdog.log`; state in `remote/runs/session.json` |
| Colab-side event log | `colab --auth=adc log -s adamem-qwen` |
| All sessions on your account | `colab --auth=adc sessions` |

The notebook is **not** saved to Google Drive, so it does not appear in Colab's "Open notebook"
list. To run it yourself from the browser instead:

1. In Colab, use *File → Upload notebook* and pick `remote/Qwen_Processor_HF.ipynb`.
2. Set the runtime to T4.
3. Add Colab secrets `TAILSCALE_AUTH_KEY` and `ADAMEM_REMOTE_TOKEN` (the same token as in `.env`).
4. Upload `weights/best_adapter/` to `/content/adamem/weights/best_adapter/`, then click
   *Run all*. Cell 1 asks you to pick the server files listed in its `NEEDED` tuple from your
   checkout.
5. Copy the printed `ADAMEM_REMOTE_URL` into `.env`.

### 2.8 Ending the session

The VM uses Colab compute for as long as it is assigned, so always end it. There are four ways:

- **Now:** `python scripts/colab_remote.py down`
- **From the browser:** on the live link, *Runtime → Disconnect and delete runtime*. The local
  watchdog notices within 5 minutes and exits.
- **Automatically after `COLAB_MAX_HOURS` (8 h).** Two independent timers enforce this:
  - a detached local watchdog runs `colab stop` at the deadline. It uses wall-clock time, so
    laptop sleep still counts.
  - a timer inside the VM kernel stops the server, leaves the tailnet and calls
    `google.colab.runtime.unassign()`. This covers the case where your machine is off.
- **More time:** `python scripts/colab_remote.py extend --hours 4` sets the deadline to now + 4 h
  on both timers.

**Keepalive.** Free Colab can reclaim a runtime whose kernel looks idle, and benchmark traffic
reaches the server over Tailscale, where Colab cannot see it. So the local watchdog also runs a
no-op in the VM kernel every `COLAB_KEEPALIVE_S` seconds (default 240). Keep this machine awake
during long runs. If the watchdog is not running, the VM can be reclaimed mid-run.

With an ephemeral key, the stopped VM also disappears from the tailnet automatically.

### 2.9 Troubleshooting

| Symptom | Cause and fix |
|---|---|
| `tailscale up failed: invalid key: API key does not exist` | Key expired, revoked, or single-use and already used. Make a new Reusable + Ephemeral key |
| VM gets an IP but `tailscale ping` says `no matching peer` | The key belongs to a different tailnet from this machine's. Use a key from this machine's tailnet, or `sudo tailscale login` / `switch` |
| `tailscale ping` works but HTTP times out | Local tailscaled is in userspace mode. Set `ADAMEM_REMOTE_PROXY` (2.2 b) |
| `HTTP 401` | `ADAMEM_REMOTE_TOKEN` differs between `.env` and the VM. Run `up --restart` |
| Server not healthy after a VM restart | `python scripts/colab_remote.py up` re-runs the notebook (model loads from cache) |
| Run fails with `HTTP 502 from proxy` / `status` says no running session | Colab reclaimed the VM. Run `up` (a new VM re-downloads the model), then re-run: a new run gets a new folder; MAB can continue with `--resume --output-dir outputs/<folder>` |
| `colab` returns 401/403 | Re-mint ADC with the four scopes in 2.2 a. `colab --auth=adc whoami` shows the scopes |

### 2.10 Running without Colab

Copy a config and set `generation_backend: transformers` with a local `device`. Remove
`embedding.backend: remote`, or set it to anything other than `remote`. Then install torch,
sentence-transformers and accelerate (plus bitsandbytes for 4-bit on CUDA). The original
`configs/phase5_*_dev.yaml` configs do this with Qwen2.5-0.5B-Instruct on CPU.

### 2.11 Remote fidelity notes

- **Same code paths.** Generation and hidden states come from the same `QwenBackend` code a
  local run uses.
- **Latency.** `generation_latency_ms` and `extraction_latency_ms` are server-side model times, so
  efficiency metrics stay comparable with local runs. Wall-clock run totals include network time.
- **Embeddings.** BGE runs on the GPU, so embeddings can differ from CPU ones at float-rounding
  level.
- **Quantization.** A T4 has 16 GB of VRAM and no bf16, so 7B runs use 4-bit NF4 with fp16 compute.
  This numeric setting differs from fp16/bf16 7B and must be stated with results.
- **One model at a time.** The server keeps one LLM resident. Only `/load` switches it (evict,
  then reload from disk). `/generate` and `/hidden_state` for any other model answer HTTP 409.
  All model calls are serialized.
- **Adapter identity.** The client hashes `weights/best_adapter/adapter_model.safetensors`
  locally and sends the SHA-256 in the model spec. The server refuses an adapter with a
  different hash.
- **Server API.** `remote/qwen_server.py` uses standard-library HTTP and a bearer token on every
  endpoint except a minimal `/health`. Endpoints: `/health`, `/load`, `/generate`,
  `/hidden_state`, `/load_embedder`, `/embed`.
- **Long prompts on a T4.** For Qwen's grouped-query attention with no mask, transformers asks
  SDPA for `enable_gqa`; on a T4 (no FlashAttention) only the math kernel accepts that, and it
  builds the full heads × n × n attention matrix, so prompts above ~6k tokens ran out of memory
  (MAB contexts, long AMA observations). Rules (`QwenBackend._run_attention`, CUDA only):
  sequences longer than 6,144 tokens (`ADAMEM_LONG_SEQUENCE_TOKENS`) expand the K/V heads and
  use the memory-efficient kernel; shorter ones use the default kernel, and a call that runs out
  of memory there is retried once on the memory-efficient kernel. It is the same attention up
  to float rounding. Each generation records the kernel in `strategy_specific.attention_kernel`
  (`default`, `memory_efficient`, `memory_efficient_after_oom`; absent in records made before
  this field existed, which all used the default kernel unless the prompt was over 6,144 tokens).
  Results produced before the rules (all prompts ≤ 5,611 tokens, none out of memory, see
  `scripts/checks/check_prompt_lengths.py`) would take the default path unchanged.

### 2.12 Whole-benchmark runs on Kaggle (2× T4)

The whole benchmarks (`configs/phase1_<benchmark>_agents_full.yaml`,
`scripts/run_agent_benchmarks.py --full`) are too long for free Colab, so RAG and Episodic run on
Kaggle. One notebook (built from `remote/kaggle_agent_runs_notebook.py`) unpacks code + data from a
private dataset, starts one `qwen_server.py` per GPU on localhost, runs RAG on GPU 0 and Episodic
on GPU 1 with resume, stops at 11 h (Kaggle's limit is 12 h) and packs `outputs_runNN.tar.gz`.

```bash
python scripts/kaggle_agent_runs.py ship --new   # new stamp: upload bundle + plan, push the notebook
python scripts/kaggle_agent_runs.py fetch        # after a session: download + merge into outputs/
python scripts/kaggle_agent_runs.py resume       # push the next session (continues the same stamp)
```

**MEM1 (SFT run 4) on vLLM.** `--plan mem1-pilot` / `--plan mem1-full --mem1-ingest F` run MEM1
alone. The notebook merges the adapter into the fp16 base (`remote/merge_adapter.py`, which checks
greedy agreement with the unmerged adapter and writes `merge_meta.json` with the adapter hash),
installs vLLM and starts one OpenAI-compatible server on both GPUs (tensor parallel 2, prefix
caching, custom all-reduce off, `max_model_len` 10,240; `--enforce-eager` if CUDA-graph capture
fails). The driver runs `--workers` sessions at once against it (`ADAMEM_SESSION_WORKERS`).
- **Ingest framing.** `tool_result` (observation as a `read_observation` result, the contract
  default) or `user_observation` (`<user>` = `Observation: …`, the SFT v2 LongMemEval layout;
  folders `…__agents_obs__<stamp>/`). The pilot runs both on the Nov 30 MEM1 pilot subset.
- **Response cache.** Greedy responses are stored in `<folder>/cache/mem1_responses.sqlite`;
  AdaMem tasks replaying one conversation reuse its ingest steps (27,812 → 2,661 generations on
  the main subset). Each turn records `cache_hit`, `finish_reason` and `hit_token_cap`.
- **Budgets.** Ingest stops at `</IS>` or 2,048 new tokens, questions at 2,560 (`agents.mem1`). A
  runaway `<IS>` that hits the cap keeps the previous state.
- **No hidden states** for MEM1 (vLLM does not return them; `hidden_state_source: deferred`).
- MEM1 runs fp16 here while RAG/Episodic ran 4-bit NF4: state it when comparing.

Push once and check the notebook page yourself; do not poll Kaggle continuously (a queued job
can stay queued). Between sessions only a small resume state is uploaded: finished runs as
`status/config/metrics.json` stubs, unfinished ones in full. Results land in
`outputs/<benchmark>__agents_full__<stamp>/` (AdaMem pilot: `adamem__agents__<stamp>/`). State
lives in `remote/runs/kaggle/state.json`.

---

## 3. Project overview

**Goal of Phase 1.** Build a common, reproducible evaluation pipeline that compares independent
memory strategies under identical conditions, and use the saved runs to generate labelled data
for the later adaptive-memory work. Phase 1 deliberately does **not** implement the adaptive
selector, the routing MLP, or heterogeneous/shared memory stores.

**Later phases** (outside this repository):

- **Read MLP**: predicts which memory strategy to read from for a query.
- **Write-Back MLP**: decides whether and where a new memory should be written.
- **Importance scorer**: learns memory importance, replacing Episodic's LLM ratings.
- **Adaptive selector / router, and heterogeneous sessions**: memory stores coexist, which also
  makes `WRONG_STORE` write labels observable.

---

## 4. Architecture and implementation

### 4.1 Repository layout

```text
schema/        TaskSession and Turn types and validation (canonical contract)
benchmarks/    LoCoMo, AdaMem, MemoryAgentBench, AMA-Bench and synthetic loaders
agents/        base interface, prompting.py (RAG/Episodic format), rag/, episodic_v2/ (current),
               episodic/ (previous version; its answer prompt is still used), mem1/ (each with prompts/; mem1/contract.py renders and validates the MEM1 contract)
entrypoints/   one entry point per agent (mem1.py, rag.py, episodic.py) + demo_session.json
llm/           qwen_wrapper.py (QwenBackend, MockBackend), remote_backend.py, model_spec.py,
               agent_models.py (configs/agent_models.yaml), model_registry.py (benchmark configs)
remote/        qwen_server.py + Qwen_Processor_HF.ipynb (Colab GPU server)
weights/       best_adapter/: the fine-tuned MEM1 LoRA adapter (gitignored)
runner/        session → seed → strategy loop, checkpoints, resume, hidden states
tools/         deterministic replay of recorded tool calls (never live tools)
evaluator/     metric dispatch + LoCoMo / AdaMem / MAB / AMA scorers, optional AMA judge
comparison/    winner rule
labeling/      model-free Read / Write-Back / Importance datasets
logging_/      ArtifactWriter (raw JSON / NumPy artifacts)
db/            SQLite indexing code (each run's index is outputs/<run>/experiments.sqlite)
outputs/       one folder per run (gitignored), see section 2.6
scripts/       run_*, analyze_*, summarize_*, rescore, preflight, colab_remote, check_remote, download_data;
               checks/ holds verification scripts that write reports to outputs/checks/
configs/       agent_models.yaml, mem1_contract.yaml, benchmark configs and model registries
tests/         unit and integration tests
```

### 4.2 Data model and execution

Every loader emits `TaskSession` objects made of ordered `Turn`s. The runner's behaviour depends
on the turn role, not on the benchmark:

| Role | Pipeline | Scoring / writes |
|---|---|---|
| `ingest` | `agent.observe(turn)` + hidden state of the observation | never scored. Stores memory, rewrites the MEM1 state, may trigger a reflection |
| `query` | `retrieve` → `generate` → hidden state of the response | scored. **No write-back**, so every question sees the post-ingest memory |
| `turn` | legacy `retrieve → (tool replay) → generate → write` | scored when ground truth exists |

Runner invariants:

- The run order is session → seed → strategy, and every run starts from a fresh `reset()`. The
  RAG, Episodic and MEM1 stores never share memory.
- Recorded tool calls are replayed by `ToolReplayer`. Live tools and APIs are never called.
- Each turn writes `checkpoints/<turn_id>/{turn.json,complete.json}`. Resume continues over
  contiguous complete checkpoints; `run_mab.py --resume --output-dir <folder>` exposes this.
- Raw artifacts are authoritative: `outputs/<run>/raw/<benchmark>/<session>/<strategy>/seed<seed>/`
  holds `config.json`, `conversation.json`, `retrieval.json`, `memory_state.json`, `evaluation.json`,
  `metrics.json`, `status.json`, `hidden_states/` and `checkpoints/`. The run's `experiments.sqlite`
  and `datasets/` are derived from them.
- The run ID is `benchmark__session__strategy__seed__<config-hash>`. The hash covers the whole
  config, plus the registry, contract and prompt files in registry mode.
- Stable IDs: turns `D{s}_{t}`, LoCoMo questions `q{idx:04d}`, memories `rag_<turn>`,
  `epi_<turn>` / `refl_<turn>`, MEM1 `is_state`.

### 4.3 Memory strategies

- **Flat RAG** (`agents/rag/agent.py`):
  - one memory per ingest observation, embedded with `BAAI/bge-small-en-v1.5` (384-d, normalized);
  - top-k (5) inner-product search with FAISS, or NumPy when FAISS is absent;
  - no consolidation or eviction; BGE truncates embedding input at 512 tokens, but the full text
    is stored.
- **Episodic + reflection**, v2 (`agents/episodic_v2/agent.py`), based on Generative Agents:
  - episodes go into an in-memory SQLite store, and the LLM rates each one's importance 1–10 (an
    unreadable rating becomes 5 and is logged as `rating_ok=false`);
  - when the ratings since the last reflection add up to 75, the LLM summarizes those episodes, and
    the reflection is stored as a memory whose importance is their mean. It is stored **only** when
    the model closes its `<output>` tag with text; otherwise the failure is logged and nothing is
    stored;
  - retrieval scores `0.5·recency + 3·relevance + 2·importance` (recency decays 0.99 per newer
    memory), with each component min-max normalized **over that query's candidates**;
  - ratings and reflections are cached, so sessions that replay one conversation rate it once;
  - settings: `agents.episodic` in `configs/agent_models.yaml` for the `*_agents*` configs, the
    `episodic` block for `configs/phase5_*`. Older configs are rejected when Episodic is selected;
  - v2 runs carry `_episodic_version: episodic_v2` in `config.json`. Do not mix them with earlier
    `episodic` results, which came from the previous version (`agents/episodic/agent.py`: heuristic
    importance, a reflection every 5 turns, weights 0.34/0.33/0.33). To re-run that version, check
    out commit `0535eb3`.
- **MEM1** (`agents/mem1/agent.py`): one compact `<IS>` state rewritten after every ingest. Queries
  use the state and never commit a new one. Details in 4.4.

**RAG and Episodic prompt format** (`agents/prompting.py`). The input is plain text built from
ordinary-token tags, and the prompt ends with an open `<output>` tag:

```text
<system>
{agents/rag/prompts/system.md or agents/episodic/prompts/system.md}[\n\n{benchmark rule}]
</system>

<user>
{question}
</user>

<memories>
1. [rag_D1_3 | turn D1_3] Caroline: ...            (Episodic: [epi_D1_3 | episode | turn D1_3],
2. ...                                              [refl_D1_5 | reflection | turns D1_1, ...])
</memories>

<output>
```

- The model writes the answer and `</output>`, and generation stops at `</output>`.
- The saved response is `<output>…</output>`, so the evaluators' `<output>` extraction works
  unchanged.
- An answer that never closes the tag is kept as-is and flagged `closed_tag=false`; it is never
  repaired.
- A benchmark rule (turn metadata `benchmark_rule`, set on every MAB and AMA turn) is appended
  to the system block after a blank line. MEM1 does the same after its SFT prompt.
- Each system prompt contains one made-up worked example showing the format and the
  `No information available` answer. Episodic v2 reflections use
  `agents/episodic_v2/prompts/reflection_system.md` with a `<records>` block; its importance
  ratings are a plain completion ending in `Rating:`.

### 4.4 LLM layer and models

- `QwenBackend`: HF transformers.
  - Greedy decoding at temperature 0. Optional stop strings.
  - Reports prompt and completion token counts.
  - Can load a PEFT/LoRA adapter (`peft >= 0.22`) with the adapter's own tokenizer, and verifies
    the adapter's SHA-256.
  - `prompt_format: raw` tokenizes the given text as-is (no chat template, no added special
    tokens). `chat` is the older chat-template path, kept for the existing benchmark configs.
  - Hidden states come from a separate teacher-forced forward pass, mean-pooled over the response
    tokens of the final layer. For a PEFT model the forward pass runs through the LoRA layers.
    The width is read from the model (3584 for 7B).
- `MockBackend`: deterministic and dependency-free; it answers in the format each prompt asks
  for. Plumbing only.
- `RemoteQwenBackend` / `RemoteEmbedder`: the same calls served by `remote/qwen_server.py`.
  `RemoteQwenBackend(spec, switch=False)` attaches only if the server already holds `spec`.
  Reported latencies are server-side model time.
- **Agent models** (`configs/agent_models.yaml`, `llm/agent_models.py`): the two model specs
  (`mem1_qwen25_7b_lora`, `qwen25_7b_base`), the model and settings for each agent, and the
  embedder. The entry points read this file.
- **MEM1 contract** (`configs/mem1_contract.yaml` v1.2, `agents/mem1/contract.py`):
  - **System prompt.** It is the SFT training prompt, byte for byte. The loader refuses to run if
    its SHA-256 changes.
  - **Input layout** (raw text). Each block is written `<tag>\n…\n</tag>` and blocks are separated
    by a blank line: `<system>`, `<user>`, `<tools>`, `<context>`, `<IS>`, then optionally the
    previous `<tool_call>` and the `<tool_result>`. JSON is compact. There are four newlines
    before a re-sent `<tool_call>`, reproducing a quirk of the training pipeline. The renderer
    reproduces all 1,699 SFT training/validation inputs byte for byte
    (`scripts/checks/check_mem1_render_vs_sft.py`).
  - **Ingest turn.** `<user>` is the fixed text in `agents/mem1/prompts/ingest_user.txt`
    ("Remember the facts in this conversation; you will be asked questions about it later.") on
    every benchmark. The observation arrives as the result of a host-executed `read_observation`
    call: the host writes both the `<tool_call>` and the `<tool_result>`. MEM1 keeps the new
    `<IS>`. A tool call or output after it is logged and never executed.
  - **Benchmark rule.** On MAB and AMA turns the benchmark rule is appended to the system block
    after the SFT prompt (ingest and query); elsewhere the system block is the SFT prompt alone.
  - **Query turn.** `<user>` is the question, with `{"tools":[]}`, `{}` context and the current
    `<IS>`. The answer comes from `<output>`. The generated state is discarded. A tool call here
    is a format failure, because Phase 1 has no agent loop.
  - **Validation.** Strict and lenient validators check every reply. A reply without exactly one
    non-empty `<IS>` keeps the previous state.
- **Model registry** (`llm/model_registry.py`, `models_file:` in a benchmark config): the older
  per-role routing used by the older benchmark configs. The `*_agents` benchmark configs use
  `model: {source: agent_models}` instead (`runner/agent_runs.py`).
- **MEM1 pre-flight** checks contract compliance over frozen benchmark selections and writes
  reports to `outputs/mem1_preflight__<profile>[__mock]__<timestamp>/`
  (`python scripts/preflight_mem1.py --mock`).

### 4.5 Evaluation, comparison, analysis, labels

| Benchmark | Metric (`turn.metadata["metric"]`) | Primary rule |
|---|---|---|
| LoCoMo | `locomo_f1` (`v2_strict`) | stemmed token-F1 ≥ 0.5 with date/qualifier checks; abstention fails |
| AdaMem | `adamem_hybrid` | same-backbone Qwen judge; deterministic normalized match as a diagnostic; graph-memory precision/recall; staleness |
| MAB | `mab_match` | normalized gold-alias substring match; strict equality is diagnostic |
| AMA | `ama_match` (`ama_proxy_v1`) | numeric equivalence, or token-F1 ≥ 0.5 / short-phrase containment. A lexical **proxy**, not the official judge (`scripts/judge_ama.py` is optional and off) |

- **Comparison** (`comparison/compare.py`): ranks by task-success rate, then mean accuracy. An
  exact tie is reported as `tie`; failed runs are excluded.
- **Analysis** (model-free):
  - `analyze_locomo.py`: Wilson CIs, paired sign tests, failure taxonomy, evidence age.
  - `analyze_mab.py` and `analyze_ama.py`: per-slice summaries and sign tests.
  - `analyze_adamem.py`: judge/parse diagnostics by slice.
  - `rescore_locomo.py`: re-scores runs offline and keeps `*_v1.json` backups.
- **Labels** (`labeling/`, model-free, built after every run):
  - Read-MLP: the per-query unique best strategy; ties go to `ties.csv`.
  - Write-Back: `USED_CORRECTLY` / `RETRIEVED_BUT_ANSWER_WRONG` / `NOT_USED`.
  - Importance: 8/5/3 from later use, plus evidence-based labels.
  - Splits are group-based (seed 1337, 60/20/20). `WRONG_STORE` cannot be observed while stores
    are isolated.

---

## 5. Benchmarks

| Benchmark | Loader / runner | Configs | What a session is |
|---|---|---|---|
| LoCoMo | `benchmarks/locomo.py`, `scripts/run_locomo.py` (`--num-windows`, `--strategy`, `--baseline-root <run folder>`, `--output-dir`, `--raw-only`) | `phase5_locomo_dev`, `phase1_locomo_agents`, `_dev`, `_15b`, `_mem1_15b_pilot`, `_mem1_7b`, `_remote_sample`, `_remote_tunedprompt` | a window of consecutive dialogue sessions as ingest turns, then the questions whose evidence lies in the window (categories 1–4; adversarial category 5 excluded) |
| Custom AdaMem | `benchmarks/adamem.py`, `scripts/run_adamem.py` (`--subset main\|pilot`, `--session-ids`, `--strategy`, `--output-dir`, `--raw-only`) | `phase5_adamem_dev`, `phase1_adamem_agents`, `_dev`, `_main`, `_mem1_7b` | each task is its own episode: the conversation prefix up to `evaluation_turn`, then one query (main set: 646 tasks from 50 sessions; pilot: 5 sessions × 5 tasks) |
| MemoryAgentBench | `benchmarks/memoryagentbench.py`, `scripts/run_mab.py` (`--num-contexts`, `--resume` + `--output-dir`, `--strategy`, `--raw-only`) | `phase5_mab_dev`, `phase1_mab_agents`, `_dev`, `_mem1_7b`, `_remote_sample`, `_remote_tunedprompt` | FactConsolidation context split into upstream 4096-token chunks (tiktoken gpt-4o-mini), then up to 10 questions; single- and multi-hop subsets at 6K and 32K |
| AMA-Bench | `benchmarks/ama_bench.py`, `scripts/run_ama.py` (`--num-episodes`, `--strategy`, `--output-dir`, `--raw-only`) | `phase5_ama_dev`, `phase1_ama_agents`, `_dev`, `_cpu_smoke`, `_mem1_7b`, `_remote_sample`, `_remote_sample_r2`, `_remote_tunedprompt` | one serialized trajectory step per ingest turn, then A–D QA pairs; TEXT2SQL and WEB; episodes under 32,768 tokens |

### 5.1 Custom AdaMem data format

`benchmarks/adamem/data/` holds `sessions/*.json` (main set, `subset: main`) and
`pilot_sessions/*.json` (`subset: pilot`). The pilot sessions are separate from the main
aggregate. Each session JSON has these top-level keys:

| Key | Contents |
|---|---|
| `metadata` | includes `session_id` |
| `scenario` | scenario description |
| `conversation` | turns keyed by `turn_number` |
| `memory_graph` | memory nodes with `memory_id`, content and `introduced_turn` |
| `artifacts` | `artifact_id` and `content_ref` (a file under `data/`, or inline text) |
| `tasks` | `task_id`, `question`, `expected_answer`, optional `expected_answer_short`, `evaluation_turn`, `memory_category`, `difficulty`, optional `required_memories` / `distractor_memories` / `expected_reasoning` |

How a task is run and scored:

- Each task gets a fresh strategy state. It ingests the conversation up to its `evaluation_turn`,
  with referenced artifacts added as static text at their first reference. It then answers the
  question. No live tools are called.
- `judge_correct` from the Qwen judge (the same model as the agent) drives task success.
  Deterministic normalized matching against `expected_answer_short` and the judge's 0–1 score are
  kept as diagnostics.
- Memory metrics: RAG and Episodic retrievals map source turns to graph nodes via
  `introduced_turn`. MEM1's graph recall is a state-content proxy: token recall of each node
  against the `<IS>` state, with a 0.7 threshold.

```bash
python scripts/run_adamem.py --mock --subset pilot
python scripts/run_adamem.py --config configs/phase1_adamem_main.yaml   # all 646 tasks per strategy
python scripts/analyze_adamem.py outputs/adamem__<variant>__<timestamp>
```

### 5.2 MemoryAgentBench notes

- The implemented subset is FactConsolidation, from the `Conflict_Resolution` split.
- Single-hop and multi-hop rows at the same length share the same context bytes; only the
  questions differ. A context hash groups them for leakage-safe splits.
- The nominal context length (6K / 32K) is the upstream label. The measured Qwen token length can
  differ.
- The dataset has no gold evidence positions, so evidence recall and stale-answer correctness
  cannot be measured.
- A freshness rule for serial-numbered facts is added to the RAG and Episodic question. MEM1's
  contract input has no slot for it yet (see section 7).
- 32K contexts are slow on small hardware. Use `--resume --output-dir outputs/<folder>` to continue
  interrupted runs.

### 5.3 AMA-Bench notes

- Trajectory steps are serialized exactly as upstream (`Step N: / Action: / Observation:`). The
  task description is a header on the first ingest turn (for MEM1 it stays inside that
  observation; MEM1's `<user>` is the fixed ingest text).
- Episodes are selected by Qwen-tokenizer length below `max_total_tokens` (32,768), with a
  per-domain round-robin. Source records are never truncated.
- Question types: A recall, B causal inference, C state updating, D state abstraction.
- `ama_proxy_v1` is lexical. For a semantic score, configure `evaluation.judge` and run
  `python scripts/judge_ama.py <run_dir> --config <config>`.

---

## 6. Current state

**Working now**

- Shared schema, three isolated agents, runner with per-turn checkpoints and resume, hidden-state
  extraction, tool replay, artifact logging, SQLite index, comparison, and model-free label generation.
- The Phase 1 agent setup:
  - MEM1 on the fine-tuned adapter (`weights/best_adapter`, SFT run 3 best checkpoint), with the
    SFT system prompt and input layout (verified byte for byte against all 1,699 SFT inputs);
  - RAG and Episodic on base Qwen2.5-7B, each with its own system prompt and the prefilled-`<output>`
    format;
  - one entry point per agent with model checking and switching;
  - a Colab server that holds one model at a time, switches only on request, and verifies the
    adapter hash.
- All four benchmark adapters, with their evaluators, analysis scripts and configs.
- Remote GPU execution: Colab T4 server, Tailscale networking and `.env` configuration; a reusable
  VM with an 8-hour auto-stop, a live browser link, and a connection check.
- Benchmark runs on the agent models: `configs/phase1_<benchmark>_agents.yaml` and
  `scripts/run_agent_benchmarks.py` (MEM1 → RAG → Episodic, raw outputs only). Checked in mock
  mode by `scripts/checks/check_benchmark_agent_io.py`.
- Tests: all pass (the private AdaMem data is in `benchmarks/adamem/data/`).
- **Real runs (raw records only, not yet scored with a judge):**
  - stamp `20261130-213016` (Colab, small selections): MEM1 on all four, RAG/Episodic on LoCoMo;
  - stamp `20261201-212801` (Kaggle, whole benchmarks, RAG + Episodic, two sessions): AdaMem
    pilot (25), AdaMem main (646), LoCoMo (213 windows) and MAB (4 contexts) complete for both
    agents; AMA 59/66 episodes per agent (54 completed by both). The 7 + 7 AMA episodes that
    ran out of GPU memory are not retried for now; the out-of-memory retry (§2.11) was added
    after this run. Status and failure details: `outputs/FULL_RUN_STATUS.md`.

**Not available yet**

- 4-bit inference has not been compared with the fp16 evaluation from training
  (`scripts/checks/check_adapter_parity.py` exists but has not been run).
- The custom AdaMem data. It is private and not downloaded by `scripts/download_data.py`.
- MEM1 (SFT run 4) on the benchmarks: the vLLM setup is ready and mock/fake-server tested; the
  pilot (both ingest framings) is the next run, then the whole benchmarks.
- Multi-seed runs; judge scoring (AdaMem judge deferred, AMA proxy).

---

## 7. Known issues and limitations

- **The three agents differ in more than memory.** MEM1 uses fine-tuned weights and the contract
  format; RAG and Episodic use base weights and their own prompts. That is the intended Phase 1
  design, and results must be reported as model + memory comparisons.
- **The base model was never instruction-tuned.** RAG and Episodic rely on a worked example and
  the prefilled `<output>` tag. How well the base model answers is untested on a real run; watch
  `closed_tag` / `format_ok` in the saved generations.
- **Base-model special tokens.** Every Qwen2.5-7B base special token except `<|endoftext|>` has
  untrained embedding and output rows, including the chat tokens. This is why no chat template
  is used. The adapter trains only the `<tool_call>` / `</tool_call>` rows.
- **MEM1 input length.** Every SFT example had at most 2,048 tokens. Longer inputs (for example
  4,096-token MAB chunks) are outside the trained range; MEM1 generations record
  `over_trained_length`.
- **Benchmark rules in MEM1's system block.** Appending the MAB/AMA rule after the SFT prompt
  makes MEM1's system block differ from training on those two benchmarks.
- **Hidden states differ by strategy** in agent-model runs (fine-tuned vs base model), so they
  are not yet comparable across strategies.
- **4-bit inference.** Both models run 4-bit NF4 with fp16 compute on a T4. Training was fp16.
  This must be disclosed with results.
- **Episodic scoring.** Episodic v2 has only been run with mock models: whether the base model's
  importance ratings are readable and varied is untested. Per-query min-max normalization can distort
  rankings. All saved Episodic results so far come from the previous version.
- **Judges and metrics.** Custom AdaMem uses an LLM judge (with the older benchmark configs, the
  same backbone as the agent), which risks bias and parse failures; the `_agents` config defers
  it, so its saved success is only the deterministic match until a judge pass is added. AMA uses a lexical proxy,
  and its official judge (`scripts/judge_ama.py`) is off by default. Metrics differ by benchmark,
  so success rates are not comparable across benchmarks.
- **Evidence annotations.** MAB and AMA have no gold evidence positions. MEM1 evidence and graph
  recall are text-overlap proxies.
- **Context accounting.** Reflection prompts have no truncation policy. Token caps do not reserve
  room for generation. BGE truncates at 512 tokens.
- **Labels.** Several Read/Write features are placeholders. Many Read labels come from ties.
  Small runs have few independent groups, so splits can be empty. `WRONG_STORE` cannot be observed.
- **Remote execution.** Free Colab sessions can be pre-empted; Kaggle sessions end at 12 h. All
  four runners resume with `--strategy S --resume` (the agent drivers do this automatically).
- **Long prompts.** Prompts over 6,144 tokens, and shorter ones that ran out of memory on the
  default kernel, use the memory-efficient attention kernel; numerically the same attention up
  to float rounding, recorded per generation as `attention_kernel` (§2.11).
- **Scale.** Single seed only.

## 8. Future additions

In priority order:

1. **Preliminary benchmark runs:** `python scripts/run_agent_benchmarks.py` on Colab, then adjust
   MEM1 (ingest text, chunk sizes against the 2,048-token training length) from the results.
2. **AdaMem judge pass** over the saved answers with a separate judge model; hidden-state policy
   for agent-model runs.
3. **Agent loop (later phase):** let agents call tools (for example a memory-search tool) and feed
   the results back until they answer.
4. **Episodic:** rate about 200 messages with the real base model to check Episodic v2's ratings,
   then re-run only Episodic against frozen baselines.
5. **Accounting:** a shared pre-flight length check for every agent.
6. **Annotations:** add evidence and stale-answer annotations for MAB/AMA where possible.
7. **Splits:** session-level, leakage-safe splits for the 646 AdaMem tasks; backfill the
   placeholder Read/Write features.
8. **Judging:** a separate non-self judge for AdaMem, and the official AMA judge.
9. **Deferred:** a tie margin in comparisons and Read labels, significance gating in
   `analyze_locomo.py`.
10. **Later phases:** Read-MLP, Write-Back-MLP and Importance-scorer training, the adaptive
    selector or router, and heterogeneous memory sessions.
