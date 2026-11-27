# AdaMem Phase 1

A pilot-scale research harness that compares three LLM memory strategies (**Flat RAG**,
**Episodic memory with reflection**, and **MEM1**) on four benchmarks (**LoCoMo**, a custom
**AdaMem** benchmark, **MemoryAgentBench**, and **AMA-Bench**). It runs every strategy on the
same frozen sessions, saves every prompt, response, retrieval and hidden state, scores answers
with each benchmark's own evaluator, and derives model-free training datasets for the later
Read-MLP, Write-Back-MLP and Importance-Scorer phases.

Real model inference runs on a **Google Colab T4 GPU** reached over **Tailscale**. The harness,
data and all results stay on your machine.

> Status: all four benchmark adapters are integrated, and Qwen2.5-7B-Instruct runs end to end
> through the remote Colab server. The configured runs are pilot-scale (single windows, contexts
> and episodes, one seed). See [Current state](#6-current-state).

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
9. [Working rules](#9-working-rules)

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
python scripts/run_locomo.py --mock --num-windows 1  # plumbing smoke runs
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

The VM runs the repository's **own** `QwenBackend`, so the chat template, greedy decoding and the
hidden-state recipe are identical to a local transformers run. Only where the weights live
changes. Hidden states are extracted on every turn for the importance labels, so the server must
be a transformers backend.

- **What runs** (model id, dtype, quantization, embedder) is in the frozen YAML config, and so in
  the config hash. Configs choose the remote path with `model.generation_backend: remote` and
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
| `ADAMEM_PRELOAD_SPEC`, `ADAMEM_PRELOAD_EMBEDDER` | Model and embedder loaded before the server reports healthy |

### 2.3 Start (or reuse) the GPU server

```bash
python scripts/colab_remote.py up            # optional: --hours 8, --restart
```

On first use, `up` does the following:

1. Creates the T4 VM.
2. Uploads `llm/qwen_wrapper.py` and `remote/qwen_server.py`, plus a short-lived `remote.env`
   holding the secrets. The notebook deletes `remote.env` after reading it.
3. Runs `remote/Qwen_Processor_HF.ipynb` on the VM. The notebook installs Tailscale, joins the
   tailnet, installs bitsandbytes, starts the server, and arms the auto-shutdown timer.
4. Writes `ADAMEM_REMOTE_URL` into `.env`.

The first start downloads Qwen2.5-7B-Instruct and takes about 10 minutes.

**One VM serves many runs.** Benchmark runs only read `ADAMEM_REMOTE_URL` and never provision.
Running `up` again is instant while the server is healthy. On an unhealthy server, `up` re-runs
the notebook, which reloads the model from the VM's disk cache in about a minute, with no
re-download.

### 2.4 Verify the connection

```bash
python scripts/check_remote.py
```

This checks, in order: health over Tailscale and the token; loading the config's exact model
spec; a greedy generation run twice (the outputs must match); hidden-state shape; and BGE
embeddings (unit norm, with a related text scoring above an unrelated one). It ends with
`"remote_check": "PASSED"`.

### 2.5 Run the benchmarks

```bash
# Legacy MEM1 prompt, all strategies on Qwen2.5-7B-Instruct 4-bit (remote)
python scripts/run_locomo.py --config configs/phase1_locomo_remote_sample.yaml
python scripts/run_mab.py    --config configs/phase1_mab_remote_sample.yaml
python scripts/run_ama.py    --config configs/phase1_ama_remote_sample.yaml

# MEM1 contract v1.1 with the tuned prompt (agents/mem1/prompts/instruction_tuned.md)
python scripts/run_locomo.py --config configs/phase1_locomo_remote_tunedprompt.yaml
python scripts/run_mab.py    --config configs/phase1_mab_remote_tunedprompt.yaml
python scripts/run_ama.py    --config configs/phase1_ama_remote_tunedprompt.yaml

# Offline analysis (no model calls); pass the run folder printed at the end of the run
python scripts/analyze_locomo.py outputs/locomo__remote_tunedprompt__<timestamp>
python scripts/analyze_mab.py    outputs/mab__remote_tunedprompt__<timestamp>
python scripts/analyze_ama.py    outputs/ama__remote_tunedprompt__<timestamp>
```

Each run prints its folder at the start (`run folder: …`) and the end (`outputs: …`). For a new
setting, **copy a config** instead of editing a frozen one.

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
4. Click *Run all*. Cell 1 asks you to pick `llm/qwen_wrapper.py` and `remote/qwen_server.py`
   from your checkout.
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
`configs/phase1_*_dev.yaml` configs do this with Qwen2.5-0.5B-Instruct on CPU.

### 2.11 Remote fidelity notes

- **Same code paths.** Generation and hidden states come from the same `QwenBackend` code a
  local run uses.
- **Latency.** `generation_latency_ms` and `extraction_latency_ms` are server-side model times, so
  efficiency metrics stay comparable with local runs. Wall-clock run totals include network time.
- **Embeddings.** BGE runs on the GPU, so embeddings can differ from CPU ones at float-rounding
  level.
- **Quantization.** A T4 has 16 GB of VRAM and no bf16, so 7B runs use 4-bit NF4 with fp16 compute.
  This numeric setting differs from fp16/bf16 7B and must be stated with results.
- **One model at a time.** The server keeps one LLM resident. A request with a different model
  spec evicts it and loads the new one. All model calls are serialized.
- **Server API.** `remote/qwen_server.py` uses standard-library HTTP and a bearer token on every
  endpoint except a minimal `/health`. Endpoints: `/health`, `/load`, `/generate`,
  `/hidden_state`, `/load_embedder`, `/embed`.

---

## 3. Project overview

**Goal of Phase 1.** Build a common, reproducible evaluation pipeline that compares independent
memory strategies under identical conditions, and use the saved runs to generate labelled data
for the later adaptive-memory work. Phase 1 deliberately does **not** implement the adaptive
selector, the routing MLP, or heterogeneous/shared memory stores.

**Later phases** (outside this repository):

- **Read MLP**: predicts which memory strategy to read from for a query.
- **Write-Back MLP**: decides whether and where a new memory should be written.
- **Importance scorer**: learns memory importance, replacing Episodic's constant.
- **Adaptive selector / router, and heterogeneous sessions**: memory stores coexist, which also
  makes `WRONG_STORE` write labels observable.

---

## 4. Architecture and implementation

### 4.1 Repository layout

```text
schema/        TaskSession and Turn types and validation (canonical contract)
benchmarks/    LoCoMo, AdaMem, MemoryAgentBench, AMA-Bench and synthetic loaders
agents/        base interface + rag/, episodic/, mem1/ (mem1/contract.py, mem1/prompts/)
llm/           qwen_wrapper.py (QwenBackend, MockBackend), remote_backend.py, model_registry.py
remote/        qwen_server.py + Qwen_Processor_HF.ipynb (Colab GPU server)
runner/        session → seed → strategy loop, checkpoints, resume, hidden states
tools/         deterministic replay of recorded tool calls (never live tools)
evaluator/     metric dispatch + LoCoMo / AdaMem / MAB / AMA scorers, optional AMA judge
comparison/    winner rule
labeling/      model-free Read / Write-Back / Importance datasets
logging_/      ArtifactWriter (raw JSON / NumPy artifacts)
db/            SQLite indexing code (each run's index is outputs/<run>/experiments.sqlite)
outputs/       one folder per run (gitignored), see section 2.6
scripts/       run_*, analyze_*, summarize_*, rescore, preflight, colab_remote, check_remote, download_data
configs/       frozen experiment configs, MEM1 contract and model registries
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
- **Episodic + reflection** (`agents/episodic/agent.py`):
  - episodes go into an in-memory SQLite store;
  - every 5 stored turns the LLM writes a reflection, which is stored as an episode;
  - importance is a **constant placeholder** (5.0 for episodes, 6.0 for reflections);
  - retrieval scores `0.34·recency + 0.33·relevance + 0.33·importance`, with each component
    min-max normalized **over that query's candidates**.
- **MEM1** (`agents/mem1/agent.py`): one compact `<IS>` state rewritten after every ingest. The
  query uses the state as context and never commits a state.
  - `legacy_prompt` (default): `<IS>…</IS>` rewrite and `<answer>` extraction; the state is capped
    at 512 **words**. This mode must stay byte-identical.
  - `contract_v1_1` (opt-in via `models_file`): ordered input tags `<user> <tools> <context> <IS>
    <tool_result>`. Each response must contain exactly one `<IS>` plus exactly one of
    `<tool_call>` / `<output>`, checked by strict and lenient validators. Stray tool calls are
    logged and never executed. The answer comes from `<output>`. Tags and rules live in
    `configs/mem1_contract.yaml`; profiles are `base_instructed` (`instruction_base.md`) and
    `tuned` (`instruction_tuned.md`). No retention-boosting instructions are allowed in any profile.

### 4.4 LLM layer and model routing

- `QwenBackend`: HF transformers. Generation is greedy at temperature 0. Hidden states come from
  a separate teacher-forced forward pass, mean-pooled over response tokens of the final layer;
  the width is read from the model (3584 for 7B).
- `MockBackend`: deterministic and dependency-free; for plumbing only.
- `RemoteQwenBackend` / `RemoteEmbedder`: the same calls served by `remote/qwen_server.py`.
  Reported latencies are server-side model time; network time is excluded.
- **Model registry** (`llm/model_registry.py`, `models_file:` in a config): routes `rag`,
  `episodic`, `mem1`, `hidden_states` and `judge` to model keys, and supports PEFT adapters on a
  local transformers base. Registries:
  - `mem1_models.yaml`: target design. Base `Qwen/Qwen2.5-7B` for RAG/Episodic and a tuned MEM1
    adapter whose path is still a placeholder.
  - `mem1_models_15b_pilot.yaml`: 1.5B contract pilot.
  - `mem1_models_remote_7b_tuned_prompt.yaml`: remote 7B-Instruct with the tuned prompt.
- **MEM1 design decisions.**
  - In the target design, RAG and Episodic use base Qwen2.5-7B and MEM1 uses the fine-tuned
    Qwen2.5-7B, so memory structure and weights vary together. Report it as a design choice.
  - One contract file plus prompt files govern the XML tags, so MEM1 runs on either model by
    changing only the config.
- **MEM1 pre-flight** checks contract compliance (strict format, empty states, stray tool calls,
  state length) over frozen loader selections before a real run. It writes `.md` and `.json`
  reports to `outputs/mem1_preflight__<profile>[__mock]__<timestamp>/`:

  ```bash
  python scripts/preflight_mem1.py --models-file configs/mem1_models_remote_7b_tuned_prompt.yaml --profile tuned
  python scripts/preflight_mem1.py --mock     # scripted compliant responder; tests the plumbing only
  ```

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
| LoCoMo | `benchmarks/locomo.py`, `scripts/run_locomo.py` (`--num-windows`, `--strategy`, `--baseline-root <run folder>`, `--output-dir`) | `phase1_locomo_dev`, `_15b`, `_mem1_15b_pilot`, `_mem1_7b`, `_remote_sample`, `_remote_tunedprompt` | a window of consecutive dialogue sessions as ingest turns, then the questions whose evidence lies in the window (categories 1–4; adversarial category 5 excluded) |
| Custom AdaMem | `benchmarks/adamem.py`, `scripts/run_adamem.py` (`--subset main\|pilot`, `--session-ids`, `--output-dir`) | `phase1_adamem_dev`, `_main`, `_mem1_7b` | each task is its own episode: the conversation prefix up to `evaluation_turn`, then one query (main set: 646 tasks from 50 sessions; pilot: 5 sessions × 5 tasks) |
| MemoryAgentBench | `benchmarks/memoryagentbench.py`, `scripts/run_mab.py` (`--num-contexts`, `--resume` + `--output-dir`) | `phase1_mab_dev`, `_mem1_7b`, `_remote_sample`, `_remote_tunedprompt` | FactConsolidation context split into upstream 4096-token chunks (tiktoken gpt-4o-mini), then up to 10 questions; single- and multi-hop subsets at 6K and 32K |
| AMA-Bench | `benchmarks/ama_bench.py`, `scripts/run_ama.py` (`--num-episodes`, `--output-dir`) | `phase1_ama_dev`, `_cpu_smoke`, `_mem1_7b`, `_remote_sample`, `_remote_sample_r2`, `_remote_tunedprompt` | one serialized trajectory step per ingest turn, then A–D QA pairs; TEXT2SQL and WEB; episodes under 32,768 tokens |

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
- A freshness rule for serial-numbered facts is added to the query prompt for all three
  strategies.
- 32K contexts are slow on small hardware. Use `--resume --output-dir outputs/<folder>` to continue
  interrupted runs.

### 5.3 AMA-Bench notes

- Trajectory steps are serialized exactly as upstream (`Step N: / Action: / Observation:`). The
  task description is a header on the first ingest turn.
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
- All four benchmark adapters, with their evaluators, analysis scripts and frozen configs.
- MEM1 in both modes: `legacy_prompt` and the opt-in `contract_v1_1`, with a model registry,
  prompt profiles, validators and a mock pre-flight (`scripts/preflight_mem1.py`).
- Remote GPU execution:
  - Colab T4 server, Tailscale networking and `.env` configuration;
  - a reusable VM with an 8-hour auto-stop, a live browser link, and a connection check.
- Ready-to-run remote configs: `configs/phase1_{locomo,mab,ama}_remote_sample.yaml` (legacy
  MEM1) and `configs/phase1_{locomo,mab,ama}_remote_tunedprompt.yaml` (MEM1 contract v1.1 with
  the tuned prompt).
- Tests: the remote-protocol tests plus the existing suites. All pass except the 3 in
  `tests/test_adamem.py`, which need the private AdaMem data.

**Not available yet**

- The tuned MEM1 adapter: `configs/mem1_models.yaml` still holds a placeholder path, so the
  tuned-prompt configs run the tuned *prompt* on untuned Qwen2.5-7B-Instruct weights.
- The custom AdaMem data. It is private and not downloaded by `scripts/download_data.py`.
- Remote loading of PEFT adapters.
- Multi-seed or benchmark-wide runs. The configured remote runs are single-sample pilots.

---

## 7. Known issues and limitations

- **MEM1 state quality.**
  - The legacy ingest prompt ends with the literal template `<IS>updated memory</IS>`
    (`agents/mem1/agent.py:231`). Qwen2.5-7B-Instruct copies it verbatim, so the state is the
    placeholder after every turn: 100 % "format-compliant", but empty in practice.
  - No validator rejects degenerate or placeholder states.
  - The tuned MEM1 adapter does not exist yet (`configs/mem1_models.yaml` placeholder). The
    "tuned prompt" runs use **untuned** weights.
- **Episodic scoring.** Importance is constant, and per-query min-max normalization can distort
  rankings. Treat Episodic comparisons as confounded until this is audited.
- **Judges and metrics.** Custom AdaMem uses a same-backbone judge, which risks bias and judge
  parse failures. AMA uses a lexical proxy, and its official judge (`scripts/judge_ama.py`) is
  off by default. Metrics differ by benchmark, so success rates are not comparable across
  benchmarks.
- **Evidence annotations.** MAB and AMA have no gold evidence positions. MEM1 evidence and graph
  recall are text-overlap proxies.
- **Context accounting.** Prompt-token accounting is not reliable. Reflection prompts have no
  truncation policy. Token caps do not reserve room for generation or the chat template. BGE
  truncates at 512 tokens.
- **Labels.** Several Read/Write features are placeholders. Many Read labels come from ties.
  Small runs have few independent groups, so splits can be empty. `WRONG_STORE` cannot be observed.
- **Remote execution.**
  - 7B runs are 4-bit NF4, which must be disclosed with results. Embeddings run on the GPU.
  - Free Colab sessions can be pre-empted.
  - Remote PEFT adapters are not supported yet.
  - Only `run_mab.py` exposes `--resume`.
- **Scale.** No multi-seed or benchmark-wide run exists. The custom AdaMem main set (646 tasks)
  has not been run with a real model.

## 8. Future additions

In priority order:

1. **MEM1:** obtain and integrate the tuned MEM1 checkpoint and run the real contract
   pre-flight. Add degenerate or placeholder state validation. Decide how to fix the legacy
   template (needs approval, because legacy mode is frozen). Support PEFT adapters through the
   remote server.
2. **Episodic:** audit and fix the score normalization (approval required), then re-run only
   Episodic against frozen baselines.
3. **Accounting:** fix prompt-token and context-length accounting with a shared pre-flight
   length check.
4. **Annotations:** add evidence and stale-answer annotations for MAB/AMA where possible.
5. **Splits:** session-level, leakage-safe splits for the 646 AdaMem tasks; backfill the
   placeholder Read/Write features.
6. **Scale-up on GPU:** frozen multi-window LoCoMo across all three strategies; the AdaMem pilot,
   then the main set; error-free representative AMA episodes; MAB 32K contexts and multi-hop;
   multiple seeds.
7. **Judging:** a separate non-self judge for AdaMem, and the official AMA judge.
8. **Deferred by decision (do not implement unless asked):** a tie margin in comparisons and Read
   labels, significance gating in `analyze_locomo.py`, and a shared short-answer prompt.
9. **Later phases:** Read-MLP, Write-Back-MLP and Importance-scorer training, the adaptive
   selector or router, and heterogeneous memory sessions.

## 9. Working rules

**Artifacts and configs**

1. Never overwrite or delete run folders in `outputs/`. Every run gets a new timestamped folder;
   `--output-dir` is only for resuming that same run.
2. Never edit a config once a run has started from it; copy it instead.

**Code changes**

3. Benchmark-specific logic belongs in loaders and evaluators, not in agents.
4. Changes to RAG/Episodic behaviour or tooling must account for MEM1 too, and every metric or
   table must be able to show all three strategies.
5. Keep `legacy_prompt` MEM1 byte-identical. Keep contract tags and rules in YAML and prompt
   files, not in Python.
6. Add no "remember everything" or other retention-boosting instructions to any MEM1 prompt:
   task-anchored memory is a MEM1 design property.
7. Labeling and rescoring stay model-free and reproducible from raw artifacts.

**Reporting**

8. Never call live tools or external APIs from benchmark runs.
9. Label mock runs as mock. Report format-compliance and empty-state failures; don't hide them.
10. With any result, state the model size, quantization, device, seed, sample size, subset,
    metric and abstention rate.
11. Compare strategies only on identical frozen sessions and seeds, and never present pilot
    results as leaderboard evidence.
