# benchtest

[![CI](https://github.com/gitmlxbench/benchtest/actions/workflows/ci.yml/badge.svg)](https://github.com/gitmlxbench/benchtest/actions/workflows/ci.yml)

**Local LLM benchmarking for Apple Silicon.** Compare how the same model performs
across the major local inference frameworks (OMLX, MTPLX, MLX-VLM, MLX-Serve, llama.cpp) and
across harnesses — **raw** (a single one-shot API call, no agent), **raw+**
(raw with automatic continuation: when the reply hits the token cap, the
streaming buffer is seamlessly continued so long artifacts finish), and
the agent CLIs pi / opencode / aider / hart — with real generation and
prefill speed, latency, energy, and the actual artifact each cell
produces, linked for your own review.

Everything runs **locally** against models already on your machine. No cloud, no
accounts, no telemetry. The backend is **pure Python standard library** — there is
nothing to `pip install`.

**Contents** · Start here: [What's new in v2](#whats-new-in-v2) · [Quick start](#quick-start--set-up-with-the-setup-wizard) · [Headline results](#headline-results-apple-m5-max-128-gb--the-v20-baseline) · [What it measures](#what-it-measures) · [Benchmark tasks](#benchmark-tasks--real-datasets-proven-graders) · [The Benchmarks tab](#the-benchmarks-tab) · [Documentation](#documentation)

Reference: [Prerequisites](#prerequisites) · [Configuration](#configuration) · [Ports](#ports) · [How a run works](#how-a-run-works) · [Running tasks in parallel](#running-tasks-in-parallel-optional) · [Capacity planner](#capacity-planner--how-many-parallel-users-fit) · [Known engine limits](#known-engine-limits--memory-under-parallel-load) · [Project layout](#project-layout)

Community: [Contributing results](#contributing-results--run-it-on-your-mac) · [Shape v3](#shape-v3--vote-on-what-we-benchmark-next) · [Roadmap](#roadmap)

---

## What's new in v2

v2 is self-contained: clone, run `./install.sh`, start the server. Nothing
from v1 is required (v1 stays available as the `v1.0.0` tag). Full list:
[CHANGELOG](CHANGELOG.md).

**Since v1**

- **Parallel users** — real multi-user load on every engine.
- **Real benchmark datasets** with deterministic graders (HumanEval, MMLU,
  Exercism, RULER, BFCL-style, a terminal task).
- **llama.cpp with native MTP**.
- **One model folder for every engine** (the Hugging Face cache — MTPLX
  included).
- **Energy per token** — whole-chip power (CPU + GPU + Neural Engine, via
  macOS `powermetrics`) for every cell: joules per token, tok/s per watt,
  watt-hours and the electricity cost of a run. Turn it on once with
  `make energy-setup`.
- A **memory-based capacity planner** that shows its formula.
- A **Benchmarks** tab that compares engines, models and harnesses like for
  like across every saved run.
- Repeat statistics (p50/p90/p99) and an optional **memory guard**.

**New since the v2 preview**

- **Setup tab** — detects your Mac, recommends models for its memory,
  shows what is installed and downloads or installs what you confirm (or
  gives you the exact command).
- **Thinking level** (Low / Medium / High) chosen in the Run tab and
  applied the same way on every engine and every harness; nothing in
  `config.json`.
- **Agents can't cheat** — a macOS sandbox hides answer keys, the grader,
  results, other copies of benchtest, archives and other harnesses'
  state; a cell whose tool output shows answer-key content is left out of
  scores. Startup proves it on your Mac.
- **One sampler for everyone** — temperature, top_p 0.95 and top_k 20
  sent by every harness.
- **Per-cell History and Explain** — compare a cell with its like-for-like
  runs, and have a local model explain the differences.
- **Honest speed** — the headline is the engine's own generation speed;
  the old tokens-over-wall-time figure is shown as "Effective tok/s".
- **Published baseline** — four clean runs (Low and Medium thinking,
  single-user and 5 parallel users) on identical code: see
  [RESULTS.md](RESULTS.md).

## Quick start — set up with the Setup wizard

```bash
# 1. Get the code
git clone https://github.com/gitmlxbench/benchtest.git
cd benchtest

# 2. Check prerequisites + seed config.json
./install.sh

# 3. Start the server — no config editing needed on the default path
#    (config.json is only for custom start commands, ports, or model-set presets)
python3 server.py            # or: make run
#    ➜ Open http://localhost:7090

# 4. New here? Open the Setup tab: it detects your Mac, recommends models
#    for its memory, shows what's installed and downloads or installs what
#    you confirm (or gives you the exact command to run yourself)
```

**The Setup tab** (the wizard) walks you through four steps. Every download
or install happens only after you confirm it, and each step also shows the
Terminal command if you'd rather run it yourself:

1. **Know your Mac** — chip, memory, GPU cores, memory bandwidth and free
   disk, read for you.
2. **Pick models for your memory** — only models that fit this Mac are
   recommended.
3. **Install the engines and harnesses you want** — install only what you
   need (see [Prerequisites](#prerequisites) for the full list).
4. **Use the models and do a first run** — a short check on Tetris and the
   two speed probes.

Step by step, with the same choices the Setup tab offers: **[SETUP.md](SETUP.md)**.

Then in the browser: pick a model per engine, tick harnesses and tasks, and press
**Run**.

> **First run tip:** every engine's folder defaults to your Hugging Face cache, and
> each dropdown lists only the formats that engine loads (GGUF for llama.cpp,
> MTPLX builds for MTPLX, MLX safetensors for the rest). **Validate** checks the
> model is servable and fits this Mac before you run.

**Already have one framework (e.g. OMLX) and a model downloaded?**
You're three commands from a run — no config editing needed on the
default path: `./install.sh` → `python3 server.py` → open
`http://localhost:7090`, pick your model in the dropdown, tick tasks,
Run. (Editing `config.json` is only for custom start commands, ports, or
model-set presets.)

## Headline results (Apple M5 Max, 128 GB) — the v2.0 baseline

Four clean runs on identical code — Low and Medium thinking, single-user
and 5 parallel users — on Qwen3.8-Flash-Next, 5 engines × 6 harnesses × 5
tasks each (600 cells). Full tables, settings and the cells that did not
finish: **[RESULTS.md](RESULTS.md)**. Your Mac will differ — run it.

| Engine | Gen tok/s, single-user (Low · Medium) | Total tok/s, 5 users (Low · Medium) | Mean QA (Low · Medium, single-user) |
|---|---|---|---|
| **OMLX** | 123.9 · 114.1 | 89.2 · 89.8 | 93 · 98 |
| **MTPLX** | 108.7 · 99.9 | 85.2 · 92.5 | 96 · 98 |
| **MLX-Serve** | 128.6 · 110.8 | 89.3 · 99.2 | 96 · 98 |
| **llama.cpp** (MTP, GGUF) | 69.6 · 67.7 | 59.8 · 59.0 | 92 · 95 |
| **MLX-VLM** | 42.0 · 40.5 | 33.6 · 15.4 | 93 · 88 |

What the data says: **Medium thinking lifts MMLU (~80 → 94) but not code**
— HumanEval drops when cells think until they run out of output or time,
and Medium costs 3–14% generation speed. **MLX-VLM thinks far longer at
Medium** than the other engines on the same model and accounts for most
unfinished cells. With 5 parallel users OMLX, MTPLX and MLX-Serve keep a
total of ~85–100 tok/s.

**Positioning**: raw-performance Apple-Silicon benchmarks exist
([apple-silicon-llm-bench](https://github.com/john-rocky/apple-silicon-llm-bench));
agent-harness leaderboards exist for cloud APIs. benchtest is the cross:
**local serving frameworks × real agent harnesses × real build artifacts,
on one Mac** — the "which framework should serve this model, and does the
harness change the outcome?" tool.

Screenshot of the Benchmarks tab (engines compared on one model, engine × task heat map, models per engine, harness comparison): **[assets/benchmarks-tab.png](assets/benchmarks-tab.png)**

## What it measures

For every **framework × harness** cell on a chosen task, benchtest records:

| Metric | Meaning |
|--------|---------|
| **Gen tok/s** | Generation speed — tokens the engine writes per second (engine-measured where the framework reports it). The headline speed figure |
| **PP tok/s** | Prefill speed — prompt tokens processed per second |
| **Effective tok/s** | Completion tokens ÷ the whole cell time (incl. prompt reading, tool runs and waits) — low for short answers by design |
| **Energy** | Whole-chip energy (CPU + GPU + Neural Engine via powermetrics) while the cell ran |
| **QA** | Deterministic grade of the artifact (HumanEval tests, MMLU answers, probe checks, Tetris structure) |
| **Run time** | End-to-end wall time for the cell |
| **Iter** | Model requests the harness made (agent loops, raw+ continuations; raw = 1) |
| **Tokens** | Completion tokens produced |
| **Output** | The actual artifact (HTML/text), saved and viewable |

The dashboard shows a live activity feed, a per-cell streaming tail, a comparison
chart (generation / effective / prefill speed, energy and J/token per framework
across harnesses), and a "winning combo" (best usable result, soonest). Every completed run is saved to `runs/*.json` for later comparison.

## Benchmark tasks — real datasets, proven graders

**The task suite** — five tasks make up the published baseline: `tetris`
(an interactive game built from one prompt), **HumanEval** (all 164
problems), **MMLU** (40 stratified questions) and two speed probes (prefill
8K→one word, decode →1,200 lines). The other tasks above (Exercism, RULER,
BFCL-style, the terminal fix, code review) and **✏️ Custom prompt** are
there to run on your own. Every done cell gets a **QA score** (`qa.py`):
deterministic grading — the official HumanEval checks, the MMLU answer
key, the probe checks, and structural checks of the Tetris artifact — with
the breakdown one hover away.

| Task | Data | Grading | Proof the grader works |
|---|---|---|---|
| **HumanEval · official 164** | the OpenAI HumanEval dataset (MIT), bundled in `fixtures/benchmarks/` — **all 164 problems in one prompt, 0-shot, n=1** (per-problem protocol differs; a reply cut off mid-file, or one malformed function, costs only those problems — the rest are still graded) | the official protocol: run each canonical `check(candidate)` | OpenAI's own canonical solutions must score 100 through the exact grading path (unit-tested) |
| **MMLU · official test set** | the CAIS/Hendrycks test split — 14,042 questions, 57 subjects; **40 seed-pinned stratified questions per cell, 0-shot, single sample** — comparable across engines on this box, NOT to published 5-shot/14,042-question numbers (±14-pt CI at n=40) | exact answer-letter match | the dataset's answer key must score 100 through the parser (unit-tested) |
| **Exercism editing** | real Exercism exercises (the source of aider's polyglot benchmark) with their official unittest suites | run the official suites unmodified | validated reference implementations must pass all suites (unit-tested) |
| RULER · NIAH 52K + 8K answer | deterministic synthetic haystack (RULER's own methodology), sized to fit a 64K window | exact-match of 4 hidden values | generator is seed-pinned; answers graded against the same seed |
| BFCL-style · function calling | curated cases in the BFCL single-call format | name + arguments match | case-by-case expected values |
| Terminal · fix the pipeline | a 3-bug shell pipeline with its own check script | run the check script | buggy fails / fixed passes, both tested |
| Probe · prefill 8K→one word | deterministic 8K-token filler, answer is the word OK (1K cap so reasoning models can answer) | answered OK (load probe) | filler is seed-pinned |
| Probe · decode →1200 lines | tiny prompt, ~4.9K-token answer (16K cap for raw/raw+, room to think at Medium) | share of 1..1200 written in order | — |

**The grader proof suite.** `tests/test_graders.py` checks every grader
through the exact path a cell uses: the reference answer scores full marks,
known-bad answers score zero, every answer format the harnesses produce is
read correctly, and real outputs captured from runs keep their hand-checked
scores (`tests/grader_proof/`). It runs in `make check`; `make proof` runs it
against all 164 HumanEval problems. **[METHODOLOGY.md](METHODOLOGY.md)**
explains every metric and grader, and its known limits.

Runs record reproducibility metadata (`env`: python, platform, chip, code
commit, seeds, engine start commands) and, when **Repeats ≥ 2** in the
dashboard, per-group **p50/p90/p99** latency and tok/s statistics
(`stats`, surfaced in the cell detail view). Parallel phases also record
**aggregate throughput** (Σ tokens / concurrent wall) alongside the per-cell
mean. `/api/runs_history` serves the newest 25 runs by default (`?all=1`
for everything).

Scores land in each cell's `bench` field — click a benchmark cell in the
dashboard for the per-problem drilldown (which problems failed, expected vs
got). HumanEval/MMLU/Exercism are the real industry datasets; the remaining
three are format-faithful samples until their full harnesses land (SWE-bench
and Terminal-Bench need per-instance environments — tracked as the next
step).

## The Benchmarks tab

Every saved run feeds one comparison view, so results accumulate instead of
living in separate run files:

- **Engines on one model** — each engine running its own build of the same
  model family, side by side: completion rate, throughput, decode, prefill,
  first token, run time, QA and graded score, with the best value per
  column highlighted and the gap to it. With *All tasks* selected the
  comparison is restricted to the tasks every engine ran, so no engine is
  rewarded for its task mix.
- **Engine × task** — a heat map of any metric per task.
- **Models on one engine** — every build you have benchmarked on an engine.
- **Harnesses** — raw API against the agent CLIs: what the agent loop costs
  in speed and buys in completion.

Filters: model family, mode (serial, or parallel with N users — never mixed),
task and harness. **Export CSV** downloads every cell for your own analysis.

**Concurrency curve.** How each engine holds up as users are added: speed
per user, total throughput, time to first token, pass rate, failed cells
and tok/s per watt, against the user count. Points come from every Parallel
users run; a **sweep** draws a complete curve in one go: choose *Parallel
users*, enter **Sweep users** next to Run (for example `1,2,4,8`) and tick
one task for the cleanest comparison. Each step is a normal parallel run
tagged with the sweep's id, and the chart can show one sweep on its own.

**Energy per token.** Run `make energy-setup` once (it asks for your
password and allows only `/usr/bin/powermetrics` to run without one). From
then on every run records the chip's power: joules per token and tok/s per
watt per cell, or per phase in parallel runs, where users share the chip.
`make energy-remove` undoes it.

**Results report and energy cost.** When a run finishes, the Results link
beside Winning combo opens three tables for the whole run: score by task and
engine, an engine summary and score by task and harness. Energy is turned
into a cost at the Electricity ($/kWh) rate in Settings (default 0.17, a
typical US residential rate; set your own tariff). The results table shows
Energy (Wh) and Cost for every cell, and the bar above it the run's totals.

**Cell history and Explain.** Click any cell, then **History**, to see every
saved run of that engine, harness and task. *Same settings* lists the runs
that match this one (model, reasoning level, temperature, parallel users,
time limit and methodology version), with the median and range and whether
this run falls inside it: each cell runs once per run, so this is how you
tell a real change from noise. *Other settings* lists the runs where one of
those differed, names what differed and shows the change in score and
tok/s. **Explain** is offered once a run has finished: it starts a local
model (OMLX by default, or any engine you pick; the others are stopped so it
fits in memory) and asks it to compare this run with its history, from the
saved run data only. Nothing leaves your Mac.

## Documentation

- **[RESULTS.md](RESULTS.md)** — the v2.0 baseline: Low vs Medium thinking, single-user vs 5 parallel users.
- **[COMPARISONS.md](COMPARISONS.md)** — model-vs-model comparisons on the same Mac, tasks and harnesses (latest: Qwen4-35B-A3B vs Qwen3.8-Flash-Next).
- **[CHANGELOG.md](CHANGELOG.md)** — everything new in v2 and every fix since.
- **[SETUP.md](SETUP.md)** — first setup on any M-series Mac: which models fit, what to install, a first run.
- **[METHODOLOGY.md](METHODOLOGY.md)** — every metric and grader, the proof suite, known limits.
- **[ARCHITECTURE.md](ARCHITECTURE.md)** — full system diagram (Mermaid) + data flow.
- **[CONFIG.md](CONFIG.md)** — every config key, explained.
- **[TROUBLESHOOTING.md](TROUBLESHOOTING.md)** — common failures and fixes.

---

# Reference

## Prerequisites

- **Apple Silicon Mac** (M1 or later) with a recent **Python 3.10+** on your `PATH`.
- The **framework CLIs** you want to benchmark (install only what you need):

| Framework | What it is | Install | Repo / site |
|-----------|-----------|---------|-------------|
| **OMLX** | macOS app + `omlx` CLI | download the app from the site | [omlx.ai](https://omlx.ai) · [github.com/jundot/omlx](https://github.com/jundot/omlx) |
| **MTPLX** | MTP speculative decoding for Qwen3-Next | `brew tap youssofal/mtplx && brew install mtplx` | [github.com/youssofal/MTPLX](https://github.com/youssofal/MTPLX) |
| **MLX-Serve** | OpenAI/Anthropic-compatible server | `brew tap ddalcu/mlx-serve && brew install mlx-serve` | [github.com/ddalcu/mlx-serve](https://github.com/ddalcu/mlx-serve) |
| **MLX-VLM** | VLM / omni inference via `mlx_vlm` | `pip install mlx-vlm` (into the `python3` on your `PATH`) | [github.com/Blaizzy/mlx-vlm](https://github.com/Blaizzy/mlx-vlm) |
| **llama.cpp** | Unsloth's llama.cpp build (MTP for Qwen3.8-Flash-Next) | `make llama-unsloth` — installs into `engines/llama-unsloth/` (see below) | [github.com/unslothai/llama.cpp](https://github.com/unslothai/llama.cpp/releases) |

- **llama.cpp for Qwen3.8-Flash-Next with MTP.** Flash-Next's GGUF ships
  its MTP draft head as a separate file, and stock llama.cpp (Homebrew
  included) loads the model but refuses that head. benchtest therefore runs
  Unsloth's prebuilt llama.cpp from inside the repo, leaving your own
  `llama` alone:

  ```bash
  make llama-unsloth          # pinned release, checksum-verified, into engines/llama-unsloth/
  engines/llama-unsloth/llama-server --version

  # update later — pick the newest tag from github.com/unslothai/llama.cpp/releases
  LLAMA_UNSLOTH_TAG=<tag> make llama-unsloth

  # the model and its MTP head (~111 GB + 2.8 GB) — the head is NOT in the default download
  hf download unsloth/Qwen3.8-Flash-Next-GGUF --include "*UD-Q4_K_XL*"
  hf download unsloth/Qwen3.8-Flash-Next-GGUF MTP/mtp-Qwen3.8-Flash-Next-shared-Q8_0.gguf
  ```

  (`hf download` ignores `--include` when a file name is also given, so the
  two downloads are separate commands.) The binary path is
  `frameworks.llamacpp.llama_bin` in `config.json`; clear it to use
  `llama serve` from your `PATH` (fine for GGUFs with built-in MTP layers,
  e.g. the 27B). The head (`mtp_draft`) is only used with the model from
  the same repo. Resident memory is about 75 GB on a 128 GB Mac: the
  n-gram embedding table stays memory-mapped on SSD.

- **Agent harness CLIs** (only for the agent rows) — community tools you install yourself:

| Harness | Install | Repo / site |
|---------|---------|-------------|
| **pi** | `npm install -g @earendil-works/pi-coding-agent` | [github.com/earendil-works/pi](https://github.com/earendil-works/pi) |
| **opencode** | `npm install -g opencode-ai` | [opencode.ai](https://opencode.ai) · [github.com/anomalyco/opencode](https://github.com/anomalyco/opencode) |
| **aider** | `python3 -m pip install aider-chat` | [aider.chat](https://aider.chat) |
| **hart** | *bundled in this repo — no install* | [`hart/`](hart/) |

- **Models** — **one folder for every engine: your Hugging Face cache**
  (`~/.cache/huggingface/hub`; `HF_HUB_CACHE` / `HF_HOME` are honored).
  OMLX, MLX-VLM, MLX-Serve, llama.cpp (GGUF per quant) and MTPLX all read
  from it. Download with `hf download <repo>`.
  - Already have models in MTPLX's own store (`~/.mtplx/models`)? Move them
    once: `python3 scripts/migrate_mtplx_to_hf_cache.py` (dry run), then
    `--apply`. It renames on the same disk (instant), sets duplicates aside
    instead of deleting them, and leaves symlinks so `mtplx` keeps working.
  - `make models` lists every model on disk, its size, and whether benchtest
    still uses it (active, in a model set, benchmarked, duplicate or unused).

  benchtest tags each model with the frameworks it can serve and tells you what fits in
  your free RAM. If you're starting fresh, these are good models to download first (all
  verified against the frameworks above):

  | Model | Size | Good for | Link |
  |-------|------|----------|------|
  | Qwen3.8-27B-8bit | ~28 GB | OMLX / MLX-VLM / MLX-Serve (all-round starter) | [mlx-community/Qwen3.8-27B-8bit](https://huggingface.co/mlx-community/Qwen3.8-27B-8bit) |
  | Qwen3.8-27B-MTP-8bit | ~0.5 GB | MTP draft — pairs with the 27B for speculative decoding, used for OMLX / MLX-VLM / MLX-Serve (all-round starter) | [mlx-community/Qwen3.8-27B-MTP-8bit](https://huggingface.co/mlx-community/Qwen3.8-27B-MTP-8bit) |
  | Qwen3.8-27B-MTPLX-Optimized-Quality | ~28 GB | MTPLX (quality) | [Youssofal/Qwen3.8-27B-MTPLX-Optimized-Quality](https://huggingface.co/Youssofal/Qwen3.8-27B-MTPLX-Optimized-Quality) |
  | Qwen3.8-27B-MTP-GGUF :Q8_0 | ~27 GB | llama.cpp (native MTP speculative decoding) | [Jackrong/Qwen3.8-27B-MTP-GGUF](https://huggingface.co/Jackrong/Qwen3.8-27B-MTP-GGUF) |
  | Qwen3.8-27B-bf16 | ~51 GB | OMLX / MLX-VLM / MLX-Serve — **full-precision (bf16) reference** for quality validation | [mlx-community/Qwen3.8-27B-bf16](https://huggingface.co/mlx-community/Qwen3.8-27B-bf16) |

  > **Quality validation (full-precision vs quantized):** to check whether a
  > quantized build (e.g. the 8-bit starter) is losing quality, run the same task
  > with the **bf16** model and compare throughput. Select `Qwen3.8-27B-bf16`
  > per framework in the *Model per Framework* panel, run the task, then repeat
  > with the 8-bit model and diff the TPS / run-time columns, then compare artifacts side by side via the Artifacts links.
  > The bf16 model needs ~51 GB of free RAM, so stop other framework servers
  > (e.g. OMLX) first. It is an HF-cache model, so it is offered for OMLX /
  > MLX-VLM / MLX-Serve; MTPLX needs an MTPLX build of the same weights.

  > Download any of these with `hf download <repo>` (or `huggingface-cli download <repo>`),
  > or open the link and use the **Files** tab. MTPLX builds download the same way —
  > `hf download Youssofal/Qwen3.8-27B-MTPLX-Optimized-Quality` — and MTPLX loads
  > them from the HF cache.

`install.sh` checks all of the above and tells you exactly what's missing.

## Configuration

All machine-specific settings live in **`config.json`** (seeded from
`config.example.json` on first run). The important knobs:

| Key | What it does |
|-----|--------------|
| `host` / `port` | Where the web UI listens. Keep `host: 127.0.0.1` unless you know why you'd expose it. |
| `frameworks.<id>.model` | The model id that framework serves / should serve. |
| `frameworks.<id>.model_source` | Which model format the engine loads — all from the HF cache: `hf` (MLX safetensors), `mtplx` (MTPLX builds), or `gguf` (llama.cpp, per quant). Controls which models the picker offers for that engine. |
| `frameworks.<id>.start_cmd` | The exact command to cold-start that framework's server. Placeholders: `{model}`, `{repo}`, `{model_path}`, `{mtplx_model}` (MTPLX: the repo's HF-cache snapshot path, else the repo id), `{hf_spec}` (llama.cpp: serve the local GGUF when cached, else `-hf repo:quant`), `{draft}`, `{draft_path}`, `{ctx}`, `{ctx_total}`, `{max_tokens}`, `{slots}`, `{reasoning}`. |
| `frameworks.<id>.port` | The port that framework's server listens on. |
| `frameworks.<id>.ctx_tokens` | Configured context window (used for compatibility scoring + ctx-fill %). |
| `frameworks.<id>.model_gb` | Fallback weight size in GB, used only when the model is not on disk (the real size is read from the files). |
| `frameworks.<id>.overhead_gb` | Optional: engine runtime overhead for the capacity planner (defaults: 2–3 GB per engine). |
| `route_via_proxy` | Route agent harnesses through the local measurement proxy (adds per-request PP/TGS/TTFT to agent rows). |
| `hart_path` | Path to the `hart` agentic harness script. Defaults to the bundled `./hart/hart.py`. |

See **[CONFIG.md](CONFIG.md)** for the full reference and **[ARCHITECTURE.md](ARCHITECTURE.md)**
for how it all fits together.

## Ports

| Port | Used by | Notes |
|------|---------|-------|
| **7090** | Dashboard + HTTP API | The web UI you open in the browser (`host`/`port` in `config.json`). |
| **7010** | Measurement proxy (internal) | Must be **free** when `route_via_proxy: true` — agent harnesses (pi, opencode, aider, hart) send their model calls here; the proxy forwards to the framework under test and records per-request TTFT / prompt / completion tokens (the agent rows' PP/TGS and the token-cap-truncation warning). If 7010 is taken, set `route_via_proxy: false` (agent cells then rely on server-side metrics only) or free the port. |
| **7001–7005** | Framework servers | `omlx` 7001, `mtplx` 7002, `mlxvlm` (MLX-VLM) 7003, `mlxserve` (MLX-Serve) 7004, `llamacpp` (llama.cpp MTP) 7005 — per-framework `frameworks.<id>.port` in `config.json`; change freely as long as each is unique and free. |
| **7005** | llama.cpp (MTP) | Unsloth's `llama-server` (`engines/llama-unsloth`, or `llama serve` when `llama_bin` is cleared) with MTP speculative decoding (`--spec-type draft-mtp`): a separate MTP head for Qwen3.8-Flash-Next (`--model-draft`), built-in MTP layers for the GGUF MTP builds (`Jackrong/Qwen3.8-*-MTP-GGUF`). GGUF repos are discovered per-quant from the HF cache and served straight from disk when cached (no duplicate download). |

The dashboard also exposes `/api/relay/<port>/<path>` so pages it serves
(e.g. an Agent Console artifact) can reach a framework that rejects
browser-originated requests.

### Framework settings parity

Every framework is driven to the same *effective* settings so cells are
comparable. The run's **Thinking level** (Run tab: Low, Medium — the
default — or High, fixed for the whole run) maps to each runtime's own flag
via `frameworks.<id>.reasoning_flags`; the context window and output cap come
from the model set (`ctx_tokens` / `max_tokens`).

| Setting | OMLX | MTPLX | MLX-VLM | MLX-Serve | llama.cpp (MTP) |
|---------|------|-------|---------|-----------|-----------------|
| Model format | MLX safetensors (HF cache) | MTPLX build (HF cache) | MLX safetensors (HF cache) | MLX safetensors (HF cache) | GGUF (HF cache, per quant) |
| Context window | 131072 | 131072 | model-native (adopted) | 131072 * | 131072 (`-c {ctx}`) |
| Output cap (server default) | 65536 | 65536 | 65536 | 65536 | 65536 (`-n {max_tokens}`) |
| Thinking · low | off (`enable_thinking: false`) | off (`enable_thinking: false`) | off (no flag) | off (`enable_thinking: false`) | off (`--reasoning-budget 0`) |
| Thinking · medium/high | effort level | effort level | `--enable-thinking` | on, no budget | on, no budget |
| Speculative decoding | MTP | turbo MTP | MTP draft (8-bit) | PLD | `draft-mtp`, 2 draft tokens |
| Server-side metrics | admin API | JSON `/metrics` | JSON `/metrics` | Prometheus | Prometheus (+ draft-accept rate) |

\* MLX-Serve's `--ctx-size` can be overridden by `~/.mlx-serve/model-settings.json`,
and MLX-VLM deliberately serves the model's native context (no ctx flag) — in
both cases the benchmark adopts the value the server actually reports, and the
cell records carry the real window.

Notes:

- llama.cpp's `low` maps to `--reasoning-budget 0` (thinking fully off):
  Qwen3.8 otherwise spends its entire output cap inside `<think>` and the
  cell records `empty response` (run 20261101-210707). The medium/high
  budgets mirror MLX-Serve's.
- Output caps are server-side *defaults* — harness per-request limits
  (e.g. pi's 32K) still win.

## How a run works

1. For each selected **framework** (in order):
   - Start its server (or reuse one already healthy on its port).
   - Wait for its `/v1/models` endpoint to answer.
   - For each selected **harness**, run the task and record the cell.
   - Shut the server down (SIGTERM → SIGKILL) before moving on.
2. Results stream to the dashboard live; the full run is saved to `runs/`.

Frameworks are run **one at a time** so they never compete for RAM/GPU. You can
**Stop** a run at any time — in-flight work is killed and partial results are kept.

**Max task run time.** A *cell* is one framework × harness × task
combination. Every cell gets a hard wall-clock cap (default **2 h**, set in
the dashboard's *Max task run time (min)* field; clamped 1 min–6 h):
if the harness is still working when the cap hits, it is stopped, any
artifact it already wrote is kept, and the cell is recorded as an error row
(`timeout after ...s`). This keeps one stuck cell from blocking a multi-day
campaign, and the timeouts themselves are honest data — a slow framework
burning the full budget is a real result. Agent harnesses budget their
per-call limits to fit inside the cap (e.g. hart splits it into 2–3 calls).
**Agents run offline and blind to the answers.** Every agent harness runs
under a macOS sandbox that lets it write only to its own cell folder, reach
only the engines on localhost (no internet, no dashboard API) and never read
benchtest's answer keys, grader, code, results, logs, other agents' cells,
the Hugging Face datasets cache or installed benchmark packages. Nothing in a run downloads anything; whatever a task needs
ships with the tool. Startup proves this on your Mac and refuses agent cells
if it can't. Any cell whose agent still reaches one of those places is
flagged and left out of scores.

LONG tasks, and HumanEval (all 164 problems in one cell), use the separate
*Long-task run time (min)* cap instead (default **45 min**). HumanEval takes only the longer limit; like every task it runs at the
run's Thinking level.

pi and opencode run in their structured JSON event modes (`--mode json` /
`--format json`) — the same event stream their TUIs render — so the Live
Harness Activity feed shows real agent narration: tool calls with target
paths, thinking phases, chat replies, and per-step token counts. Their token totals are the
model's exact output tokens (not word-count estimates); when the engine
counted more for the cell (an agent stopped at the time limit reports only
the steps it finished), the engine's count is used. Sibling files an
agent writes next to its HTML (e.g. `app.js`) are inlined into the collected
artifact so the Artifacts links show what was actually built.

## Running tasks in parallel (optional)

Tick **Run parallel tasks** next to Run Benchmark and the SELECTED tasks
run **concurrently** as separate user sessions against each framework
instead of in order (a single task is just a normal run). Frameworks still
run one after another (RAM isolation), but within a framework the sessions
share the engine the way real users would.

- **Users = ticked tasks by default**; the *Parallel users* field decouples
  them — set 8 users over 2 ticked tasks and the sessions cycle the task
  list, which is how a 1→64 concurrency sweep is run (the load path
  handles 64 users at 96% efficiency; measured, not assumed).
- **Single user / Parallel users** is a choice next to the Run button, with
  a **Context per user** selector beside it (16K–256K). Every engine is
  started with that window, and the reply cap is kept within it (at most
  64K). Parallel runs default to 64K per user; single-user runs default to
  the model set's own window. The *Parallel users* panel estimates how many
  users fit at the selected size (KV memory scales with users × context;
  Qwen3.8 is hybrid — 1 in 4 layers keeps KV — so a 27B session costs
  ~4 GB at 64K). Tasks can carry their own smaller output cap (RULER
  answers 4 numbers in 4K), and RULER needs at least a 64K window.
- **Repeats** (1–5) re-run every cell; 2+ unlocks p50/p90/p99 statistics.
- Slot-aware engines scale automatically: llama.cpp starts as
  `--parallel N -c {ctx_total}`, OMLX pins `--max-concurrent-requests`,
  MTPLX `--max-active-requests`, MLX-VLM `--max-num-seqs`. Every start
  command is typed into the Live Harness Activity at engine start, so the
  parallel setup is visible verbatim.

Per-user rows record each session's latency/tok/s/QA; because the streams
share the engine, server-side PP/TGS are recorded once per phase as an
aggregate (`phase_agg` on each row). A parallel run starts every framework
at the run's Thinking level. MTPLX note: its default scheduler is
*serial* MTP (the vendor's measurements favor it for prefill-heavy agent
loads) — to benchmark true batched MTP, set `--batching-preset agent` (or
`--scheduler-mode mtp_batch`) in the framework's start command and re-run.

## Capacity planner — how many parallel users fit

The **How many parallel users fit?** panel answers *"for this model and
context, how many sessions can this Mac hold?"* with one formula, shown
verbatim when you hover a number:

```
room      = usable RAM − OS/apps − model weights − draft model − engine overhead
per user  = KV cache for the context (× ½ for raw API calls), or the GB/user
            measured in past parallel runs scaled to this context — whichever is larger
max users = floor(room / per user)
```

- **Usable RAM** is the Metal wired-limit estimate for this Mac (~95% of RAM
  from 64 GB up, less on smaller machines).
- **OS/apps** is measured live while no engine is loaded (falls back to 10%
  of RAM, flagged, before the first reading).
- **Model weights** are the measured RAM residency of that engine+model when
  a clean reading exists (OMLX keeps ~72 GB of a 104 GB Flash-Next build;
  part streams from SSD), else the exact size on disk. Readings taken while
  a different model was resident are discarded.
- **KV per token** comes from the model's `config.json` (hybrid models such
  as Qwen3.8 keep KV in 1 of 4 layers), or from a sibling build of the same
  model when the build is GGUF/MTPLX.
- **llama.cpp reserves the KV for every slot when it starts**
  (`-c ctx×users --parallel users`), so raw-API sessions pay the full window
  there, and that reservation is not counted twice.
- **Past runs are evidence, not overrides**: "ran N cleanly at this
  context" appears under a number only when every cell of that harness class
  completed without a load failure at the same or larger context. It never
  raises the number, because a run that fit at a lower OS baseline does not
  prove it fits today.
- The **Memory by user count** panel uses the same function, so the two
  panels always agree.
- Every run records memory telemetry (`memory` in the run JSON: baseline,
  loaded, per-harness peaks, engine OOM-shed events), so the measured inputs
  sharpen as runs accumulate.

## Known engine limits — memory under parallel load

**Qwen3.8-Flash-Next on MLX-VLM and MLX-Serve: no measured SSD offload.**
The Flash-Next build is ~100 GB on disk. OMLX offloads to SSD and settles
at ~72 GB resident; MLX-VLM and MLX-Serve have no such offload measurement,
so the planner assumes the full size stays in RAM — and warns on any engine
in that state. The dashboard shows that amber warning on every engine
running Flash-Next without a measured-resident record. Measured evidence
from this machine (M5 Max, 128 GB), 9-user parallel run of 2026-11-11:

| Phase | Peak RAM | Outcome |
|---|---|---|
| OMLX (9 users) | 121.4 GB of the 121.6 GB ceiling | survived — degraded, kept serving |
| MTPLX (9 users) | 116.9 GB + 10 engine OOM-shed events | survived — shed requests (valid results) |
| MLX-VLM + Flash-Next (9 users) | — log ends mid-stream | **kernel panic, machine rebooted** |

Engines are *supposed* to slow down or refuse requests under load — benchtest
records that as the measurement and never blocks a run for it. The one
exception is when the whole machine is about to die, which no engine can
survive:

- For big parallel runs, prefer **OMLX for Flash-Next**, or run a **27B
  build on MLX-VLM**. The dashboard's planner table shows an amber warning
  on the MLX-VLM row whenever Flash-Next is selected there.
- **Memory guard** (watchdog + inter-engine drain) is **off by default** —
  a dashboard toggle enables it per run, and the choice is recorded as
  `memory_guard` in every run JSON. When on, during multi-user runs only, it watches hard-free
  RAM and stops the run *gracefully* — saving every completed cell to
  `runs/` — when free memory stays under ~2% for ~96 s with cells actively
  executing. It is deliberately lazy: compressed memory, swap, prefill
  waves, and engines shedding requests are all valid results and never
  trigger it; single-user runs and the model-load phase are exempt. When
  on, it also drains the previous engine's memory (up to 90 s) between
  frameworks. A run stopped this way is marked `"watchdog_stop": true`.

## Project layout

```
benchtest/
├── server.py            # the whole backend (stdlib only): HTTP API, orchestration, metrics
├── discovery.py         # model discovery + RAM/context compatibility scoring
├── index.html           # the dashboard (single-file frontend, no build step)
├── qa.py                # deterministic graders + the benchmark datasets' scoring
├── fixtures/benchmarks/ # HumanEval (official) + MMLU test set, bundled
├── fixtures/exercism/   # the Exercism exercises + validated reference solutions
├── config.example.json  # the config template (copied to config.json on first run)
├── install.sh           # prerequisite check + config seeding
├── Makefile             # setup / run / check / lint / models / migrate-mtplx / clean
├── scripts/             # model inventory, MTPLX→HF-cache migration, MCP registration, output pruning
├── tests/               # unit + HTTP + engine-startup tests (make check)
├── mcp/                 # optional MCP server exposing benchtest to agent hosts
├── skills/              # an operator skill for agent hosts
├── hart/                # the bundled `hart` agentic harness (hart.py + docs)
├── runs/                # saved runs (gitignored)
├── outputs/             # produced artifacts (gitignored)
├── logs/                # bench.log + per-framework server logs (gitignored)
├── work/                # agent cells: work/<harness>/<engine>-<id>/, temp files in work/.tmp (gitignored)
└── harness-configs/     # per-run harness configs, regenerated each run (gitignored)
```

**Everything benchtest creates stays inside its own folder.** Agent cells
work in `work/<harness>/<engine>-<id>/`, temporary files go to `work/.tmp`
(graders, agents and engines, via `TMPDIR`), and the bundled harnesses keep
their state under `harness-configs/` (pi, opencode, hart, and Aider's home).
Every run starts by emptying `work/`, and deleting it (`make clean-work`)
removes everything agents wrote. Each cell folder is its own small git repo,
so opencode and Aider treat the cell, not the benchtest repo, as their
project.

**Agents are sandboxed (macOS).** Each agent program runs under
`sandbox-exec` with a profile that refuses every file write except to its
own cell folder, `harness-configs/` and `work/.tmp` — a model that types
`/tmp/...` or a path in your home folder gets "Operation not permitted".
Reads, the engine connection and launching tools are unaffected. (The one
exception is shell here-document temp files, which macOS's bash creates in
`/var/tmp` and deletes immediately.) The backend
proves the profile at startup (a write inside must work, a write to `/tmp`
must be refused) and logs "agent sandbox on"; if the check fails it runs
agents unsandboxed and says so. `"sandbox_agents": false` in `config.json`
turns it off.

---

# Community

## Contributing results — run it on your Mac

The published numbers are one machine; yours will differ, and that's the
point. Run benchtest on your Mac (16 / 32 / 64 / 128 GB — the model
picker only offers models that fit your RAM). For a short first result, tick
a few quick tasks (the two probes, MMLU, BFCL) and one engine.

Then open **Previous results**, click **Share** on the run, and add the
saved bundle to [`community-results/`](community-results/) in a folder named
`<github-user>-<machine>` with a pull request. A bundle records the chip,
RAM, macOS, each engine's version, model and start command, the settings and
every cell's numbers and scores. It contains no model output, file paths or
user names, and carries a sha256 of its content. Merged bundles appear on the
**public leaderboard**, which `scripts/build_leaderboard.py` builds and
`.github/workflows/leaderboard.yml` publishes to GitHub Pages (enable Pages
once: Settings → Pages → Source: GitHub Actions).

## Shape v3 — vote on what we benchmark next

The framework list (Ollama, LM Studio, vLLM-for-Qwen-MTP when upstream
supports it) is the starting ballot, not the limit. **Voting is open** in the
**[Vote](https://github.com/gitmlxbench/benchtest/discussions/1)** GitHub Discussion:

- 🗳️ **Vote by reaction**: each candidate framework / model family /
  harness is its own comment in the Discussion — add a 👍 to everything
  you want benchmarked. One reaction per comment = one vote; the tally
  is the comment's reaction count.
- ✍️ **Write-ins welcome**: don't see your pick? Add it as a new comment
  in the right category (framework / model / harness) and others can
  vote on it too.
- 📊 **Tallies steer the roadmap**: we pick up the top vote-getters for
  each milestone, in order, and edit the Roadmap below when a pick
  moves into development.

Anything with an OpenAI-compatible `/v1` endpoint and a CLI-launchable
server is eligible; the bar for inclusion is that a community member can
reproduce the numbers on their own machine.

## Roadmap

**v1.0.0 (archived, tag `v1.0.0`)** — the single-user release: OMLX, MTPLX,
MLX-VLM, MLX-Serve plus vLLM, six harnesses, the built-in task suite,
per-cell metrics and reliability QA. Not needed for v2.

**v2.0 (current)** — parallel users, the real benchmark datasets,
llama.cpp (native MTP, GGUF per quant) replacing vLLM (it could not load
the Qwen MTP builds these benchmarks run), one shared model folder, the
capacity planner, the Benchmarks comparison tab, repeat statistics, and the
optional memory guard.

**Next on the ballot.**
- **Ollama (llama-server)** as a first-class framework
- **SWE-bench / Terminal-Bench** proper (per-instance environments — the
  format-faithful samples ship today)
- **A public cross-chip results set (M1–M5)** — the leaderboard and
  shareable bundles ship in v2; it fills as community runs arrive (see
  [Contributing results](#contributing-results--run-it-on-your-mac))

**Future releases.** More agent harnesses as the ecosystem grows, and
richer aggregate statistics across community submissions. benchtest is a
clone-and-run tool — it is not packaged on PyPI and has no runtime
dependencies to install.

---

## Requirements & license

- Python 3.10+ (standard library only — no dependencies).
- MIT License. See [LICENSE](LICENSE).
- Bundled datasets keep their own licenses: HumanEval (MIT, OpenAI),
  MMLU test split (MIT, Hendrycks et al.), Exercism exercises (MIT,
  exercism/python).
