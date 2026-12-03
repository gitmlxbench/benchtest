# benchtest — Configuration reference

All configuration lives in **`config.json`** at the project root. On first run it is
seeded from **`config.example.json`**. The server merges `config.json` over built-in
defaults, so you only need to specify the keys you care about.

> **Live editing:** the dashboard's *Model per Framework* panel writes `model` (and
> `ctx_tokens`) straight back to `config.json` via `POST /api/models/select`. Other
> keys are edited by hand, then restart the server.

## Top-level keys

| Key | Type | Default | Description |
|-----|------|---------|-------------|
| `host` | string | `"127.0.0.1"` | Interface the web UI binds to. **Keep `127.0.0.1`** — binding `0.0.0.0` exposes run control, run deletion and the Setup tab's install and download buttons to your whole network (the server warns loudly if you do). Use it only on a network you trust, e.g. to watch runs from your phone at home; for access away from home use a private network such as Tailscale, never an open router port. |
| `port` | int | `7090` | Port for the web UI. Override per-invocation with `python3 server.py <port>`. |
| `route_via_proxy` | bool | `false` | Route agent harnesses (pi/opencode/aider/hart) through the local measurement proxy so their rows get per-request PP/TGS/TTFT. `false` = agents connect straight to the framework (byte-identical to an independent harness run; agent rows then report effective tok/s only). |
| `hart_path` | string | `"./hart/hart.py"` (bundled) | Path to the hart harness. Defaults to the bundled copy; override only to use your own. |
| `opencode_temperature` | bool | `true` | Pass the run's temperature to opencode (`agent.build.temperature`). Turn off only for opencode builds that reject the key. |
| `sandbox_agents` | bool | `true` on macOS | Run agents under the isolation sandbox (see *Agent sandbox*). |
| `allow_unisolated_agents` | bool | `false` | Run agent cells even when the sandbox self-test fails. Results from such runs are not comparable and are labelled as unisolated; leave this off for anything you publish. |
| `frameworks` | object | (see below) | One entry per framework. Merged per-framework over the defaults. |

## `frameworks.<id>` keys

Each framework has a stable id (e.g. `omlx`, `mtplx`, `mlxvlm`, `mlxserve`). The MLX-VLM framework's id was renamed from `mlxlm` to `mlxvlm` — the wrapped engine is mlx-vlm (MLX-LM is a different project without MTP support); old configs are migrated on load. You can
**add** new frameworks or **remove** ones you don't use — the UI renders whatever is
here.

| Key | Type | Required | Description |
|-----|------|----------|-------------|
| `name` | string | yes | Display name (e.g. `"OMLX"`). |
| `model_source` | string | no | The model format the engine loads — every format lives in the Hugging Face cache: `"hf"` (MLX safetensors, the default), `"mtplx"` (MTPLX builds: repos named `*MTPLX*` or carrying `.mtplx-source.json`) or `"gguf"` (llama.cpp, one entry per quant). The picker offers each engine only the formats it can load. |
| `port` | int | yes | Port the framework's inference server listens on. benchtest waits for `/v1/models` here before running, and reuses a healthy server already on this port. |
| `model` | string | yes | The model id the framework serves / should serve. This is the id used in requests. (Some frameworks normalize it — e.g. MTPLX serves `mtplx-qwen38-27b-optimized-quality`.) |
| `repo` | string | no | The Hugging Face repo behind a normalized served id (used for cache mapping in discovery and for the `{repo}` placeholder). Set this when `model` is a normalized id that differs from the repo name. For MTPLX it is the repo resolved to its HF-cache snapshot by `{mtplx_model}`. |
| `start_cmd` | string[] | yes | The exact command to cold-start the framework's server. May use the placeholders `{model}`, `{model_path}`, and `{reasoning}` (see below). |
| `reasoning_flags` | object | no | Maps a reasoning level (`"low"`, `"medium"`, `"high"` — all three are pre-wired for every framework) to the CLI flag list that implements it (e.g. `"medium": ["--reasoning-effort", "medium"]`). Injected where `{reasoning}` appears in `start_cmd`. If the level for the task type has no entry, the server starts without reasoning flags (and logs a warning). |
| `reasoning_file` | string | no | For frameworks with no CLI reasoning flag (omlx): the per-model settings file the level is written into before the run (`~/.omlx/model_settings.json`). The benchmark rewrites the served model's `chat_template_kwargs[<reasoning_key>]` for the run and restores the original value afterwards. |
| `reasoning_key` | string | `"reasoning_effort"` | The `chat_template_kwargs` key used when `reasoning_file` is set. |
| `overhead_gb` | number | no | Engine runtime memory for the capacity planner (defaults 2–3 GB per engine). Set it if you measure your engine differently. |
| `ctx_tokens` | int | no | Configured context window. Used for compatibility scoring and the ctx-fill % metric. |
| `model_gb` | number | no | Approximate weight size in GB. Used for RAM-fit scoring and the effective-bandwidth estimate. |
| `llama_bin` | string | no | Path to the llama-server binary for this row (e.g. `engines/llama-unsloth/llama-server` installed by `make llama-unsloth`). Defaults to `llama-server` on PATH. |
| `mtp_draft` | string | no | llama.cpp MTP head, as `repo:file.gguf`, passed with `--model-draft`. Used only when the served model comes from the same repo as the head. |
| `notes` | string | no | Free-text shown in the framework info modal — document *when* each parameter applies (per-request vs at-start). |

### Placeholders in `start_cmd`

- `{model}` → the value of `model` (the served/request id).
- `{repo}` → the value of `repo` (or `model` if `repo` is unset). Use this for CLIs whose
  `--model` flag needs the HF repo id rather than the normalized served id.
- `{mtplx_model}` → MTPLX's `--model` argument: the repo's snapshot path in the HF cache
  (a snapshot migrated from the MTPLX store is preferred), else the repo id, which MTPLX
  resolves through its legacy `~/.mtplx/models` store or downloads.
- `{slots}` → the parallel user count (1 for serial runs).
- `{ctx_total}` → `ctx_tokens × slots` (llama.cpp splits `-c` across `--parallel` slots).
- `{hf_spec}` → llama.cpp's model argument: `-m <local gguf>` when the quant is cached,
  else `-hf repo:quant`.
- `{draft}` / `{draft_path}` → MLX-VLM speculative-decoding flags / the draft model's path.
- `{model_path}` → the resolved local HF-cache snapshot directory (a real path), when
  the model (or its `repo`) is cached; otherwise falls back to `model`. Use this for
  CLIs whose `--model` flag needs a real path rather than a repo id.
- `{reasoning}` → `reasoning_flags[<level>]` for the run's Thinking level (chosen in
  the Run tab: low, medium or high). Expands to nothing when the level has no
  mapping. The level is baked in at server start, so a run at another level
  restarts the framework server automatically.
- `{ctx}` → the model set's `ctx_tokens` (context window). Model sets pin this so a
  model with a smaller native window doesn't inherit a larger one the other sets
  run with; switching sets restores the covered frameworks' values.
- `{max_tokens}` → the model set's `max_tokens` (output cap). Must stay below the
  window so harness input budgets (`ctx − max_tokens`) remain positive.

### Example (from `config.example.json`)

```json
"omlx": {
  "name": "OMLX",
  "model_source": "hf",
  "port": 7001,
  "model": "mlx-community--Qwen3.8-27B-8bit",
  "model_gb": 28,
  "ctx_tokens": 131072,
  "start_cmd": ["omlx", "serve", "--port", "7001"]
}
```

MTPLX reads MTPLX-format repos from the shared HF cache, so it uses
`model_source: "mtplx"` and the `{mtplx_model}` placeholder. The run's Thinking level
(Run tab) is applied via `{reasoning}` + `reasoning_flags`:

```json
"mtplx": {
  "name": "MTPLX",
  "model_source": "mtplx",
  "port": 7002,
  "model": "mtplx-qwen38-27b-optimized-quality",
  "repo": "Youssofal/Qwen3.8-27B-MTPLX-Optimized-Quality",
  "model_gb": 28,
  "ctx_tokens": 131072,
  "reasoning_flags": {
    "low": ["--reasoning-effort", "low"],
    "medium": ["--reasoning-effort", "medium"]
  },
  "start_cmd": ["mtplx", "serve", "--model", "{mtplx_model}",
                "--context-window", "{ctx}", "--max-tokens", "{max_tokens}",
                "--max-active-requests", "{slots}",
                "{reasoning}", "--port", "7002"]
}
```

omlx applies reasoning per model from its settings file at request time (no CLI
flag), so it uses `reasoning_file`/`reasoning_key` instead — the benchmark rewrites
the entry before the run and restores it after:

```json
"omlx": {
  "name": "OMLX",
  "model_source": "hf",
  "port": 7001,
  "model": "mlx-community--Qwen3.8-27B-8bit",
  "model_gb": 28,
  "ctx_tokens": 131072,
  "reasoning_file": "~/.omlx/model_settings.json",
  "reasoning_key": "reasoning_effort",
  "start_cmd": ["omlx", "serve", "--port", "7001"]
}
```

## Adding a new framework

1. Add an entry under `frameworks` with a new id.
2. Set `name`, `port`, `model`, and `start_cmd`.
3. Restart the server. The new framework appears in the top strip, the selection grid,
   and the model picker automatically.

## Removing a framework

Delete its entry under `frameworks` and restart. (Its port is then free for anything
else.)

## What is *not* in config.json

- **Tasks / prompts** — defined in `server.py` (`TASKS`) and editable live in the UI.
- **Harness list** — defined in `server.py` (`HARNESS_LABELS`); the UI renders it from
  `/api/harnesses`.
- **Run history** — written to `runs/*.json`, not config.

## Agent work folder

`"work_dir": "work"` (top level of `config.json`, relative to the benchtest
folder) sets where agent cells work: `<work_dir>/<harness>/<engine>-<id>/`,
with temporary files in `<work_dir>/.tmp`. It must be inside the benchtest
folder; a path outside it falls back to `work`. The folder is emptied at the
start of every run; delete it (`make clean-work`) any time no run is active.

Each cell folder is initialised as its own git repo. opencode and Aider
treat the nearest enclosing git repo as their project, so without this a
file they write with a relative name lands in the benchtest repo instead of
the cell (git must be installed; the backend warns if `git init` fails).

## Agent sandbox

`"sandbox_agents": true` (the default on macOS) runs every agent program
under `sandbox-exec`, allowed to write only to its cell folder,
`harness-configs/` and `work/.tmp`, and to read nothing that could give
away an answer: benchtest's answer keys, grader, code, results, logs and
other cells, the Hugging Face datasets cache, installed benchmark packages,
and any file anywhere whose path names HumanEval, MMLU, evalplus or `qa.py`.
Network connections are allowed only to engines on localhost. The startup
self-test proves each rule on your Mac (including a decoy answer file outside
benchtest) and agent cells are refused if any check fails. Set it to `false`
to run agents without the sandbox (also `BENCHTEST_NO_SANDBOX=1`); such
results should not be published. The startup log says whether it is on and why.

Run settings also take a `seed` (default: a fresh random seed per cell for
raw requests, Aider and hart, and per run for pi; opencode has no seed option).

## Environment variables

| Variable | Default | What it does |
|---|---|---|
| `BENCHTEST_WORK_DIR` | `work` | Same as `work_dir`; the variable wins. Must be inside the benchtest folder. |
| `BENCHTEST_LOG_DIR` | `logs/` | Where `bench.log` and engine logs go (the test suite points it elsewhere). |
