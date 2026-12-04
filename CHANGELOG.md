# Changelog

## v2.0.0 (2026-12-02)

v2 is the parallel-users release. Everything below is new relative to
v1.0.0. v2 is self-contained: a fresh clone needs nothing from v1.

**Highlights**
- Five engines (OMLX, MTPLX, MLX-VLM, MLX-Serve, llama.cpp with native
  MTP) × six harnesses (raw, raw+, pi, opencode, Aider, hart), single-user
  or many users in parallel, with a memory-based capacity planner.
- Real benchmark datasets with deterministic, unit-tested graders:
  HumanEval (all 164), MMLU, Exercism, RULER, BFCL-style, a terminal task,
  and prefill/decode speed probes.
- A **Setup** tab that detects the Mac, recommends models for its memory
  and installs what you confirm.
- A **Thinking level** (Low / Medium / High) picked per run and applied the
  same way on every engine and harness.
- Agents that cannot reach answers: a macOS sandbox, verified at startup.
- One sampler for every harness (temperature, top_p 0.95, top_k 20).
- Generation speed as the headline metric, per-cell History and Explain,
  and a Benchmarks tab across all saved runs.
- **Energy per token**: whole-chip power for every cell via `powermetrics`
  (joules per token, tok/s per watt, watt-hours, electricity cost).
- A published baseline: four clean runs, Low and Medium thinking,
  single-user and 5 parallel users — [RESULTS.md](RESULTS.md).

### Release hardening (since the 2026-11-18 cut)

- **Same sampler everywhere.** Raw requests sent `top_p 0.95` and no top_k; the agents sent neither, so each engine used its own defaults (engines that read the model's `generation_config.json` apply top_k 20, the others none). Every harness now sends the run's top_p (0.95) and top_k (20): pi via `samplingParams`, opencode via model options, Aider via `extra_body`, hart via new `--top-p` / `--top-k`.
- **Medium is the same on every engine.** Qwen3.8's chat template defaults to `reasoning_effort: "xhigh"`, so engines with no effort setting of their own (MLX-VLM above all; MLX-Serve and llama.cpp within their budgets) ran Medium at xhigh while OMLX and MTPLX ran medium — MLX-VLM failed every Medium HumanEval cell thinking. Every request at Medium now carries `chat_template_kwargs.reasoning_effort: "medium"`, from raw and from every agent (pi via `chat-template` kwargs, opencode and Aider via request options, hart via its new `--chat-template-kwargs`); the activity log shows "effort switch sent on N/M" for proxied agents. High no longer writes `reasoning_effort: high` into OMLX's settings (Qwen3.8's template rejects it); it uses the template default.
- **hart's own answer file is found.** The lookup for the file hart names after its plan step (`step1-output.md`) read only bare JSON lines, but hart prints `HART_RESULT {…}` — so it never matched and the cell was graded from hart's log (OMLX/hart MMLU 0/40 in the medium parallel run).
- **Speed shown is generation speed.** The headline tok/s was tokens ÷ the whole cell time, which includes reading the prompt, tool runs and waits — near zero for the prefill probe's one-word answer, and low for MMLU and agents. The results table and charts now lead with generation speed (the engine's own decode rate where it reports one) and show the old figure as "Effective tok/s".
- **Token counts no longer short.** opencode stopped at the time limit reports only the steps it finished (4,757 tokens where the engine counted 38,756). Single-user cells now take the engine's count when it is larger.
- **MMLU reads worked answers.** A reply that explains each question and ends it with "Answer: **C**" (instead of the asked-for `1. C` list) scored 0/40; the grader now takes each numbered paragraph's last explicit "Answer: X" when the strict list is missing. The strict format still wins where present.
- **No false stall on MLX-Serve.** The stall watchdog stopped an agent after 10 minutes of silence when the engine's generated-token counter had not moved — but mlx-serve adds a request's tokens only when the request finishes, so a long silent opencode thinking step looked like a hang (MLX-Serve/opencode HumanEval stopped at 660 s, 0). While mlx-serve reports a request in flight, silence is no longer read as a stall; the cell's time limit still bounds it.
- **Parallel users keep their own task's time limit.** With HumanEval in a parallel batch, every user got HumanEval's 45-minute limit — a Tetris or probe cell ran 45 minutes in parallel but 30 single-user (MLX-VLM/hart Tetris ran 2,701 s). Each user's cell now gets its own task's limit (and LONG-task budget), as single-user cells do.
- **Decode probe cap 16,384.** Raw and raw+ decode-probe requests were capped at 8,192 tokens; at Medium thinking MLX-VLM used most of it before writing the list (raw 88, raw+ 51). The 1,200-line answer is ~4,900 tokens.
- **raw+ continues a reply cut off inside its code.** A reply that ends with `finish_reason: stop` while a code block it opened is still open is treated like a length cut: raw+ asks for the rest (OMLX HumanEval stopped mid-docstring, 117/164). Continuations are now primed with the open block's language (they always said ```` ```html ````, also for HumanEval's Python). The row records `early_stop_continuations`.
- **No thinking budget at Medium or High.** MLX-Serve and llama.cpp ran Medium with a 4,096-token thinking budget (High 16,384) while the other engines had none; at the budget llama.cpp closed the thought and the model ended the reply with no answer (llama.cpp/Aider HumanEval: 0). Medium and High now think without a budget on every engine — the level is the template's effort switch on each request. Low is unchanged (thinking off).
- **Aider's token-limit stop is named right.** When the model's thinking used up the output cap with input far below the window, the log said Aider "hit the context window"; it now says the output cap was spent, and the cell shows that reason.
- **Answer-key detection needs evidence.** A tool result now counts as a leak only when it holds the dataset itself (HumanEval's official test lines or solution lines with the field name, the dataset's column list, or three MMLU rows with answers); the model's own messages are never scanned. The first version flagged MTPLX/pi for drafting a checker script that named the `canonical_solution` field.
- **Agents can no longer reach answers through leftovers.** In the low single-user run MTPLX/opencode printed HumanEval's canonical solutions from a dataset an earlier cell had downloaded into OMLX's opencode cache (a hash-named file the name rules could not see), and the cell was scored; at medium an MLX-Serve/opencode MMLU agent searched old benchtest copies, a zip of the repo and other harnesses' session databases. Now: every opencode session store and download cache is wiped at run start and before and after each opencode cell; an agent can read only its own harness folder under `harness-configs/`; other copies of benchtest anywhere on the Mac (`benchtest 2.zip`, `benchtest-stage-v1`, `benchtest-main`) and archive or dataset files (`.zip`, `.tar*`, `.tgz`, `.7z`, `.rar`, `.parquet`, `.arrow`) are hidden; and a cell whose tool output shows answer-key content is left out of scores even when the sandbox was on. The startup self-test proves each of these.
- **No-answer raw cells keep their thinking.** A raw cell that spent its whole budget reasoning now saves the reasoning text like every other raw cell, so the reason it never answered can be read.
- **Agents get room to think at Medium.** opencode silently capped every step at 32,000 output tokens whatever the model's declared limit, and pi was set to 32,768; at Medium thinking a HumanEval step could spend all of it thinking and answer nothing (OMLX/opencode, MTPLX/pi). opencode now gets the raw rows' cap (65,536, via `OPENCODE_EXPERIMENTAL_OUTPUT_TOKEN_MAX`) and pi 49,152 (half the window at most, so its input budget still fits).
- **No config keys for dashboard choices.** Settings picked in the Run tab are no longer read from `config.json`: `reasoning`, `pi_thinking`, `cell_timeout_s`, `pressure_watchdog` and `electricity_rate_per_kwh` were removed (Thinking level, Max task run time, Memory guard and the rate field set them per run). Old keys left in an existing `config.json` are ignored.
- **Same settings everywhere.** Standard tasks run with thinking off on every engine (OMLX and MTPLX thought 50–137K characters at "low" while the other three thought none); the run's temperature now reaches pi, opencode, Aider and hart (they sent 1.0, 1.0, 0 and 0.4); raw requests, Aider and hart cells carry a fresh seed and pi one per run (MLX-VLM returned byte-identical replies run after run). See METHODOLOGY.md.
- **Probes work with agents.** Agents write probe answers to `answer.txt` themselves; a decode list written by a script scores 0 (hart had saved "OK" as a file name, pi/opencode wrote 1..1200 with `seq`).
- **Raw answers left in the reasoning are recovered** when the reply stops inside an unfinished code block and the reasoning holds the complete code (OMLX raw HumanEval scored 2/164); flagged on the cell, reasoning text saved for every raw cell, finish reason recorded.
- **No cross-cell prompt caching.** Every cell's prompt starts with its own nonce line: engines with prefix caching served raw+'s prompt from raw's cache (prefill "120K–380K tok/s", ~0 s, no energy sample).
- **Parallel throughput from the engine's own count.** A phase's combined tok/s is now the engine's completion tokens over the phase's real length; it used the agents' own (under-reported) token counts over the slowest *finished* user (OMLX + pi read 7.9 tok/s for a phase the engine ran at 30).
- **benchtest's operator skill is hidden from agents** wherever it is installed (`~/.agents/skills/benchtest-operator/`): opencode loads skills from there and read it during a HumanEval cell. It describes the tool and grader, not answers.
- **Parallel log lines say which user they belong to** (`[MTPLX/opencode·u3]`): with five users per engine, a phase's lines were indistinguishable.
- **MTPLX is no longer pinned to low thinking.** Every engine now runs at the run's thinking level. The pin was a workaround for older MTPLX builds that stalled during long silent thinking; the current build passed prefill, decode and MMLU at medium. A `reasoning_override` left in an old config.json is ignored.
- **Thinking level per run, chosen in the dashboard.** The Run tab's Thinking level (Low = thinking off on every engine, Medium — the default — or High; `settings.reasoning` in the API) applies to every engine for the whole run. The config.json settings `reasoning`, `reasoning_override` and `thinking_at_low` are gone: one level, picked per run, nothing to configure. METHODOLOGY.md maps each level onto each engine.
- **Probe answers written with escape sequences as text are read correctly.** hart on MLX-VLM saved the prefill answer as `OK\n` with a literal backslash-n, and the grader scored it 0; literal `\n`, `\r` and `\t` now read as the whitespace they stand for (both probes).
- **Setup tab and SETUP.md.** A guided first setup: it detects the Mac (chip, CPU and GPU cores, memory, memory bandwidth, macOS, free disk), recommends models for its memory from `catalog/models.json` (16–24 GB, 32–36 GB, 48–96 GB, 128 GB and up), shows which engines, harnesses and tools are installed, and downloads models or installs tools in the background after a confirm, with live progress. Every item also shows the exact command and links for running it yourself. The chosen models become a model set, and a short first run can start from the same page. A benchmark can't start while a download or install is running.
- **Cell history and Explain.** Each cell's detail has a History view: every saved run of that engine/harness/task, split into same-settings runs (median, range, and whether this run is inside it) and runs with other settings (what differed, and the change in score and tok/s). Explain, offered once a run has finished, starts a local model (OMLX by default) and has it compare the run with its history. Run files now carry a methodology version (`env.methodology`) so history compares like with like.
- **Thinking off reaches the agents too.** Only raw requests carried `enable_thinking: false`; agents build their own requests, so on MTPLX (whose "low" effort still thinks) pi thought ~8K characters a step and up to 78K (one HumanEval cell then answered nothing), and MLX-Serve agents up to 1,024 tokens. pi, opencode, Aider and hart now send the same switch through their own settings.
- **hart answers saved under its own file names are graded.** When hart wrote MMLU answers to `step1-output.md` (not `mmlu_answers.txt` or any `.txt`), the grader read its log and scored 0/40; benchtest now falls back to the files hart reports writing.
- **A cell stopped at its time limit is logged as that**, not as "truncated at max_tokens, raise the cap" (single-user runs; parallel runs already said it right).
- **Agents can read their own `humaneval_*` files.** The rule that hides files named like a benchmark also hid the agent's own `humaneval_solutions.py` in its cell (Aider could not load the file it was editing; pi could not test its solutions — 5 cells in the 2026-11-26 parallel run). The cell is now allowed back for the same operation, and the startup self-test proves the agent can read such a file in its own cell.
- **Exercism solutions stay out of agent cells.** Whole-folder fixtures were copied into the cell with their `.meta/` (reference solution), `.solutions/`, `.approaches/` and `.articles/` folders; those are now left out of the copy.
- **Answer files are hidden by name, anywhere on the Mac.** Agents found a `human_eval` package in the user's own Python and a second benchtest checkout outside the benchtest folder (`find ~ -iname "*humaneval*"`); the sandbox now refuses to read any file whose path names HumanEval, MMLU, evalplus, `fixtures/benchmarks/` or `qa.py`, except in the agent's own cell, and the startup self-test proves it with a decoy answer file outside benchtest.
- **Blocked attempts vs. contamination.** With the sandbox proven, an agent's attempt to reach answers is recorded as a blocked attempt and its score kept; installed benchmark packages (human_eval, evalplus) are now unreadable too.
- **Parallel runs:** the per-user context is raised to what the tasks need (HumanEval 128K); energy per token counts every token the engine generated, failed users included; OMLX phase speeds survive its counter flush; each parallel run is its own batch in the Results report.
- **Agents are fully isolated — no web, no answer keys.** In the 2026-11-24/25 runs, agents read benchtest's own answer files (`fixtures/benchmarks/`), the grader (`qa.py`) and `server.py`, called the dashboard API, and downloaded HumanEval/MMLU from the internet. The agent sandbox now also blocks reads of benchtest's answer keys, grader, code, results, logs and other agents' cells, of the Hugging Face datasets cache and of installed benchmark packages, and allows network connections only to engines on localhost (not the internet, not the dashboard port). opencode's web tools are switched off. The startup self-test proves all of it on the machine and agent cells are refused if it can't. A live integrity watch flags any cell whose tool calls reach those places (`contaminated`, shown struck through with ⚑ and left out of every score). The activity log now records the harness next to the engine.
- **Energy shown on every row of a parallel phase**: each user's row carries an equal share of the phase's measured energy (marked *), so rows add up to the phase total; the Results report counts a phase once (it previously summed it once per user).
- **HumanEval gets the long-task time limit** (Long-task run time, 45 min by default) instead of the everyday cap: all 164 problems through an agent harness don't fit in 15 minutes. Its reasoning level and HART budget stay those of a standard task.
- **llama.cpp runs Qwen3.8-Flash-Next with MTP.** `make llama-unsloth` installs Unsloth's prebuilt llama.cpp (checksum-verified) into `engines/llama-unsloth/`; the llama.cpp row uses it via `llama_bin`, passes the separate MTP head (`mtp_draft`) with `--model-draft`, and only for the model from the head's own repo. GGUF discovery now accepts split sets whose first shard is a tiny header file and keeps Unsloth's `UD-` prefix in quant names.
- **Quick run removed.** The one-click quick profile (button, `/api/presets`, `make quick`, the `quick` bundle flag) duplicated the task and harness pickers and confused the run settings; tick the tasks you want instead.
- **Results report.** A Results link beside Winning combo opens, once a run has finished, three tables for the whole run: score by task and engine, an engine summary (score, errors, hours, decode and prefill tok/s, energy, cost) and score by task and harness. Multi-task runs now carry a batch id so their per-task run files are reported together (`/api/run_report`).
- **Energy cost.** Settings has an Electricity ($/kWh) field; the report turns measured energy into a cost at that rate.
- **Probes graded on what they ask for.** The prefill probe scores 100 when the reply is the word OK (a correct 2-byte answer scored 43 as "not substantial"); its output cap is 1K so reasoning models can answer (at 16 tokens they never did and the cell errored). The decode probe scores the share of 1..1200 written in order.
- **The code review is graded by what it finds.** It scored 100 for any
  delivered, untruncated review. It now scores the share of the 7 planted
  defects reported (each finding must name the function and describe the
  defect; the "done well" list does not count). On the 2026-11-23 run the
  30 cells, all 100 before, scored 71–100.
- **Bandwidth estimate fixed.** It divided tok/s × GB by 1024, so every
  figure was about 1000× too low. It is now withheld for MoE and
  multi-token decoding, where it cannot be real bandwidth.
- **llama.cpp moved from port 7007 to 7005**, so the five engines sit on
  7001–7005 with no gap. An existing `config.json` that still pins 7007 is
  migrated on load (port and `--port` together), and a llama.cpp server an
  older backend left on 7007 is stopped before the next engine starts.
- **Agents can no longer write into the benchtest repo, and nothing leaves
  the benchtest folder.** Agent cells work in
  `work/<harness>/<engine>-<id>/`, each initialised as its own git repo.
  Before, opencode and Aider treated the enclosing benchtest repo as their
  project: a relative write landed in the repo root, the cell was graded
  without it (llama.cpp/opencode Tetris scored 43 with the game sitting in
  the repo root), and Aider kept 40+ MB of chat history there. Temporary
  files (graders, agents, engines via `TMPDIR`) go to `work/.tmp`; hart's
  state moved from `~/.hart` to `harness-configs/hart` (`HART_HOME`) and
  Aider's from `~/.aider` to `harness-configs/aider-home`. `make
  clean-work` deletes `work/`.
- **Stuck agents are stopped.** An agent that makes the same tool call 12
  times in a row is stopped like a timeout instead of running to the cell
  limit; the cell says "agent stuck in a loop" and any file it already
  wrote is still graded. Calls are compared on their full arguments, read
  from the harness's own events and counted once per call (pi reports each
  call twice); digits are ignored only in shell commands (`probe17` =
  `probe18`), so an agent editing one file with a new change each time is
  never mistaken for a loop. (MLX-VLM in opencode repeated
  `node -e "console.log('probeN')"` 40+ times, heading for the cell cap.)
- **Agents are sandboxed on macOS.** Agent programs run under
  `sandbox-exec`: file writes are allowed only in the cell folder,
  `harness-configs/` and `work/.tmp`. A looping agent had run
  `cd /tmp && rm -rf sv` and written 132 scripts to `/tmp/sv`. The backend
  self-tests the profile at startup (inside write, a shell here-document,
  and a refused `/tmp` write) and falls back, with a warning, if it cannot
  prove it. The one exception outside the folder is shell here-document
  temp files (`/var/tmp/sh-thd-*`, `/tmp/zsh*`), which macOS's bash writes
  there regardless of `TMPDIR` and deletes at once.
  `sandbox_agents: false` turns it off.
- **Dashboard settings are shared by every browser.** Run settings (time
  limits, mode, context, sweep, ticked tasks and harnesses) were saved only
  in the browser that set them; a run started from another browser used
  its defaults — a 120-minute cell limit instead of the user's 15. They are
  now saved on the backend (`ui_settings` in `config.json`).
- **Separate time limit for LONG tasks** (default 45 min), so a short
  everyday limit does not time out every long build.
- **Grader proof suite** (`tests/test_graders.py`, in `make check`;
  `make proof` for all 164 HumanEval problems). For every graded task the
  reference scores full marks, known-bad answers score zero, every format
  the harnesses produce is read correctly, and real captured outputs keep
  their hand-checked scores (`tests/grader_proof/`). **METHODOLOGY.md**
  documents every metric and grader.
- **Concurrency curve** on the Benchmarks tab (speed per user, total
  throughput, TTFT, pass rate, failures and tok/s per watt against user
  count) and **Sweep users** next to Run, which runs 1 → N users in one go.
- **Quick run** (about 15 minutes, one engine, raw harness, six short
  tasks): a button next to Run, and `make quick`.
- **Shareable result bundles** (**Share** on each run in Previous results)
  and a **public leaderboard** built from `community-results/` and published
  to GitHub Pages. Bundles hold no model output, paths or user names, and
  carry a sha256 checked at build time.
- **Energy per token**: with `make energy-setup`, runs record the chip's
  power through `powermetrics` (joules per token, tok/s per watt).
- **HumanEval's maximum was 158, not 164.** The dataset reuses six
  function names (problems 45/71, 53/85, 56/61, 84/161, 88/116, 133/142);
  in the shared module the later definition replaced the earlier, so six
  problems failed even with perfect answers — the official reference
  solutions scored 158. Each problem is now tested against its own
  definition; the reference scores 164 (`make proof` checks it).
- **HumanEval grading survives a cut-off reply.** A reply truncated
  mid-block (context window or token cap) scored 0/164 because one
  SyntaxError failed the whole file; incomplete or malformed functions are
  now dropped and the rest graded (OMLX raw at 64K: 0 → 81/164).
- **Context-window truncation is flagged.** Raw replies that fill the window
  and agents that hit it (Aider's "token limit") are marked truncated, and
  the popup says so. Tasks declare the context they need (`min_ctx`); the
  dashboard warns when the selected size is too small.
- **RULER's reply cap is 8K** (was 4K): reasoning models spent all of it
  thinking and never answered.
- **MMLU reads markdown-wrapped answers** (`**1.** C`, `Q1: C`, `1. (C)`,
  tables) and no longer reads prose such as "1. A generator…" as answer A.
- **The Parallel users count is honoured.** The dashboard sent it as
  `settings.users`, which the server never read: every run used one user
  per ticked task. A single task with a user count or a sweep is now valid.
- **hart failures show hart's own error** instead of a fragment of its JSON
  summary.
- **Run mode and context are chosen in the dashboard.** A Single user /
  Parallel users choice sits next to Run, with a Context per user selector
  (16K–256K) that every engine's start command now uses (it was fixed at
  64K for parallel runs). The Parallel users panel follows the same
  selection. The run record stores the context used.
- **Failure popups explain themselves.** A failed cell's popup (and its
  hover tooltip, which an empty inner title used to blank out) now says in
  plain words why it failed, shows the full error message, and suggests
  what to try. Cells that finished but failed grading say so too.
- **Agent crashes report their real error.** pi/opencode errors were
  replaced by the empty chat reply ("no output"); the stream's own error
  event, or the CLI's last stderr lines, is now the cell's error.
- **MMLU agent cells graded correctly.** Aider's rendered list (`33 C`)
  is now read, and an agent that saves its answers under its own file name
  (hart: `answers.txt`) is still graded on that file rather than its log.
  Artifact discovery also compared file times with a monotonic clock, so
  "files written during this cell" matched everything; fixed.
- **RULER haystack is really ~52K tokens.** It assumed 4 characters per
  token, but engines counted 64,759 prompt tokens, overflowing the 64K
  window the task is sized for. Calibrated to 3.2 (about 51.8K tokens);
  RULER scores from earlier runs used the larger haystack.
- **Expanded comparison chart has a legend** and its own TPS/TGS/PP tabs.
- **Exercism raw/raw+ grading fixed.** Answers given as code blocks were
  written to `exercism/<module>` instead of `exercism/<exercise>/<module>`,
  and the last block was reused for every module, so correct answers scored
  0/4. Blocks are now matched to exercises by the function each stub
  defines (prompt order as fallback). Agent harnesses were unaffected.
- **One model folder for every engine.** MTPLX now reads its models from
  the Hugging Face cache like OMLX, MLX-VLM, MLX-Serve and llama.cpp
  (`{mtplx_model}` passes the repo's snapshot path; un-migrated models fall
  back to `~/.mtplx/models`). `scripts/migrate_mtplx_to_hf_cache.py` moves an
  existing MTPLX store (dry run by default, same-disk renames, duplicates set
  aside, symlinks left behind). `HF_HUB_CACHE` / `HF_HOME` are honored.
- **`make models`** (`scripts/model_inventory.py`): every model on disk across
  the HF cache, MTPLX store, OMLX dir and llama.cpp cache, tagged ACTIVE /
  IN-SET / BENCHED / DUPLICATE / HELPER / UNUSED with sizes.
- **Capacity planner rebuilt on one formula** shared by both panels
  (previously the explanation and the number used different ceilings, and
  the two panels disagreed):
  - the ceiling is the wired-limit estimate again; a peak that once survived
    through compression no longer raises it
  - past runs are shown as evidence ("ran N cleanly at this context") and no
    longer override the formula — the old floor let a run where one of nine
    sessions finished pin the budget at nine, at any context
  - measured GB/user is split by harness class and scaled to the requested
    context (it was applied unchanged from 16K to 256K)
  - llama.cpp's start-time KV reservation is no longer counted twice, and
    raw sessions there pay the full window
  - draft-model weights count; per-engine `overhead_gb` is configurable
  - residency readings from a different resident model are discarded
- **Benchmarks tab** (replaces "Benchmark Summary"): engines on one model,
  engine × task heat map, models on one engine, harness comparison — medians
  over all saved runs, serial and parallel never mixed, "All tasks" limited
  to the tasks every engine ran. New `/api/summary` endpoint; CSV export of
  every cell.
- **UI fixes**: chart metric tabs no longer clear the page tab highlight;
  undefined `--line` color (missing borders); warning text rendered inside a
  table; model cards no longer flip to the raw id on every poll; the aider
  harness counted as raw in the parallel hint; parallel-users field and
  custom prompt persistence; empty-state colspan; null model/framework rows;
  stale "32k" in the raw+ explanation; Escape closes dialogs; per-engine
  dropdowns list only the formats that engine loads; refreshed palette and
  type, sentence-case headings, focus rings, responsive layout.
- **Security**: mutating API calls from another site are refused (non-JSON
  bodies or a foreign `Origin`), closing CSRF / DNS-rebinding against a
  backend that starts engines and agent CLIs.
- **Fixes**: drain-timeout log line printed a raw `{...}` template; shell
  graders now restore the exec bit (zip downloads / Windows checkouts);
  outputs dir created on demand; MTPLX "will download" detection; default
  start commands use `{ctx}` / `{max_tokens}` everywhere; default model sets
  include llama.cpp and the current Flash-Next build.
- `__version__` in `server.py`, reported by `/api/health` and recorded in
  every run's `env`.

### Added

- **Real industry benchmark datasets** with deterministic graders, each
  validated against its official reference:
  - **HumanEval · official 164** (OpenAI, MIT) — graded by the canonical
    `check(candidate)` protocol; the canonical solutions must score 100
    through the exact grading path (unit-tested)
  - **MMLU · official test set** (CAIS/Hendrycks, 14,042 questions / 57
    subjects) — 40 seed-pinned stratified questions per cell, exact
    answer-letter match; the answer key must score 100 through the parser
  - **Exercism editing** — real exercises with their official unittest
    suites (the source of aider's polyglot benchmark); reference
    implementations validated through the grader
  - **RULER · NIAH 52K + 4K answer** — deterministic seed-pinned haystack
  - **BFCL-style function calling** and **Terminal · fix the pipeline**
    (format-faithful samples until the full harnesses land)
  - **Probe · prefill 8K→16** and **Probe · decode →1200 lines** —
    length-controlled load probes isolating PP and TGS
  - per-cell `bench` drilldown in the dashboard (per-problem pass/fail,
    expected vs got)
- **Parallel users, decoupled from the task list**: an explicit `users`
  parameter (dashboard field or API) cycles sessions over the ticked tasks
  — the 1→64 concurrency sweep is reachable; duplicate task ids are
  rejected instead of silently discarding cells
- **Repeats + percentiles**: Repeats (1–5) in the dashboard; run JSONs
  carry per-group p50/p90/p99 latency and tok/s (`stats`), surfaced in the
  cell detail view
- **Capacity planner** using measured RAM residency per engine+model (OMLX
  Flash-Next ~72 GB with SSD offload) and measured per-user memory growth
  on top of the KV theory (see "Release hardening" for the final formula).
  Per-engine memory telemetry (`memory`) in every run JSON
- **Memory guard** (default OFF, dashboard toggle per run, recorded as
  `memory_guard`): graceful multi-user stop when hard-free RAM stays
  under ~2% for ~96 s with cells actively executing; inter-engine memory
  drain; `watchdog_stop` provenance in run JSONs. `pressure_watchdog:
  false` in config.json is the hard kill switch
- **Reproducibility metadata** in every run JSON: python, platform, chip,
  RAM, code commit, seeds, engine start commands; task params (e.g.
  RULER's 4K cap)
- **Aggregate throughput** per parallel phase (Σ tokens / concurrent
  wall) alongside the per-cell mean
- **llama.cpp framework** with native MTP speculative decoding (see the
  v1.1 notes below — carried into v2)
- Runs are **always saved** (previously only when a cell completed), and
  the run-end summary names exactly which engines ran

### Changed

- **vLLM removed**: it cannot load the Qwen MTP builds the benchmark
  suite runs, and llama.cpp covers the GGUF path. v1.0.0 remains
  available for vLLM users
- Proxy-derived TTFT/PP computed over streamed calls only
- `est_gbps` uses the measured model size (was 3.6× understated)
- `/api/runs_history` serves the newest 25 runs by default (`?all=1`)
- HTTP API responses send `Cache-Control: no-store` (a heuristically
  cached `/api/state` froze the dashboard at a stale pre-run snapshot)
- RULER downsized to a 52K haystack + 4K per-task answer cap so
  prompt+output fits engines that validate the window (MTPLX 400'd the
  60K haystack)

### Fixed

- Benchmark graders never ran in single-user mode (serial rows omitted
  `task_id`); the workdir fixture graders read a stripped `_workdir` and
  graded pristine stubs; the Exercism grader restored the wrong files and
  ran from the wrong directory — all three criticals fixed and pinned by
  a 22-test regression suite (`tests/03_test_review_regressions.py`)
- A severed stream (engine crash, watchdog kill) recorded as a complete
  answer — now flagged `severed`/`stream_completed` and truncated
- Duplicate `RAWPLUS_MAX_ROUNDS` definition (last-wins silently);
  the no-duplicate-defs meta-test now also walks assignments
- Accept backlog pinned to 128 (was 5 on Python < 3.15)
- Idle-baseline poisoning at engine seams (a stacked reading could show
  "0 parallel users" mid-run while phases completed fine) — phase-start
  readings can only lower the baseline now
- MMLU answer parsing accepted A/B/D but not C (typo in the regex)

## v1.1.0 (unreleased — folded into v2.0.0)

Capacity planner (first version), parallel mode (users = ticked tasks,
64K profile), llama.cpp framework, draft-model compatibility gate,
run-deletion regex, hart jail, run-claim across batches, instance lock,
import purity, cell cap on raw streams. See git history.

## v1.0.0 (2026-10-18)

Initial release. Single-user benchmarking: OMLX, MTPLX, MLX-VLM,
MLX-Serve + vLLM (standard HF repos, off by default) × raw, raw+, pi,
opencode, aider, hart harnesses on the built-in task suite (tetris,
codereview, markdown, agentconsole, custom). Model discovery with
RAM-fit validation, per-cell TPS/TGS/PP metrics with engine-side
cross-checks, reliability QA scoring, frozen results for Qwen3.8-27B and
Flash-Next, the bundled hart harness, and a stdlib-only backend.

### Added

- **Capacity planner** (⚡ panel in the dashboard): for the selected model,
  context length, and user count — weights + KV-cache memory vs usable RAM,
  per-engine overhead, fits/tight/exceeds verdicts for 1-6 users, and the
  max-users verdict at the model-set context and at 64K. KV bytes/token is
  read exactly from cached model configs (GGUF builds use class estimates).
  Capacity-related cell failures (OOM, memory-guard, KV allocation) are
  flagged `capacity_related` in run JSONs, and timeouts under parallel load
  are marked as such.
- **Draft-model compatibility gate** (MLX-VLM): the external 27B-MTP-8bit
  draft head is skipped automatically when a Flash-Next build is selected
  (its quants ship native MTP — the draft head is architecturally
  incompatible); plain 27B builds keep draft-assisted decoding.
- **Parallel mode** ("Run parallel tasks" toggle in the dashboard): the
  selected tasks (2 to all 5) run concurrently as separate user sessions
  against each framework instead of in order, with the
  context/output caps pinned to 64K per user (KV-memory budget: 4×131K of
  Qwen3.8-27B KV alone is 128 GB — does not fit). Slot-aware engines scale
  automatically (`{slots}`/`{ctx_total}` start-command placeholders —
  llama.cpp runs `--parallel 4 -c 262144`); every engine's concurrency knob
  is now explicit in its start command (OMLX `--max-concurrent-requests`,
  MTPLX `--max-active-requests`, MLX-VLM/llama.cpp/vLLM their own), and the
  typed command is visible in the Live Harness Activity; concurrent streams
  are all reachable by Stop; server-side PP/TGS recorded as a per-phase
  aggregate (shown with a ≈ marker in the results table).
- **llama.cpp framework** (`llamacpp`, port 7005): `llama serve` with native
  MTP speculative decoding (`--spec-type draft-mtp --spec-draft-n-max 2`),
  the only runtime that loads the GGUF MTP builds. GGUF repos are discovered
  per-quant from the HF cache and served straight from disk when cached
  (`-m <local file>`); otherwise fetched with `-hf repo:quant` on start
  (60-min start budget for the first download).
- Framework **settings parity**: llama.cpp pinned to the model set's
  context window (`-c {ctx}`), output cap (`-n {max_tokens}`), explicit
  host, and the task-driven reasoning level (`--reasoning-budget`: 0 at
  low, mirroring MLX-VLM; 4096/16384 at medium/high, mirroring MLX-Serve).
  llama.cpp exposes Prometheus `/metrics` including MTP
  draft-acceptance counters — cells record server-side PP/TGS plus a
  `server_accept_rate` for speculative decoding.
- `default_off` framework flag — vLLM's model dropdown now starts on
  *— off —* so it never joins a run by accident.
- `{hf_spec}` start-command placeholder (local GGUF when cached, `-hf`
  fetch otherwise) and `default_off` / `gguf` model-source documentation.
- HTTP **route tests** on an in-process ephemeral server (delete route,
  input validation, 409-on-claim) and hart jail tests (relative workdir,
  symlink escape).
- CI workflow (tests on Linux + macOS, pinned ruff lint job), `ruff.toml`,
  `make lint`, `make prune` (`scripts/prune_outputs.py`), CONTRIBUTING.md,
  this changelog, and issue/PR templates.

### Fixed

- **Run deletion never worked**: the DELETE route's regex didn't match the
  `<ts>-<6-hex>.json` names the writer produces. Now matches, and keeps
  artifacts another surviving run still references.
- **hart rejected every file write** when started with a relative
  `--workdir` (its own documented quick start): the jail now compares
  realpaths. Symlinked escapes are refused; `list_files` can list the
  workdir root.
- **Unknown single `task_id`** was accepted and ran a real cell with an
  empty prompt; both run-start paths now validate against known tasks, and
  the custom task requires a non-empty `prompt`.
- **Multi-task runs released the global run claim between tasks** — a
  second POST in that window could interleave two workers. The batch now
  holds the claim for its whole duration.
- **Max cell run time was ignored by raw/raw+** — the cap is now a
  wall-clock deadline in the stream loop (the CLI harnesses already
  honored it).
- **A second backend instance hijacked the machine** (killing framework
  servers, rewriting global settings). Starts are now guarded by a
  pidfile lock; `--force` overrides, stale locks are replaced.
- **`import server` mutated config.json** — module import is now
  side-effect-free; seeding/model-set application happens in `_startup()`
  from `main()`.
- `make check` masked test failures behind a `tail` pipe (exit status was
  tail's). Now fails correctly — CI-safe.
- Stale references removed: dead `bugfix` task branch, retired LONG-task
  names in comments/docs, hart's missing-DESIGN.md pointer, the README
  roadmap claiming llama.cpp was future work, and a hardcoded
  Homebrew-Python path in hart's framework presets.
- `config.example.json` regenerated from the shipped defaults (adds
  llama.cpp, `cell_timeout_s`, `default_off`; drops `hart_path`; binds
  `127.0.0.1` instead of all interfaces).
- Lint: all `F`/`B` findings resolved (raise-from, unused imports/vars,
  unused loop variables); `fixtures/` excluded (planted defects are the
  codereview task's input).
