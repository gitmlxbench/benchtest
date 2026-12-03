# How benchtest measures and grades

This page explains what each number on the dashboard means, how every graded
task is scored, and how you can check that the graders are right. The proof
lives in `tests/test_graders.py`; `make check` runs it on every change and
`make proof` runs it against all 164 HumanEval problems.

## What a run is

A run sends the same tasks, through the same harnesses, to every selected
engine, one engine at a time. Only one engine is in memory at once, so no
engine's numbers are affected by another's. Each (engine, harness, task)
result is a **cell**.

- **Single user**: the ticked tasks run one after another.
- **Parallel users**: the ticked tasks run at the same time, one user each
  (or the *Parallel users* count, cycling the task list). This is how real
  multi-agent use loads an engine.
- **Context per user**: every engine is started with this window per user,
  and the reply cap is kept inside it (at most 64K). It is stored with the
  run.

Harnesses are the programs that talk to the engine: **raw** (one streaming
request), **raw+** (raw, continued when the reply hits its cap — or says it stopped while a code block it opened is still open, which is a cut-off reply too), and the real
agent programs **pi**, **opencode**, **Aider** and **hart**. Agents work in a
fresh folder per cell and are graded on the files they write.

### Same settings for every engine and harness

- **Thinking.** Standard tasks run with the model's thinking **off** on
  every engine; LONG tasks turn it on. `reasoning_effort=low` alone only
  asks the model to think briefly — on Qwen3.8-Flash-Next it still thought
  50–137K characters on HumanEval on two engines while three thought none,
  which made speed and accuracy incomparable. Off is the one state every
  engine can reach. Every request carries
  `chat_template_kwargs: {enable_thinking: false}`: raw requests directly,
  and each agent through its own settings — pi (`qwen-chat-template`
  thinking format at level `off`), opencode (model `options`), Aider
  (`extra_body`) and hart (`--no-thinking`). Without it, agents on MTPLX
  (whose "low" effort still thinks) thought up to 78K characters a step.
- **Temperature.** The run's temperature (default 0.7) goes to every
  harness: raw requests, pi (`samplingParams`), opencode (agent
  temperature), Aider (model settings) and hart (`--temperature`). Left
  alone the agents used their own (pi and opencode 1.0, Aider 0, hart 0.4).
- **top_p and top_k.** The run's top_p (default 0.95) and top_k (default
  20, the model card's setting) go to every harness the same way (hart:
  `--top-p`, `--top-k`). Agents used to send neither, and raw sent no
  top_k: engines that read the model's `generation_config.json` sampled
  with top_k 20, the others from the whole vocabulary.
- **Seed.** Every raw request, Aider cell and hart cell carries a fresh
  random seed, and pi a fresh one per run (its config is shared by every pi
  cell), so an engine with a fixed sampler seed (MLX-VLM) does not return the
  same reply every run. opencode has no seed setting; on MLX-VLM its cells
  can repeat across runs.
- **Offline and blind to the answers.** Agents run in a sandbox that
  allows only the engine on localhost, their own cell folder and their own
  harness's config folder: no internet, no dashboard API, no benchmark
  answer files, grader, results or installed benchmark packages, no other
  copy of benchtest on the Mac (an old checkout, a zip of the repo), no
  archive or dataset files, and no other harness's state. opencode's
  session store and download cache are wiped at run start and around
  every opencode cell, so no cell finds an earlier session or download.
  Startup proves it on the machine. A tool call that tries anyway is
  recorded on the cell ("blocked attempt", score kept); a cell whose tool
  output shows answer-key content, or that ran with no working sandbox, is
  left out of scores.

## Speed metrics

| Metric | Meaning | Source |
|---|---|---|
| Gen tok/s (TGS) | Generation speed while the model is producing tokens — the headline speed | the engine's own counters where it reports them, else measured from the stream |
| Effective tok/s (TPS) | Output tokens per second over the whole cell, including prompt reading, tool and agent time — low for short answers by design | tokens ÷ wall time |
| PP | Prompt processing speed (prefill), tokens per second | engine counters |
| TTFT | Time to first token | measured from the stream |
| Aggregate tok/s | All users' tokens together per second, for parallel phases | engine counters over the phase |
| Joules per token, tok/s per watt | Energy use while the engine generated (see below) | macOS `powermetrics`, when enabled |

Where an engine reports exact token counts the dashboard uses them; a number
marked *estimated* was counted from text and is approximate. In a
single-user cell, when the engine counted more tokens than the harness
reported (an agent stopped at the time limit reports only the steps it
finished), the engine's count is used.

The TGS tooltip also shows an **effective bandwidth estimate**: TGS × the
model's weight size on disk, which is the memory bandwidth a dense model
needs to decode at that speed. It is left out for mixture-of-experts models
and multi-token (MTP or speculative) decoding, where each token reads only
part of the weights; there the product exceeds any Apple Silicon memory bus
and would mislead.

## Graded tasks

Every graded task uses an official, published dataset or a fixed fixture, and
a deterministic grader: no model judges another model.

| Task | What is graded | Pass rule |
|---|---|---|
| HumanEval · official 164 | Python functions | each problem's official `check()` passes, run in its own process with a 15 s limit |
| MMLU · official test set | 40 questions, stratified over all 57 subjects, fixed seed | answer letter equals the key |
| BFCL-style function calling | one JSON call per query | function name and every expected argument match |
| RULER · NIAH 52K | four numbers hidden in a ~52K-token document | each number found |
| Exercism editing · 4 official suites | two-fer, leap, raindrops, hamming | each exercise's official unittest suite passes, unmodified |
| Terminal · fix the report pipeline | a buggy shell script | the fixture's checker passes |
| Code review · find the planted defects | a review of `fixtures/review-sample.py`, which has 7 planted defects | a defect counts when one finding names its function and describes the problem (SQL injection, mutable default, off-by-one, bare `except`, two unclosed files, an unlocked counter); the "done well" list never earns credit |

### Answer formats the graders accept

Graders accept the formats real harnesses produce. Each one below has a test.

- **HumanEval**: a fenced ```` ```python ```` block, bare code (an agent's
  file), or prose around the block. A reply cut off mid-block (context window
  or token cap) is still graded: the incomplete function is dropped and every
  complete function is tested. One malformed function does not fail the rest.
- **MMLU**: `1. C`, `1) C`, `1: C`, Aider's rendered list `1 C`, `**1.** C`,
  `1. **C**`, `Q1: C`, `1. (C)`, a markdown table, or bare letters in order.
  When an answer appears twice (reasoning, then a final list) the last one
  counts. A numbered line of prose such as `1. A generator of…` is not read as
  an answer. When no such list is there, a worked reply — one numbered
  paragraph per question ending in `Answer: **C**` — is read by taking each
  paragraph's last explicit `Answer: X`.
- **RULER / BFCL**: a JSON object or array, fenced or bare, with prose around
  it; numbers or strings.
- **Exercism**: four ```` ```python ```` blocks are matched to exercises by the
  function each stub declares, in any order. Agents' edited files are graded
  in their folder.
- **Agents' files**: graded from the file the task asks for. If the agent
  saved its answer under another name with the same extension (hart writes
  `answers.txt`), that file is used; so is the file hart reports writing in
  its closing `HART_RESULT` line (it names files after its plan step, e.g.
  `step1-output.md`). The harness's own log is never graded.

### What cannot earn credit

- **Edited tests.** For Exercism and the terminal task, the test files are
  restored from the pristine fixture before grading, so an agent that rewrote
  the tests still fails.
- **Logs and narration.** A cell scores only what its answer or files
  contain.
- **Placeholder answers.** Stub functions that return `None` score 0 on all
  164 HumanEval problems.

## The proof (`tests/test_graders.py`)

For every graded task the suite checks, through the same code path a cell
uses:

1. the reference answer scores full marks;
2. known-bad answers (wrong letters, stubs, wrong calls, the original buggy
   script) score zero;
3. every accepted format above grades correctly;
4. **captured outputs**: real harness outputs saved from benchmark runs in
   `tests/grader_proof/`, each with a hand-checked expected score and the
   reason (`expected.json`). Every grader bug found so far has one here: the
   cut-off HumanEval reply, Aider's period-less list, hart's `answers.txt`,
   Exercism blocks in the wrong folder.

If you find an answer graded wrong, add the output to `tests/grader_proof/`
with the score it should get and open a pull request. That turns the bug into
a permanent test.

## Known limits

- **One reply, one module.** HumanEval answers share one Python module.
  HumanEval reuses six function names (`triangle_area` is problems 45 and
  71, likewise `add`, `correct_bracketing`, `solve`, `sort_array`,
  `sum_squares`); each problem is tested against its own definition, in
  order. A helper defined in one problem's prompt (problem 10's prompt
  carries `is_palindrome`) can still satisfy a later problem of that name.
- **Context needs.** Answering all of HumanEval in one reply needs about 128K
  of context (a ~24K-token prompt and ~70K of code). At 64K the reply is cut
  off around problem 80 and the cell is marked truncated. RULER needs 64K.
  The dashboard warns when the selected context is too small.
- **MMLU is a 40-question sample.** It is fixed by seed, so every engine and
  harness answers the same questions, but one question is 2.5 points.
- **Reasoning models think first.** A task's reply cap includes reasoning.
  RULER's cap is 8K for that reason.
- **Code review recall is keyword-based.** A finding has to name the
  function and use a recognisable term for the defect ("SQL injection",
  "parameterized", "mutable default", "race", "lock"…). Quoting the buggy
  line inside an unrelated finding for the same function can earn credit;
  extra findings that are not real are not penalised yet.
- **Agent time limits.** Agents stop at the cell time limit (30 minutes
  for the published runs; 45 for LONG tasks and HumanEval) and are graded on what they
  wrote by then. There is no turn cap: agents that solve HumanEval
  properly make 170+ tool calls, more than an agent polishing a finished
  Tetris, so any cap would cut real work. Some agents (pi especially) keep
  improving a working game until the limit; their run time reflects that.
- **Probes and agents.** Agents deliver probe answers in `answer.txt`,
  typed out themselves. A decode-probe list written by a script (fewer
  than 1,500 generated tokens) scores 0: the probe measures decoding.
  Raw and raw+ probe requests carry a per-probe output cap — 1,024 tokens
  for the prefill probe, 16,384 for the decode probe (the 1,200-line answer
  is ~4,900 tokens, the rest is room to think at Medium/High); agents keep
  their normal caps.
- **Where engines differ (by design or by necessity).**
  - *Model build.* Each engine runs the model in the format it serves:
    OMLX, MLX-VLM and MLX-Serve the MLX weights, MTPLX its own MTP-tuned
    build, llama.cpp a GGUF quant. Same model, different quantisations.
  - *Context window.* Every engine serves 131,072 tokens except MLX-VLM,
    which has no context limit and serves the model's native window; its
    only related option (`MAX_KV_SIZE`) is a rotating cache that silently
    drops old context, so it is not used. Every harness is told 131,072.
  - *Speculative decoding.* MTP on every engine except MLX-Serve (PLD).
  - *Harness caps.* pi's output cap is 49,152 (65,536 would overflow the
    window once its input passes ~80K); everyone else 65,536. opencode has
    no seed setting.
- **MLX-VLM at Medium thinks much longer** than the other engines on the
  same model. In the v2.0 baseline it failed HumanEval at Medium in both
  runs — 65,536 tokens of thinking without an answer (raw, raw+) or the
  45-minute limit (Aider, hart); with 5 parallel users its Tetris cells were
  also cut off at 30 minutes. The limits are kept: it fails the same way in
  every run, so this is the engine's expected behaviour at this level,
  reported as-is.
- **Model failures seen in more than one run** (the tool graded them
  correctly; they are what the model did):
  - *Ends without writing the file.* An agent says what it will write, then
    ends its reply without the tool call: OMLX/pi HumanEval in runs 1, 2
    and 4; MTPLX/pi HumanEval in run 4; llama.cpp/opencode HumanEval in run 3.
  - *Tool calls printed as text, or a repeated call.* opencode on MMLU:
    MLX-VLM repeated the same call until benchtest stopped it (runs 1 and
    2); llama.cpp wrote its tool calls out as JSON text (run 2) or only five
    answers (run 1).
  - *Long single-file answers cut off.* Tetris or HumanEval replies that
    stop before the end (llama.cpp/Aider Tetris in run 1, llama.cpp/raw
    HumanEval in run 4). raw+ continues such replies; raw does not.
  Full per-cell results are in [RESULTS.md](RESULTS.md) and the run files.
- **Answer left in the reasoning.** If a raw reply stops inside an
  unfinished code block while the model's reasoning holds the complete
  code, the complete block is graded and the cell says so
  ("Answer source"); the reasoning text is saved next to the output.

## Energy

When enabled, benchtest samples the Mac's CPU, GPU and ANE power with
`powermetrics` once a second while each engine runs, and reports joules per
output token and tokens per second per watt. `powermetrics` needs
administrator rights; see the README for the one-time setup. Power is
whole-system package power for the Apple silicon chip, so close other heavy
apps for clean numbers.

### Methodology version

Every run file records `env.methodology`, a number bumped whenever a change
makes results incomparable with earlier runs (a grader, a same-settings rule,
an isolation rule). Cell history only calls runs "same settings" when the
version matches; runs saved before the number existed count as version 0.

| Version | Since | What changed |
|---|---|---|
| 1 | 2026-11-26 | agent sandbox isolation; the run's temperature and a seed for every harness; a per-cell prompt nonce (no cross-cell prompt cache); thinking off for raw requests |
| 2 | 2026-11-28 | thinking off for agents too; hart's own answer files graded; probe answers written with literal `\n` read correctly; the operator skill hidden from agents |
| 3 | 2026-11-30 | agents read only their own harness folder; opencode sessions and caches wiped per cell; other benchtest copies and archives hidden; answer-key content in a tool result excludes the cell; opencode and pi output caps raised (65,536 / 49,152) so Medium thinking fits; every harness sends the run's top_p (0.95) and top_k (20); Medium sends `reasoning_effort: medium` on every request (the template default was xhigh); no thinking budget at Medium/High on any engine; raw+ also continues a reply that stops inside an open code block, primed with that block's language; decode-probe cap 8,192 → 16,384 |

### Thinking levels

The Run tab's **Thinking level** (or `settings.reasoning` in the API) sets
how much every engine may think, for the whole run: Low, Medium (the default)
or High. There is no config setting for it. Engines expose thinking differently, so a level is the closest setting
each one has, not an identical one:

| Engine | Low | Medium | High |
|---|---|---|---|
| OMLX | thinking off (`enable_thinking: false`) | `reasoning_effort: medium` | template default (Qwen3.8: `xhigh`) |
| MTPLX | thinking off | `--reasoning-effort medium` | `--reasoning-effort high` |
| MLX-VLM | thinking off | thinking on | thinking on |
| MLX-Serve | thinking off | thinking on, no budget | thinking on, no budget |
| llama.cpp | thinking off (budget 0) | thinking on, no budget | thinking on, no budget |

On top of the engine setting, every request of the run carries the chat
template's own switch, from raw requests and from every agent (pi, opencode,
Aider and hart each send it): at Low `chat_template_kwargs.enable_thinking:
false`, at Medium `chat_template_kwargs.reasoning_effort: "medium"`, at High
nothing (the template's default is its highest level). This is what makes
Medium the same on every engine: Qwen3.8's template defaults to
`reasoning_effort: "xhigh"` (it asks the model to "think carefully …
consider plausible alternatives"), so without the switch an engine with no
effort setting of its own ran Medium at xhigh — MLX-VLM thought for 65,536
tokens on HumanEval and never answered (2026-11-29). A template without the
switch ignores it. No engine gets a thinking-token budget at Medium or
High: llama.cpp's 4,096-token budget ended the thought and then the whole
reply with no answer (Aider on HumanEval, 2026-11-30), and a budget on two
engines only would not be the same level anyway. The level is part of a cell's "same settings" in
history, so runs at
different levels are listed as variations of each other.

