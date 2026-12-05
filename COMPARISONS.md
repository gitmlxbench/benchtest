# Comparisons

Model-vs-model and engine-vs-engine results from benchtest v2, run on the
same Mac, tasks, harnesses and sampler as the [v2.0 baseline](RESULTS.md). Newest first. Every
number comes from a saved run file; the method behind each metric is in
[METHODOLOGY.md](METHODOLOGY.md). Your Mac will differ — run it.

- [Summary — which model, engine and harness wins](#summary--which-model-engine-and-harness-wins)
- [Qwen4-35B-A3B on OMLX vs llama.cpp — single user (2026-12-05)](#qwen4-35b-a3b-on-omlx-vs-llamacpp--single-user-2026-12-05)
- [Qwen4-35B-A3B vs Qwen3.8-Flash-Next — OMLX, single user (2026-12-04)](#qwen4-35b-a3b-vs-qwen38-flash-next--omlx-single-user-2026-12-04)

---

## Summary — which model, engine and harness wins

One line per model, engine and thinking level, from the sections below
(Apple M5 Max, 128 GB, single user, same tasks, harnesses and sampler).
**raw API** and **raw+** send the prompt straight to the engine; **pi,
opencode, Aider and hart** are coding agents that plan, write files and run
tools.

| Model · engine · thinking | Generation speed | HumanEval: raw API · raw+ | HumanEval: pi · opencode · Aider · hart | MMLU, mean of 6 harnesses | Energy per token |
|---|---|---|---|---|---|
| Qwen3.8-Flash-Next · OMLX · Low | 124 tok/s | 96 · 95 | 0 · 96 · 96 · 98 | 85 | 0.72 J |
| Qwen3.8-Flash-Next · OMLX · Medium | 114 tok/s | 92 · 96 | **98 · 96 · 96 · 96** | **96** | 0.60 J |
| Qwen4-35B-A3B · OMLX · High | **147 tok/s** | 94 · 96 | 95 · 0 · 0 · 0 | 74 | **0.37 J** |
| Qwen4-35B-A3B · llama.cpp · High | 98 tok/s | 95 · 94 | 96 · 0 · 94 · 91 | 87 | 0.47 J |

**Verdict:** pick **Qwen3.8-Flash-Next** for quality — above all through
coding agents and on knowledge. Pick **Qwen4-35B-A3B** for speed and for Macs
with less memory: its weights are 58 GB against 100 GB, so it runs on a 96 GB
Mac where Qwen3.8-Flash-Next needs 128 GB. Energy per task is about the same —
Qwen4-35B-A3B uses less per token but writes more of them.

**Readout**

- **Fastest:** Qwen4-35B-A3B on OMLX — 147 tok/s, with prefill 2.5–3.8×
  faster and a first token in under a second, on the least energy per token.
- **Most accurate for coding:** Qwen3.8-Flash-Next on OMLX at Medium — 92–98
  on HumanEval through every harness, all four agents included.
  Qwen4-35B-A3B matches it through raw API and raw+, and through pi; with
  opencode, Aider and hart it does best on llama.cpp (Aider 94, hart 91) and
  scores 0 on OMLX.
- **Most accurate on knowledge:** Qwen3.8-Flash-Next at Medium (MMLU 96).
- **Faster engine for Qwen4-35B-A3B:** OMLX (+50% generation). **More
  accurate engine through agents:** llama.cpp.
- **Most reliable harnesses:** raw API and raw+ score 92–96 on HumanEval for
  both models on both engines; pi scores 94–98 everywhere except
  Qwen3.8-Flash-Next at Low. opencode is the least reliable with
  Qwen4-35B-A3B — it scores 0 on HumanEval on both engines.
- **Thinking level (Qwen3.8-Flash-Next):** Medium over Low costs 8% speed and
  buys +11 on MMLU and a working pi on HumanEval (0 → 98).

**Where Qwen4-35B-A3B scores 0 through agents (HumanEval)**

| Agent | OMLX | llama.cpp | What happened |
|---|---|---|---|
| pi | 95 | 96 | Works on both engines |
| opencode | 0 | 0 | Both engines: used its full 65,536-token budget reasoning and returned an empty reply |
| Aider | 0 | 94 | OMLX: used all 65,536 tokens reasoning, no code ("has hit a token limit"). llama.cpp: finished with code |
| hart | 0 | 91 | OMLX: 37 rounds and 164,437 tokens without solution code. llama.cpp: finished, cut off at the 45-minute limit with 91 already passing |

In every zero cell the model kept reasoning until it reached the output limit
and never wrote a solution. On llama.cpp that happened only with opencode; on
OMLX also with Aider and hart. Both engines ran the same model, thinking
level, prompts and limits — the Aider cell was re-run on OMLX after a
benchtest fix gave both engines the same 65,536-token limit, with the same
result. Why the same model stops reasoning in time on llama.cpp but not on
OMLX is not yet known. The prompt asks for all 164 HumanEval functions in one
file; Qwen3.8-Flash-Next finishes it through every agent.

**How big is the difference? Qwen4-35B-A3B against Qwen3.8-Flash-Next**

Each model at its strongest measured setting: Qwen3.8-Flash-Next on OMLX at
Medium, Qwen4-35B-A3B at High (its default) on OMLX and on llama.cpp. Same
three tasks (Tetris, HumanEval, MMLU), 18 cells each. Deltas are relative to
Qwen3.8-Flash-Next; within ±5% counts as the same.

| What you use it for | Qwen3.8-Flash-Next · OMLX | Qwen4-35B-A3B · OMLX | Δ | Qwen4-35B-A3B · llama.cpp | Δ |
|---|---|---|---|---|---|
| Coding with raw API and raw+ (HumanEval) | 94.0 | 95.0 | +1% · **same** | 94.5 | +1% · **same** |
| Coding with agents: pi, opencode, Aider, hart (HumanEval) | **96.5** | 23.8 | **−75%** | 70.3 | **−27%** |
| Knowledge with raw API and raw+ (MMLU) | **98.0** | 89.0 | −9% | 86.5 | −12% |
| Knowledge with agents: pi, opencode, Aider, hart (MMLU) | **94.5** | 65.8 | −30% | 87.5 | −7% |
| Build an app in one file (Tetris, all 6 harnesses) | 100 | 100 | 0% · **same** | 100 | 0% · **same** |
| Generation speed (median) | 111 tok/s | **147 tok/s** | **+33%** | 98 tok/s | −12% |
| Prompt processing (prefill, raw API) | 1,493 tok/s | **5,620 tok/s** | **3.8×** | 1,664 tok/s | +11% |
| Time to first token (raw API) | 2.32 s | **0.68 s** | **−71%** | 2.17 s | −6% |
| Energy per generated token | 0.53 J | **0.37 J** | −31% | 0.47 J | −12% |
| Energy for the 18 cells | 70.8 Wh | 71.1 Wh | +0.4% · **same** | 96.8 Wh | +37% |
| Time for the 18 cells | 91 min | 89 min | −2% · **same** | 131 min | +44% |
| Weights on disk | 100 GB | **58 GB** | −42% | 49 GB | −51% |

**How to pick**

- **The same either way:** coding through raw API and raw+, app building, and
  — surprisingly — total energy and total time per task: Qwen4-35B-A3B is
  faster per token but writes about 1.7× as many tokens, so the work takes as
  long and costs as much.
- **Qwen3.8-Flash-Next clearly ahead:** coding through agents (Qwen4-35B-A3B
  scores 27–75% lower) and knowledge (7–30% lower).
- **Qwen4-35B-A3B clearly ahead:** responsiveness — prompts processed 3.8×
  faster and a first token in under a second — and memory: it fits a 96 GB
  Mac.

**Run Qwen4-35B-A3B yourself (OMLX)**

- Needs OMLX 0.8.5 or newer (update it from omlx.ai) and a Mac with 96 GB or
  more.
- Download the model from the **Setup** tab: choose *Qwen4-35B-A3B (try it)*
  and download the OMLX build — or in Terminal:
  `hf download mlx-community/Qwen4-35B-A3B-oQ8e-mtp`. The model picker finds
  it on its own.
- Use **High** (the model's default) or **Low** thinking. **Medium is not
  supported yet:** Qwen4-35B-A3B's chat template has no medium level, so a
  Medium run fails on llama.cpp, and on OMLX it is not certain which level is
  used — choose High instead.

Generation speed is the median over each run's cells (Qwen3.8-Flash-Next:
Tetris, HumanEval, MMLU and the two speed probes in the summary table, the
three tasks in the difference table; Qwen4-35B-A3B: Tetris, HumanEval, MMLU).
The Qwen4-35B-A3B OMLX rows are the 2026-12-05 run; the 2026-12-04 run at the
same level gave the same picture (149 tok/s, HumanEval raw API · raw+ 92 · 94,
opencode · Aider · hart 0, MMLU 88).

---

## Qwen4-35B-A3B on OMLX vs llama.cpp — single user (2026-12-05)

**Faster: OMLX. More accurate for coding through agents: llama.cpp.**
Through raw API, raw+ and pi the two engines score the same.

**Setup.** Same Mac, harnesses and sampler as above. Three tasks — Tetris,
HumanEval (all 164), MMLU (40) — 18 cells per engine. **High thinking**, the
model's default: Qwen4-35B-A3B's chat template has no "medium" level, so
benchtest's Medium cannot be applied to it yet. Task limit 30 minutes (45 for
HumanEval). OMLX loads `mlx-community/Qwen4-35B-A3B-oQ8e-mtp` (8-bit,
built-in MTP head); llama.cpp loads `ggml-org/Qwen4-35B-A3B-GGUF` Q8_0 with
its MTP head (`mtp-Qwen4-35B-A3B-Q8_0.gguf`, draft-mtp, 2 draft tokens), on a
llama.cpp built from source — Qwen4-35B-A3B needs build b12969 or newer, which
Homebrew did not have yet. Tetris scored 100 on every harness on both engines
and is left out below.

| Qwen4-35B-A3B · High · 1 user | OMLX | llama.cpp | Difference |
|---|---|---|---|
| **Speed** | | | |
| Median generation speed | **147 tok/s** | 98 tok/s | OMLX +50% |
| Prefill speed (raw API, median) | **5,620 tok/s** | 1,664 tok/s | OMLX 3.4× |
| Time to first token (raw API, median) | **0.68 s** | 2.17 s | OMLX 3.2× sooner |
| Time for all 18 cells | **89 min** | 131 min | OMLX 32% less |
| **Coding — HumanEval** | | | |
| raw API · raw+ | 94 · 96 | 95 · 94 | same |
| pi | 95 | 96 | same |
| opencode | 0 | 0 | both fail |
| Aider | 0 | **94** | llama.cpp |
| hart | 0 | **91** | llama.cpp |
| Mean of 6 harnesses | 48 | **78** | llama.cpp +30 |
| **Knowledge — MMLU** | | | |
| raw API · raw+ | 88 · 90 | 88 · 85 | same |
| pi · opencode · Aider · hart | 88 · 0 · 85 · 90 | 88 · **80** · **90** · **92** | llama.cpp |
| Mean of 6 harnesses | 74 | **87** | llama.cpp +13 |
| **Power** | | | |
| Energy per generated token, median | **0.37 J** | 0.47 J | OMLX 21% less |
| Average chip power, median | 49 W | **44 W** | llama.cpp 5 W less |
| Energy for all 18 cells | **71 Wh** | 97 Wh | OMLX 27% less |

**What the difference comes from**

- **Speed.** OMLX generates half again as fast and pre-fills more than three
  times as fast, so it finishes the same work sooner and on less energy in
  total, even though llama.cpp draws a few watts less while it runs.
- **Coding through agents.** On OMLX, Qwen4-35B-A3B kept reasoning until it
  reached the output limit with opencode, Aider and hart; on llama.cpp only
  with opencode (details in the summary above). On llama.cpp, Aider and hart
  finished HumanEval (94 and 91) and opencode finished MMLU (80). pi works on
  both engines.
- **opencode on HumanEval** fails on both engines — it used its whole
  65,536-token budget and replied with nothing — so that cell is the model,
  not the engine.

**Pick OMLX** for speed, prompt processing and use through raw API, raw+ or
pi; **pick llama.cpp** if you drive Qwen4-35B-A3B through opencode, Aider or
hart.

**Caveats.** One run per cell. llama.cpp is a source build, not the Homebrew
package the tool normally uses. The Aider cell was re-run on OMLX after a
benchtest fix: Aider sent no output limit of its own, so OMLX applied 32,768
tokens and llama.cpp 65,536; both now get 65,536 (benchtest 2.0.0 +
`9d168f1`). The re-run used the full 65,536 tokens and still wrote no code.

---

## Qwen4-35B-A3B vs Qwen3.8-Flash-Next — OMLX, single user (2026-12-04)

**Setup.** Apple M5 Max, 128 GB. Engine OMLX with MTP, one user. Six
harnesses (raw API, raw+, pi, opencode, Aider, hart). Five tasks: Tetris in
one HTML file, HumanEval (all 164), MMLU (40 questions), an 8K-token prefill
probe and a decode probe — 30 cells per column. Temperature 0.7, top_p 0.95,
top_k 20 from every harness. Energy is the whole chip (CPU + GPU + Neural
Engine) read by macOS `powermetrics` while each cell ran.

| OMLX · 1 user | Qwen4-35B-A3B oQ8e-mtp · High thinking | Qwen3.8-Flash-Next oQ4e-mtp · Medium | Qwen3.8-Flash-Next oQ4e-mtp · Low |
|---|---|---|---|
| Weights on disk | 57.8 GB (8-bit, 256 experts) | 100.3 GB (4-bit, 512 experts) | 100.3 GB |
| **Speed** | | | |
| Median generation speed (all cells) | **149.4 tok/s** | 114.1 tok/s | 123.9 tok/s |
| Decode probe (raw API) | **165.0 tok/s** | 134.3 tok/s | 137.5 tok/s |
| Prefill, 8K-token prompt (raw API) | **5,793 tok/s** | 2,183 tok/s | 2,315 tok/s |
| Time to first token, median (raw API) | **0.84 s** | 2.32 s | 2.33 s |
| **Quality** | | | |
| Tetris (6 harnesses) | 100 | 100 | 100 |
| HumanEval — raw API · raw+ | 92 · 94 | 92 · 96 | 96 · 95 |
| HumanEval — pi · opencode · Aider · hart | 94 · 0 · 0 · 0 | 98 · 96 · 96 · 96 | 0 · 96 · 96 · 98 |
| HumanEval — mean of 6 harnesses | 47 | 96 | 80 |
| MMLU — mean of 6 harnesses | 88 | 96 | 85 |
| **Power** | | | |
| Energy per generated token, median | **0.41 J** | 0.60 J | 0.72 J |
| Average chip power while generating, median | **50.2 W** | 52.5 W | 54.6 W |
| Energy for all 30 cells | 92.9 Wh | **76.7 Wh** | 89.4 Wh |
| Tokens generated, all 30 cells | 841 K | 423 K | 404 K |

**What the numbers say**

- **Speed.** On the same engine, Qwen4-35B-A3B generates 20–30% faster, pre-fills
  ~2.5× faster and returns its first token in under a second, with weights
  ~40% smaller on disk.
- **Quality.** Level on Tetris; HumanEval through the raw API and raw+ is on
  par. The low HumanEval mean comes from three agent cells at High thinking:
  opencode returned an empty response, Aider's reply had no parseable code,
  and hart reached the 45-minute limit. MMLU is 8 points below Qwen3.8-Flash-Next at
  Medium.
- **Power.** Qwen4-35B-A3B uses 32–43% less energy per token at slightly lower chip
  power. High thinking generated about twice as many tokens, so the 30 cells
  used about as much energy in total as Qwen3.8-Flash-Next (93 Wh against 77–89 Wh).

**Caveats**

- **Not a matched pair yet.** Qwen4-35B-A3B ran at High thinking (the model's
  default) with a 15-minute task limit (45 minutes for HumanEval); Qwen3.8-Flash-Next
  ran at Low and Medium with 30 minutes. A Qwen4-35B-A3B run at Low and Medium is
  next.
- **OMLX only.** It is the one engine here that loads Qwen4-35B-A3B with MTP today.
  MLX-VLM has no Qwen4-35B-A3B MTP drafter yet and MLX-Serve no Qwen4-35B-A3B
  support; MTPLX has no Qwen4-35B-A3B build. OMLX against llama.cpp is in the
  section above.
- **Different quantization.** 8-bit against 4-bit — each is the MTP build
  the engine loads.
- One Mac, one run per cell.

The Qwen4-35B-A3B batch also ran the Markdown and Agent console tasks; they are left
out above because the Qwen3.8-Flash-Next baseline does not include them.
