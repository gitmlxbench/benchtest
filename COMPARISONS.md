# Comparisons

Model-vs-model and engine-vs-engine results from benchtest v2, run on the
same Mac, tasks, harnesses and sampler as the [v2.0 baseline](RESULTS.md). Newest first. Every
number comes from a saved run file; the method behind each metric is in
[METHODOLOGY.md](METHODOLOGY.md). Your Mac will differ — run it.

- [Summary — which model, engine and harness wins](#summary--which-model-engine-and-harness-wins)
- [Muse Glimmer 1.5 with a wider DFlash draft window (3 → 7 tokens) — llama.cpp, single user (2026-12-20)](#muse-glimmer-15-with-a-wider-dflash-draft-window-3--7-tokens--llamacpp-single-user-2026-12-20)
- [Four models ranked: Muse Glimmer 1.5, NemoChonk-Nano, Qwen4-35B-A3B, Qwen3.8-Flash-Next — single user (2026-12-19)](#four-models-ranked-muse-glimmer-15-nemochonk-nano-qwen4-35b-a3b-qwen38-flash-next--single-user-2026-12-19)
- [NemoChonk-Nano-95B-A7B-Preview against Qwen4-35B-A3B and Qwen3.8-Flash-Next — OMLX 0.8.6rc2, single user (2026-12-18)](#nemochonk-nano-95b-a7b-preview-against-qwen4-35b-a3b-and-qwen38-flash-next--omlx-086rc2-single-user-2026-12-18)
- [Qwen4-35B-A3B with the updated MTP head and OMLX 0.8.6rc2 — single user (2026-12-16)](#qwen4-35b-a3b-with-the-updated-mtp-head-and-omlx-086rc2--single-user-2026-12-16)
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
| Qwen4-35B-A3B · OMLX 0.8.6rc2 · High · updated MTP head | **165 tok/s** | 95 · 97 | 91 · 100 · 0 · 0 | 88 | **0.33 J** |
| NemoChonk-Nano-95B-A7B-Preview · OMLX 0.8.6rc2 · High | 91 tok/s | 86 · 99 | 99 · 96 · 99 · 99 | **96** | 0.49 J |
| NemoChonk-Nano-95B-A7B-Preview · OMLX 0.8.6rc2 · Low | 91 tok/s | 97 · 97 | **99 · 98 · 96 · 96** | 94.5 | 0.46 J |
| Muse Glimmer 1.5 30B Q8_0 · llama.cpp + DFlash · High (xhigh) | 35 tok/s | 98 · **100** | **100 · 98 · 99** · 21 | 95.5 | 1.15 J |
| Muse Glimmer 1.5 30B Q8_0 · llama.cpp + DFlash · Medium | 37 tok/s | 98 · 97 | 99 · 98 · 97 · 0 | 81 | 1.24 J |
| Muse Glimmer 1.5 30B Q8_0 · llama.cpp + DFlash window 7 · Medium | 45 tok/s | 96 · 96 | 97 · 98 · 97 · — | 94.4 (5 harnesses) | 0.93 J |
| Qwen4-35B-A3B · llama.cpp · High | 98 tok/s | 95 · 94 | 96 · 0 · 94 · 91 | 87 | 0.47 J |

**Verdict:** pick **Qwen3.8-Flash-Next** for quality — above all through
coding agents and on knowledge. Pick **Qwen4-35B-A3B** for speed and for Macs
with less memory: its weights are 58 GB against 100 GB for the builds tested
here. Energy per task is about the same —
Qwen4-35B-A3B uses less per token but writes more of them.

**Everyday coding pick (2026-12-16):** Qwen4-35B-A3B, if you use it
through raw API, raw+, pi or opencode. There it is within about 1% of
Qwen3.8-Flash-Next on accuracy (Tetris, HumanEval, MMLU: 94 against 95),
finishes the same work 12% sooner on 18% less energy, and needs about 40%
less memory (58 GB of weights against 100 GB).
Pick Qwen3.8-Flash-Next if you work through Aider or hart: Qwen4-35B-A3B
scores 0 on HumanEval through both, where Qwen3.8-Flash-Next scores 94–95.

**Memory.** Every result here comes from one Mac with 128 GB and the whole
model in memory. Smaller quantizations and SSD offload let both models run
with less: a 64 GB M5 Pro runs the 6-bit Qwen4-35B-A3B build at 130 tok/s
([community results](community-results/README.md)). How speed and accuracy
change with less memory is not measured here yet.

**Readout**

- **Updated MTP head (2026-12-16):** Qwen4-35B-A3B decodes 35% faster
  (165 → 223 tok/s) on 18% less energy per token, and opencode now finishes
  HumanEval (100) and MMLU (92). Details in the section below.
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
  Qwen3.8-Flash-Next at Low. opencode was the least reliable with
  Qwen4-35B-A3B on the original MTP head — 0 on HumanEval on both engines;
  with the updated head on OMLX it scores 100.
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
  faster and a first token in under a second — and memory: about 40% smaller
  weights.

**Run Qwen4-35B-A3B yourself (OMLX)**

- Needs OMLX 0.8.5 or newer (update it from omlx.ai). The 8-bit build tested
  here has 58 GB of weights.
- Download the model from the **Setup** tab: choose *Qwen4-35B-A3B (try it)*
  and download the OMLX build — or in Terminal:
  `hf download mlx-community/Qwen4-35B-A3B-oQ8e-mtp`. The model picker finds
  it on its own. If you downloaded it before 2026-12-07, run the same command
  again to get the updated MTP head.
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

## Muse Glimmer 1.5 with a wider DFlash draft window (3 → 7 tokens) — llama.cpp, single user (2026-12-20)

**A draft window of 7 makes Muse Glimmer 13–25% faster on the same work
with the same accuracy, and saves 4–23% energy.** At Medium the 15
HumanEval, MMLU and Tetris cells take **44 minutes instead of 59**, which
makes Muse Glimmer at Medium the fastest of the four models ranked below,
at the accuracy of NemoChonk-Nano at Low (97.1 against 97.3). benchtest now
passes `--spec-draft-n-max 7` with every DFlash drafter.

**Setup.** Same Mac (M5 Max, 128 GB), model
(`ggml-org/Muse-Glimmer-1.5-30B-GGUF:Q8_0` with its DFlash-2 drafter),
tasks, sampler (temperature 0.7) and time limits as the section below; the
only change is the draft window. llama.cpp's default draft window is 3
tokens; the DFlash drafter proposes a 16-token block per pass, and Meta's
guide uses 15. Window 15 was tried first on the speed probes and HumanEval:
it doubled the decode probe (51 → 121 tok/s) but made reasoning-heavy work
slower (pi HumanEval 37 → 34 tok/s), because most of a long draft is
rejected on reasoning text. Window 7 kept most of the probe gain and sped
up every task. **hart is left out** of both sides: it ran out of time in
most of Muse Glimmer's cells and is being dropped from benchtest runs (it
returns as a candidate only if fixed); every figure below covers raw API,
raw+, pi, opencode and Aider.

| Muse Glimmer · level · task set (cells) | Completed | Accuracy: window 3 → 7 | Time: window 3 → 7 | Generation speed | Energy |
|---|---|---|---|---|---|
| High · HumanEval, MMLU, Tetris (15) | 15 / 15 both | 98.2 → **98.3** | 146 → **116 min** (−20%) | 34 → **41 tok/s** | 90.7 → **74.1 Wh** |
| High · seven harder tasks (35) | 35 / 35 both | 98.6 → **98.6** | 145 → **117 min** (−19%) | 35 → **44 tok/s** | 99.4 → **76.1 Wh** |
| **Medium · HumanEval, MMLU, Tetris (15)** | 15 / 15 both | 97.1 → **97.1** | 59 → **44 min** (−25%) | 34 → **45 tok/s** | 37.6 → **30.6 Wh** |
| Low · HumanEval, MMLU, Tetris (15) | 15 / 15 both | 93.8 → **94.0** | 37 → **33 min** (−13%) | 35 → **46 tok/s** | 25.0 → **24.0 Wh** |

| HumanEval (raw API · raw+ · pi · opencode · Aider), window 7 | Score | Time per cell |
|---|---|---|
| High | 99 · 99 · 99 · 98 · 98 | 635–1,325 s |
| Medium | 96 · 96 · 97 · 98 · 97 | 254–489 s |
| Low | 93 · 94 · 94 · 94 · 93 | 171–562 s |

**Readout**

- **Generation speed rises 20–34% on real work, not the 80–95% of the
  decode probe** (51 → 92 tok/s at High, 50 → 92 at Medium, 52 → 100 at
  Low). The probe writes predictable text; on reasoning, code and answers
  the drafter's longer guesses are rejected more often. Per pass it now
  lands about 4.7 tokens instead of 3.1, at an acceptance rate that drops
  from about 68% to 43–53%.
- **The gain depends on the task.** Tetris and function calling, which
  are predictable code, generate 35–53% faster; code review and HumanEval
  18–33%; the 64K long-context task not at all (prefill dominates it, and
  prefill is unchanged at about 650–710 tok/s).
- **Accuracy is unchanged within run-to-run noise.** HumanEval at Medium
  and Low is 1 point lower (one or two of 164 problems), MMLU 1–2 points
  higher; at temperature 0.7 single runs move that much.
- **Low gains least** (−13% time) because this run wrote 16% more tokens
  than the window-3 run; speed per token rose the most there (+34%).
- **Energy per token** falls from about 1.1 J to 0.94 J at every level.

---

## Four models ranked: Muse Glimmer 1.5, NemoChonk-Nano, Qwen4-35B-A3B, Qwen3.8-Flash-Next — single user (2026-12-19)

**Most accurate: Muse Glimmer 1.5 30B at High. Best balance: Muse Glimmer at
Medium if you leave out hart, NemoChonk-Nano at Low if you count every
harness. Fastest: Muse Glimmer at Low.** Muse Glimmer decodes at only
about 52 tok/s, but it writes so few tokens at Medium and Low that it
finishes the work sooner than the faster-decoding models. Its one weak
spot is hart, which ran out of time in most of its cells at every level.

**Setup.** Same Mac (M5 Max, 128 GB), tasks, harnesses and sampler
(temperature 0.7) as the sections below. Muse Glimmer runs on **llama.cpp**
(`ggml-org/Muse-Glimmer-1.5-30B-GGUF:Q8_0`, 29.6 GB, dense 30B) with its
DFlash-2 drafter (`dflash-…-Q8_0.gguf`, 3.0 GB, `--spec-type draft-dflash`);
the three others run on **OMLX 0.8.6rc2** (sections below), so each row is
a model on its engine, not the model alone. Muse Glimmer's template has
four levels (low 8, medium 32, high 256, xhigh 512 "reasoning strength");
benchtest's High sends no level, so Muse Glimmer's **High is its default,
xhigh**. Task limit 30 minutes (45 for long tasks); one run per cell; speed
probes 3 runs each. Licences: Muse Glimmer is Apache 2.0; NemoChonk-Nano
uses Mistral's own open-weight licence.

**How to read the scores.** A cell is *incomplete* when benchtest marks it
cut off by the time limit or the output-token cap, or as an error.
"Accuracy" below is the mean score of the **completed** cells, next to how
many cells completed. hart is a custom agent that not everyone uses, so
every figure is also given without it.

**HumanEval, MMLU and Tetris** (18 cells; 15 without hart). Tetris scored
100 for every model through every harness except hart time-outs, so it is
counted in these totals but does not separate the models; the per-harness
table below shows HumanEval and MMLU only.

| Model · level | Completed | Accuracy | Without hart: completed · accuracy | Time | Time without hart | Energy without hart | Weights |
|---|---|---|---|---|---|---|---|
| **Muse Glimmer · High (xhigh)** | 16 / 18 | **98.0** | 15 / 15 · **98.2** | 226 min | 146 min | 90.7 Wh | **33 GB** |
| **Muse Glimmer · Medium** | 16 / 18 | 92.2 | 15 / 15 · 97.1 | 142 min | **59 min** | **37.6 Wh** | **33 GB** |
| Muse Glimmer · Low | 16 / 18 | 93.9 | 15 / 15 · 93.8 | 118 min | **37 min** | **25.0 Wh** | 33 GB |
| **NemoChonk-Nano · Low** | **18 / 18** | 97.2 | 15 / 15 · 97.3 | 86 min | 78 min | 54.8 Wh | 55 GB |
| NemoChonk-Nano · High | 16 / 18 | 97.9 | 13 / 15 · 97.8 | 145 min | 125 min | 85.2 Wh | 55 GB |
| Qwen3.8-Flash-Next · Medium | **18 / 18** | 95.2 | 15 / 15 · 95.1 | **70 min** | 64 min | 50.8 Wh | 100 GB |
| Qwen4-35B-A3B · High | 16 / 18 | 88.2 | 13 / 15 · 94.2 | 100 min | 62 min | 44.7 Wh | 58 GB |

| HumanEval (raw API · raw+ · pi · opencode · Aider · hart) | Muse High | Muse Medium | Muse Low |
|---|---|---|---|
| Score | 98 · **100 · 100** · 98 · 99 · 21 | 98 · 97 · 99 · 98 · 97 · 0 | 93 · 97 · 95 · 95 · 93 · 0 |
| MMLU, same order | 95 · 98 · 98 · 92 · 95 · 95 | 95 · 98 · 92 · 92 · 90 · 20 | 92 · 90 · 82 · 90 · 80 · 95 |

- **Muse Glimmer at High** is the only model with a perfect HumanEval
  (164/164 through raw+ and pi) and the highest accuracy, but it takes over
  twice as long as anything else.
- **Muse Glimmer at Medium** matches NemoChonk-Nano at Low without hart
  (97.1 against 97.3) in 24% less time, on 31% less energy and 60% of the
  weights. It writes 121K tokens for the 15 cells, against 315K.
- **Muse Glimmer at Low** is the fastest (37 minutes, 25 Wh) but gives up
  about 3 points on HumanEval and 5 on MMLU against Medium.
- **hart** is Muse Glimmer's weak spot: at 52 tok/s, hart's long sessions
  hit the time limit on HumanEval at every level and on Tetris at every
  level (0 at High, 86 at Medium and Low). At Medium its MMLU answer file held
  20 of the 40 answers (score 20). NemoChonk-Nano at Low is the only model
  that completed all 18 cells.
- **Qwen4-35B-A3B** is the fastest decoder but the least accurate: through
  Aider and hart it scores 0 on HumanEval at High.

**Speed probes** (raw API, 3 runs each)

| | Muse Glimmer High | Medium | Low | NemoChonk-Nano Low | Qwen4-35B-A3B High | Qwen3.8-Flash-Next Medium |
|---|---|---|---|---|---|---|
| Decode probe | 51.9 tok/s | 50.1 tok/s | 52.1 tok/s | 139.5 tok/s | **222.9 tok/s** | 140.5 tok/s |
| Prefill, 8K-token prompt | 689 tok/s | 638 tok/s | 664 tok/s | 3,392 tok/s | **5,890 tok/s** | 2,645 tok/s |
| Energy per token, decode probe | 0.84 J | 0.77 J | 0.77 J | 0.30 J | **0.23 J** | 0.36 J |
| MMLU (raw API), 3 runs | 98 · 98 · 95 | 95 · 95 · 95 | 92 · 90 · 88 | 95 · 95 · 95 | | |
| MMLU time per run | 172–267 s | 51–55 s | **26–34 s** | 17–41 s | | |

A dense 30B model reads all its weights for every token, so Muse Glimmer
decodes 2.7–4.3× slower and uses 2–4× the energy per token. Its speed comes
from writing fewer tokens. At BF16 (56 GB) the same setup decoded at 32 tok/s.

**Harder tasks at High** (42 cells; Muse Glimmer at xhigh)

| Task (raw API · raw+ · pi · opencode · Aider · hart) | Muse Glimmer | NemoChonk-Nano | Qwen4-35B-A3B |
|---|---|---|---|
| Function calling, terminal fix | 100 ×6 | 100 ×6 | 100 ×6 |
| Code review | 100 ×6 | 100 ×6 | 100 · 100 · 100 · 100 · 29 · 100 |
| Markdown compiler | 100 ×5 · 57 | 100 ×4 · 14 · 100 | 100 ×4 · 71 · 100 |
| Agent Console | 100 ×5 · 0 | 100 ×5 · 86 | 100 ×6 |
| Exercism editing | 75 · 100 · 100 · 100 · 75 · 100 | 75 · 75 · 100 · 100 · 75 · 100 | 75 · 75 · 100 · 100 · 50 · 75 |
| RULER, 52K-token haystack | 100 ×6 | 100 ×6 | 100 ×6 |
| Completed · accuracy | 40 / 42 · **98.8** | 41 / 42 · 96.1 | 41 / 42 · 95.2 |
| Without hart | 35 / 35 · **98.6** | 35 / 35 · 95.4 | 34 / 35 · 94.9 |
| Time (without hart) | 263 min (145) | 218 min (128) | **69 min (45)** |

NemoChonk-Nano's Markdown through Aider is the refusal described in the
section below, scored 14 under the corrected grader.

**Tool changes found by this run** (benchtest `0efbc48`, `ecfab75`)

- **DFlash drafters.** benchtest now serves a GGUF repo's `dflash-*.gguf`
  with `--model-draft … --spec-type draft-dflash -ngld 99`, and no longer
  counts the drafter as a second weight file.
- **Low on llama.cpp.** Low sent only the thinking-off switch and
  `--reasoning-budget 0`; Muse Glimmer's template has no thinking-off key and
  this llama.cpp build ignored the budget, so the first Low run thought at
  xhigh (24–38K reasoning characters per MMLU reply). Low now also sends
  the template's `reasoning_effort: "low"` on every request, from raw API and
  every agent; that run was discarded and the table above is the re-run
  (2,750 characters). Qwen4-35B-A3B's earlier llama.cpp Low results came
  from the old behaviour.

**Caveats.** Muse Glimmer runs on llama.cpp and the others on OMLX, so
engine and model are measured together. OMLX 0.8.6rc2 is a pre-release and
NemoChonk-Nano a preview. One run per six-harness cell; the Qwen runs are
from 2026-12-15/16 on the same engine build and Mac.

---

## NemoChonk-Nano-95B-A7B-Preview against Qwen4-35B-A3B and Qwen3.8-Flash-Next — OMLX 0.8.6rc2, single user (2026-12-18)

**At Low thinking, NemoChonk-Nano-95B-A7B-Preview is as accurate as
Qwen3.8-Flash-Next and more accurate than Qwen4-35B-A3B, and it is the only
one of the three that finished every cell through every harness.** It
decodes at about 135 tok/s, against 223 for Qwen4-35B-A3B, but at Low it
writes fewer tokens, so it finishes the same 18 cells 14% sooner than
Qwen4-35B-A3B at High. Qwen3.8-Flash-Next is still the fastest. Thinking level
matters more for this model than for the Qwen models: Low takes 41% less time
than High for the same score.

**Setup.** Same Mac, harnesses and sampler as the sections below; OMLX
0.8.6rc2 (build 4251, a pre-release) for all three models. NemoChonk loads
`mlx-community/NemoChonk-Nano-95B-A7B-Preview-oQ4e-mtp` (4-bit, built-in MTP
head; 95B parameters, about 7B active; 55 GB of weights) at High, Medium and
Low. Qwen4-35B-A3B (updated MTP head, 58 GB) at High and Qwen3.8-Flash-Next
(100 GB) at Medium are the 2026-12-15 runs from the section below. Task limit
30 minutes (45 for long tasks). Speed probes through the raw API, 3 runs
each; the six-harness tasks one run per cell. The licence is Mistral's own
"Mistral 5 Ecosystem Open-Weight License" — read it before you build on the
model.

**Tetris, HumanEval and MMLU through all six harnesses** (18 cells)

| | NemoChonk · High | NemoChonk · Medium | **NemoChonk · Low** | Qwen4-35B-A3B · High | Qwen3.8-Flash-Next · Medium |
|---|---|---|---|---|---|
| Time for the 18 cells | 146 min | 115 min | 86 min | 100 min | **70 min** |
| Output tokens | 623K | 517K | 358K | 753K | **335K** |
| Energy | 98.0 Wh | 78.1 Wh | 60.1 Wh | 71.5 Wh | **55.3 Wh** |
| Tetris, 6 harnesses | 100 ×6 · 21 min | 100 ×5, Aider 14 · 16 min | 100 ×6 · 13 min | 100 ×6 · 13 min | 100 ×6 · **8 min** |
| HumanEval — raw API · raw+ | 86 · 99 | 99 · 98 | 97 · 97 | 95 · 97 (means of 3) | 95 · 96 (means of 3) |
| HumanEval — pi · opencode · Aider · hart | 99 · 96 · 99 · 99 | 99 · 0 · 99 · 98 | **99 · 98 · 96 · 96** | 91 · 100 · 0 · 0 | 98 · 98 · 94 · 95 |
| MMLU — mean of 6 harnesses | **96** | 79 (opencode: empty reply) | 94.5 | 88 | 94 |
| Mean score, 18 cells | **97** | 82 | **97** | 84 | 97 |

- **Low is the best NemoChonk level.** It scored as well as High (97 against
  97) in 41% less time, on 39% less energy and 43% fewer tokens, and nothing
  failed. Decode speed hardly changes with the level (130, 133 and 140 tok/s);
  the time saved is reasoning not written.
- **Against Qwen4-35B-A3B:** NemoChonk at Low finishes the same work 14%
  sooner on 16% less energy, despite decoding 37% slower, because it writes
  under half the tokens (358K against 753K). It also finishes HumanEval
  through Aider and hart (96 · 96), where Qwen4-35B-A3B reaches its output
  limit and scores 0 at High.
- **Against Qwen3.8-Flash-Next:** the same accuracy (97 against 97) from
  about half the weights (55 GB against 100 GB), but 22% more time and 9% more
  energy.
- **Medium was the least reliable level.** opencode compacted its context
  while planning HumanEval and stopped without writing the solutions file (0),
  then returned an empty reply on MMLU. Aider answered the Tetris task by
  saying it had no file-writing tools (see the grader note below).
- The Qwen rows' raw-API HumanEval figures are means of 3 runs, because the
  six-harness runs each had a one-off low score (57 and 68) — see the section
  below. The 18-cell mean uses the three-run means.

**Speed probes** (raw API, 3 runs each)

| | NemoChonk · High | Medium | Low | Qwen4-35B-A3B · High | Qwen3.8-Flash-Next · Medium |
|---|---|---|---|---|---|
| Decode probe | 130.4 tok/s | 132.9 tok/s | 139.5 tok/s | **222.9 tok/s** | 140.5 tok/s |
| Prefill, 8K-token prompt | 3,391 tok/s | 3,390 tok/s | 3,392 tok/s | **5,890 tok/s** | 2,645 tok/s |
| Energy per token, decode probe | 0.323 J | 0.308 J | 0.299 J | **0.234 J** | 0.364 J |
| MMLU (raw API), 3 runs | 98 · 95 · 95 | 92 · 95 · 95 | 95 · 95 · 95 | | |
| MMLU time per run | 94–211 s | 64–157 s | **17–42 s** | | |

**Harder tasks at High** (NemoChonk 2026-12-18, Qwen4-35B-A3B 2026-12-16)

| Task | NemoChonk: raw API · raw+ · pi · opencode · Aider · hart | Qwen4-35B-A3B: same order |
|---|---|---|
| Function calling (BFCL-style) | 100 · 100 · 100 · 100 · 100 · 100 | 100 · 100 · 100 · 100 · 100 · 100 |
| Terminal: fix the report pipeline | 100 · 100 · 100 · 100 · 100 · 100 | 100 · 100 · 100 · 100 · 100 · 100 |
| Code review: find 7 planted defects | 100 · 100 · 100 · 100 · **100** · 100 | 100 · 100 · 100 · 100 · 29 · 100 |
| Markdown compiler + spec tests | 100 · 100 · 100 · 100 · 14 · 100 | 100 · 100 · 100 · 100 · 71 · 100 |
| Agent Console (chat → agent, skills, MCP) | 100 · 100 · 100 · 100 · 100 · 86 | 100 · 100 · 100 · 100 · 100 · 100 |
| Exercism editing (4 suites) | 75 · 75 · 100 · 100 · **75** · **100** | 75 · 75 · 100 · 100 · 50 · 75 |
| RULER, 52K-token haystack | 100 · 100 · 100 · 100 · 100 · 100 | 100 · 100 · 100 · 100 · 100 · 100 |
| Mean of 42 cells · time | **96** · 218 min | 95 · **69 min** |

NemoChonk at High is slightly ahead on the harder tasks but takes about three
times as long; its Agent Console through hart reached the 45-minute limit
(86). The Markdown compiler and Agent Console found no "N/M passed" line in
either model's pages, so both are scored on the artifact checks alone for
both models.

**Grader fix found by this run.** Twice, through Aider, NemoChonk wrote no
file and replied that it had no file-writing tools (Markdown at High, Tetris
at Medium). Aider's session log was then graded as a text artifact and scored
100. benchtest now treats a text file as no delivery when the task asks for an
HTML page (`f5dcdf4`); those two cells score 14, as a missing file does, and
the tables above use 14. The same check marks two older Qwen4-35B-A3B Aider
cells (2026-12-04, engine errors) that had scored 100; neither appears in
these tables.

**Caveats.** OMLX 0.8.6rc2 is a pre-release. NemoChonk is a preview build.
One run per six-harness cell, so a single cell can be a one-off. The Qwen runs
are three days older but on the same engine build and Mac.

---

## Qwen4-35B-A3B with the updated MTP head and OMLX 0.8.6rc2 — single user (2026-12-16)

**Decode is 35% faster and uses 18% less energy per token; accuracy is
unchanged, except that opencode now finishes.** Two things changed at once:
the model's MTP head (the 7 December update, revision `a6ecad0`) and OMLX
(0.8.5 → 0.8.6rc2, build 4251, a pre-release). Qwen3.8-Flash-Next, whose
weights did not change, separates the two: OMLX alone adds 5% to decode and
21% to prefill, so most of Qwen4-35B-A3B's decode gain comes from the new head.

**Setup.** Same Mac, harnesses and sampler as the sections below; benchtest
2.0.0 (`0c6f2c6`). Qwen4-35B-A3B at High thinking, Qwen3.8-Flash-Next at
Medium. Task limit 30 minutes (45 for long tasks). Speed probes through the
raw API, 3 runs each; the six-harness tasks one run per cell. "Before" is the
2026-12-05 run for Qwen4-35B-A3B and the 2026-12-02 run for
Qwen3.8-Flash-Next, both on OMLX 0.8.5.

**Speed and energy**

| OMLX · 1 user | Qwen4-35B-A3B before | after | Change | Qwen3.8-Flash-Next before | after | Change |
|---|---|---|---|---|---|---|
| Decode probe (raw API) | 165.0 tok/s | **222.9 tok/s** | **+35%** | 134.3 tok/s | 140.5 tok/s | +5% |
| Prefill, 8K-token prompt (raw API) | 5,793 tok/s | 5,890 tok/s | +2% | 2,183 tok/s | **2,645 tok/s** | **+21%** |
| Energy per token, decode probe | 0.284 J | **0.234 J** | **−18%** | 0.398 J | 0.364 J | −9% |
| Chip power, decode probe | 47.0 W | 52.0 W | +5 W | 53.5 W | 50.8 W | −3 W |
| Median generation speed, 18 cells | 146 tok/s | **165 tok/s** | +13% | 111 tok/s | 115 tok/s | +4% |
| Energy for the 18 cells | 67.9 Wh | 71.5 Wh | +5% | 70.8 Wh | 55.3 Wh | −22% |

The three decode runs after the update gave 222.0, 223.8 and 222.8 tok/s and
each wrote all 1,200 lines. The Qwen3.8-Flash-Next prefill figure is the mean
of runs two and three; the first was a cold start at 1,240 tok/s. The 18 cells
are Tetris, HumanEval and MMLU through all six harnesses.

**Accuracy** (Tetris scored 100 through every harness, before and after, for
both models, and is left out)

| | Qwen4-35B-A3B before | after | Qwen3.8-Flash-Next before | after |
|---|---|---|---|---|
| HumanEval — raw API | 94 | 93 · 96 · 97 (3 runs) | 92 | 96 · 96 · 92 (3 runs) |
| HumanEval — raw+ | 96 | 98 · 95 · 97 (3 runs) | 96 | 97 · 94 · 96 (3 runs) |
| HumanEval — pi · opencode · Aider · hart | 95 · 0 · 0 · 0 | 91 · **100** · 0 · 0 | 98 · 96 · 96 · 96 | 98 · 98 · 94 · 95 |
| MMLU — raw API · raw+ | 88 · 90 | 78 · 90 | 98 · 98 | 98 · 95 |
| MMLU — pi · opencode · Aider · hart | 88 · 0 · 85 · 90 | 88 · **92** · 90 · 88 | 90 · 95 · 98 · 95 | 92 · 92 · 95 · 92 |
| MMLU — mean of 6 harnesses | 74 | **88** | 96 | 94 |

- **opencode now finishes** HumanEval and MMLU with Qwen4-35B-A3B; on
  2026-12-05 it used its whole 65,536-token budget reasoning and replied with
  nothing. Aider and hart still fail HumanEval at High: both reached the
  output limit again.
- **One-off low scores.** In the six-harness run, raw-API HumanEval scored 57
  for Qwen4-35B-A3B (it reached the 65,536-token output limit) and 68 for
  Qwen3.8-Flash-Next (the reply stopped after 22,437 tokens, part-way through
  problem 116). Three repeats of each, above, scored 92–97, so neither is a
  regression.
- **MMLU through the raw API** varies with how much the model reasons in its
  one request: Qwen4-35B-A3B scored 78, 85, 75 and 78 across four runs
  (88 before).

**Qwen4-35B-A3B on tasks not run before** (High, updated head, OMLX 0.8.6rc2)

| Task | raw API | raw+ | pi | opencode | Aider | hart |
|---|---|---|---|---|---|---|
| Function calling (BFCL-style) | 100 | 100 | 100 | 100 | 100 | 100 |
| Terminal: fix the report pipeline | 100 | 100 | 100 | 100 | 100 | 100 |
| Code review: find 7 planted defects | 100 | 100 | 100 | 100 | 29 | 100 |
| Markdown compiler + spec tests | 100 | 100 | 100 | 100 | 71 | 100 |
| Agent Console (chat → agent, skills, MCP) | 100 | 100 | 100 | 100 | 100 | 100 |
| Exercism editing (4 suites) | 75 | 75 | 100 | 100 | 50 | 75 |
| RULER, 52K-token haystack | 100 | 100 | 100 | 100 | 100 | 100 |

**Thinking level: High against Low** (Qwen4-35B-A3B, updated head)

| HumanEval | raw API | raw+ | pi | opencode | Aider | hart | MMLU, mean of 6 |
|---|---|---|---|---|---|---|---|
| High | 95 (mean of 3) | 97 (mean of 3) | 91 | 100 | 0 | 0 | 88 |
| Low | 91 | 98 | 88 | 0 | **97** | 0 | 85 |

No single level makes every agent work: Low lets Aider finish (97) but
opencode then returns an empty reply after 65,583 tokens, and hart fails at
both levels after 250,000–300,000 tokens. The failures follow output length,
not the thinking setting.

**Update yours.** Run `hf download mlx-community/Qwen4-35B-A3B-oQ8e-mtp`
again: it fetches only the three changed weight files, about 11 GB. The
llama.cpp MTP head (`ggml-org/Qwen4-35B-A3B-GGUF`) had not been updated when
this ran.

**Caveats.** OMLX 0.8.6rc2 is a pre-release. The head and the engine changed
together; the split above rests on Qwen3.8-Flash-Next. The "before" decode
probe is a single run. One run per six-harness cell.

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
