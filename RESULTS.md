# Results — benchtest v2.0 baseline

Four clean runs on identical code (methodology version 3), Apple **M5 Max,
128 GB**, model **Qwen3.8-Flash-Next** — each engine serving the build it
loads (OMLX, MLX-VLM and MLX-Serve the oQ4e MLX weights, MTPLX its own MTP
build, llama.cpp the Unsloth UD-Q4_K_XL GGUF).

| Run | Thinking | Users | Cells | Dates |
|---|---|---|---|---|
| 1 | Low (thinking off) | 1 | 150 | 2026-11-30 → 12-01 |
| 2 | Low (thinking off) | 5 in parallel | 150 | 2026-12-01 |
| 3 | Medium | 1 | 150 | 2026-12-01 → 12-02 |
| 4 | Medium | 5 in parallel | 150 | 2026-12-02 |

Each run: 5 engines × 6 harnesses (raw, raw+, pi, opencode, Aider, hart) ×
5 tasks (Tetris, HumanEval 164, MMLU 40, prefill probe, decode probe).
Temperature 0.7, top_p 0.95, top_k 20 from every harness; 30-minute limit
per task, 45 minutes for HumanEval; memory guard off. Thinking level is set
the same way on every engine (see [METHODOLOGY](METHODOLOGY.md#thinking-levels)).
Your Mac will differ — run it.

## What the numbers say

- **Medium thinking buys MMLU, not code.** MMLU rises from ~80 to 94 on
  average; Tetris stays at ~100; HumanEval drops (91 → 82 single-user,
  92 → 74 with 5 users) — mostly cells that thought until they ran out of
  output or time, not wrong code.
- **MLX-VLM is the outlier at Medium.** It thinks far longer than the other
  engines on the same model and accounts for most unfinished cells (HumanEval
  timeouts, Tetris cut off at 30 minutes); its quality falls to 88
  single-user and 75 with 5 users. This is the engine's behaviour at this
  level, reported as-is.
- **Speed:** single-user generation is fastest on MLX-Serve and OMLX
  (~110–130 tok/s), then MTPLX (~100–110), llama.cpp (~68) and MLX-VLM
  (~41). Medium costs 3–14% generation speed. With 5 parallel users the
  engine's total throughput is ~85–100 tok/s on OMLX, MTPLX and MLX-Serve,
  ~59 on llama.cpp and 15–34 on MLX-VLM.
- **Unfinished cells:** 2, 4, 3 and 8 of 150 in runs 1–4. Apart from
  MLX-VLM, they are agents that stopped without writing the answer file or
  printed tool calls as text — listed in
  [METHODOLOGY → Known limits](METHODOLOGY.md#known-limits).

Three corrections were made to these runs after they finished, each one
for a benchtest bug that is now fixed in the tool (so a new run gets the
same result on its own): OMLX/hart MMLU in run 4 scored 0 because
benchtest could not find hart's answer file — the cell was re-run on the
fixed code and its grade (38/40) is used, with the original timing kept;
MTPLX/opencode MMLU in run 1 wrote 40 correct worked answers the old
grader could not read (0 → 90); and opencode cells stopped at the time
limit had their token counts taken from the engine, as the fixed tool
does. Each change is recorded in its run file.

### Quality — mean QA score per engine (all harnesses, all tasks)

| Engine | Low · single-user | Medium · single-user | Low · 5 parallel users | Medium · 5 parallel users |
|---|---|---|---|---|
| OMLX | 93 | 98 | 92 | 94 |
| MTPLX | 96 | 98 | 95 | 94 |
| MLX-VLM | 93 | 88 | 92 | 75 |
| MLX-Serve | 96 | 98 | 96 | 97 |
| llama.cpp | 92 | 95 | 93 | 96 |


### Quality per task — mean QA score (all engines and harnesses)

| Task | Low · single-user | Medium · single-user | Low · 5 parallel users | Medium · 5 parallel users |
|---|---|---|---|---|
| Tetris | 97 | 100 | 99 | 92 |
| HumanEval | 91 | 82 | 92 | 74 |
| MMLU | 80 | 94 | 78 | 94 |
| Prefill probe | 100 | 100 | 100 | 100 |
| Decode probe | 100 | 100 | 100 | 97 |


### Generation speed, single-user — median Gen tok/s per engine (engine-measured decode rate)

| Engine | Low · single-user | Medium · single-user |
|---|---|---|
| OMLX | 123.9 | 114.1 |
| MTPLX | 108.7 | 99.9 |
| MLX-VLM | 42.0 | 40.5 |
| MLX-Serve | 128.6 | 110.8 |
| llama.cpp | 69.6 | 67.7 |


### Throughput, 5 parallel users — median tok/s per engine (every token the engine generated in a phase ÷ the phase's length, all 5 users together)

| Engine | Low · 5 parallel users | Medium · 5 parallel users |
|---|---|---|
| OMLX | 89.2 | 89.8 |
| MTPLX | 85.2 | 92.5 |
| MLX-VLM | 33.6 | 15.4 |
| MLX-Serve | 89.3 | 99.2 |
| llama.cpp | 59.8 | 59.0 |


### Time per cell — median minutes per task (all engines and harnesses)

| Task | Low · single-user | Medium · single-user | Low · 5 parallel users | Medium · 5 parallel users |
|---|---|---|---|---|
| Tetris | 2.2 | 1.8 | 6.7 | 7.0 |
| HumanEval | 7.8 | 10.5 | 12.2 | 14.4 |
| MMLU | 0.1 | 1.1 | 1.1 | 4.7 |
| Prefill probe | 0.2 | 0.3 | 1.2 | 1.7 |
| Decode probe | 0.9 | 0.9 | 5.5 | 5.3 |


### Energy — whole-chip Wh per engine (sum over its 30 cells)

| Engine | Low · single-user | Medium · single-user | Low · 5 parallel users | Medium · 5 parallel users |
|---|---|---|---|---|
| OMLX | 89.4 | 76.7 | 55.7 | 73.3 |
| MTPLX | 75.9 | 49.9 | 42.8 | 70.0 |
| MLX-VLM | 166.9 | 204.2 | 115.2 | 148.9 |
| MLX-Serve | 80.5 | 79.9 | 62.1 | 42.9 |
| llama.cpp | 86.3 | 86.4 | 63.1 | 91.4 |


### Cells that did not finish (score 0 or error)

- **Low · single-user**: 2 of 150 — OMLX/pi/HumanEval; MLX-VLM/opencode/MMLU
- **Medium · single-user**: 4 of 150 — MLX-VLM/Raw (api)/HumanEval; MLX-VLM/raw+/HumanEval; MLX-VLM/hart/HumanEval; llama.cpp/opencode/HumanEval
- **Low · 5 parallel users**: 3 of 150 — OMLX/pi/HumanEval; MLX-VLM/opencode/MMLU; llama.cpp/opencode/MMLU
- **Medium · 5 parallel users**: 8 of 150 — OMLX/pi/HumanEval; MTPLX/pi/HumanEval; MLX-VLM/Raw (api)/HumanEval; MLX-VLM/raw+/HumanEval; MLX-VLM/Aider/HumanEval; MLX-VLM/hart/Tetris; MLX-VLM/hart/HumanEval; MLX-VLM/hart/Decode probe

---

Model-vs-model comparisons run on this same setup (for example Qwen4-35B-A3B
vs Qwen3.8-Flash-Next) are published in **[COMPARISONS.md](COMPARISONS.md)**.
