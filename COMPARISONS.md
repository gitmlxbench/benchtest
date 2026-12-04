# Comparisons

Model-vs-model results from benchtest v2, run on the same Mac, tasks,
harnesses and sampler as the [v2.0 baseline](RESULTS.md). Newest first. Every
number comes from a saved run file; the method behind each metric is in
[METHODOLOGY.md](METHODOLOGY.md). Your Mac will differ — run it.

- [Qwen4-35B-A3B vs Qwen3.8-Flash-Next — OMLX, single user (2026-12-04)](#qwen4-35b-a3b-vs-qwen38-flash-next--omlx-single-user-2026-12-04)

---

## Qwen4-35B-A3B vs Qwen3.8-Flash-Next — OMLX, single user (2026-12-04)

**Setup.** Apple M5 Max, 128 GB. Engine OMLX with MTP, one user. Six
harnesses (raw API, raw+, pi, opencode, Aider, hart). Five tasks: Tetris in
one HTML file, HumanEval (all 164), MMLU (40 questions), an 8K-token prefill
probe and a decode probe — 30 cells per column. Temperature 0.7, top_p 0.95,
top_k 20 from every harness. Energy is the whole chip (CPU + GPU + Neural
Engine) read by macOS `powermetrics` while each cell ran.

| OMLX · 1 user | Qwen4-35B-A3B oQ8e-mtp · High thinking | Flash-Next oQ4e-mtp · Medium | Flash-Next oQ4e-mtp · Low |
|---|---|---|---|
| Weights on disk | 57.8 GB (8-bit, 256 experts) | 100.3 GB (4-bit, 512 experts) | 100.3 GB |
| **Speed** | | | |
| Median generation speed (all cells) | **149.4 tok/s** | 114.1 tok/s | 123.9 tok/s |
| Decode probe (raw API) | **165.0 tok/s** | 134.3 tok/s | 137.5 tok/s |
| Prefill, 8K-token prompt (raw API) | **5,793 tok/s** | 2,183 tok/s | 2,315 tok/s |
| Time to first token, median (raw API) | **0.84 s** | 2.32 s | 2.33 s |
| **Quality** | | | |
| Tetris (6 harnesses) | 100 | 100 | 100 |
| HumanEval — raw · raw+ · pi | 92 · 94 · 94 | 92 · 96 · 98 | 96 · 95 · 0 |
| HumanEval — mean of 6 harnesses | 47 | 96 | 80 |
| MMLU — mean of 6 harnesses | 88 | 96 | 85 |
| **Power** | | | |
| Energy per generated token, median | **0.41 J** | 0.60 J | 0.72 J |
| Average chip power while generating, median | **50.2 W** | 52.5 W | 54.6 W |
| Energy for all 30 cells | 92.9 Wh | **76.7 Wh** | 89.4 Wh |
| Tokens generated, all 30 cells | 841 K | 423 K | 404 K |

**What the numbers say**

- **Speed.** On the same engine, Qwen4 generates 20–30% faster, pre-fills
  ~2.5× faster and returns its first token in under a second, with weights
  ~40% smaller on disk.
- **Quality.** Level on Tetris; HumanEval through the raw API and raw+ is on
  par. The low HumanEval mean comes from three agent cells at High thinking:
  opencode returned an empty response, Aider's reply had no parseable code,
  and hart reached the 45-minute limit. MMLU is 8 points below Flash-Next at
  Medium.
- **Power.** Qwen4 uses 32–43% less energy per token at slightly lower chip
  power. High thinking generated about twice as many tokens, so the 30 cells
  used about as much energy in total as Flash-Next (93 Wh against 77–89 Wh).

**Caveats**

- **Not a matched pair yet.** Qwen4 ran at High thinking (the model's
  default) with a 15-minute task limit (45 minutes for HumanEval); Flash-Next
  ran at Low and Medium with 30 minutes. A Qwen4 run at Low and Medium is
  next.
- **OMLX only.** It is the one engine here that loads Qwen4 with MTP today.
  MLX-VLM has no Qwen4 MTP drafter yet; MLX-Serve and llama.cpp builds are
  being set up; MTPLX has no Qwen4 build. The full engine comparison, single
  user and 5 parallel users, will be added here.
- **Different quantization.** 8-bit against 4-bit — each is the MTP build
  the engine loads.
- One Mac, one run per cell.

The Qwen4 batch also ran the Markdown and Agent console tasks; they are left
out above because the Flash-Next baseline does not include them.
