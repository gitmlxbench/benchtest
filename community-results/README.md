# Community results

Result bundles from benchtest users. Every bundle here becomes a row on the
public leaderboard, rebuilt automatically on each merge
(`scripts/build_leaderboard.py`, published by `.github/workflows/leaderboard.yml`).

## Add your Mac

1. Run benchtest. A **Quick run** (about 15 minutes) is a fine first entry; a
   full run or a **Sweep users** run adds more.
2. Open **Previous results**, find the run and click **Share**. That saves a
   `benchtest-…json` result bundle.
3. Put the file in a folder named `<github-user>-<machine>`, for example
   `jdoe-m4max-128gb/`, and open a pull request.

## What a bundle contains

- The chip, RAM and macOS version.
- Each engine's name, version and model, and the exact command that
  started it.
- The run settings: single or parallel users, context per user, reasoning
  level, repeats, seeds.
- Every cell's speed numbers (tok/s, TTFT, prompt processing, energy when
  measured) and graded scores.

It contains **no model output, file paths or user names**: paths are
rewritten to `~`, and outputs stay on your Mac.

Each bundle carries a sha256 of its content. The leaderboard build skips a
bundle whose content no longer matches, so please submit files unedited.

## Comparing fairly

Results compare best like for like: same harness, same user count, same
context. The leaderboard has filters for each. Small Macs benchmarking
smaller quants are valid and useful entries. How every score is graded,
and the tests that prove the graders, is in `METHODOLOGY.md`.

## Reported results (no bundle yet)

Results that benchtest users shared elsewhere, as they reported them. They
are not on the leaderboard and were not checked against a bundle; if you
are the author, a **Share** bundle in a pull request puts your run on the
leaderboard.

### Qwen4-35B-A3B oQ6e-mtp on a 64 GB M5 Pro (2026-12-05, via Reddit)

MacBook Pro M5 Pro, 64 GB · macOS 26.7.3 · OMLX 0.8.5 with Lightning MTP ·
`Qwen4-35B-A3B-oQ6e-mtp` · benchtest 2.0.0 (commit `2db290f`) · raw API,
single user, High thinking, temperature 0.7 · one run per test.

| Test | Generation speed | Prefill | TTFT | Chip power | Energy per token | Result |
|---|---|---|---|---|---|---|
| Decode probe | 98.6 tok/s (engine: 98.2) | — | 0.238 s | 30.3 W | 0.309 J | 1,200 / 1,200 lines, 5,006 tokens in 51.0 s |
| Prefill probe | — | 2,476 tok/s (engine: 2,081) | 4.318 s | 44.0 W | — | passed |
| MMLU | 85.8 tok/s | — | — | 30.4 W | 0.372 J | 87.5% (35 / 40), 44.3 s |

No cell was truncated. For reference, the 128 GB M5 Max with the 8-bit
oQ8e-mtp build scored 88 on MMLU through the raw API at High thinking
(see [COMPARISONS.md](../COMPARISONS.md)): the 6-bit build on a 64 GB M5 Pro
matches it on quality at about 60% of the decode speed, 43% of the prefill
speed and about 40% less chip power (30 W against 50 W). Different quantization and hardware, so not a like-for-like
comparison.

**Update, 2026-12-10: re-run with the updated MTP head, now on the
leaderboard.** The same author replaced the checkpoint's three shards that
the model's 7 December update changed (04, 05 and 10; per the model's README
only the MTP head changed), kept the same Mac, OMLX 0.8.5 and benchtest
commit, ran each test three times, and submitted all nine runs as bundles
in [`stubrown72-m5pro-64gb/`](stubrown72-m5pro-64gb/).

| Test | Original MTP head (1 run, above) | Updated MTP head (3 runs) |
|---|---|---|
| Decode probe | 98.6 tok/s · 30.3 W · 0.309 J/token · 51.0 s | **129.8 tok/s** (128.9, 129.6, 130.8) · 33.4 W · **0.257 J/token** · 38.4 s |
| Prefill probe | 2,476 tok/s · TTFT 4.32 s | 2,552 tok/s · TTFT 4.19 s |
| MMLU | 87.5% | 90%, 77.5%, 85% |

Every decode run wrote all 1,200 lines. Decode is about 32% faster at about
17% less energy per token; prefill barely moves, as expected when only the
MTP head changed. The 77.5% MMLU run produced 196 tokens against 6,440 and
4,295 in the other two: benchtest sends all 40 questions as one request, so
in that run the model answered the whole cell without reasoning, despite the
same High setting. Read MMLU on this Mac as 85–90% when it reasons. The
M5 Max re-run on the updated head (with OMLX 0.8.6rc2) decodes at 223 tok/s
— see [COMPARISONS.md](../COMPARISONS.md) — so this 64 GB M5 Pro on OMLX
0.8.5 is at about 58% of it. Different quantization and OMLX version, so not
a like-for-like comparison.
