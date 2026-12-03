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
