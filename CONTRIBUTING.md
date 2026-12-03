# Contributing to benchtest

Thanks for helping make local-LLM benchmarking more honest. This guide
covers the dev workflow; for *submitting results* (no code involved), see
[Contributing results](README.md#contributing-results--run-it-on-your-mac)
in the README.

## Setup

```bash
git clone https://github.com/gitmlxbench/benchtest && cd benchtest
make setup        # prerequisites + seeds config.json
make run          # ➜ http://localhost:7090
make check        # syntax + unit tests — must be green before any PR
make lint         # ruff, with the repo's configured rule set (ruff.toml)
make prune        # delete /output artifacts no surviving run references
```

Python 3.9+ required; the backend itself is **stdlib-only** — please keep
it that way (the one pinned dependency in the tree is the MCP server's
`mcp==2.2.0`, in its own venv).

## How the code is organized

| Path | What |
|---|---|
| `server.py` | Backend: config, framework lifecycle, harness execution, metrics, HTTP API |
| `discovery.py` | Model discovery + RAM-fit scoring (HF cache, MTPLX store, GGUF) |
| `index.html` | The dashboard (single file, no build step) |
| `hart/` | The bundled agentic harness (`hart.py`, stdlib-only) |
| `qa.py` | Deterministic artifact scoring |
| `tests/test_pure.py` | Regression suite (`make check`) |

Importing `server` is **side-effect-free by design** — startup work
(directory creation, config seeding, model-set application) lives in
`_startup()`, called only from `main()`. Tests rely on this, and CI
asserts it. Don't move work back to module level.

## Conventions that came from real bugs

- Encode regression knowledge **at the fix site**: comments here explain
  *why* (e.g. the run-claim handling in `run_benchmark_batch`, the
  `models--` store-layout pitfall in discovery). When you fix a bug, leave
  a comment telling the next person what it broke.
- Add a test that fails without your fix. Route-level changes deserve a
  route test (`TestRunRoutes` spins the real handler on an ephemeral port).
- Benchmarked numbers must stay comparable: new frameworks should map the
  model set's `ctx_tokens`/`max_tokens` and the task-driven reasoning level
  (see the *Framework settings parity* table in the README), and report
  server-side metrics where the runtime exposes them.
- Validate input at the API boundary (`_validate_run`) — anything reaching
  a cell must be a known task/harness/model.

## Pull requests

1. Branch from `main`; keep the diff focused (one bug or one feature).
2. `make check` and `make lint` green; new behavior covered by a test.
3. Update docs when behavior is user-visible (`README.md`, `CONFIG.md`,
   `TROUBLESHOOTING.md`, `CHANGELOG.md`).
4. Results submissions go to `community-results/<github-user>-<machine>/`
   with a short README (chip, RAM, models, engines) and the `runs/*.json`
   files you want to publish — see
   [`community-results/README.md`](community-results/README.md).

## Reporting bugs

Open an issue with: what you ran (framework × harness × task), the relevant
`logs/<fw>-*.log` tail, `bench.log` lines for the failing cell, and the run
JSON. Cell errors are meant to be actionable — if an error string misled
you, that's a bug in the error string; tell us.
