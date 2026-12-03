<!-- PRs adding benchmark results go to community-results/<github-user>-<machine>/ -->

## What

<!-- one paragraph: bug fix / feature / results submission -->

## Why

<!-- link the issue, or describe the failure mode this prevents -->

## How it was tested

- [ ] `make check` green
- [ ] `make lint` green
- [ ] New behavior covered by a test (route-level changes get a route test)
- [ ] Docs updated where user-visible (README / CONFIG / TROUBLESHOOTING / CHANGELOG)

## For results submissions (`community-results/`) only

- [ ] Folder named `<github-user>-<machine>` (e.g. `jdoe-m4-16gb/`)
- [ ] Short README in the folder: chip, RAM, models, frameworks run
- [ ] Run JSONs copied from `runs/` verbatim (no hand edits)
- [ ] Manifest format matches [`results/`](results/)
