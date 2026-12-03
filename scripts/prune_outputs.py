#!/usr/bin/env python3
"""Delete /output artifacts that no surviving run JSON references.

Safe to run any time — it only removes files nothing points at, and the
same reference-counting rule the DELETE /api/runs/<name> route applies.

    python3 scripts/prune_outputs.py          (or: make prune)
"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import server  # noqa: E402  (import is side-effect-free)

if __name__ == "__main__":
    removed = server.prune_orphan_outputs()
    print(f"pruned {removed} orphaned output file(s) from {server.OUTPUT_DIR}")
