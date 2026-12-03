#!/usr/bin/env python3
"""
Repair a Hugging Face cache entry whose CURRENT revision is a partial
download, so every engine loads the complete snapshot that is still on disk.

    python3 scripts/repair_hf_snapshot.py                 # check every cached repo
    python3 scripts/repair_hf_snapshot.py org/name        # check one repo
    python3 scripts/repair_hf_snapshot.py org/name --apply

How it happens: an engine started with a repo id asks the Hub for `main`.
If the author pushed a new revision, the engine starts downloading it and
moves refs/main to it; stop the engine mid-pull and the cache's current
revision is a snapshot with only some weight shards. OMLX then skips the
model, and mlx-vlm / huggingface_hub load the broken snapshot.

--apply:
  * moves the partial snapshot to <hf cache>/_benchtest_quarantine/<repo>/<rev>
    (nothing is deleted — remove it yourself once runs work)
  * points refs/main back at the newest COMPLETE snapshot
    (the old value is kept in refs/main.benchtest-bak)

To get the NEW revision instead, finish the download: `hf download org/name`.
Stdlib only.
"""

import argparse
import os
import shutil
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import discovery  # noqa: E402


def repos(arg):
    if arg:
        return [arg]
    out = []
    if os.path.isdir(discovery.HF_CACHE):
        for e in sorted(os.listdir(discovery.HF_CACHE)):
            if e.startswith("models--"):
                out.append(e[len("models--"):].replace("--", "/", 1))
    return out


def repair(repo, issue):
    entry = discovery.cache_dirname(repo)
    rev = os.path.basename(issue["ref"])
    q = os.path.join(discovery.HF_CACHE, "_benchtest_quarantine",
                     repo.replace("/", "--"))
    os.makedirs(q, exist_ok=True)
    shutil.move(issue["ref"], os.path.join(q, rev))
    ref = os.path.join(entry, "refs", "main")
    shutil.copy2(ref, ref + ".benchtest-bak")
    with open(ref, "w", encoding="utf-8") as f:
        f.write(os.path.basename(issue["complete"]))
    print(f"  repaired: partial {rev[:12]} -> {os.path.join(q, rev)}")
    print(f"            refs/main -> {os.path.basename(issue['complete'])[:12]}"
          f" (old value in refs/main.benchtest-bak)")


def main():
    ap = argparse.ArgumentParser(description="Repair partial HF-cache revisions")
    ap.add_argument("repo", nargs="?", help="org/name (default: every cached repo)")
    ap.add_argument("--apply", action="store_true")
    a = ap.parse_args()
    found = 0
    for repo in repos(a.repo):
        issue = discovery.ref_snapshot_issue(repo)
        if not issue:
            continue
        found += 1
        rev = os.path.basename(issue["ref"])[:12]
        if not issue["complete"]:
            print(f"{repo}: current revision {rev} is partial "
                  f"({issue['files']} files) and no complete snapshot exists "
                  f"— finish it with: hf download {repo}")
            continue
        print(f"{repo}: current revision {rev} is partial ({issue['files']} "
              f"files); complete snapshot "
              f"{os.path.basename(issue['complete'])[:12]} is on disk")
        if a.apply:
            repair(repo, issue)
    if not found:
        print("No partial current revisions found.")
    elif not a.apply:
        print("\nDry run. Stop the engines, then re-run with --apply.")


if __name__ == "__main__":
    main()
