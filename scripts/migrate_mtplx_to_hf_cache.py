#!/usr/bin/env python3
"""
Move MTPLX's models into the Hugging Face cache so every engine reads from
ONE folder (~/.cache/huggingface/hub).

    python3 scripts/migrate_mtplx_to_hf_cache.py            # dry run: show the plan
    python3 scripts/migrate_mtplx_to_hf_cache.py --apply    # do it

For each model directory in ~/.mtplx/models:

  * the repo is NOT in the HF cache yet
      -> moved to ~/.cache/huggingface/hub/models--<org>--<name>/snapshots/mtplx-store/
         (a rename on the same disk: instant, no extra space)
  * the SAME files are already in the HF cache (e.g. you also downloaded the
    repo for MLX-VLM / MLX-Serve)
      -> the MTPLX copy is a duplicate; it is moved aside to
         ~/.mtplx/_migrated_duplicates/<name> for you to delete after a test run
  * the HF cache has the repo but MTPLX's copy holds extra files (n-gram
    table, draft sidecar ...)
      -> moved to .../snapshots/mtplx-store/ next to the hub snapshot; MLX
         engines keep loading the hub snapshot, MTPLX loads mtplx-store

A repo moved in whole also gets refs/main pointing at mtplx-store, so engines
that load by repo id (MLX-VLM) find it in the cache instead of downloading it.

Every moved model leaves a symlink at its old ~/.mtplx/models/<name> path, so
`mtplx serve --model <org/name>` keeps working exactly as before, and the
benchmark passes MTPLX the HF-cache path directly ({mtplx_model}).

With --apply the script also switches config.json's MTPLX start command from
{repo} to {mtplx_model} (a backup is written to config.json.bak).

Nothing is deleted. Stdlib only.
"""

import argparse
import json
import os
import shutil
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import discovery  # noqa: E402

GB = 1024 ** 3


def repo_of(d, entry):
    src = os.path.join(d, discovery.MTPLX_MARKER)
    if os.path.isfile(src):
        try:
            with open(src, encoding="utf-8") as f:
                rid = json.load(f).get("repo_id")
            if rid:
                return rid
        except (OSError, json.JSONDecodeError):
            pass
    name = entry[len("models--"):] if entry.startswith("models--") else entry
    return name.replace("--", "/", 1)


def files_of(d):
    """{relative path: size} of real files (symlinks resolved)."""
    out = {}
    for dirpath, _dirs, files in os.walk(d):
        for fn in files:
            fp = os.path.join(dirpath, fn)
            try:
                out[os.path.relpath(fp, d)] = os.path.getsize(fp)
            except OSError:
                pass
    return out


def plan():
    store = discovery.MTPLX_MODELS
    if not os.path.isdir(store):
        return []
    steps = []
    for entry in sorted(os.listdir(store)):
        d = os.path.join(store, entry)
        if not os.path.isdir(d) or os.path.islink(d) or entry.startswith(("_", ".")):
            continue
        repo = repo_of(d, entry)
        cache_entry = os.path.join(discovery.HF_CACHE,
                                   "models--" + repo.replace("/", "--"))
        target = os.path.join(cache_entry, "snapshots", "mtplx-store")
        mine = files_of(d)
        size = sum(mine.values())
        hub = discovery.pick_snapshot(cache_entry) if os.path.isdir(cache_entry) else None
        if hub and not os.path.isfile(os.path.join(hub, discovery.MTPLX_MARKER)):
            theirs = files_of(hub)
            extra = {k: v for k, v in mine.items()
                     if k != discovery.MTPLX_MARKER and theirs.get(k) != v}
            if not extra:
                steps.append({"kind": "duplicate", "repo": repo, "src": d,
                              "link_to": hub, "bytes": size,
                              "aside": os.path.join(store, "_migrated_duplicates", entry)})
                continue
            steps.append({"kind": "move-extra", "repo": repo, "src": d,
                          "dst": target, "bytes": size,
                          "extra": sorted(extra)[:5]})
            continue
        if os.path.exists(target):
            steps.append({"kind": "skip", "repo": repo, "src": d,
                          "why": f"{target} already exists"})
            continue
        steps.append({"kind": "move", "repo": repo, "src": d, "dst": target,
                      "bytes": size})
    return steps


def _move(src, dst):
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    try:
        os.rename(src, dst)                 # same volume: instant
    except OSError:
        print(f"    (different volume — copying {src} -> {dst}; needs free space)")
        shutil.move(src, dst)


def apply_steps(steps):
    for s in steps:
        if s["kind"] in ("move", "move-extra"):
            print(f"  moving  {s['src']}\n      ->  {s['dst']}")
            _move(s["src"], s["dst"])
            # the migrated snapshot must carry the marker so discovery knows
            # MTPLX owns it (and MLX engines skip it)
            mk = os.path.join(s["dst"], discovery.MTPLX_MARKER)
            if not os.path.isfile(mk):
                with open(mk, "w", encoding="utf-8") as f:
                    json.dump({"repo_id": s["repo"], "migrated": True}, f)
            os.symlink(s["dst"], s["src"])
            # a repo moved in whole has no Hub revision pointer: point
            # refs/main at the moved snapshot so engines that load by repo id
            # (MLX-VLM) find it offline instead of downloading the repo
            if s["kind"] == "move":
                refs = os.path.join(os.path.dirname(os.path.dirname(s["dst"])),
                                    "refs")
                main = os.path.join(refs, "main")
                if not os.path.exists(main):
                    os.makedirs(refs, exist_ok=True)
                    with open(main, "w", encoding="utf-8") as f:
                        f.write(os.path.basename(s["dst"]))
        elif s["kind"] == "duplicate":
            print(f"  duplicate {s['src']}\n      ->  aside: {s['aside']}")
            _move(s["src"], s["aside"])
            os.symlink(s["link_to"], s["src"])


def update_config():
    p = os.path.join(ROOT, "config.json")
    if not os.path.isfile(p):
        return
    with open(p, encoding="utf-8") as f:
        cfg = json.load(f)
    fw = (cfg.get("frameworks") or {}).get("mtplx") or {}
    cmd = fw.get("start_cmd") or []
    if "{repo}" not in cmd:
        return
    shutil.copy2(p, p + ".bak")
    fw["start_cmd"] = ["{mtplx_model}" if a == "{repo}" else a for a in cmd]
    with open(p, "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2)
    print("  config.json: MTPLX --model now uses {mtplx_model} "
          "(backup: config.json.bak)")


def main():
    ap = argparse.ArgumentParser(description="Move MTPLX models into the HF cache")
    ap.add_argument("--apply", action="store_true", help="perform the plan")
    args = ap.parse_args()
    steps = plan()
    if not steps:
        print(f"Nothing to migrate in {discovery.MTPLX_MODELS} — MTPLX already "
              f"reads from {discovery.HF_CACHE}.")
        if args.apply:
            update_config()
        return
    print(f"HF cache : {discovery.HF_CACHE}\nMTPLX    : {discovery.MTPLX_MODELS}\n")
    for s in steps:
        gb = s.get("bytes", 0) / GB
        if s["kind"] == "move":
            print(f"MOVE       {gb:6.1f} GB  {s['repo']}")
        elif s["kind"] == "move-extra":
            print(f"MOVE+KEEP  {gb:6.1f} GB  {s['repo']}  (HF cache has the hub "
                  f"download; MTPLX copy has extra files: {', '.join(s['extra'])})")
        elif s["kind"] == "duplicate":
            print(f"DUPLICATE  {gb:6.1f} GB  {s['repo']}  (identical to "
                  f"{s['link_to']}) — moved aside, delete after a test run")
        else:
            print(f"SKIP                {s['repo']}  ({s['why']})")
    if not args.apply:
        print("\nDry run. Stop MTPLX (and the benchmark) first, then re-run "
              "with --apply.")
        return
    print()
    apply_steps(steps)
    update_config()
    print("\nDone. Verify: start benchtest, pick the MTPLX model, press "
          "Validate, run one task.\nIf MTPLX refuses a path for --model, set "
          "its start_cmd back to {repo}: the symlinks keep that working.")


if __name__ == "__main__":
    main()
