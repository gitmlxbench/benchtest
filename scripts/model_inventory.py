#!/usr/bin/env python3
"""
Model inventory: every model on this Mac's disk, how big it is, and whether
benchtest still uses it.

    python3 scripts/model_inventory.py            # table
    python3 scripts/model_inventory.py --json     # machine-readable
    make models                                   # same as the first line

Scans the stores engines load from:
  - Hugging Face hub cache  (~/.cache/huggingface/hub — HF_HUB_CACHE/HF_HOME honored)
  - MTPLX legacy store      (~/.mtplx/models)
  - OMLX model dir          (~/.omlx/models)
  - llama.cpp download cache (~/.cache/llama.cpp)

and marks each model as
  ACTIVE     selected for an engine in config.json right now
  IN-SET     listed in one of config.json's model_sets
  BENCHED    used by at least one saved run in runs/ (last date shown)
  DUPLICATE  the same repo also exists in another store (MTPLX store + HF cache)
  HELPER     a draft head an engine config references, or a sub-1 GB
             MTP/draft artifact (check before deleting)
  UNUSED     none of the above — a deletion candidate

Read-only: nothing is deleted. Stdlib only.
"""

import argparse
import glob
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import discovery  # noqa: E402

GB = 1024 ** 3
STORES = {
    "hf": discovery.HF_CACHE,
    "mtplx-legacy": discovery.MTPLX_MODELS,
    "omlx": os.path.expanduser("~/.omlx/models"),
    "llama.cpp": os.path.expanduser("~/.cache/llama.cpp"),
}


def du(path):
    """Bytes on disk under path. Symlinks are NOT followed (HF snapshots
    symlink into blobs/ — the blobs are counted once at the repo level)."""
    total = 0
    for dirpath, _dirs, files in os.walk(path):
        for fn in files:
            fp = os.path.join(dirpath, fn)
            try:
                if not os.path.islink(fp):
                    total += os.path.getsize(fp)
            except OSError:
                pass
    return total


def norm(model_id):
    """Comparable key: org/name, case-folded, quant tag and models-- prefix
    stripped, '--' treated as '/'."""
    m = (model_id or "").split(":")[0]
    if m.startswith("models--"):
        m = m[len("models--"):]
    return m.replace("--", "/").strip("/").lower()


def short(model_id):
    return norm(model_id).split("/")[-1]


def scan():
    out = []
    hf = STORES["hf"]
    if os.path.isdir(hf):
        for e in sorted(os.listdir(hf)):
            if not e.startswith("models--"):
                continue
            d = os.path.join(hf, e)
            repo = e[len("models--"):].replace("--", "/")
            snaps = glob.glob(os.path.join(d, "snapshots", "*"))
            out.append({"store": "hf", "id": repo, "path": d,
                        "bytes": du(d),
                        "mtplx_snapshot": any(
                            os.path.isfile(os.path.join(s, discovery.MTPLX_MARKER))
                            for s in snaps)})
    for store in ("mtplx-legacy", "omlx"):
        root = STORES[store]
        if not os.path.isdir(root):
            continue
        for e in sorted(os.listdir(root)):
            d = os.path.join(root, e)
            if not os.path.isdir(d) or e.startswith((".", "_")):
                continue
            if os.path.islink(d):
                out.append({"store": store, "id": e.replace("--", "/"),
                            "path": d, "bytes": 0,
                            "symlink_to": os.path.realpath(d)})
                continue
            repo = e
            src = os.path.join(d, discovery.MTPLX_MARKER)
            if os.path.isfile(src):
                try:
                    with open(src, encoding="utf-8") as f:
                        repo = json.load(f).get("repo_id") or e
                except (OSError, json.JSONDecodeError):
                    pass
            out.append({"store": store, "id": repo.replace("--", "/")
                        if "/" not in repo else repo, "path": d,
                        "bytes": du(d)})
    lc = STORES["llama.cpp"]
    if os.path.isdir(lc):
        for fp in sorted(glob.glob(os.path.join(lc, "*.gguf"))):
            out.append({"store": "llama.cpp", "id": os.path.basename(fp),
                        "path": fp, "bytes": os.path.getsize(fp)})
    return out


def references():
    """(active, in_sets, helpers, benched{key: last_run_date})"""
    active, in_sets, helpers, benched = set(), set(), set(), {}
    cfgp = os.path.join(ROOT, "config.json")
    if os.path.isfile(cfgp):
        with open(cfgp, encoding="utf-8") as f:
            cfg = json.load(f)
        for fw in (cfg.get("frameworks") or {}).values():
            if fw.get("model") and fw.get("model_available", True):
                active.add(norm(fw["model"]))
            for k in ("repo", "draft_model"):
                if fw.get(k):
                    (helpers if k == "draft_model" else active).add(norm(fw[k]))
        for s in (cfg.get("model_sets") or {}).values():
            for m in (s.get("models") or {}).values():
                in_sets.add(norm(m))
    for fp in sorted(glob.glob(os.path.join(ROOT, "runs", "*.json"))):
        try:
            with open(fp, encoding="utf-8") as f:
                d = json.load(f)
        except (OSError, json.JSONDecodeError):
            continue
        date = os.path.basename(fp)[:8]
        for fwc in (d.get("frameworks") or {}).values():
            m = fwc.get("model")
            if m:
                benched[norm(m)] = max(benched.get(norm(m), ""), date)
    return active, in_sets, helpers, benched


def match(key, pool):
    """Exact org/name match, or name-only match (OMLX/MTPLX ids often drop
    the org or use org--name)."""
    if key in pool:
        return key
    s = key.split("/")[-1]
    for p in pool:
        if p.split("/")[-1] == s:
            return p
    return None


def classify(models):
    active, in_sets, helpers, benched = references()
    by_short = {}
    for m in models:
        by_short.setdefault(short(m["id"]), []).append(m)
    for m in models:
        k = norm(m["id"])
        tags = []
        if m.get("symlink_to"):
            tags.append("LINK")
        if match(k, active):
            tags.append("ACTIVE")
        if match(k, in_sets):
            tags.append("IN-SET")
        hit = match(k, benched)
        if hit:
            tags.append("BENCHED")
            m["last_run"] = benched[hit]
        small_helper = (m["bytes"] and m["bytes"] < GB and any(
            t in k for t in ("mtp", "draft", "dflash", "eagle")))
        if match(k, helpers) or small_helper:
            tags.append("HELPER")
        stores = {x["store"] for x in by_short[short(m["id"])]
                  if not x.get("symlink_to")}
        if len(stores) > 1 and not m.get("symlink_to"):
            tags.append("DUPLICATE")
        if not tags or tags == ["DUPLICATE"]:
            tags.append("UNUSED")
        m["tags"] = tags
    return models


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()
    models = classify(scan())
    if args.json:
        print(json.dumps(models, indent=2))
        return
    if not models:
        print("No models found in:", ", ".join(STORES.values()))
        return
    print(f"{'STATUS':26} {'SIZE':>8}  {'STORE':13} MODEL")
    unused = 0
    for m in sorted(models, key=lambda x: ("UNUSED" not in x["tags"],
                                           -x["bytes"])):
        gb = m["bytes"] / GB
        if "UNUSED" in m["tags"]:
            unused += m["bytes"]
        tag = ",".join(m["tags"])
        extra = f"  (last run {m['last_run']})" if m.get("last_run") else ""
        if m.get("symlink_to"):
            extra = f"  -> {m['symlink_to']}"
        print(f"{tag:26} {gb:7.1f}G  {m['store']:13} {m['id']}{extra}")
        print(f"{'':26} {'':8}  {'':13} {m['path']}")
    print(f"\nUNUSED total: {unused / GB:.1f} GB  "
          "(review, then delete with Finder or `rm -rf <path>`; "
          "for HF-cache repos `hf cache delete` also works)")
    dups = [m for m in models if "DUPLICATE" in m["tags"]
            and m["store"] == "mtplx-legacy"]
    if dups:
        print("DUPLICATE copies in the MTPLX store can be folded into the HF "
              "cache with: python3 scripts/migrate_mtplx_to_hf_cache.py")


if __name__ == "__main__":
    main()
