#!/usr/bin/env python3
"""
Model discovery & compatibility scoring for benchtest.

Two discovery sources per framework:
  1. served — the framework's live /v1/models (authoritative while it runs)
  2. local  — repos already in the Hugging Face cache (serve-ready, no download)

Every candidate is scored for compatibility with the benchmark:
  RAM fit (weights + KV-cache headroom), context window vs the configured
  window, local availability, and MTP draft availability for speculative
  decoding. The UI uses this to let users pick a model per framework.

Stdlib only.
"""

import glob
import json
import os
import re
import subprocess
import urllib.request

def _hf_cache_root():
    """The Hugging Face hub cache, honoring the same env vars the hub
    library does (HF_HUB_CACHE, then HF_HOME/hub)."""
    if os.environ.get("HF_HUB_CACHE"):
        return os.path.expanduser(os.environ["HF_HUB_CACHE"])
    if os.environ.get("HF_HOME"):
        return os.path.join(os.path.expanduser(os.environ["HF_HOME"]), "hub")
    return os.path.expanduser("~/.cache/huggingface/hub")


# ONE model folder for every engine: the Hugging Face hub cache.
HF_CACHE = _hf_cache_root()
# Legacy: MTPLX's own store. v2 reads MTPLX models from the HF cache
# (scripts/migrate_mtplx_to_hf_cache.py moves them); this path is only a
# read-only fallback for models that have not been migrated yet.
MTPLX_MODELS = os.path.expanduser(
    os.environ.get("MTPLX_MODELS_DIR", "~/.mtplx/models"))
# Marker MTPLX writes next to the weights it pulls; a snapshot carrying it
# (or a repo named *MTPLX*) is MTPLX-format and servable by MTPLX.
MTPLX_MARKER = ".mtplx-source.json"
_GB = 1073741824
# Weights + KV cache + engine overhead: 25% headroom over raw weight size.
RAM_HEADROOM = 1.25


def _get_json(url, timeout=4):
    try:
        with urllib.request.urlopen(url, timeout=timeout) as r:
            return json.loads(r.read())
    except Exception:
        return None


def cache_dirname(model_id):
    """Resolve an HF-cache directory for a model id. Handles both id styles:
    repo ids ("org/name") and cache-style ids ("org--name" as served by OMLX),
    plus llama.cpp quant tags ("org/name:Q8_0" — the tag is not part of the
    cache dir name). Returns the directory path or None."""
    candidates = []
    if "/" in model_id:
        candidates.append("models--" + model_id.replace("/", "--"))
    candidates.append("models--" + model_id)
    if ":" in model_id:
        base = model_id.rsplit(":", 1)[0]
        candidates.append("models--" + base.replace("/", "--")
                          if "/" in base else "models--" + base)
    for c in candidates:
        d = os.path.join(HF_CACHE, c)
        if os.path.isdir(d):
            return d
    return None


# Any of these means the snapshot can be served: an engine cannot start
# without a tokenizer, which is exactly what the partial download was missing.
TOKENIZER_NAMES = ("tokenizer.json", "tokenizer_config.json",
                   "tokenizer.model", "vocab.json", "merges.txt")


def snapshot_complete(snap):
    """True only if the snapshot can actually be served: config.json, a
    tokenizer, and every weight shard its index references (or a single
    non-empty `model.safetensors` when there is no index).

    A fetch killed mid-download leaves a snapshot with a handful of shards and
    no tokenizer, and because snapshot ids are content hashes the new partial
    one sorts AFTER the complete older one — so a plain newest-snapshot pick
    hands the engine a broken model dir."""
    try:
        names = set(os.listdir(snap))
        if "config.json" not in names:
            return False
        if not any(n in names for n in TOKENIZER_NAMES):
            return False
        if "model.safetensors.index.json" in names:
            with open(os.path.join(snap, "model.safetensors.index.json"),
                      encoding="utf-8") as f:
                want = set((json.load(f).get("weight_map") or {}).values())
            return bool(want) and all(n in names for n in want)
        return ("model.safetensors" in names
                and os.path.getsize(os.path.join(snap, "model.safetensors")) > 0)
    except (OSError, ValueError):
        return False


def incomplete_snapshots(model_id):
    """Newest-first list of cached snapshots that are NOT servable, as
    (path, files_present). Lets the caller name the partial download instead
    of letting the engine fail on it."""
    d = cache_dirname(model_id)
    if not d:
        return []
    out = []
    for snap in sorted(glob.glob(os.path.join(d, "snapshots", "*")),
                       reverse=True):
        if not snapshot_complete(snap):
            try:
                n = len(os.listdir(snap))
            except OSError:
                n = 0
            out.append((snap.rstrip("/"), n))
    return out


def _is_mtplx_snapshot(snap):
    return os.path.isfile(os.path.join(snap, MTPLX_MARKER))


def snapshot_dir(model_id):
    """Newest SERVE-READY snapshot dir inside the cache entry (CLI --model
    flags need a real path; repo names only work as request ids). A partial
    download does not qualify — see snapshot_complete. Snapshots migrated
    from the MTPLX store (they carry MTPLX_MARKER plus SSD-streamed extras
    such as the n-gram table) are only used when nothing else exists, so
    MLX engines keep loading the plain hub download. Falls back to the
    newest when nothing cached is complete, so the caller's own check
    reports the real problem instead of a misleading path."""
    d = cache_dirname(model_id)
    return pick_snapshot(d) if d else None


def pick_snapshot(cache_entry):
    """snapshot_dir's rule applied to one models--org--name directory
    (used for folders other than the default HF cache too)."""
    hits = sorted(glob.glob(os.path.join(cache_entry, "snapshots", "*")))
    if not hits:
        return None
    plain = [h for h in hits if not _is_mtplx_snapshot(h)] or hits
    for snap in reversed(plain):
        if snapshot_complete(snap):
            return snap.rstrip("/")
    return plain[-1].rstrip("/")


def ref_snapshot_issue(model_id):
    """A hub cache whose CURRENT revision is a partial download.

    When an engine is started with a repo id it asks the Hub for `main`; if
    the author has pushed a new revision it starts downloading it, moves
    refs/main to the new commit, and — if the engine is stopped mid-pull —
    leaves a snapshot with only some of the weight shards. Every engine that
    resolves the repo afterwards (OMLX's discovery, mlx-vlm, huggingface_hub
    offline mode) then sees an incomplete model, although the previous
    complete snapshot is still on disk (observed 2026-11-19: MLX-VLM pulled
    6 of 31 files of a new Flash-Next revision; OMLX then skipped the model).

    Returns {"ref": <partial snapshot>, "complete": <newest complete
    snapshot or None>, "files": n} when refs/main points at an incomplete
    snapshot, else None."""
    d = cache_dirname(model_id or "")
    if not d:
        return None
    try:
        with open(os.path.join(d, "refs", "main"), encoding="utf-8") as f:
            rev = f.read().strip()
    except OSError:
        return None
    snap = os.path.join(d, "snapshots", rev)
    if not os.path.isdir(snap) or gguf_variants(d) or snapshot_complete(snap):
        return None
    others = [h for h in sorted(glob.glob(os.path.join(d, "snapshots", "*")))
              if h.rstrip("/") != snap and snapshot_complete(h)]
    try:
        n = len(os.listdir(snap))
    except OSError:
        n = 0
    return {"ref": snap, "complete": others[-1].rstrip("/") if others else None,
            "files": n}


def offline_ready(model_id):
    """True when an engine can load this repo with HF_HUB_OFFLINE=1: it is
    cached, and the revision huggingface_hub resolves locally (refs/main) is
    complete. GGUF repos qualify when the quant file is on disk."""
    d = cache_dirname(model_id or "")
    if not d:
        return False
    if gguf_variants(d):
        return True
    try:
        with open(os.path.join(d, "refs", "main"), encoding="utf-8") as f:
            rev = f.read().strip()
    except OSError:
        return False
    return snapshot_complete(os.path.join(d, "snapshots", rev))


def mtplx_snapshot_dir(model_id):
    """The HF-cache snapshot MTPLX should load for a repo id: a snapshot
    migrated from the MTPLX store (MTPLX_MARKER) first, else the newest
    complete hub snapshot of an MTPLX-format repo. None when the repo is
    not in the HF cache."""
    d = cache_dirname(model_id)
    if not d:
        return None
    hits = sorted(glob.glob(os.path.join(d, "snapshots", "*")))
    for snap in reversed(hits):
        if _is_mtplx_snapshot(snap):
            return snap.rstrip("/")
    if "mtplx" not in (model_id or "").lower():
        return None
    for snap in reversed(hits):
        if snapshot_complete(snap):
            return snap.rstrip("/")
    return None


def legacy_mtplx_dir(model_id):
    """The model's directory in the legacy ~/.mtplx/models store (either
    org--name or models--org--name), or None."""
    if not model_id or not os.path.isdir(MTPLX_MODELS):
        return None
    for name in (model_id.replace("/", "--"),
                 "models--" + model_id.replace("/", "--")):
        d = os.path.join(MTPLX_MODELS, name)
        if os.path.isdir(d):
            return d
    return None


def mtplx_model_path(model_id):
    """Where MTPLX's weights for a repo id live: the HF cache first (the one
    shared model folder), then the legacy MTPLX store. None if neither."""
    return mtplx_snapshot_dir(model_id) or legacy_mtplx_dir(model_id)


def is_mtplx_repo(model_id, snap=None):
    """MTPLX-format: named *MTPLX* or carrying MTPLX's marker file."""
    if "mtplx" in (model_id or "").lower():
        return True
    return bool(snap and _is_mtplx_snapshot(snap))


def _snapshot_size_gb(cache_dir):
    """Largest snapshot's total size in GB (models may have several)."""
    best = 0
    for snap in glob.glob(os.path.join(cache_dir, "snapshots", "*")):
        total = 0
        for dirpath, _dirnames, filenames in os.walk(snap):
            for fn in filenames:
                try:
                    total += os.path.getsize(os.path.join(dirpath, fn))
                except OSError:
                    pass
        best = max(best, total)
    return round(best / _GB, 1) if best else None


def _context_from_cfg(cfg):
    """Context window from a config dict, when the model declares one. Checks
    the top level and the nested text_config (multimodal models nest the LM
    config there)."""
    for node in (cfg, cfg.get("text_config") or {}):
        if not isinstance(node, dict):
            continue
        for key in ("max_position_embeddings", "seq_len", "model_max_length"):
            v = node.get(key)
            if isinstance(v, int) and v > 0:
                return v
    return None


def _file_context(path):
    """Context window from a single config.json file (None if absent/invalid)."""
    if not os.path.isfile(path):
        return None
    try:
        with open(path) as f:
            return _context_from_cfg(json.load(f))
    except (OSError, json.JSONDecodeError):
        return None


def _cached_context(cache_dir):
    """Context window from the cached config.json (largest snapshot)."""
    for p in sorted(glob.glob(os.path.join(cache_dir, "snapshots", "*", "config.json"))):
        ctx = _file_context(p)
        if ctx:
            return ctx
    return None


def _dir_size_gb(d):
    """Total size of a directory tree in GB (MTPLX models have no snapshots/)."""
    total = 0
    for dirpath, _dirnames, filenames in os.walk(d):
        for fn in filenames:
            try:
                total += os.path.getsize(os.path.join(dirpath, fn))
            except OSError:
                pass
    return round(total / _GB, 1) if total else None


def normalize_key(model_id):
    """Canonical dedup key for a model id, in either style. Repo ids
    ("org/name") and cache-style ids ("org--name", as OMLX serves them) both
    map to the HF-cache directory name, so the same model de-dups across the
    served and local sources."""
    if "/" in model_id:
        return "models--" + model_id.replace("/", "--")
    return "models--" + model_id


def discover_served(port, timeout=4):
    """Live model list from a running OpenAI-compatible server."""
    data = _get_json(f"http://127.0.0.1:{port}/v1/models", timeout)
    if not data:
        return []
    out = []
    for m in data.get("data", []):
        mid = m.get("id")
        if not mid:
            continue
        out.append({
            "id": mid,
            "context_length": m.get("context_length"),
            "served": True,
            "in_cache": cache_dirname(mid) is not None,
        })
    return out


def _snapshot_complete(cache_dir):
    """True when ANY snapshot's shards match its weight index (None when no
    snapshot has an index to check). Catches half-downloaded models —
    observed twice: a 38 GB partial Speed build, and an interrupted re-
    download whose stub snapshot (index present, zero shards) HID the
    complete snapshot next to it from discovery — check every snapshot, a
    complete one anywhere means the model is usable."""
    any_index = False
    for p in sorted(glob.glob(os.path.join(cache_dir, "snapshots", "*",
                                           "model.safetensors.index.json"))):
        any_index = True
        try:
            with open(p) as f:
                index = json.load(f)
            needed = sorted(set(index.get("weight_map", {}).values()))
        except (OSError, json.JSONDecodeError, AttributeError):
            continue
        base = os.path.dirname(p)
        if all(os.path.isfile(os.path.join(base, s)) for s in needed):
            return True
    return False if any_index else None


# public aliases — server.py's extra-path scan shares these instead of
# duplicating them locally
dir_size_gb = _dir_size_gb
file_context = _file_context
cached_context = _cached_context


_GGUF_QUANT_RE = re.compile(r"[-_]((?:UD-)?(?:I?Q|BF|F)\d[A-Za-z0-9_]*)\.gguf$",
                            re.IGNORECASE)


def gguf_variants(cache_dir):
    """Runnable GGUF weight files in a cache entry, as (quant, path, size_gb).

    A GGUF-format repo (llama.cpp) stores one file per quant; the quant is
    parsed from the file name. mmproj-*.gguf are vision projectors and
    mtp-*/dflash-*.gguf are draft heads, not weights, and sub-1 GB files (LoRA adapters, stubs) are ignored. A quant
    split into shards (-00001-of-00003) is one entry whose path is the FIRST
    shard (llama.cpp loads the rest itself) and only once every shard is in
    the cache: a download in progress links each shard as it completes, and
    serving a partial set fails at load. Returns [] for non-GGUF repos."""
    snaps = sorted(glob.glob(os.path.join(cache_dir, "snapshots", "*")))
    for snap in reversed(snaps):   # newest first
        found = {}
        for dirpath, _dirnames, filenames in os.walk(snap):
            for fn in sorted(filenames):
                if not fn.lower().endswith(".gguf") or fn.lower().startswith(
                        ("mmproj", "mtp-", "dflash-")):
                    continue
                shard = re.search(r"-(\d+)-of-(\d+)\.gguf$", fn)
                stem = re.sub(r"-\d+-of-\d+(?=\.gguf$)", "", fn)
                m = _GGUF_QUANT_RE.search(stem)
                quant = m.group(1).upper() if m else "GGUF"
                p = os.path.join(dirpath, fn)
                try:
                    size = os.path.getsize(p)   # follows the blob symlink
                except OSError:
                    continue                    # link to a missing blob
                if size < _GB and not shard:
                    continue                    # adapters/stubs; a split
                    # set's first shard can be a tiny header-only file
                e = found.setdefault(quant, {"path": None, "size": 0,
                                             "have": set(), "of": 1})
                e["size"] += size
                if shard:
                    idx, of = int(shard.group(1)), int(shard.group(2))
                    e["have"].add(idx)
                    e["of"] = of
                    if idx == 1:
                        e["path"] = p
                else:
                    e["have"].add(1)
                    e["path"] = e["path"] or p
        ready = [(q, e["path"], round(e["size"] / _GB, 1))
                 for q, e in sorted(found.items())
                 if e["path"] and len(e["have"]) >= e["of"]
                 and e["size"] >= _GB]
        if found:
            return ready
    return []


def gguf_metadata(path, keys_like=("nextn", "general.name", "architecture",
                                   "block_count", "context_length")):
    """A few metadata values from a GGUF header (the first shard of a split
    model holds them all), without reading the tensors. {} on any error."""
    import struct
    sizes = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8,
             12: 8}
    fmts = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f",
            7: "<?", 10: "<Q", 11: "<q", 12: "<d"}
    out = {}
    try:
        with open(path, "rb") as f:
            if f.read(4) != b"GGUF":
                return {}
            f.read(4)                                   # version
            _nt, nkv = struct.unpack("<QQ", f.read(16))

            def string():
                n, = struct.unpack("<Q", f.read(8))
                return f.read(n).decode("utf-8", "replace")

            def value(t):
                if t == 8:
                    return string()
                if t == 9:
                    at, = struct.unpack("<I", f.read(4))
                    n, = struct.unpack("<Q", f.read(8))
                    if at == 8:
                        for _ in range(n):
                            string()
                    else:
                        f.seek(sizes[at] * n, 1)
                    return None
                return struct.unpack(fmts[t], f.read(sizes[t]))[0]

            for _ in range(min(nkv, 4096)):
                k = string()
                t, = struct.unpack("<I", f.read(4))
                v = value(t)
                if any(x in k for x in keys_like):
                    out[k] = v
    except (OSError, KeyError, struct.error):
        return {}
    return out


def gguf_has_mtp(path):
    """True when the GGUF ships multi-token-prediction (NextN) layers, which
    llama.cpp's --spec-type draft-mtp needs; a model without them fails to
    start with those flags."""
    meta = gguf_metadata(path)
    return any(k.endswith("nextn_predict_layers") and (v or 0) > 0
               for k, v in meta.items())


def _full_attention_layers(tc, layers):
    """Layers that keep a KV cache growing with context. Hybrid models
    (Qwen3.8 / Qwen3-Next style) mark the rest as linear_attention via
    layer_types or full_attention_interval — those hold a small fixed-size
    recurrent state per sequence instead, so counting them overstates KV
    memory (4x for Qwen3.8: 12 of 48 Flash-Next layers, 16 of 64 on 27B)."""
    lt = tc.get("layer_types")
    if isinstance(lt, list) and lt:
        n = sum(1 for x in lt if "full" in str(x))
        if n:
            return n
    fai = tc.get("full_attention_interval")
    if isinstance(fai, int) and fai > 1:
        return max(1, layers // fai)
    return layers


def kv_profile_from_config(cfg):
    """KV-cache bytes per token from a model config dict (fp16 K+V):
    2 x full-attention layers x num_key_value_heads x head_dim x 2 bytes.
    Returns None when the config lacks the params."""
    tc = cfg.get("text_config", cfg) if isinstance(cfg, dict) else None
    if not isinstance(tc, dict):
        return None
    layers = tc.get("num_hidden_layers")
    kvh = tc.get("num_key_value_heads")
    hd = tc.get("head_dim")
    if not hd:
        hs = tc.get("hidden_size")
        heads = tc.get("num_attention_heads")
        hd = (hs // heads) if (hs and heads) else None
    if not (layers and kvh and hd):
        return None
    return 2 * _full_attention_layers(tc, layers) * kvh * hd * 2


def model_kv_params(model_id):
    """KV-cache profile for a cached model: (kv_bytes_per_token, layers,
    kv_heads, head_dim, source) from its config.json — exact for MLX
    safetensors builds; None for GGUF repos (llama.cpp reads GGUF metadata,
    not config.json — use class estimates for those). Also checks the MTPLX
    store (~/.mtplx/models), whose builds carry a plain config.json."""
    cd = cache_dirname(model_id) or legacy_mtplx_dir(model_id)
    if not cd:
        return None
    for snap in sorted(glob.glob(os.path.join(cd, "snapshots", "*")),
                       reverse=True):
        cfgp = os.path.join(snap, "config.json")
        if not os.path.isfile(cfgp):
            continue
        try:
            with open(cfgp, encoding="utf-8") as f:
                cfg = json.load(f)
        except (OSError, json.JSONDecodeError):
            continue
        kv = kv_profile_from_config(cfg)
        if kv:
            return {"kv_bytes_per_token": kv, "layers":
                    cfg.get("num_hidden_layers") or
                    (cfg.get("text_config") or {}).get("num_hidden_layers"),
                    "source": "config.json"}
    # a bare model dir (MTPLX store layout) keeps config.json at its root
    cfgp = os.path.join(cd, "config.json")
    if os.path.isfile(cfgp):
        try:
            with open(cfgp, encoding="utf-8") as f:
                cfg = json.load(f)
            kv = kv_profile_from_config(cfg)
            if kv:
                return {"kv_bytes_per_token": kv, "layers":
                        cfg.get("num_hidden_layers") or
                        (cfg.get("text_config") or {}).get("num_hidden_layers"),
                        "source": "config.json"}
        except (OSError, json.JSONDecodeError):
            pass
    return None


def _name_tokens(model_id):
    name = (model_id or "").split(":")[0].split("/")[-1].split("--")[-1]
    return re.split(r"[-_]", name.lower())


_FAMILY_KV = {}


def _family_kv(model_id):
    """Exact KV/token borrowed from another cached build of the same base
    model (longest shared name prefix, at least 2 parts — e.g. an MTPLX or
    GGUF Qwen3.8-27B build borrows from a cached Qwen3.8-27B MLX config):
    quantization and packaging change the weights, not the attention shape."""
    if model_id in _FAMILY_KV:
        return _FAMILY_KV[model_id]
    want = _name_tokens(model_id)
    best, best_len = None, 1
    try:
        entries = os.listdir(HF_CACHE)
    except OSError:
        entries = []
    for entry in entries:
        if not entry.startswith("models--"):
            continue
        repo = entry[len("models--"):].replace("--", "/")
        toks = _name_tokens(repo)
        n = 0
        while n < min(len(want), len(toks)) and want[n] == toks[n]:
            n += 1
        if n > best_len:
            prof = model_kv_params(repo)
            if prof:
                best, best_len = prof["kv_bytes_per_token"], n
    _FAMILY_KV[model_id] = best
    return best


def kv_bytes_per_token_for(model_id, weight_gb=None):
    """Best-effort KV bytes/token for a model id. Exact from config.json
    when cached; else exact from a cached sibling build of the same model
    family; otherwise a class estimate from the weight size (27B-class
    dense ≈ 256 KiB/tok, 9-15B-class ≈ 128 KiB/tok at fp16).
    Returns (bytes, 'exact'|'family'|'estimated')."""
    prof = model_kv_params(model_id)
    if prof:
        return prof["kv_bytes_per_token"], "exact"
    fam = _family_kv(model_id)
    if fam:
        return fam, "family"
    gb = (weight_gb or 0)
    if gb >= 45:
        est = 262144 * 2      # ~70B-class
    elif gb >= 18:
        est = 262144          # 27B-class dense
    elif gb >= 9:
        est = 131072          # ~13B-class
    else:
        est = 65536           # small models
    return est, "estimated"

# quant tag at the end of a GGUF file name: …-Q8_0.gguf, …-Q4_K_M.gguf,
# …-IQ4_XS.gguf, …-BF16.gguf …

def discover_local():
    """All repos in the local HF cache, with size + context where known."""
    out = []
    if not os.path.isdir(HF_CACHE):
        return out
    for entry in sorted(os.listdir(HF_CACHE)):
        if not entry.startswith("models--"):
            continue
        d = os.path.join(HF_CACHE, entry)
        repo = entry[len("models--"):].replace("--", "/")
        # half-downloaded models (shards missing vs their weight index) must
        # not be offered as if runnable
        if _snapshot_complete(d) is False:
            continue
        # a download that never started leaves only refs/ — nothing to load
        if not glob.glob(os.path.join(d, "snapshots", "*", "*")):
            continue
        size = _snapshot_size_gb(d)
        # skip helper artifacts: draft heads / embedders are not runnable
        # language models (observed: the 0.4 GB MTP-8bit draft head was
        # selectable and produced zero-token completions)
        if size is not None and size < 1.0:
            continue
        name_l = repo.lower()
        if "draft" in name_l or name_l.endswith(("-embed", "-embedder")):
            continue
        # GGUF-format repo (llama.cpp): one candidate per quant, id extended
        # with the quant tag ("org/name:Q8_0") — the tag is what llama.cpp's
        # -hf spec expects. MLX/MTPLX runtimes cannot load these files.
        variants = gguf_variants(d)
        if variants:
            for quant, path, gb in variants:
                out.append({
                    "id": f"{repo}:{quant}",
                    "gguf_path": path,
                    "served": False,
                    "in_cache": True,
                    "size_gb": gb,
                    "context_length": None,
                    "moe": False, "moe_detail": "",
                })
            continue
        snaps = sorted(glob.glob(os.path.join(d, "snapshots", "*")))
        out.append({
            "id": repo,
            "served": False,
            "in_cache": True,
            "size_gb": size,
            "context_length": _cached_context(d),
            "moe": _cached_moe(d)[0],
            "moe_detail": _cached_moe(d)[1],
            "mtplx_format": any(is_mtplx_repo(repo, sn) for sn in snaps)
                            or is_mtplx_repo(repo),
        })
    return out


def discover_mtplx():
    """Models still in the LEGACY MTPLX store (~/.mtplx/models) — v2 reads
    MTPLX models from the HF cache; run scripts/migrate_mtplx_to_hf_cache.py
    to move them. Each dir is a cache-style name (org--name) holding the
    weights plus .mtplx-source.json (the original repo_id) and config.json
    (context). Entries that are symlinks back into the HF cache (left by the
    migration) are skipped — discover_local already lists those."""
    out = []
    if not os.path.isdir(MTPLX_MODELS):
        return out
    hf_real = os.path.realpath(HF_CACHE)
    for entry in sorted(os.listdir(MTPLX_MODELS)):
        d = os.path.join(MTPLX_MODELS, entry)
        if not os.path.isdir(d):
            continue
        if entry.startswith(("_", ".")):
            continue   # _migrated_duplicates/ etc.
        if os.path.islink(d) and os.path.realpath(d).startswith(hf_real):
            continue
        repo = None
        src = os.path.join(d, ".mtplx-source.json")
        if os.path.isfile(src):
            try:
                with open(src) as f:
                    repo = json.load(f).get("repo_id")
            except (OSError, json.JSONDecodeError):
                pass
        if not repo:
            # store dirs may be cache-style (org--name) or HF-cache-style
            # (models--org--name, as mtplx pull creates) — parse both
            stripped = entry[len("models--"):] if entry.startswith("models--") else entry
            repo = stripped.replace("--", "/")
        out.append({
            "id": repo,
            "source": "mtplx",
            "served": False,
            "in_cache": True,
            "size_gb": _dir_size_gb(d),
            "context_length": _file_context(os.path.join(d, "config.json")),
        })
    return out


def mtp_draft_for(model_id, local_ids):
    """Heuristic: a cached MTP draft matching the base model (speculative
    decoding). Returns the draft repo id or None."""
    base = model_id.split("/")[-1]
    for lid in local_ids:
        short = lid.split("/")[-1]
        if short != base and short.startswith(base) and "mtp" in short.lower():
            return lid
    return None



def machine_profile():
    """What THIS machine can run: chip name, total RAM and the practical
    Metal wired-limit estimate for model + KV residency. Deliberately
    machine-independent: verdicts scale from a 36 GB M1 to a 512 GB studio
    because every verdict is computed against the detected ceiling."""
    chip, total_gb = "Apple Silicon", None
    try:
        chip = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"],
                              capture_output=True, text=True, timeout=5
                              ).stdout.strip() or chip
        total_gb = round(int(subprocess.run(["sysctl", "-n", "hw.memsize"],
                                            capture_output=True, text=True,
                                            timeout=5).stdout.strip()) / _GB, 1)
    except (OSError, ValueError, subprocess.TimeoutExpired):
        pass
    if not total_gb:
        return {"chip": chip, "total_gb": None, "usable_gb": None}
    # macOS wired-limit defaults: ~75% of RAM on small machines, rising with
    # capacity (observed: 121.6 GB on a 128 GB M5 Max). Estimate, not gospel.
    frac = 0.95 if total_gb >= 64 else (0.85 if total_gb >= 48 else 0.75)
    return {"chip": chip, "total_gb": total_gb,
            "usable_gb": round(total_gb * frac, 1),
            "note": "usable = estimated Metal wired limit for model + KV"}


_QUANT_TOKENS = re.compile(
    r"(?i)(\d+bit|\d+bit-?mlx|oq\d+e?|bf16|fp16|fp8|int\d+|mlx|mlxl|mtp|optimized|"
    r"instruct|it\b|speed|quality|bare|gguf|exl\d|nvfp4|gsq|rcq|heretic|uncensored|"
    r"turbo|splash|draft|snapshot\d*)")


def family_for(model_id):
    """Base family name: the model id with quant/runtime packaging tokens
    removed, so every quant of one model groups together ('Qwen3.8-Flash-Next
    4bit/5bit/Speed' all land in one family)."""
    # "org/name-GGUF:UD-Q4_K_XL": the ":quant" tag is packaging, not the model
    name = model_id.split("/")[-1].split(":")[0]
    name = re.sub(r"(?i)^mtplx-", "", name)
    # "...-MLX-Serve-8bit": a build made for one engine is still the same model
    name = re.sub(r"(?i)[-_]MLX[-_]Serve\b", "", name)
    name = re.sub(r"(?i)^[a-z0-9]+[-—]?(Qwen|Llama|Gemma|Mistral)", r"\1", name)
    tokens = re.split(r"[-_ ]", name)
    keep = [t for t in tokens if not _QUANT_TOKENS.match(t)]
    core = "-".join(keep) or name
    return re.sub(r"(?i)[-_]?(MLX|MTPLX)$", "", core) or name


def _moe_from_cfg(cfg):
    """MoE detection from a config dict: returns (is_moe, detail)."""
    for node in (cfg, cfg.get("text_config") or {}):
        if not isinstance(node, dict):
            continue
        for key in ("num_experts", "n_routed_experts", "num_local_experts",
                    "n_experts", "moe_num_experts"):
            v = node.get(key)
            if isinstance(v, int) and v > 1:
                return True, f"{v} experts"
    return False, None


def _cached_moe(cache_dir):
    for p in sorted(glob.glob(os.path.join(cache_dir, "snapshots", "*", "config.json"))):
        if not os.path.isfile(p):
            continue
        try:
            with open(p) as f:
                cfg = json.load(f)
        except (OSError, json.JSONDecodeError):
            continue
        moe, detail = _moe_from_cfg(cfg)
        if moe:
            return moe, detail
    return False, None



def compatibility(cand, free_ram_gb, ctx_tokens, machine=None):
    """Score one candidate model. Returns {verdict, reasons[]}.
    verdict: ready | tight | too-large | unknown
      ready     — fits RAM, context OK, locally available
      tight     — fits, but declared context < configured window
      too-large — weights + KV headroom exceed free RAM
      unknown   — not locally cached and not currently served (download needed)
    """
    reasons = []
    verdict = "ready"
    size = cand.get("size_gb")
    if size and free_ram_gb:
        need = size * RAM_HEADROOM
        if need > free_ram_gb:
            verdict = "too-large"
            reasons.append(f"~{size} GB weights (+KV headroom) > {free_ram_gb:.0f} GB free")
    ctx = cand.get("context_length")
    if ctx and ctx_tokens and ctx < ctx_tokens:
        if verdict == "ready":
            verdict = "tight"
        reasons.append(f"context {ctx:,} < configured {ctx_tokens:,}")
    if not cand.get("in_cache") and not cand.get("served"):
        if verdict == "ready":
            verdict = "unknown"
        reasons.append("not in local cache — framework must download on start")
    # machine fit: verdict against the machine's wired ceiling — stable across
    # sessions, unlike free RAM (which drops whenever another model is loaded)
    machine_fit = None
    size = cand.get("size_gb")
    if machine and machine.get("usable_gb") and size:
        need = round(size * 1.1 + 2.0, 1)   # weights + KV/overhead estimate
        cap = machine["usable_gb"]
        machine_fit = ("fits" if need <= cap * 0.85
                       else "tight" if need <= cap else "wont-fit")
        cand["need_gb"] = need
        if machine_fit == "wont-fit":
            reasons.append(f"~{need} GB needed > {cap} GB usable on this machine")
        elif machine_fit == "tight":
            reasons.append(f"tight fit: ~{need} GB vs {cap} GB usable")
    return {"verdict": verdict, "reasons": reasons, "machine_fit": machine_fit}


def all_candidates(free_ram_gb, frameworks, machine=None):
    """Unified, de-duplicated candidate list across ALL sources (HF cache +
    MTPLX store + anything currently served), each tagged with the list of
    frameworks it is compatible with. Compatibility is by model source: a
    framework's "model_source" ("hf" or "mtplx") must match the model's source.
    The UI uses this to show every model and grey out the ones a selected
    framework can't serve (e.g. MTPLX-only models for OMLX/MLX-VLM/MLX-Serve).

    frameworks: the full {id: cfg} map (so sources can be computed globally).
    Returns a list of candidate dicts, each with: id, source, frameworks[],
    served, in_cache, size_gb, context_length, compat, mtp_draft."""
    hf_fws = [fw for fw, c in frameworks.items()
              if c.get("model_source", "hf") == "hf"]
    mtp_fws = [fw for fw, c in frameworks.items()
               if c.get("model_source") == "mtplx"]
    gguf_fws = [fw for fw, c in frameworks.items()
                if c.get("model_source") == "gguf"]
    by_key = {}
    local_models = discover_local()   # one full HF-cache walk, used twice
    for m in local_models:
        # GGUF candidates are only servable by gguf-source frameworks
        # (llama.cpp); safetensors/MLX repos by the hf-source ones
        m["source"] = "gguf" if m.get("gguf_path") else "hf"
        m["frameworks"] = list(gguf_fws) if m.get("gguf_path") else list(hf_fws)
        if m.get("mtplx_format"):
            # MTPLX-format repos in the HF cache: MTPLX loads them, and the
            # MLX engines load the same safetensors
            m["frameworks"] = sorted(set(m["frameworks"]) | set(mtp_fws))
        by_key[normalize_key(m["id"])] = m
    for m in discover_mtplx():
        m["source"] = "mtplx"
        k = normalize_key(m["id"])
        e = by_key.get(k)
        if e is None:
            m["frameworks"] = list(mtp_fws)
            by_key[k] = m
        else:
            # The same weights are present in BOTH registries (e.g. a model
            # pulled by mtplx and downloaded to the HF cache). Union the
            # framework tags so neither side greys it out, keep the existing
            # entry's metadata, and mark the dual presence.
            e["frameworks"] = sorted(set(e.get("frameworks", [])) | set(mtp_fws))
            e["in_mtplx_store"] = True
    # Merge in whatever each framework is serving right now (authoritative
    # while it runs). A served id that matches a local model just flags it;
    # an unknown served id is added, compatible with the serving framework.
    for fw, cfg in frameworks.items():
        port = cfg.get("port")
        if not port:
            continue
        for m in discover_served(port):
            k = normalize_key(m["id"])
            e = by_key.get(k)
            if e is None:
                e = dict(m)
                e["source"] = "served"
                e["frameworks"] = [fw]
                by_key[k] = e
            else:
                e["served"] = True
                if fw not in e["frameworks"]:
                    e["frameworks"].append(fw)
    # Score each candidate. Context window is per-framework; use the first
    # compatible framework's configured window (they normally agree).
    local_ids = [m["id"] for m in local_models]
    out = []
    for m in by_key.values():
        ctx_tokens = None
        for fw in m.get("frameworks", []):
            ctx_tokens = frameworks[fw].get("ctx_tokens")
            if ctx_tokens:
                break
        m["compat"] = compatibility(m, free_ram_gb, ctx_tokens, machine)
        m["family"] = family_for(m["id"])
        m["mtp_draft"] = mtp_draft_for(m["id"], local_ids) if m.get("source") == "hf" else None
        out.append(m)
    rank = {"ready": 0, "tight": 1, "unknown": 2, "too-large": 3}
    out.sort(key=lambda m: (0 if m.get("served") else 1,
                            rank.get(m["compat"]["verdict"], 9), m["id"]))
    return out
