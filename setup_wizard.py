"""Setup wizard: what this Mac is, what to download for it, what is already
installed, and background jobs that download models or install engines and
harnesses after the user confirms each one.

Nothing here runs on its own: every download and install starts from a
button the user clicks, and only for entries in catalog/models.json (no
arbitrary commands or repos). The exact CLI command is always shown too, for
anyone who prefers to run it themselves.
"""
import fnmatch
import json
import os
import re
import shutil
import subprocess
import threading
import time
import urllib.request
import uuid

import discovery

ROOT = os.path.dirname(os.path.abspath(__file__))
CATALOG_PATH = os.path.join(ROOT, "catalog", "models.json")
_GB = 1024 ** 3

# Unified-memory bandwidth (GB/s) per chip. Max chips come in two GPU
# configurations with different bandwidth; the value is picked by GPU cores.
# Sources: Apple's chip announcements (M5 Pro/Max: Apple Newsroom, March 2026).
BANDWIDTH_GBS = {
    "M1": 68, "M1 Pro": 200, "M1 Max": 400, "M1 Ultra": 800,
    "M2": 100, "M2 Pro": 200, "M2 Max": 400, "M2 Ultra": 800,
    "M3": 100, "M3 Pro": 150, "M3 Max": {30: 300, 40: 400}, "M3 Ultra": 819,
    "M4": 120, "M4 Pro": 273, "M4 Max": {32: 410, 40: 546},
    "M5": 153, "M5 Pro": 307, "M5 Max": {32: 460, 40: 614},
}


def load_catalog():
    with open(CATALOG_PATH, encoding="utf-8") as f:
        return json.load(f)


def _run(cmd, timeout=10):
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        return r.returncode, (r.stdout or "") + (r.stderr or "")
    except (OSError, subprocess.SubprocessError) as e:
        return None, str(e)


def _sysctl(name):
    rc, out = _run(["sysctl", "-n", name], timeout=5)
    return out.strip() if rc == 0 else None


def chip_family(brand):
    """'Apple M4 Max' -> 'M4 Max'; None when it isn't an M-series chip."""
    m = re.search(r"\bM(\d+)(?:\s+(Pro|Max|Ultra))?\b", brand or "")
    if not m:
        return None
    return f"M{m.group(1)}" + (f" {m.group(2)}" if m.group(2) else "")


def bandwidth_for(chip, gpu_cores=None):
    """Memory bandwidth in GB/s, or None when the chip isn't in the table.
    For chips with two GPU configurations the matching one is used; with an
    unknown GPU count, the smaller (guaranteed) figure."""
    v = BANDWIDTH_GBS.get(chip or "")
    if not isinstance(v, dict):
        return v
    if gpu_cores in v:
        return v[gpu_cores]
    if gpu_cores:
        below = [bw for cores, bw in v.items() if cores <= gpu_cores]
        if below:
            return max(below)
    return min(v.values())


def _disk_free_gb(path):
    p = path
    while p and not os.path.exists(p):
        p = os.path.dirname(p)
    try:
        return round(shutil.disk_usage(p or "/").free / _GB, 1)
    except OSError:
        return None


def machine():
    """What this Mac is: model, chip, CPU and GPU cores, RAM, memory
    bandwidth, macOS and free disk where models and benchtest live."""
    prof = discovery.machine_profile()
    brand = prof.get("chip") or _sysctl("machdep.cpu.brand_string") or ""
    info = {"chip_brand": brand, "chip": chip_family(brand),
            "ram_gb": prof.get("total_gb"), "usable_gb": prof.get("usable_gb"),
            "machine": None, "model_id": _sysctl("hw.model"),
            "cpu_cores": None, "cpu_performance": None, "cpu_efficiency": None,
            "gpu_cores": None, "macos": None}
    try:
        info["cpu_cores"] = int(_sysctl("hw.physicalcpu") or 0) or None
    except ValueError:
        pass
    # core groups by the names macOS gives them: Performance + Efficiency on
    # most chips, Super + Performance on M5 Pro/Max (no efficiency cores)
    groups = []
    for lvl in range(int(_sysctl("hw.nperflevels") or 0) or 3):
        try:
            n = int(_sysctl(f"hw.perflevel{lvl}.physicalcpu") or 0)
        except ValueError:
            n = 0
        if n:
            groups.append({"name": _sysctl(f"hw.perflevel{lvl}.name")
                           or f"level {lvl}", "count": n})
    info["cpu_groups"] = groups
    rc, out = _run(["system_profiler", "-json", "SPHardwareDataType",
                    "SPDisplaysDataType"], timeout=20)
    if rc == 0:
        try:
            sp = json.loads(out)
            hw = (sp.get("SPHardwareDataType") or [{}])[0]
            info["machine"] = hw.get("machine_name")
            for g in sp.get("SPDisplaysDataType") or []:
                cores = g.get("sppci_cores")
                if cores and str(cores).isdigit():
                    info["gpu_cores"] = int(cores)
                    break
        except (ValueError, AttributeError, IndexError):
            pass
    rc, out = _run(["sw_vers", "-productVersion"], timeout=5)
    if rc == 0:
        info["macos"] = out.strip()
    info["bandwidth_gbs"] = bandwidth_for(info["chip"], info["gpu_cores"])
    info["apple_silicon"] = bool(info["chip"])
    info["disk_free_gb"] = {"models": _disk_free_gb(discovery.HF_CACHE),
                            "benchtest": _disk_free_gb(ROOT)}
    info["hf_cache"] = discovery.HF_CACHE
    return info


def pick_tier(catalog, ram_gb):
    """The largest tier whose minimum RAM this machine has. A tier marked
    "auto": false (a model being tried out) is listed but never the default."""
    tiers = sorted(catalog["tiers"], key=lambda t: t["min_ram_gb"])
    fit = [t for t in tiers if ram_gb and ram_gb >= t["min_ram_gb"]
           and t.get("auto", True)]
    return (fit[-1] if fit else None), tiers


def _cached(repo, include=None):
    """Is this repo (or the include pattern's files) downloaded? MTPLX builds
    also count when MTPLX keeps them its own way (a migrated snapshot or the
    legacy ~/.mtplx/models store)."""
    if not include and discovery.is_mtplx_repo(repo) and \
            discovery.mtplx_model_path(repo):
        return True
    if include:
        d = os.path.join(discovery.HF_CACHE, discovery.cache_dirname(repo) or "")
        snaps = os.path.join(d, "snapshots")
        try:
            for snap in os.listdir(snaps):
                for _dp, _dn, files in os.walk(os.path.join(snaps, snap)):
                    if any(fnmatch.fnmatch(f, include) for f in files):
                        return True
        except OSError:
            return False
        return False
    try:
        return bool(discovery.offline_ready(repo))
    except Exception:
        return bool(discovery.snapshot_dir(repo))


def download_command(entry):
    """The exact hf command(s) for a catalogue entry."""
    cmds = []
    if entry.get("include"):
        cmds.append(f'hf download {entry["repo"]} --include "{entry["include"]}"')
    else:
        cmds.append(f'hf download {entry["repo"]}')
    if entry.get("draft"):
        cmds.append(f'hf download {entry["draft"]}')
    if entry.get("mtp_file"):
        cmds.append(f'hf download {entry["repo"]} {entry["mtp_file"]}')
    return cmds


def recommend(ram_gb, tier_id=None):
    cat = load_catalog()
    tier, tiers = pick_tier(cat, ram_gb)
    if tier_id:
        tier = next((t for t in tiers if t["id"] == tier_id), tier)
    out = {"tiers": [{"id": t["id"], "label": t["label"], "family": t["family"],
                      "min_ram_gb": t["min_ram_gb"],
                      "fits": bool(ram_gb and ram_gb >= t["min_ram_gb"]),
                      "benchmarked": t.get("benchmarked", False)} for t in tiers],
           "catalog_updated": cat.get("updated")}
    if not tier:
        out["tier"] = None
        out["note"] = ("benchtest needs at least 16 GB of unified memory; "
                       "this Mac has less.")
        return out
    models = []
    for fw, e in tier["models"].items():
        eng = cat["engines"].get(fw, {})
        models.append({"engine": fw, "engine_name": eng.get("name", fw),
                       "repo": e["repo"], "quant": e.get("quant"),
                       "size_gb": round((e.get("size_gb") or 0) + (e.get("draft_size_gb") or 0)
                                        + (e.get("mtp_size_gb") or 0), 1) or None,
                       "mtp": e.get("mtp"),
                       "draft": e.get("draft"),
                       "downloaded": _cached(e["repo"], e.get("include")),
                       "draft_downloaded": (_cached(e["draft"]) if e.get("draft")
                                            else None),
                       "commands": download_command(e),
                       "link": f"https://huggingface.co/{e['repo']}"})
    # one download serves every engine that uses the same repo
    need = {}
    for m, e in zip(models, tier["models"].values()):
        key = (e["repo"], e.get("include"))
        if not m["downloaded"]:
            need[key] = e.get("size_gb") or 0
    out.update(tier={k: tier[k] for k in ("id", "label", "family", "ctx_tokens",
                                          "max_tokens", "benchmarked", "note")},
               models=models, download_gb=round(sum(need.values()), 1))
    return out


def tools():
    """Every engine, harness and helper tool: installed (with version),
    missing (with its install command and links) or bundled."""
    cat = load_catalog()

    def check(item):
        if item.get("bundled"):
            return {"installed": True, "version": "bundled"}
        cmd = list(item.get("check") or [])
        if not cmd:
            return {"installed": False}
        if not os.path.isabs(cmd[0]) and "/" in cmd[0]:
            cmd[0] = os.path.join(ROOT, cmd[0])
            if not os.path.exists(cmd[0]):
                return {"installed": False}
        elif not os.path.isabs(cmd[0]) and not shutil.which(cmd[0]):
            return {"installed": False}
        rc, out = _run(cmd, timeout=15)
        out = re.sub(r"\x1b\[[0-9;]*[A-Za-z]", "", out)   # colour codes
        lines = [ln.strip() for ln in out.splitlines() if ln.strip()]
        line = next((ln for ln in lines if re.search(r"\d+\.\d+", ln)),
                    lines[0] if lines else "")
        return {"installed": rc == 0, "version": line[:80] if rc == 0 else None,
                "problem": None if rc == 0 else line[:160]}

    def group(name):
        res = {}
        for k, item in cat[name].items():
            r = {"id": k, "name": item["name"], "install": item.get("install"),
                 "manual": item.get("manual"), "needs": item.get("needs"),
                 "links": item.get("links") or {}}
            r.update(check(item))
            res[k] = r
        return res
    return {"engines": group("engines"), "harnesses": group("harnesses"),
            "tools": group("tools")}


# ---- background jobs: downloads and installs ------------------------------

JOBS = {}
JOBS_LOCK = threading.Lock()
LOG_LINES = 60


def jobs_active():
    with JOBS_LOCK:
        return any(j["status"] == "running" for j in JOBS.values())


def _job_public(j):
    return {k: j[k] for k in ("id", "kind", "label", "commands", "status",
                              "started", "ended", "rc", "bytes_done",
                              "bytes_total", "log")}


def jobs_list():
    with JOBS_LOCK:
        return [_job_public(j) for j in
                sorted(JOBS.values(), key=lambda j: j["started"], reverse=True)]


def _repo_bytes_expected(repo, include=None, files=None):
    """Exact download size from the Hub's file list (a request the user
    started by clicking Download). None if the Hub can't be reached."""
    try:
        req = urllib.request.Request(
            f"https://huggingface.co/api/models/{repo}?blobs=true",
            headers={"User-Agent": "benchtest-setup"})
        with urllib.request.urlopen(req, timeout=15) as r:
            sib = json.loads(r.read()).get("siblings") or []
    except Exception:
        return None
    total = 0
    for s in sib:
        name = s.get("rfilename") or ""
        if files is not None:
            if name not in files:
                continue
        elif include and not fnmatch.fnmatch(os.path.basename(name), include) \
                and not fnmatch.fnmatch(name, include):
            continue
        total += s.get("size") or 0
    return total or None


def _repo_bytes_on_disk(repo):
    d = os.path.join(discovery.HF_CACHE, discovery.cache_dirname(repo) or "x",
                     "blobs")
    total = 0
    try:
        for f in os.listdir(d):
            try:
                total += os.path.getsize(os.path.join(d, f))
            except OSError:
                pass
    except OSError:
        return 0
    return total


def _dir_bytes(d):
    total = 0
    for dp, _dn, files in os.walk(d):
        for f in files:
            try:
                total += os.path.getsize(os.path.join(dp, f))
            except OSError:
                pass
    return total


def _xet_cache():
    """hf 1.x+ downloads through the Xet chunk cache first and writes the
    model file only at the end; its growth is the live progress."""
    home = os.environ.get("HF_HOME") or os.path.expanduser("~/.cache/huggingface")
    return os.environ.get("HF_XET_CACHE") or os.path.join(home, "xet")


def _hf_bin():
    return shutil.which("hf") or shutil.which("huggingface-cli")


def _run_job(job, argv_list, env=None, cwd=None, progress=None):
    def tail(line):
        line = re.sub(r"\x1b\[[0-9;]*[A-Za-z]", "", line)   # colour codes
        with JOBS_LOCK:
            job["log"].append(line.rstrip()[:300])
            del job["log"][:-LOG_LINES]
    rc = 0
    try:
        for argv in argv_list:
            tail("$ " + " ".join(argv))
            p = subprocess.Popen(argv, stdout=subprocess.PIPE,
                                 stderr=subprocess.STDOUT, text=True,
                                 env=env, cwd=cwd or ROOT, bufsize=1)
            with JOBS_LOCK:
                job["proc"] = p
            buf = ""
            while True:
                ch = p.stdout.read(1)
                if not ch:
                    break
                if ch in "\r\n":   # hf prints progress bars with \r
                    if buf.strip():
                        tail(buf)
                    buf = ""
                else:
                    buf += ch
                if progress:
                    progress()
            if buf.strip():
                tail(buf)
            p.stdout.close()
            rc = p.wait()
            if rc != 0 or job.get("cancelled"):
                break
    except OSError as e:
        tail(f"could not start: {e}")
        rc = 127
    with JOBS_LOCK:
        job["proc"] = None
        job["rc"] = rc
        job["ended"] = time.time()
        job["status"] = ("cancelled" if job.get("cancelled")
                         else "done" if rc == 0 else "failed")
        if progress and job["status"] == "done" and job.get("bytes_total"):
            job["bytes_done"] = job["bytes_total"]


def _new_job(kind, label, commands):
    job = {"id": uuid.uuid4().hex[:10], "kind": kind, "label": label,
           "commands": commands, "status": "running", "started": time.time(),
           "ended": None, "rc": None, "bytes_done": None, "bytes_total": None,
           "log": [], "proc": None}
    with JOBS_LOCK:
        JOBS[job["id"]] = job
    return job


def start_download(tier_id, engine):
    """Download one catalogue entry (its model, draft and MTP head) with hf."""
    cat = load_catalog()
    tier = next((t for t in cat["tiers"] if t["id"] == tier_id), None)
    if not tier or engine not in tier["models"]:
        return {"ok": False, "error": "not in the catalogue"}
    e = tier["models"][engine]
    hf = _hf_bin()
    if not hf:
        return {"ok": False, "error": "the hf command is not installed — install "
                "the Hugging Face CLI first (Engines and tools)", "need_tool": "hf"}
    with JOBS_LOCK:
        for j in JOBS.values():
            if j["status"] == "running" and j["kind"] == "download" \
                    and j.get("repo") == e["repo"]:
                return {"ok": True, "job": j["id"], "already": True}
    argv = [[hf, "download", e["repo"]] + (["--include", e["include"]]
                                           if e.get("include") else [])]
    if e.get("draft"):
        argv.append([hf, "download", e["draft"]])
    if e.get("mtp_file"):
        argv.append([hf, "download", e["repo"], e["mtp_file"]])
    job = _new_job("download", f"{e['repo']}" + (f" ({e['quant']})" if e.get("quant") else ""),
                   download_command(e))
    job["repo"] = e["repo"]
    start_bytes = _repo_bytes_on_disk(e["repo"])
    draft_bytes = _repo_bytes_on_disk(e["draft"]) if e.get("draft") else 0
    xet_start = _dir_bytes(_xet_cache())

    def go():
        total = _repo_bytes_expected(e["repo"], e.get("include"))
        if total and e.get("mtp_file"):
            total += _repo_bytes_expected(e["repo"], files={e["mtp_file"]}) or 0
        if total and e.get("draft"):
            total += _repo_bytes_expected(e["draft"]) or 0
        with JOBS_LOCK:
            job["bytes_total"] = total
        last = [0.0]

        def progress():
            now = time.time()
            if now - last[0] < 5:   # the Xet cache can hold many files
                return
            last[0] = now
            done = (_repo_bytes_on_disk(e["repo"]) - start_bytes
                    + ((_repo_bytes_on_disk(e["draft"]) - draft_bytes)
                       if e.get("draft") else 0))
            xet = _dir_bytes(_xet_cache()) - xet_start
            done = max(done, xet)
            if job.get("bytes_total"):
                done = min(done, job["bytes_total"])
            # a resumed download already had part of it on disk
            with JOBS_LOCK:
                job["bytes_done"] = max(0, done)
        env = dict(os.environ, HF_HUB_DISABLE_TELEMETRY="1")
        _run_job(job, argv, env=env, progress=progress)
    threading.Thread(target=go, daemon=True).start()
    return {"ok": True, "job": job["id"]}


def start_install(group, item_id):
    """Install one engine, harness or helper tool with its catalogue command."""
    cat = load_catalog()
    item = (cat.get(group) or {}).get(item_id)
    if not item or not item.get("install"):
        return {"ok": False, "error": "no install command for this item — "
                "follow its instructions and links instead"}
    needs = item.get("needs")
    if needs and needs not in ("python3", "make") and not shutil.which(needs):
        return {"ok": False, "error": f"{needs} is needed first", "need_tool": needs}
    cmd = item["install"]
    job = _new_job("install", item["name"], [cmd])
    # a login shell, so brew / npm / python3 resolve the way they do in
    # the user's Terminal
    argv = [["/bin/zsh", "-lc", cmd]]
    threading.Thread(target=_run_job, args=(job, argv), daemon=True).start()
    return {"ok": True, "job": job["id"]}


def cancel_job(job_id):
    with JOBS_LOCK:
        j = JOBS.get(job_id)
        if not j or j["status"] != "running":
            return {"ok": False, "error": "no such running job"}
        j["cancelled"] = True
        p = j.get("proc")
    if p:
        try:
            p.terminate()
        except OSError:
            pass
    return {"ok": True}
