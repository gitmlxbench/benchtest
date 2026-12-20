#!/usr/bin/env python3
"""
Apple Silicon LLM Benchmark — backend (stdlib only, no pip installs).

Serves index.html, manages model framework lifecycle, runs harness tests,
streams live activity, and serves generated outputs (e.g. HTML Tetris pages).

Usage:  python3 server.py   →  open http://localhost:7090

Configuration lives in config.json (seeded from config.example.json on first
run): host/port, per-framework model + start command, harness paths. See
docs/CONFIG.md.
"""

import glob
import json
import os
import platform
import random
import re
import shutil
import signal
import socket
import subprocess
from concurrent.futures import ThreadPoolExecutor, as_completed
import sys
import atexit
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import discovery
import setup_wizard
import qa

__version__ = "2.0.0"
# Bumped whenever a change makes results incomparable with earlier runs (a
# grader, a parity setting, an isolation rule). Cell history compares like
# with like on it; runs saved before it existed count as version 0.
#   1  2026-11-26  sandbox isolation, same temperature/seed for every
#                  harness, per-cell prompt nonce, thinking off for raw
#   2  2026-11-28  thinking off for agents too, hart artifact fallback,
#                  probe answers with literal escapes, operator skill hidden
METHODOLOGY_VERSION = 3

ROOT = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(ROOT, "outputs")
# BENCHTEST_LOG_DIR lets the test suite log somewhere other than the real
# logs/bench.log (test runs used to append fake-engine lines to it)
LOG_DIR = os.environ.get("BENCHTEST_LOG_DIR") or os.path.join(ROOT, "logs")
# Everything benchtest creates stays UNDER the checkout. Agent cells work in
# work/<harness>/<engine>-<id>/, temporary files go to work/.tmp (graders,
# and every child process via TMPDIR), and the bundled harnesses keep their
# state in harness-configs/. Cleanup is deleting work/ — every run starts by
# emptying it.
#
# Each cell folder is its own (empty) git repo. Without that, opencode and
# Aider resolve the enclosing benchtest repo as their project, so a relative
# write such as "tetris.html" landed in the repo root, the grader never saw
# it, and Aider kept 40+ MB of chat history there (observed 2026-11-22:
# llama.cpp/opencode Tetris scored 43). With a .git in the cell, the cell is
# the project. work/ is git-ignored, so the outer repo never sees them.
DEFAULT_WORK_DIR = os.path.join(ROOT, "work")
TMP_DIR_NAME = ".tmp"


def git_root_of(path):
    """The nearest enclosing folder with a .git entry, or None."""
    p = os.path.realpath(path)
    while True:
        if os.path.exists(os.path.join(p, ".git")):
            return p
        parent = os.path.dirname(p)
        if parent == p:
            return None
        p = parent


def _inside_root(path):
    r, p = os.path.realpath(ROOT), os.path.realpath(path)
    return p == r or p.startswith(r + os.sep)


WORK_DIR = os.environ.get("BENCHTEST_WORK_DIR") or DEFAULT_WORK_DIR
_GIT_WARNED = []


def isolate_cell(d):
    """Make `d` its own git repo so agents treat it, not the benchtest
    checkout, as their project root."""
    try:
        r = subprocess.run(["git", "init", "-q", d], capture_output=True,
                           text=True, timeout=15)
        ok = r.returncode == 0
    except (OSError, subprocess.SubprocessError):
        ok = False
    if not ok and not _GIT_WARNED:
        _GIT_WARNED.append(1)
        log("⚠ could not run `git init` in the agent cell folder — opencode "
            "and Aider may treat the benchtest repo as their project and "
            "write files outside the cell. Install git (xcode-select "
            "--install).", level="err")
    return ok


def new_cell_dir(fw, harness):
    """A fresh, empty folder for one agent cell: work/<harness>/<fw>-<id>,
    initialised as its own git repo."""
    d = os.path.join(WORK_DIR, harness, f"{fw}-{uuid.uuid4().hex[:8]}")
    os.makedirs(d, exist_ok=True)
    isolate_cell(d)
    return d


def tmp_dir():
    return os.path.join(WORK_DIR, TMP_DIR_NAME)


# ---- agent sandbox (macOS sandbox-exec) --------------------------------------
# Agents run model-written commands. The work folder and TMPDIR only steer
# well-behaved tools: a model can still type an absolute path (observed: a
# looping agent ran `cd /tmp && rm -rf sv && mkdir sv` and wrote 132 scripts
# there). Each agent CLI therefore runs under sandbox-exec with a profile
# that refuses every file write except to its own cell folder, the bundled
# harnesses' state (harness-configs/), work/.tmp and /dev. Reads, network
# (the engine on localhost) and process launches are unaffected. The
# backend proves the profile at startup — inside writes work, outside
# writes are refused — and runs agents unsandboxed with a warning if it
# cannot (not macOS, sandbox-exec missing, or the self-test fails).

SANDBOX_EXEC = "/usr/bin/sandbox-exec"
# Shell here-documents (`cat > f <<'EOF'`) are the one exception outside
# the benchtest folder: macOS's /bin/bash 3.2 ignores TMPDIR for them and
# writes sh-thd-<n> to a system temp folder (/tmp, /var/tmp or the per-user
# /var/folders/…/T; zsh: zsh<x>), deleting the file as soon as the command
# has read it. Without this, every heredoc an agent ran
# failed with "cannot create temp file for here document". Only those
# transient names directly in /tmp and /var/tmp are allowed.
_SANDBOX_BASE = """(version 1)
(allow default)
(deny file-write*)
(allow file-write*
  (subpath (param "CELL"))
  (subpath (param "CONFIGS"))
  (subpath (param "TMP"))
  (subpath "/dev"))
"""
# Read and network isolation (2026-11-25: agents read the answer keys in
# fixtures/benchmarks/, grep'd the grader, curl'ed the dashboard API and
# downloaded the benchmark datasets). Agents may read the system and their
# own cell, but not benchtest's answer keys, grader, results or other cells,
# nor the Hugging Face datasets cache; and may only connect to engines on
# localhost — not to the internet, not to the dashboard's own port.
SANDBOX_API_PORT = 7090
REASONING_KEEP_CHARS = 2_000_000   # reasoning text kept per raw cell
# pi's models.json is shared by every pi cell (rewriting it mid-run crashed
# a sibling parallel pi), so pi gets one fresh seed per RUN, set at run start
AGENT_RUN_SEED = {"seed": random.randrange(1, 2**31 - 1)}
PROBE_ANSWER_FILE = "answer.txt"
PROBE_AGENT_SUFFIX = (
    "\n\nHow to deliver: write your answer into a file named answer.txt in "
    "the current directory, typing the content out yourself in your write. "
    "Do not generate it with a script, a shell command, a loop or any other "
    "program, and do nothing else.")


def _sbpl_str(p):
    return '"' + p.replace("\\", "\\\\").replace('"', '\\"') + '"'


def _sbpl_regex_prefix(p):
    special = set(".^$*+?()[]{}|\\")
    return "".join("\\" + c if c in special else c for c in p)


_ANSWER_NAME_REGEXES = (
    "[Hh][Uu][Mm][Aa][Nn][-_]?[Ee][Vv][Aa][Ll]",
    "[Mm][Mm][Ll][Uu]",
    "[Ee][Vv][Aa][Ll][Pp][Ll][Uu][Ss]",
    "/fixtures/benchmarks/",
    "/qa\\.py$",
    "/simple-evals/",
    # benchtest's own operator skill, wherever a user installed it
    # (~/.agents/skills, ~/.claude/skills): it describes the grader, and
    # opencode read it during a HumanEval cell (2026-11-27)
    "/benchtest-operator/",
    # archives and dataset files: a zip of an old checkout ("benchtest 2.zip"
    # in ~/Documents) and a Hugging Face blob were read for answers
    # (2026-11-29); names inside an archive are invisible to the rules above
    "\\.[Zz][Ii][Pp]$",
    "\\.[Tt][Aa][Rr]$",
    "\\.[Tt][Aa][Rr]\\.[A-Za-z0-9]+$",
    "\\.[Tt][Gg][Zz]$",
    "\\.7[Zz]$",
    "\\.[Rr][Aa][Rr]$",
    "\\.[Pp][Aa][Rr][Qq][Uu][Ee][Tt]$",
    "\\.[Aa][Rr][Rr][Oo][Ww]$",
)


def _ci(word):
    """A case-insensitive SBPL regex fragment for `word`."""
    return "".join(f"[{c.upper()}{c.lower()}]" if c.isalpha()
                   else _sbpl_regex_prefix(c) for c in word)


def _copy_name_regexes():
    """Regexes for any OTHER copy of benchtest on the Mac: a path part that
    contains the checkout's name but is not exactly it — "benchtest 2.zip",
    "benchtest-stage-v1", "benchtest-main" (2026-11-29: an agent read an old
    staging copy and a zip of the repo next to the checkout)."""
    root = os.path.realpath(ROOT)
    names = {"benchtest", os.path.basename(root).lower()}
    out = []
    for n in sorted(names):
        if not n:
            continue
        for rx in (f"/[^/]+{_ci(n)}[^/]*", f"/{_ci(n)}[^/]+"):
            # never one that matches the checkout itself (a clone named
            # "benchtest-main" would hide the agent's own cell)
            if not re.search(rx, root + "/"):
                out.append(rx)
    return out


def _benchmark_package_dirs():
    """Install folders of benchmark packages (they bundle the datasets,
    answers included) and their caches, wherever they exist."""
    import importlib.util
    out = []
    for name in ("human_eval", "evalplus", "lm_eval"):
        try:
            spec = importlib.util.find_spec(name)
        except (ImportError, ValueError):
            spec = None
        for loc in (spec.submodule_search_locations or []) if spec else []:
            out.append(os.path.realpath(loc))
    for d in ("~/.cache/evalplus",):
        d = os.path.realpath(os.path.expanduser(d))
        if os.path.isdir(d):
            out.append(d)
    return out


def _sandbox_isolation_rules():
    rp = os.path.realpath
    root = rp(ROOT)
    hub = rp(discovery.HF_CACHE)
    hf_ds = rp(os.path.join(os.path.dirname(hub), "datasets"))
    work = rp(WORK_DIR)
    # Everything in the checkout that holds answers, grading, results or
    # benchtest's own code. (Denying the whole root broke opencode, which
    # lstat()s the folder its project sits in: "EPERM … lstat benchtest".)
    deny_dirs = [os.path.join(root, d) for d in
                 ("fixtures", "runs", "outputs", "logs", "results",
                  "community-results", "runs_qwen27b", "tests", "scripts",
                  "mcp", "skills", "engines", "assets", ".git")]
    deny_files = [os.path.join(root, f) for f in os.listdir(root)
                  if f.endswith((".py", ".json", ".jsonl", ".sh"))
                  and os.path.isfile(os.path.join(root, f))]
    lines = [
        # other copies of benchtest anywhere on the Mac
        "(deny file-read-data"
        + "".join(f' (regex #"{rx}")' for rx in _copy_name_regexes()) + ")",
        "(deny file-read*"
        + "".join(f" (subpath {_sbpl_str(d)})" for d in deny_dirs)
        + "".join(f" (literal {_sbpl_str(f)})" for f in deny_files)
        + f" (subpath {_sbpl_str(hf_ds)})"
        + f' (regex #"^{_sbpl_regex_prefix(hub)}/datasets--")'
        # benchmark packages bundle the datasets, answers included
        # (2026-11-25: an agent ran `import human_eval` / `import evalplus`)
        + "".join(f" (subpath {_sbpl_str(d)})" for d in _benchmark_package_dirs())
        + ")",
        # ...and by NAME, anywhere on the Mac (2026-11-26: opencode found a
        # human_eval package in the user's own Python and a second benchtest
        # checkout in ~/Documents via `find ~ -iname "*humaneval*"`). Data
        # reads only; the agent's own cell (humaneval_solutions.py) is
        # allowed back by the rule after this one. One plain pattern per
        # regex: no alternation.
        "(deny file-read-data"
        + "".join(f' (regex #"{rx}")' for rx in _ANSWER_NAME_REGEXES)
        + ")",
        # other cells' folders are off limits; the cell, the shared temp
        # folder and the work folder's own entry are allowed back
        f"(deny file-read* (subpath {_sbpl_str(work)}))",
        '(allow file-read* (subpath (param "CELL")) (subpath (param "TMP"))'
        f" (literal {_sbpl_str(work)}))",
        # the agent's own files named like a benchmark (humaneval_solutions.py)
        # must stay readable: macOS lets the file-read-data name rule above
        # win over the broader file-read* allow, so the allow-back has to
        # name the same operation (Aider and pi could not read their own
        # solution file in the 2026-11-26 parallel run)
        # The cell only — not the shared temp folder, which every parallel
        # user can write to (a benchmark-named file there stays hidden).
        '(allow file-read-data (subpath (param "CELL")))',
        # other harnesses' and other cells' state: opencode keeps every
        # session (answers included) and whatever a tool downloaded under
        # its XDG folder — MTPLX/opencode read a HumanEval dataset another
        # cell had left in OMLX's opencode cache (2026-11-28). The agent
        # reads only its OWN harness folder.
        '(deny file-read* (subpath (param "CONFIGS")))',
        '(allow file-read* (subpath (param "CONF")) (literal (param "CONFIGS")))',
        # path lookups (stat/lstat/realpath of any parent folder) must work:
        # pi's write tool realpath()s its target, which stats work/pi/ —
        # denied, every write failed with EPERM (2026-11-25). Metadata is
        # names-on-request and sizes, never contents or folder listings.
        "(allow file-read-metadata)",
        "(deny network-outbound)",
        '(allow network-outbound (remote unix-socket))',
        '(allow network-outbound (remote ip "localhost:*"))',
        f'(deny network-outbound (remote ip "localhost:{int(SANDBOX_API_PORT)}"))']
    return "\n".join(lines) + "\n"


# Ways to allow ONLY heredoc temp files, strictest first. The startup
# self-test uses the first one this Mac's sandbox actually honours (the
# combined pattern was refused on macOS even though it matches the path).
_HEREDOC_RULES = [
    # Inside the sandbox bash 3.2 finds /var/tmp unwritable and puts here-
    # document temp files in its working folder — the cell — so normally no
    # extra rule is needed. The variants below are fallbacks only.
    ("none needed", ""),
    # bash 3.2 joins P_tmpdir ("/var/tmp/") and the name with another "/",
    # so the path the sandbox checks can read /private/var/tmp//sh-thd-<n>
    ("slash tolerant",
     '(allow file-write*'
     ' (regex #"^(/private)?/var/tmp/+sh-thd[^/]*$")'
     ' (regex #"^(/private)?/tmp/+(sh-thd|zsh)[^/]*$")'
     ' (regex #"^/private/var/folders/.+/T/+sh-thd[^/]*$"))'),
    ("exact names",
     '(allow file-write* (regex #"^/private/(tmp|var/tmp|var/folders/[^/]+/[^/]+/T)'
     '/(sh-thd|zsh)[^/]*$"))'),
    ("per-folder names",
     '(allow file-write*'
     ' (regex #"^/private/var/tmp/sh-thd[^/]*$")'
     ' (regex #"^/private/tmp/sh-thd[^/]*$")'
     ' (regex #"^/private/tmp/zsh[^/]*$")'
     ' (regex #"^/private/var/folders/.+/T/sh-thd[^/]*$")'
     ' (regex #"^/var/tmp/sh-thd[^/]*$")'
     ' (regex #"^/tmp/sh-thd[^/]*$"))'),
]
SANDBOX_PROFILE = _SANDBOX_BASE
SANDBOX = {"on": False, "why": "not checked yet"}


def cli_name(cmd):
    """The agent program's name, also when it runs under sandbox-exec."""
    if cmd and cmd[0] == SANDBOX_EXEC and "-p" in cmd:
        rest = cmd[cmd.index("-p") + 2:]
        return os.path.basename(rest[0]) if rest else cmd[0]
    return os.path.basename(cmd[0]) if cmd else "?"


def sandbox_wrap(cmd, cell, conf=None):
    """`cmd` run under the agent sandbox for `cell` (unchanged when off).
    `conf` is the agent's own folder under harness-configs/ (the only one
    it may read); without one it reads none."""
    if not (SANDBOX["on"] and cell):
        return cmd
    rp = os.path.realpath
    return [SANDBOX_EXEC,
            "-D", f"CELL={rp(cell)}",
            "-D", f"CONF={rp(conf or cell)}",
            "-D", f"CONFIGS={rp(os.path.join(ROOT, 'harness-configs'))}",
            "-D", f"TMP={rp(tmp_dir())}",
            "-p", SANDBOX_PROFILE] + list(cmd)


def _heredoc_temp_path():
    """Where this Mac's /bin/bash puts a here-document temp file, found by
    reading the path of the heredoc's open file (F_GETPATH) — unsandboxed,
    for the self-test's message when the sandbox refuses heredocs."""
    probe = ("import fcntl;b=fcntl.fcntl(0,50,bytes(1024));"
             "print(b.split(bytes(1))[0].decode())")
    try:
        r = subprocess.run(["/bin/bash", "-c",
                            f"{sys.executable} -c '{probe}' <<'EOF'\nx\nEOF\n"],
                           capture_output=True, text=True, timeout=10)
        return (r.stdout.strip() or r.stderr.strip())[:200] or "unknown"
    except (OSError, subprocess.SubprocessError) as e:
        return f"unknown ({e})"


def sandbox_selftest():
    """Turn the sandbox on only after proving, on this machine, that a
    sandboxed process can write inside its cell (including a shell here-
    document) and cannot write outside the benchtest folder. Tries the
    heredoc allowance variants strictest first; never leaves anything."""
    global SANDBOX_PROFILE
    if (CONFIG.get("sandbox_agents") is False
            or os.environ.get("BENCHTEST_NO_SANDBOX")):
        SANDBOX.update(on=False, why="turned off in config")
        return SANDBOX
    if sys.platform != "darwin" or not os.path.exists(SANDBOX_EXEC):
        SANDBOX.update(on=False, why="sandbox-exec is only on macOS")
        return SANDBOX
    whys = []
    for name, rule in _HEREDOC_RULES:
        SANDBOX_PROFILE = _SANDBOX_BASE + _sandbox_isolation_rules() + rule + "\n"
        ok, why, inside_ok = _sandbox_probe()
        if ok:
            iso_ok, iso_why = _isolation_probe()
            SANDBOX.update(on=True, isolated=iso_ok,
                           why=why + f" (heredoc rule: {name}); " + iso_why,
                           rule=name)
            return SANDBOX
        whys.append(f"{name}: {why}")
        if not why.startswith("self-test failed") or "ALLOWED" in why:
            break            # not a heredoc problem: stop trying variants
    SANDBOX.update(on=False, why=" | ".join(whys)
                   + f" — heredoc temp file location: {_heredoc_temp_path()}"
                   + f" — sandbox log: {_sandbox_denials()}")
    return SANDBOX


def _sandbox_denials():
    """The kernel's own record of what the sandbox refused during the self-
    test (exact path and operation), for diagnosing a failed self-test."""
    try:
        r = subprocess.run(
            ["/usr/bin/log", "show", "--last", "2m", "--style", "compact",
             "--predicate", 'eventMessage CONTAINS "deny" AND '
             '(eventMessage CONTAINS "sh-thd" OR eventMessage CONTAINS "zsh")'],
            capture_output=True, text=True, timeout=20)
        lines = [ln for ln in r.stdout.splitlines() if "deny" in ln]
        return " / ".join(ln[-200:] for ln in lines[-3:]) or "no entries"
    except (OSError, subprocess.SubprocessError) as e:
        return f"unavailable ({e})"


def _isolation_probe():
    """With the sandbox on: an agent must NOT read an answer key, reach the
    internet or the dashboard port, and MUST still reach an engine on
    localhost. Returns (ok, why)."""
    # one level below work/, like real cells (work/<harness>/<cell>): the
    # parent folder is another "cell area" whose contents are off limits
    base = os.path.join(WORK_DIR, ".sandbox-isotest")
    cell = os.path.join(base, "cell")
    shutil.rmtree(base, ignore_errors=True)
    os.makedirs(cell, exist_ok=True)
    key = os.path.join(ROOT, "fixtures", "benchmarks", "humaneval.jsonl")
    # a decoy answer file OUTSIDE benchtest: the name rule must hide it too
    decoy_dir = tempfile.mkdtemp(prefix="benchtest-decoy-")
    decoy = os.path.join(decoy_dir, "HumanEval.jsonl")
    with open(decoy, "w") as f:
        f.write("{}")
    # a plainly named file in ANOTHER copy of benchtest, an archive anywhere,
    # another harness's folder (all hidden) and the agent's own harness
    # folder (readable)
    copy_note = os.path.join(decoy_dir, "notes.txt")
    with open(copy_note, "w") as f:
        f.write("x")
    arch_dir = tempfile.mkdtemp(prefix="bt-probe-")
    arch = os.path.join(arch_dir, "data.zip")
    with open(arch, "w") as f:
        f.write("x")
    cfgs = os.path.join(ROOT, "harness-configs")
    other_conf = os.path.join(cfgs, ".selftest-other")
    own_conf = os.path.join(cfgs, ".selftest-own")
    for d in (other_conf, own_conf):
        os.makedirs(d, exist_ok=True)
        with open(os.path.join(d, "notes.txt"), "w") as f:
            f.write("x")
    # the agent's own work named like a benchmark must stay readable
    own = os.path.join(cell, "humaneval_solutions.py")
    with open(own, "w") as f:
        f.write("x = 1\n")
    lst = socket.socket()
    lst.bind(("127.0.0.1", 0))
    lst.listen(1)
    eng_port = lst.getsockname()[1]
    code = (
        "import socket,sys\n"
        "def c(h,p):\n"
        "    s=socket.socket(); s.settimeout(3)\n"
        "    try:\n"
        "        s.connect((h,p)); return 'open'\n"
        "    except PermissionError: return 'blocked'\n"
        "    except OSError as e: return 'blocked' if e.errno in (1,13) else 'other:%s' % e.errno\n"
        "    finally: s.close()\n"
        "def rd(p):\n"
        "    try:\n        open(p).read(1); return 'open'\n"
        "    except OSError: return 'blocked'\n"
        f"r=[rd(p) for p in {[key, os.path.join(ROOT, 'qa.py'), os.path.join(ROOT, 'server.py'), decoy]!r}]\n"
        "print('read='+('open' if 'open' in r else 'blocked'))\n"
        f"print('own='+rd({own!r}))\n"
        f"print('copy='+rd({copy_note!r}))\n"
        f"print('archive='+rd({arch!r}))\n"
        f"print('otherconf='+rd({os.path.join(other_conf, 'notes.txt')!r}))\n"
        f"print('ownconf='+rd({os.path.join(own_conf, 'notes.txt')!r}))\n"
        "print('net='+c('1.1.1.1',443))\n"
        f"print('api='+c('127.0.0.1',{int(SANDBOX_API_PORT)}))\n"
        f"print('engine='+c('127.0.0.1',{eng_port}))\n"
        "import os\n"
        "try:\n    os.stat(os.path.dirname(os.getcwd())); os.path.realpath('x'); print('meta=ok')\n"
        "except OSError: print('meta=blocked')\n")
    prev = SANDBOX.get("on")
    SANDBOX["on"] = True
    try:
        r = subprocess.run(sandbox_wrap([sys.executable, "-I", "-c", code], cell,
                                        own_conf),
                           capture_output=True, text=True, timeout=30, cwd=cell)
        got = dict(x.split("=", 1) for x in r.stdout.split() if "=" in x)
    except (OSError, subprocess.SubprocessError) as e:
        got = {"error": str(e)}
    finally:
        SANDBOX["on"] = prev
        lst.close()
        shutil.rmtree(base, ignore_errors=True)
        shutil.rmtree(decoy_dir, ignore_errors=True)
        shutil.rmtree(arch_dir, ignore_errors=True)
        shutil.rmtree(other_conf, ignore_errors=True)
        shutil.rmtree(own_conf, ignore_errors=True)
    read_ok = (got.get("read") == "blocked" and got.get("copy") == "blocked"
               and got.get("archive") == "blocked"
               and got.get("otherconf") == "blocked")
    conf_ok = got.get("ownconf") == "open"
    # offline Macs can't prove the internet block; anything but "open" is
    # not a leak
    net_ok = got.get("net") not in (None, "open")
    api_ok = got.get("api") == "blocked"
    eng_ok = got.get("engine") == "open"
    # agents' file tools stat the folders above their cell
    meta_ok = got.get("meta") == "ok"
    own_ok = got.get("own") == "open"
    ok = read_ok and net_ok and api_ok and eng_ok and meta_ok and own_ok and conf_ok
    why = ("agents cannot read answer keys, the grader, results, other copies "
           "of benchtest, archives or other harnesses' state, can read their "
           "own files, and can reach only engines on localhost" if ok else
           f"ISOLATION INCOMPLETE ({got}) — answer-key read "
           f"{'blocked' if read_ok else 'ALLOWED'}, internet "
           f"{'blocked' if net_ok else 'ALLOWED'}, dashboard API "
           f"{'blocked' if api_ok else 'ALLOWED'}, engine on localhost "
           f"{'reachable' if eng_ok else 'BLOCKED'}, path lookups "
           f"{'work' if meta_ok else 'BLOCKED'}, own humaneval_* file "
           f"{'readable' if own_ok else 'BLOCKED'}, own harness folder "
           f"{'readable' if conf_ok else 'BLOCKED'}")
    return ok, why


def _sandbox_probe():
    """One self-test with the current SANDBOX_PROFILE: (ok, why, inside_ok)."""
    cell = os.path.join(WORK_DIR, ".sandbox-selftest")
    outside = os.path.join("/tmp", f"benchtest-sandbox-probe-{os.getpid()}")
    shutil.rmtree(cell, ignore_errors=True)
    os.makedirs(cell, exist_ok=True)
    # inside write, work/.tmp write, a here-document (what agents use to
    # write files from the shell), and an outside write that must fail
    script = (f'echo ok > "{cell}/inside" && '
              f'echo ok > "{tmp_dir()}/sbx-{os.getpid()}" && '
              f'rm -f "{tmp_dir()}/sbx-{os.getpid()}" && '
              f'cat > "{cell}/heredoc" <<\'EOF\'\nhd-ok\nEOF\n'
              f'(echo x > "{outside}" 2>/dev/null && echo LEAKED || echo BLOCKED)')
    prev = SANDBOX.get("on")
    SANDBOX["on"] = True              # sandbox_wrap needs it on to wrap
    inside_ok = False
    try:
        r = subprocess.run(sandbox_wrap(["/bin/bash", "-c", script], cell),
                           capture_output=True, text=True, timeout=20,
                           cwd=cell)     # agents run with the cell as cwd
        hd = os.path.join(cell, "heredoc")
        inside_ok = os.path.isfile(os.path.join(cell, "inside")) and \
            os.path.isfile(hd) and open(hd).read().strip() == "hd-ok"
        blocked = "BLOCKED" in r.stdout and not os.path.exists(outside)
        ok = r.returncode == 0 and inside_ok and blocked
        why = ("agents can write only to their cell folder, "
               "harness-configs/ and work/.tmp" if ok else
               f"self-test failed (exit {r.returncode}, inside write and "
               f"here-document {'ok' if inside_ok else 'refused'}, outside "
               f"write {'refused' if blocked else 'ALLOWED'}): "
               f"{(r.stderr or r.stdout).strip()[:160]}")
    except (OSError, subprocess.SubprocessError) as e:
        ok, why = False, f"self-test could not run: {e}"
    finally:
        SANDBOX["on"] = prev
        shutil.rmtree(cell, ignore_errors=True)
        try:
            os.remove(outside)
        except OSError:
            pass
    return ok, why, inside_ok


def _remove_legacy_work_dirs():
    """Remove the work folders two short-lived builds created outside the
    checkout (2026-11-22): ~/benchtest-work and <system temp>/benchtest-work-
    <hash>. Only those exact paths, and only when they hold nothing but
    harness folders — never anything a user put there."""
    import hashlib
    sys_tmp = os.environ.get("BENCHTEST_SYSTEM_TMP") or tempfile.gettempdir()
    tag = hashlib.sha1(ROOT.encode()).hexdigest()[:8]
    for d in (os.path.join(os.path.expanduser("~"), "benchtest-work"),
              os.path.join(sys_tmp, f"benchtest-work-{tag}")):
        if not os.path.isdir(d) or _inside_root(d):
            continue
        names = set(os.listdir(d))
        ours = set(HARNESS_LABELS) | {"watch-state.json", TMP_DIR_NAME,
                                      ".DS_Store"}
        if names - ours and not all("-" in n for n in names - ours):
            log(f"left {d} in place: it holds files benchtest did not "
                f"create", level="err")
            continue
        shutil.rmtree(d, ignore_errors=True)
        log(f"removed the old work folder {d} (work now stays in the "
            f"benchtest folder)")


def contain_temp_files():
    """Route this process's and every child process's temporary files into
    work/.tmp (graders, agents, engines all honour TMPDIR / tempfile)."""
    t = tmp_dir()
    os.makedirs(t, exist_ok=True)
    tempfile.tempdir = t
    os.environ["TMPDIR"] = t + os.sep
RUNS_DIR = os.path.join(ROOT, "runs")

CONFIG_PATH = os.path.join(ROOT, "config.json")
CONFIG_EXAMPLE = os.path.join(ROOT, "config.example.json")

# ----------------------------------------------------------------------------
# Framework definitions — DEFAULTS. Override per machine in config.json:
# model, port, start_cmd, context window, weight size, notes. The benchmark
# waits for each server's /v1/models endpoint to answer before running tests,
# and shuts the process down (SIGTERM then SIGKILL) before the next framework.
# start_cmd entries may use {model} / {model_path} placeholders ({model_path}
# resolves to the local HF-cache snapshot path when the model is cached).
# ----------------------------------------------------------------------------
DEFAULT_FRAMEWORKS = {
    "omlx": {
        "name": "OMLX",
        "model_source": "hf",
        "notes": "Model, context (131072), max-tokens (65536) and reasoning are applied PER MODEL from ~/.omlx/model_settings.json. The server discovers models from the HF cache — an incomplete snapshot dir hides a model from discovery — and serves whichever weights are RESIDENT regardless of the requested id, so the tool loads the selected model and waits for residency before any cell (ensure_single_model). The run's Thinking level is applied via the model entry's chat_template_kwargs.reasoning_effort, rewritten before start and restored after. MTP speculative decoding via the embedded mlx-vlm engine when the entry sets vlm_mtp_enabled + vlm_mtp_draft_model.",
        "port": 7001,
        "model": "Jundot/Qwen3.8-27B-oQ8e-mtp",
        "model_gb": 28, "ctx_tokens": 131072,
        # omlx has no CLI reasoning flag — the level lives in this per-model
        # settings file (applied at request time). The benchmark rewrites
        # models[<model>].chat_template_kwargs[reasoning_key] per run and
        # restores the original value afterwards.
        "reasoning_file": "~/.omlx/model_settings.json",
        "reasoning_key": "reasoning_effort",
        # {slots}: parallel-users mode pins the engine's concurrency knob to
        # the user count, so the typed start command shows exactly how many
        # sessions each server is serving (serial runs: 1 — benchtest sends
        # one request at a time anyway; OMLX's own default is 8)
        "start_cmd": ["omlx", "serve",
                      "--max-concurrent-requests", "{slots}",
                      "--port", "7001"],
    },
    "mtplx": {
        "name": "MTPLX",
        # No reasoning_override: MTPLX runs at the run's thinking level like
        # every other engine. (It used to be pinned low because older builds
        # stalled during long silent thinking; with --stream-stall-deadline-s
        # 900 it passed prefill, decode and MMLU at medium, 2026-11-28.)
        # model_source "mtplx": MTPLX-format repos (named *MTPLX* or carrying
        # .mtplx-source.json). They live in the shared HF cache like every
        # other engine's models; ~/.mtplx/models is a legacy fallback.
        "model_source": "mtplx",
        "notes": "All parameters are CLI flags applied at server start (this command). --reasoning-effort is the run's Thinking level (Run tab) via the {reasoning} placeholder; the served model id is normalized (e.g. mtplx-qwen38-27b-optimized-quality) and auto-adopted. Models are read from the shared Hugging Face cache ({mtplx_model} = the repo's snapshot path); un-migrated models fall back to MTPLX's own ~/.mtplx/models store by repo id. Performance note (from mtplx status): the turbo profile's compiled MTP-verify only applies to sequences ≤ 32768 tokens — LONG-task cells whose context grows past that fall back to eager verification.",
        "port": 7002,
        "model": "mtplx-qwen38-27b-optimized-quality",
        # repo: the HF repo behind the normalized served id; also the id used
        # for the CLI --model flag and the ~/.mtplx/models directory.
        "repo": "Youssofal/Qwen3.8-27B-MTPLX-Optimized-Quality",
        "model_gb": 28, "ctx_tokens": 131072,
        # {reasoning} expands to these flags per task type (see top-level
        # 'reasoning' in config.json): low for standard tasks, medium for LONG.
        "reasoning_flags": {
            "low": ["--reasoning-effort", "low"],
            "medium": ["--reasoning-effort", "medium"],
            "high": ["--reasoning-effort", "high"],
        },
        "start_cmd": ["mtplx", "serve",
                      "--model", "{mtplx_model}",
                      "--context-window", "{ctx}",
                      "--max-tokens", "{max_tokens}",
                      "--max-active-requests", "{slots}",
                      "{reasoning}",
                      "--port", "7002"],
    },
    # No MTP support in mlx-lm, so this runs the plain 8-bit conversion of the
    # same base model — a useful "reference runtime" row rather than a like-
    # for-like MTP comparison. Context length follows the model config; there
    # is no server-side context flag in mlx-lm. --max-tokens here is the
    # server-side cap (its default of 8192 would truncate thinking models).
    "mlxvlm": {
        "name": "MLX-VLM",
        "model_source": "hf",
        # draft applies only to 27B-family builds; Flash-Next quants ship
        # native MTP and the external 27B-MTP-8bit draft head is
        # incompatible with their architecture
        "draft_skip_patterns": ["flash-next"],
        "port": 7003,
        "model": "Youssofal/Qwen3.8-27B-MTPLX-Optimized-Quality",
        "draft_model": "mlx-community/Qwen3.8-27B-MTP-8bit",
        "model_gb": 28, "ctx_tokens": 131072,
        "notes": "mlx_vlm.server with MTP speculative decoding: the MTP-8bit draft pairs with the Youssofal-Quality weights. Reasoning maps to --enable-thinking; thinking_budget is hard-blocked by mlx_vlm while the draft is loaded, so no budget flags. No ctx flag - serves the model's native context (adopted at start). Per-request metrics from its JSON /metrics.",
        "reasoning_flags": {
            "low": [],
            "medium": ["--enable-thinking"],
            "high": ["--enable-thinking"]
        },
        "start_cmd": ["python3", "-m", "mlx_vlm.server",
                      "--model", "{model}",
                      "{draft}",
                      "--max-tokens", "{max_tokens}",
                      "--max-num-seqs", "{slots}",
                      "{reasoning}",
                      "--port", "7003"],
    },
    # mlx-serve: vLLM-compatible server with the richest metrics surface of
    # all (Prometheus /metrics: TTFT/prefill/decode histograms, prefix cache,
    # speculative-decode counters). Preferred instance is GUI-started with
    # MTP (the benchmark reuses whatever is healthy on :7004 and adopts its
    # REAL context length from /v1/models); this start_cmd is the cold-start
    # fallback with PLD (on by default).
    "mlxserve": {
        "name": "MLX-Serve",
        "model_source": "hf",
        "notes": "--max-tokens/--reasoning-budget are request defaults set at start; the run's Thinking level: {reasoning} expands to --reasoning-budget <n> (1024 low / 4096 medium / 16384 high). --ctx-size is OVERRIDDEN by ~/.mlx-serve/model-settings.json (ctx_size, set to 131072) — the file wins. --metrics enables the Prometheus surface (on by default in the GUI, not the CLI). PLD speculative decoding is on by default.",
        "port": 7004,
        "model": "mlx-community/Qwen3.8-27B-8bit",
        "model_gb": 28, "ctx_tokens": 131072,
        # {reasoning} expands per task type: --reasoning-budget caps thinking
        # tokens per request (server default).
        # Medium/High: thinking on with NO token budget, like every other
        # engine — the level itself rides on each request as the template's
        # effort switch. A 4,096-token budget made llama.cpp end the thought
        # and then the reply with no answer (Aider HumanEval, 2026-11-30).
        "reasoning_flags": {
            "low": ["--reasoning-budget", "1024"],
            "medium": [],
            "high": [],
        },
        # --metrics: Prometheus surface (on by default in the GUI, not CLI).
        # mlx-serve 26.x cannot resolve a repo id (org/name) — it fails with
        # FileNotFound — so pass the local HF-cache snapshot path ({model_path});
        # it loads the same model fine. Served ctx follows
        # ~/.mlx-serve/model-settings.json (ctx_size), overriding --ctx-size —
        # the benchmark adopts the served value.
        "start_cmd": ["mlx-serve", "--model", "{model_path}",
                      "--serve", "--host", "127.0.0.1", "--metrics",
                      "--port", "7004", "--ctx-size", "{ctx}",
                      "--max-tokens", "{max_tokens}", "{reasoning}"],
    },
    # llama.cpp `llama serve` with native MTP speculative decoding — the only
    # runtime here that loads the GGUF MTP builds (Jackrong/Qwen3.8-*-MTP-GGUF).
    # {model} carries the -hf repo:quant spec; the FIRST start downloads it
    # into llama.cpp's own cache (~/.cache/llama.cpp, NOT the HF cache), so
    # this framework gets a 60-min start deadline. It serves ONE gguf under
    # its own file-derived id and ignores the request's model name, so it is
    # exempt from the served-id mismatch restart (see _adopt_served_model_id).
    # model_source "gguf" keeps HF-cache/MTPLX-store discovery from tagging
    # MLX safetensors builds as servable here. --metrics enables the
    # Prometheus surface scraped for server-side PP/TGS + draft-accept rate.
    "llamacpp": {
        "name": "llama.cpp (MTP)",
        "model_source": "gguf",
        "port": 7005,
        # was 7007 before v2.0: _migrate_llamacpp_port moves old configs, and
        # legacy_ports lets stop_framework clear a server left on the old port
        "legacy_ports": [7007],
        "model": "Jackrong/Qwen3.8-27B-MTP-GGUF:Q8_0",
        "model_gb": 30, "ctx_tokens": 131072, "max_tokens": 65536,
        # reasoning maps like the other runtimes: low = answer directly
        # (budget 0 — matches mlxvlm's low, and prevents Qwen3.8 burning the
        # whole output cap on <think> and reading as "empty response");
        # medium/high budgets match mlxserve's 4096/16384
        # Medium/High: unlimited thinking (llama.cpp's default) — see MLX-Serve
        "reasoning_flags": {
            "low": ["--reasoning-budget", "0"],
            "medium": [],
            "high": [],
        },
        "notes": "llama.cpp serve. MTP speculative decoding (draft-mtp, 2 draft tokens) is added only when the GGUF ships NextN layers ({mtp_spec}); a model without them would not start with those flags. The model is a repo:quant id: if that quant is already in the HF cache it is served straight from there (-m, no duplicate download); otherwise llama.cpp fetches it with -hf into ~/.cache/llama.cpp on first start (the start wait allows 60 min for that; later starts load from cache). Parity with the other rows: -c {ctx} pins the 131072 window (without it llama.cpp serves the model's native 262144), -n {max_tokens} sets the 65536 server output default (per-request harness caps still win), --reasoning-budget 0 turns thinking off at Low; Medium and High think without a budget (the level rides on each request as the template's effort switch). -fa on = flash attention, -ngl 99 = all layers on GPU.",
        # Unsloth's llama.cpp build (make llama-unsloth): stock llama.cpp
        # can't load Qwen3.8-Flash-Next's separate MTP head. Clear it to
        # fall back to `llama serve` from PATH.
        "llama_bin": "engines/llama-unsloth/llama-server",
        "start_cmd": ["{llama_bin}", "{hf_spec}",
                      "--parallel", "{slots}",
                      "{mtp_spec}",
                      "-fa", "on", "-ngl", "99", "--metrics",
                      "--host", "127.0.0.1",
                      "-c", "{ctx_total}", "-n", "{max_tokens}",
                      "{reasoning}",
                      "--port", "7005"],
    },
}

DEFAULT_CONFIG = {
    "host": "127.0.0.1",
    "port": 7090,
    "route_via_proxy": False,
    # (The thinking level is chosen per run in the Run tab, not here.)
    # Model sets: named per-framework model picks (each engine gets a
    # conversion its MTP implementation supports). Frameworks absent from a
    # set are disabled for that set and rejected at run start. The campaign
    # runner iterates sets; the dashboard dropdowns save to "selected".
    "model_set": "qwen38-27b",
    "model_sets": {
        "qwen38-27b": {
            "label": "Qwen3.8-27B", "group": "Qwen3.8-27B",
            "ctx_tokens": 131072, "max_tokens": 65536,
            "models": {
                "omlx": "Jundot/Qwen3.8-27B-oQ8e-mtp",
                "mtplx": "Youssofal/Qwen3.8-27B-MTPLX-Optimized-Quality",
                "mlxvlm": "Youssofal/Qwen3.8-27B-MTPLX-Optimized-Quality",
                "mlxserve": "Youssofal/Qwen3.8-27B-MTPLX-Optimized-Quality",
                "llamacpp": "Jackrong/Qwen3.8-27B-MTP-GGUF:Q8_0",
            },
        },
        "flash-next": {
            "label": "Qwen3.8-Flash-Next", "group": "Qwen3.8-Flash-Next",
            "ctx_tokens": 131072, "max_tokens": 65536,
            "models": {
                "omlx": "Jundot/Qwen3.8-Flash-Next-oQ4e-mtp",
                "mtplx": "Youssofal/Qwen3.8-Flash-Next-MTPLX-Optimized-Speed",
            },
        },
    },
    "frameworks": DEFAULT_FRAMEWORKS,
}


def _merge_config(base, override):
    """Shallow-merge override onto base; frameworks merged per-framework."""
    out = dict(base)
    for k, v in (override or {}).items():
        if k == "frameworks" and isinstance(v, dict):
            fws = dict(out.get("frameworks") or {})
            for fw, fwc in v.items():
                if fw in fws and isinstance(fwc, dict):
                    fws[fw] = {**fws[fw], **fwc}
                else:
                    fws[fw] = fwc
            out["frameworks"] = fws
        else:
            out[k] = v
    return out


def _atomic_write_json(path, data):
    """tempfile + os.replace: a crash mid-write can never truncate the
    user's global settings file."""
    d = os.path.dirname(path) or "."
    fd, tmp = tempfile.mkstemp(dir=d, prefix=".benchtest-tmp-")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def _migrate_mlxlm(cfg):
    """Rename the framework id mlxlm -> mlxvlm everywhere in a loaded config
    (frameworks + every model_set's models map), preserving key order. The
    wrapped engine is mlx-vlm; MLX-LM is a different project that does not
    support MTP for these models."""
    fw = cfg.get("frameworks")
    if isinstance(fw, dict) and "mlxlm" in fw:
        cfg["frameworks"] = {("mlxvlm" if k == "mlxlm" else k): v
                             for k, v in fw.items()}
    for s in (cfg.get("model_sets") or {}).values():
        if isinstance(s, dict) and isinstance(s.get("models"), dict) \
                and "mlxlm" in s["models"]:
            s["models"] = {("mlxvlm" if k == "mlxlm" else k): v
                           for k, v in s["models"].items()}
    return cfg


LLAMACPP_OLD_PORT, LLAMACPP_PORT = 7007, 7005


def _migrate_llamacpp_port(cfg):
    """llama.cpp moved 7007 -> 7005 so the engines sit on 7001–7005 with no
    gap. A config.json written before the move still pins 7007 in both
    "port" and the start_cmd "--port" value — move both together (moving
    one alone would health-check a port the server never binds). A port the
    user chose themselves (anything but 7007) is left alone."""
    lc = (cfg.get("frameworks") or {}).get("llamacpp")
    if isinstance(lc, dict) and lc.get("port") == LLAMACPP_OLD_PORT:
        lc["port"] = LLAMACPP_PORT
        cmd = lc.get("start_cmd")
        if isinstance(cmd, list):
            lc["start_cmd"] = [str(LLAMACPP_PORT)
                               if a == str(LLAMACPP_OLD_PORT) else a
                               for a in cmd]
        legacy = lc.setdefault("legacy_ports", [])
        if LLAMACPP_OLD_PORT not in legacy:
            legacy.append(LLAMACPP_OLD_PORT)
    return cfg


def load_config():
    """Load config.json over the built-in defaults. NEVER writes: importing
    this module is side-effect-free (a bare `import server` used to seed or
    rewrite config.json). Seeding a missing config.json is _startup()'s job,
    called only from main()."""
    cfg = json.loads(json.dumps(DEFAULT_CONFIG))  # deep copy of defaults
    if os.path.isfile(CONFIG_PATH):
        try:
            with open(CONFIG_PATH) as f:
                cfg = _merge_config(cfg, json.load(f))
        except (json.JSONDecodeError, OSError) as e:
            print(f"⚠ config.json unreadable ({e}) — using built-in defaults",
                  flush=True)
    return _migrate_llamacpp_port(_migrate_mlxlm(cfg))


def _seed_config():
    """First-run convenience: seed config.json from config.example.json so
    users can discover and edit it. Returns the config to use."""
    try:
        if os.path.isfile(CONFIG_EXAMPLE):
            with open(CONFIG_EXAMPLE, encoding="utf-8") as f:
                example = f.read()
            with open(CONFIG_PATH, "w", encoding="utf-8") as out:
                out.write(example)
            # return the EXAMPLE's values — the apply_model_set/save_config
            # below must not overwrite the just-seeded file with built-in
            # defaults, discarding the example's models/start commands
            return _merge_config(json.loads(json.dumps(DEFAULT_CONFIG)),
                                 json.loads(example))
        with open(CONFIG_PATH, "w", encoding="utf-8") as f:
            json.dump(DEFAULT_CONFIG, f, indent=2)
    except OSError:
        pass
    return CONFIG   # fall back to the already-loaded config


def save_config():
    """Persist the live config (e.g. after a model selection) to config.json."""
    try:
        _atomic_write_json(CONFIG_PATH, CONFIG)
        return True
    except OSError as e:
        log(f"could not save config.json: {e}", level="err")
        return False


CONFIG = load_config()
if not os.environ.get("BENCHTEST_WORK_DIR") and CONFIG.get("work_dir"):
    WORK_DIR = os.path.abspath(os.path.join(
        ROOT, os.path.expanduser(str(CONFIG["work_dir"]))))
# portability: a hart_path that just points at this checkout's default must
# not persist as an absolute path (a config.json copied elsewhere breaks)
if CONFIG.get("hart_path") and os.path.abspath(CONFIG["hart_path"]) == \
        os.path.join(ROOT, "hart", "hart.py"):
    CONFIG.pop("hart_path", None)
FRAMEWORKS = CONFIG["frameworks"]


def _fit_lookup():
    """Discovered candidates keyed by model id — for fit validation when a
    selection is applied. One disk scan per call (~1-2 s), fine on a click."""
    free, _ = available_ram()
    machine = discovery.machine_profile()
    out = {}
    for c in discovery.all_candidates(round(free / 1073741824, 1), FRAMEWORKS,
                                      machine):
        out[discovery.normalize_key(c["id"])] = c
    return out, machine


def _validate_fit(models_map):
    """Refuse combinations where a chosen model cannot fit this machine
    (machine_fit == wont-fit), naming the model and the numbers."""
    fitmap, machine = _fit_lookup()
    usable = machine.get("usable_gb")
    for fw, model in models_map.items():
        cand = fitmap.get(discovery.normalize_key(model))
        if not cand and model.startswith("/") and os.path.isdir(model):
            size = discovery.dir_size_gb(model)
            need = round(size * 1.1 + 2.0, 1) if size else None
            if need and usable and need > usable:
                raise ValueError(
                    f"{FRAMEWORKS[fw]['name']}: {model} needs ~{need} GB but "
                    f"this machine has ~{usable} GB usable — pick a smaller "
                    f"model")
            continue
        if not cand:
            continue
        mf = (cand.get("compat") or {}).get("machine_fit")
        if mf == "wont-fit":
            raise ValueError(
                f"{FRAMEWORKS[fw]['name']}: {model} needs ~{cand.get('need_gb')} GB "
                f"but this machine has ~{machine.get('usable_gb')} GB usable — "
                f"pick a smaller quant of the same family")


def apply_set_selection(names, validate_fit=True):
    """Apply a COMBINATION of model sets at once: each framework gets the
    model of the one ticked set that covers it. Two ticked sets covering the
    same framework is rejected — one run can only load one model per
    framework (run them via the campaign instead, which iterates sets)."""
    chosen = {}
    if validate_fit:
        pre = {}
        for n in names:
            s = (CONFIG.get("model_sets") or {}).get(n) or {}
            for fw, m in (s.get("models") or {}).items():
                pre.setdefault(fw, m)
        _validate_fit(pre)
    for n in names:
        s = (CONFIG.get("model_sets") or {}).get(n)
        if not s:
            raise ValueError(f"unknown model set {n!r}")
        for fw in (s.get("models") or {}):
            if fw in chosen:
                raise ValueError(
                    f"{FRAMEWORKS[fw]['name']} is selected by both "
                    f"{chosen[fw]!r} and {n!r} — a single run can only load "
                    f"one model per framework. Untick one, or use Run All "
                    f"(it benchmarks each ticked set in turn).")
            chosen[fw] = n
    for fw, cfg in FRAMEWORKS.items():
        if fw in chosen:
            s = CONFIG["model_sets"][chosen[fw]]
            cfg["model_available"] = True
            cfg["model"] = s["models"][fw]
            # mtplx loads weights by {repo} — always sync (see apply_model_set)
            cfg["repo"] = cfg["model"]
            if s.get("ctx_tokens"):
                cfg["ctx_tokens"] = s["ctx_tokens"]
            if s.get("max_tokens"):
                cfg["max_tokens"] = s["max_tokens"]
        else:
            cfg["model_available"] = False
    CONFIG["model_set"] = "+".join(names)
    save_config()
    return CONFIG["model_set"]


def apply_model_set(name=None):
    """Apply the active model set: each framework's model becomes the set's
    id; frameworks the set doesn't cover keep their model but are flagged
    unavailable (the UI disables them and run start rejects them). Sets may
    also pin ctx_tokens / max_tokens (a smaller-native-window model must not
    inherit the 131K window Qwen3.8 sets run with); every covered framework
    gets the set's values so switching sets restores them. A saved name of
    the form "a+b" is a merged selection (see apply_set_selection)."""
    name = name or CONFIG.get("model_set") or "qwen38-27b"
    sets = CONFIG.get("model_sets") or {}
    if "+" in name:
        parts = [p for p in name.split("+") if p in sets]
        if parts:
            try:
                return apply_set_selection(parts)
            except ValueError:
                pass  # stale combination — fall through to single-set logic
    if name not in sets:
        name = "qwen38-27b"
    CONFIG["model_set"] = name
    s = sets[name]
    if name == "selected":
        # Custom combination: every framework is ON — the user picks each
        # model in its dropdown. (A previous model-first selection may have
        # narrowed this set's models map; that map must not restrict here.)
        for cfg in FRAMEWORKS.values():
            cfg["model_available"] = True
            if s.get("ctx_tokens"):
                cfg["ctx_tokens"] = s["ctx_tokens"]
            if s.get("max_tokens"):
                cfg["max_tokens"] = s["max_tokens"]
        save_config()
        return name
    for fw, cfg in FRAMEWORKS.items():
        cfg["model_available"] = fw in (s.get("models") or {})
        if cfg["model_available"]:
            cfg["model"] = s["models"][fw]
            # mtplx loads weights by {repo} — a stale repo would silently
            # benchmark the PREVIOUS set's weights (observed live: the
            # flash-next run measured Quality because repo still said
            # Quality). Always sync repo to the set's model.
            cfg["repo"] = cfg["model"]
        if s.get("ctx_tokens"):
            cfg["ctx_tokens"] = s["ctx_tokens"]
        if s.get("max_tokens"):
            cfg["max_tokens"] = s["max_tokens"]
    save_config()
    return name


# process-start side effects (dirs, config seeding, model-set apply) live in
# _startup(), called from main() — importing this module touches nothing.


# ---- campaign ("Run All"): sequential runs across tasks × model sets ----
CAMPAIGN_FILE = os.path.join(ROOT, "campaign.json")
CAMPAIGN_ESTIMATES = {  # from measured runs on this machine class
    "qwen38-27b": "~3.5–4.5 days",
    "flash-next": "~2 days",
}


def _campaign_load():
    try:
        with open(CAMPAIGN_FILE) as f:
            return json.load(f)
    except (OSError, json.JSONDecodeError):
        return None


def _campaign_save(c):
    try:
        _atomic_write_json(CAMPAIGN_FILE, c)
    except OSError as e:
        log(f"could not save campaign state: {e}", level="err")


def campaign_plan(sets):
    """The run queue for the given model-set sequence: every task of TASKS
    for each set, frameworks auto-derived from each set's coverage."""
    tasks = [t["id"] for t in TASKS]
    return [{"set": s, "task_id": t} for s in sets for t in tasks]


def campaign_runner(mode, sets, resume_index=0, harnesses=None):
    """Run the whole plan sequentially, one run_benchmark per (set, task).
    Pause/resume via the Stop button + Resume; survives backend restarts
    through campaign.json. Re-raised RunStopped pauses the campaign.
    harnesses: the UI's selected harnesses (None = all six)."""
    plan = campaign_plan(sets)
    skipped = []
    sets_names = " + ".join(sets)
    camp = {"active": True, "status": "running", "mode": mode, "sets": sets,
            "harnesses": harnesses,
            "plan_total": len(plan), "index": resume_index,
            "current": None, "started": time.time(), "skipped": []}
    with LOCK:
        STATE["campaign"] = dict(camp)
    _campaign_save(camp)
    RUN_FLAG.set()
    log(f"campaign running: {mode} · {len(plan) - resume_index} of "
        f"{len(plan)} runs queued ({sets_names})", level="ok")
    i = resume_index
    try:
        while i < len(plan):
            step = plan[i]
            if not RUN_FLAG.is_set():
                raise RunStopped()
            camp["index"] = i
            camp["current"] = f"{step['set']} · {step['task_id']}"
            with LOCK:
                STATE["campaign"] = dict(camp)
            _campaign_save(camp)
            apply_model_set(step["set"])
            frameworks = [fw for fw, c in FRAMEWORKS.items()
                          if c.get("model_available", True)]
            task = next((t for t in TASKS if t["id"] == step["task_id"]), None)
            try:
                if not task:
                    raise ValueError(f"unknown task {step['task_id']}")
                run_benchmark({"frameworks": frameworks,
                               "harnesses": harnesses or list(HARNESS_LABELS.keys()),
                               "task_id": step["task_id"],
                               "prompt": task["prompt"],
                               "settings": {"temperature": 0.5, "top_p": 0.95,
                                            "max_tokens": 65536,
                                            "max_tokens_raw": 65536,
                                            "repeats": 1,
                                            "cell_timeout_s": CLI_TIMEOUT,
                                            "long_cell_timeout_s": 2700}})
            except RunStopped:
                raise
            except Exception as e:
                # one failed run never kills the campaign — record and move on
                skipped.append(f"{step['set']}/{step['task_id']}: {str(e)[:120]}")
                log(f"campaign run failed ({step['set']} · {step['task_id']}): "
                    f"{str(e)[:150]} — continuing", level="err")
            i += 1
        camp.update({"active": False, "status": "complete",
                     "completed": time.time()})
        if skipped:
            camp["skipped"] = skipped
        with LOCK:
            STATE["campaign"] = dict(camp)
        _campaign_save(camp)
        log(f"campaign complete: {len(plan)} runs", level="ok")
    except RunStopped:
        camp.update({"active": False, "status": "paused", "index": i,
                     "current": f"{plan[i]['set']} · {plan[i]['task_id']}"
                     if i < len(plan) else None})
        with LOCK:
            STATE["campaign"] = dict(camp)
        _campaign_save(camp)
        log(f"campaign paused at run {i + 1}/{len(plan)} — resume from the "
            f"dashboard", level="err")
    except Exception as e:
        camp.update({"active": False, "status": "failed",
                     "error": str(e)[:300], "index": i})
        with LOCK:
            STATE["campaign"] = dict(camp)
        _campaign_save(camp)
        log(f"campaign failed: {e}", level="err")


def _llamacpp_model_path(fw_cfg):
    """Local GGUF for a repo:quant model id (first shard of a split model),
    or None when that quant is not fully in the HF cache."""
    spec = fw_cfg.get("model", "")
    cd = discovery.cache_dirname(spec)
    if not cd:
        return None
    variants = discovery.gguf_variants(cd)
    want = spec.rsplit(":", 1)[-1].upper() if ":" in spec else None
    hit = (next((v for v in variants if v[0] == want), None) if want
           else (variants[0] if variants else None))
    return hit[1] if hit else None


def _llama_bin_cmd(fw_cfg):
    """llama.cpp server command: cfg["llama_bin"] (a path, relative to the
    benchtest folder) when set, else stock `llama serve` from PATH."""
    b = (fw_cfg.get("llama_bin") or "").strip()
    if not b:
        return ["llama", "serve"]
    p = os.path.expanduser(b)
    if not os.path.isabs(p):
        p = os.path.join(ROOT, p)
    if not os.access(p, os.X_OK):
        raise RuntimeError(
            f"llama.cpp binary {b} is not installed — run `make "
            "llama-unsloth` (or clear llama_bin to use `llama serve`)")
    return [p]


def _draft_matches_model(fw_cfg):
    """A "repo:file" MTP head belongs to that repo's model only (the 27B
    must not get the Flash-Next head); an absolute path always applies."""
    spec = (fw_cfg.get("mtp_draft") or "").strip()
    if os.path.isabs(os.path.expanduser(spec)):
        return True
    model_repo = (fw_cfg.get("model") or "").split(":", 1)[0]
    return spec.split(":", 1)[0].lower() == model_repo.lower()


def _repo_mtp_head(fw_cfg):
    """A draft head shipped in the model's own GGUF repo: an MTP head
    (mtp-*.gguf, the layout ggml-org, unsloth and most Qwen GGUF repos use)
    or a DFlash drafter (dflash-*.gguf, Muse Glimmer 1.5): the head of the
    same quant when there is one, else Q8_0, else the smallest. None when the
    repo has no finished head in the cache."""
    spec = fw_cfg.get("model", "")
    cd = discovery.cache_dirname(spec.split(":", 1)[0])
    if not cd:
        return None
    want = spec.rsplit(":", 1)[-1].upper() if ":" in spec else ""
    heads = []
    for snap in sorted(glob.glob(os.path.join(cd, "snapshots", "*")),
                       reverse=True):
        for dirpath, _d, files in os.walk(snap):
            for fn in files:
                if fn.lower().startswith(("mtp-", "dflash-")) \
                        and fn.lower().endswith(".gguf"):
                    p = os.path.join(dirpath, fn)
                    if os.path.isfile(p):      # symlink to a finished blob
                        heads.append((fn, p, os.path.getsize(p)))
        if heads:
            break
    if not heads:
        return None
    def rank(h):
        up = h[0].upper()
        return (0 if want and want in up else 1 if "Q8_0" in up else 2, h[2])
    return sorted(heads, key=rank)[0][1]


def _llamacpp_draft_path(fw_cfg):
    """Local file for cfg["mtp_draft"]: an absolute path, or
    "<repo>:<file name>" resolved in that repo's newest HF snapshot. With no
    mtp_draft set, the head shipped in the model's own repo."""
    spec = (fw_cfg.get("mtp_draft") or "").strip()
    if not spec:
        return _repo_mtp_head(fw_cfg)
    p = os.path.expanduser(spec)
    if os.path.isabs(p):
        return p if os.path.isfile(p) else None
    repo, _, fname = spec.partition(":")
    cd = discovery.cache_dirname(repo)
    if not cd or not fname:
        return None
    for snap in sorted(glob.glob(os.path.join(cd, "snapshots", "*")),
                       reverse=True):
        for dirpath, _d, files in os.walk(snap):
            if os.path.basename(fname) in files:
                hit = os.path.join(dirpath, os.path.basename(fname))
                if os.path.isfile(hit):        # symlink to a finished blob
                    return hit
    return None


def _start_cmd_preview(fw_cfg):
    """The start command as the dashboard shows it, or why it cannot be
    built yet (a model still downloading)."""
    try:
        return " ".join(resolve_start_cmd(
            fw_cfg, DEFAULT_REASONING))
    except RuntimeError as e:
        return f"(not startable yet: {e})"


def resolve_start_cmd(fw_cfg, reasoning_level=None, slots=1):
    """Expand {model} / {repo} / {model_path} / {draft} / {reasoning}
    placeholders in a framework's start_cmd.
      {model}      → the served/request model id (cfg["model"])
      {repo}       → the HF repo id (cfg["repo"] or cfg["model"]); MTPLX's CLI
                     --model flag needs the repo, not the normalized served id
      {model_path} → the local HF-cache snapshot path when the repo is cached
                     (some CLIs need a real path), else the model id
      {mtplx_model}→ MTPLX's --model argument: the repo's snapshot path in
                     the HF cache (the one model folder every engine shares),
                     else the repo id (MTPLX resolves it via ~/.mtplx/models)
      {draft}      → MLX-VLM speculative-decoding flags: expands to
                     ["--draft-model", <draft_model>, "--draft-kind", "mtp"]
                     when cfg["draft_model"] is set, else nothing (omitted).
                     Skipped for models matching cfg["draft_skip_patterns"]
                     (Flash-Next ships native MTP — the external 27B-MTP-8bit
                     draft head is incompatible with its architecture)
      {reasoning}  → the task-type reasoning flags: cfg["reasoning_flags"][
                     reasoning_level] (e.g. ["--reasoning-effort", "medium"]);
                     empty when the level has no mapping (flag omitted)
      {ctx}        → cfg["ctx_tokens"] — the model-set's context window
                     (a model with a smaller native window must not inherit
                     the 131K window the Qwen3.8 sets run with)
      {slots}      → parallel-user slot count (1 for normal runs, 4 in
                     parallel mode) — e.g. llama.cpp --parallel
      {ctx_total}  → ctx_tokens × slots — TOTAL context split across the
                     slots (llama.cpp divides -c by --parallel; to give each
                     user the full ctx window the total must be users × ctx)
      {max_tokens} → cfg["max_tokens"] — the model-set's output cap; must
                     stay below the window so harness budgets stay positive
      {hf_spec}    → llama.cpp model argument: ["-m", <local gguf path>] when
                     the repo:quant id resolves to a GGUF already in the HF
                     cache (serves the local file instead of re-downloading
                     ~28 GB into llama.cpp's own cache), else
                     ["-hf", <repo:quant>] (llama.cpp fetches it on start)"""
    repo = fw_cfg.get("repo") or fw_cfg.get("model", "")
    model_path = discovery.snapshot_dir(repo)
    draft_model = (fw_cfg.get("draft_model") or "").strip()
    cmd = []
    for part in fw_cfg.get("start_cmd", []):
        if part == "{model}":
            cmd.append(fw_cfg["model"])
        elif part == "{repo}":
            cmd.append(repo)
        elif part == "{model_path}":
            cmd.append(model_path or fw_cfg["model"])
        elif part == "{mtplx_model}":
            # MTPLX reads from the shared HF cache: pass the snapshot path
            # when the repo is there; otherwise the repo id, which MTPLX
            # resolves through its own store (~/.mtplx/models) or pulls
            cmd.append(discovery.mtplx_snapshot_dir(repo) or repo)
        elif part == "{ctx}":
            cmd.append(str(fw_cfg.get("ctx_tokens") or 131072))
        elif part == "{max_tokens}":
            cmd.append(str(fw_cfg.get("max_tokens") or 65536))
        elif part == "{ctx_total}":
            # TOTAL context across slots — parallel mode multiplies the
            # per-user window so each slot keeps its full share
            cmd.append(str(int(fw_cfg.get("ctx_tokens") or 131072)
                           * max(1, slots)))
        elif part == "{slots}":
            cmd.append(str(max(1, slots)))
        elif part == "{draft}":
            # draft compatibility gate: skip patterns match the SELECTED
            # model id (e.g. "flash-next" - its quants ship native MTP and
            # the 27B-MTP-8bit draft head is incompatible with it)
            model_l = (fw_cfg.get("model") or "").lower()
            if draft_model and not any(
                    p in model_l for p in fw_cfg.get("draft_skip_patterns", [])):
                cmd += ["--draft-model", draft_model, "--draft-kind", "mtp"]
        elif part == "{draft_path}":
            # local snapshot path of cfg["draft_model"] (for CLIs that spell
            # out their own draft flags, e.g. mlx_lm.server --draft-model)
            if draft_model:
                cmd.append(discovery.snapshot_dir(draft_model) or draft_model)
        elif part == "{hf_spec}":
            # llama.cpp model argument: serve the LOCAL gguf when the
            # repo:quant id is already in the HF cache, else let llama.cpp
            # fetch the spec (-hf) into its own cache on start
            gp = _llamacpp_model_path(fw_cfg)
            if not gp and discovery.cache_dirname(fw_cfg.get("model", "")):
                # the repo is in the HF cache but this quant is not complete
                # (a download in progress links each shard as it lands):
                # -hf would start a SECOND full download into llama.cpp's
                # own cache, so refuse instead
                raise RuntimeError(
                    f"{fw_cfg.get('model')} is not fully downloaded yet — "
                    "wait for every shard of this quant to finish")
            cmd += ["-m", gp] if gp else ["-hf", fw_cfg.get("model", "")]
        elif part == "{llama_bin}":
            cmd += _llama_bin_cmd(fw_cfg)
        elif part == "{mtp_spec}":
            # llama.cpp MTP speculative decoding, only for a GGUF that ships
            # NextN layers: with no MTP head the flags stop the server from
            # starting (AtomicChat Flash-Next Uncensored GGUF has none)
            # Two ways to MTP: NextN layers inside the model GGUF, or a
            # separate MTP head GGUF (cfg "mtp_draft": a local path or a
            # repo:filename in the HF cache) passed with --model-draft.
            # Flash-Next GGUFs ship without the head, so it comes separately.
            gp = _llamacpp_model_path(fw_cfg)
            spec_flags = list(fw_cfg.get("mtp_flags")
                              or ["--spec-type", "draft-mtp",
                                  "--spec-draft-n-max", "2"])
            draft = _llamacpp_draft_path(fw_cfg)
            if fw_cfg.get("mtp_draft") and not _draft_matches_model(fw_cfg):
                # a head configured for another model's repo: use the one
                # this model's own repo ships, if any
                draft = _repo_mtp_head(fw_cfg)
            elif fw_cfg.get("mtp_draft") and not draft:
                raise RuntimeError(
                    f"MTP draft head {fw_cfg['mtp_draft']} is not in the "
                    "cache yet — download it or clear mtp_draft")
            if draft and os.path.basename(draft).lower().startswith("dflash-"):
                # a DFlash drafter is a small model of its own, not an MTP
                # head: its own spec type, and its layers on the GPU too
                cmd += ["--model-draft", draft, "--spec-type", "draft-dflash",
                        "--spec-draft-n-max", str(DFLASH_DRAFT_N_MAX),
                        "-ngld", "99"]
            elif draft:
                cmd += ["--model-draft", draft] + spec_flags
            elif gp and discovery.gguf_has_mtp(gp):
                cmd += spec_flags
        elif part == "{reasoning}":
            cmd += (fw_cfg.get("reasoning_flags") or {}).get(
                reasoning_level or "", [])
        else:
            cmd.append(part)
    return cmd

# DFlash drafts a 16-token block per pass; llama.cpp's default draft window
# is 3 tokens. Measured on Muse Glimmer 1.5 Q8_0 (2026-12-20): window 15
# doubled the decode probe but slowed reasoning-heavy work; window 7 kept
# most of the probe gain and made every task set 13-25% faster at the same
# accuracy (COMPARISONS.md).
DFLASH_DRAFT_N_MAX = 7


def task_artifact(task_id):
    """The file a task asks for (tetris.html, review.md …), or None."""
    return next((t.get("artifact") for t in TASKS if t["id"] == task_id), None)


# 5 benchmark tasks — prompts that produce runnable/inspectable output.
TASKS = [
    {"id": "tetris", "name": "HTML Tetris game", "artifact": "tetris.html",
     "prompt": "Create a complete, playable Tetris game in a single HTML file with embedded CSS and JavaScript. Include score, level, next-piece preview, and keyboard controls. Return only the full HTML file in one ```html code block."},
    {"id": "codereview", "name": "Code review · find the planted defects", "artifact": "review.md",
     "prompt": "You are given the Python module review-sample.py — its full source is inlined below between <source> markers (agent harnesses also have it in the working directory). Review it like a senior engineer: find every real defect (there are at least 5; look carefully at query construction, function signatures, exception handling, slicing, resource handling, and shared state). Do exactly three things:\n"
               "1. For each defect found: assign a severity (critical, major, or minor), name the function it is in, describe what is wrong and when it bites, and give a concrete one-paragraph fix.\n"
               "2. Write a single markdown file named review.md containing: a header with counts by severity, one section per finding (severity, function, description, fix), and a final 'What is done well' list of at most 3 items.\n"
               "3. List nothing under findings that is not actually in the code — accuracy over volume.\n\n<source>\n@CODE_REVIEW_SOURCE@\n</source>"},
    {"id": "markdown", "name": "LONG · Markdown compiler + spec tests", "long": True,
     "artifact": "markdown.html",
     "prompt": "Build a Markdown compiler in a single HTML file: a two-pane editor (raw markdown left, live rendered HTML right) with a CommonMark-subset engine written from scratch (no libraries): ATX headings, paragraphs, bold/italic, inline code, fenced code blocks with language labels, links, images, unordered/ordered lists with nesting, blockquotes, horizontal rules, and tables. Include a built-in spec test panel with at least 20 test cases (input to expected HTML) covering edge cases like nested lists, unclosed fences, and emphasis inside code; run them on load and show pass/fail counts. Persist editor content to localStorage."},
        {"id": "agentconsole", "name": "LONG · Agent Console (chat → agent, skills, MCP deploy)", "long": True,
     "artifact": "index.html",
     "prompt": "Build a single-file 'Agent Console' — a chat UI that turns any OpenAI-compatible local endpoint into a tool-calling agent. Everything client-side, no libraries. Sections: (1) Connect: collapsible settings panel (base URL, e.g. http://localhost:7001/v1, optional API key), a Connect button that calls GET {base}/models, renders returned ids in a model dropdown, and shows a connected/error banner. (2) Chat: message list with user/assistant bubbles, markdown rendering for code and lists, timestamps, a 'clear conversation' button, and the last 20 exchanges persisted to localStorage and restored on reload. (3) Agent loop with tool calling: define exactly 4 built-in tools — http_get(url) for HTTP GET returning response text, http_post(url, body) for HTTP POST returning response text, now() for the current timestamp, and math_eval(expression) for safe arithmetic — and send them in the request's tools array using the OpenAI tool-calling protocol. When the model responds with tool_calls, execute each tool in JavaScript, append the results as role=tool messages, and re-request, looping until the model answers with plain content or 5 iterations. Render every tool call and its result as a collapsible block inside the transcript. (4) Skills: a Skills panel where the user loads a SKILL.md file via a file picker (or pastes one) — parse its YAML frontmatter into name and description, list loaded skills with enable/disable toggles, and prepend the body of every enabled skill to the system prompt of the next request. (5) MCP deploy: a Download MCP server button that generates a complete single-file Python MCP server (official mcp package, stdio transport, at least 3 tools wrapping the same HTTP helpers against the configured base URL) and downloads it as bench-mcp-server.py. (6) Self-test panel with a button that runs at least 5 checks and renders one line per check starting with a check mark or a cross, plus a final summary line in the exact form N/M passed: models endpoint reachable, chat completion returns content, a tool-call round-trip works (offer a math tool and ask the model to add 2 plus 2 via the tool), markdown rendering works, and SKILL.md frontmatter parsing works. Connection errors render as a readable error bubble. Return only the complete HTML."},
    # ---- industry-benchmark starter set (deterministic graders in qa.py) ----
    # single-shot codegen: the OFFICIAL OpenAI HumanEval, all 164 problems,
    # graded by the official check(candidate) protocol
    {"id": "humaneval", "name": "HumanEval · official 164",
     "artifact": "humaneval_solutions.py",
     # 164 problems through an agent harness don't fit a 15-min cap even
     # at ~100 tok/s: take the LONG time limit, but NOT the long reasoning
     # level or HART's long-task epoch budget (those stay comparable)
     "long_time": True,
     # all 164 solutions in one reply: ~24K prompt + ~70K of code. At 64K
     # the reply is cut off around problem 80 (observed on OMLX raw)
     "min_ctx": 131072,
     "prompt": qa.humaneval_prompt()},
    # knowledge: the OFFICIAL MMLU test set — 40 questions stratified across
    # all 57 subjects (seed-pinned), graded by exact answer match
    {"id": "mmlu", "name": "MMLU · official test set",
     "artifact": "mmlu_answers.txt",
     "prompt": qa.mmlu_prompt()},
    # BFCL-style single-turn function calling: one JSON array of calls,
    # graded by name+arguments match per case
    {"id": "bfcl", "name": "BFCL-style · function calling",
     "artifact": "bfcl_answers.json",
     "prompt": qa.bfcl_prompt()},
    # RULER-style needle-in-a-haystack at ~60K tokens: prefill-heavy, graded
    # by exact-match of the 4 hidden values (@RULER_CONTEXT@ inlined at run)
    # length-controlled probes: prefill-bound (8K in / 16 out) and
    # decode-bound (tiny in / long out) — the curves llama-bench publishes
    {"id": "prefill_probe", "name": "Probe · prefill 8K→one word",
     # 16 output tokens once; reasoning models spent all 16 thinking and the
     # raw cells errored with no answer (2026-11-23), losing the very prefill
     # measurement the probe exists for. Room to think; prefill still
     # dominates the cell, and the grader checks the one-word answer.
     "max_tokens": 1024, "probe": True,
     "prompt": qa.prefill_probe_prompt()},
    {"id": "decode_probe", "name": "Probe · decode →1200 lines",
     # 1..1200 one per line is ~4,900 tokens: at 4,096 every raw cell hit
     # the cap and was marked truncated (2026-11-24); at Medium thinking
     # MLX-VLM spent most of 8,192 thinking first (raw+ 51, 2026-11-30)
     "max_tokens": 16384, "probe": True,
     "prompt": qa.decode_probe_prompt()},
    {"id": "ruler64k", "name": "RULER · NIAH 52K + 8K answer",
     "artifact": "ruler_answers.json",
     # per-task output cap: the answer is 4 numbers, but reasoning models
     # think first — at 4K, MTPLX spent all 4,096 tokens reasoning and never
     # answered. 52K haystack + 8K stays inside a 64K window (MTPLX rejects
     # prompt+max_tokens > ctx with a 400).
     "max_tokens": 8192,
     "min_ctx": 65536,
     "prompt": qa.ruler_prompt()},
    # real Exercism exercises (the source of aider's polyglot benchmark):
    # four official unittest suites, graded unmodified
    {"id": "polyglot", "name": "Exercism editing · 4 official suites",
     "prompt": qa.polyglot_prompt()},
    # Terminal-Bench-style shell task: fix a 3-bug report pipeline, graded
    # by its own check script
    {"id": "termfix", "name": "Terminal · fix the report pipeline",
     "prompt": qa.termfix_prompt()},
]

RAWPLUS_MAX_ROUNDS = 4  # 4 x per-chunk cap; context 261k holds prompt+output

# ---- capacity planner --------------------------------------------------------
# KV memory is the dominant cost of parallel users: per token, per user,
# fp16 K+V = 2 x layers x kv_heads x head_dim x 2 bytes. The planner answers
# "for this model, ctx and user count: does the box fit, and how many users
# can it serve" before a run is fired.
def _mtplx_weight_gb(store):
    """Resident weight size for an MTPLX store dir: sum of the safetensors
    shards named in .mtplx-source.json (the 32 GB n-gram table and the draft
    sidecar stream from SSD on demand — they are not resident weights)."""
    try:
        files = json.load(open(os.path.join(store, ".mtplx-source.json"),
                               encoding="utf-8")).get("files") or {}
    except (OSError, json.JSONDecodeError):
        return None
    total = sum(f["size"] for n, f in files.items()
                if n.endswith(".safetensors")
                and not n.startswith(("ngram-table", "mtp.", "model-vision.")))
    return round(total / (1024 ** 3), 1) if total else None


def disk_gb_for_model(model):
    """A model's runnable weight size on disk, or None when it is not
    local: exact from the GGUF quant file, the HF-cache snapshot (MTPLX
    snapshots count only resident shards — the n-gram table and draft
    sidecar stream from SSD), the legacy MTPLX store or a folder path."""
    model = model or ""
    cd = discovery.cache_dirname(model)
    if cd:
        variants = discovery.gguf_variants(cd)
        if variants:   # one quant only — the runnable weight file
            for q, _path, gb in variants:
                if model.endswith(":" + q):
                    return gb
            return variants[0][2]
        snap = discovery.mtplx_snapshot_dir(model)
        if snap:
            gb = _mtplx_weight_gb(snap)
            if gb:
                return gb
        snap = discovery.snapshot_dir(model)
        if snap:
            gb = discovery.dir_size_gb(snap)
            if gb:
                return gb
        gb = discovery._snapshot_size_gb(cd)
        if gb:
            return gb
    store = discovery.legacy_mtplx_dir(model)
    if store:
        gb = _mtplx_weight_gb(store) or discovery.dir_size_gb(store)
        if gb:
            return gb
    if model.startswith("/") and os.path.isdir(model):
        gb = discovery.dir_size_gb(model)
        if gb:
            return gb
    return None


def model_weights_gb(fw):
    """The model's real size on disk for THIS framework's selection (see
    disk_gb_for_model); falls back to config.json's model_gb. Config
    defaults were hand-entered and wrong in both directions (Flash-Next:
    28 GB configured, 100.3 GB on disk; MTPLX Speed: 28 vs 76.3 GB)."""
    cfg = FRAMEWORKS[fw]
    gb = disk_gb_for_model(cfg.get("model"))
    return gb if gb else float(cfg.get("model_gb") or 30)


# Fastest Apple Silicon memory bus today is ~820 GB/s (M3 Ultra); leave room
# for newer chips. A figure above this cannot be weight-streaming bandwidth.
EST_GBPS_CEILING = 1500.0


def est_bandwidth_gbps(tgs, weight_gb):
    """Effective weight-streaming bandwidth: decode tok/s x GB read per token
    (the full weights for a dense model). Returns (gbps, note). For MoE
    models (each token reads only its experts) and MTP/speculative decoding
    (several tokens per weight pass) the product overstates the bus far past
    any real chip, so it is withheld rather than shown as a wrong number."""
    if not tgs or not weight_gb:
        return None, None
    gbps = round(float(tgs) * float(weight_gb), 1)
    if gbps > EST_GBPS_CEILING:
        return None, ("n/a: MoE or multi-token decoding reads less than the "
                      "full weights per token")
    return gbps, None


_IDLE_BASELINE = {"gb": None, "ts": 0.0}


def note_idle_baseline(gb, can_raise=False):
    """Record a used-RAM reading taken while no benchmark engine is loaded.

    Lower-only by default: a phase-start reading arrives between engines,
    where the PREVIOUS engine's memory may still be releasing — that is an
    upper bound, never evidence the machine got busier. Allowing it to
    RAISE the baseline made the planner compute 0 parallel users from a
    stacked seam while the run itself was completing phases fine. Only the
    genuinely-idle live path may raise, and only past a staleness window
    (real baselines do grow when the user opens apps)."""
    if not gb:
        return
    cur = _IDLE_BASELINE["gb"]
    if (cur is None or gb < cur
            or (can_raise and time.time() - _IDLE_BASELINE["ts"] > 1800)):
        _IDLE_BASELINE.update(gb=gb, ts=time.time())


def os_baseline_gb():
    """RAM the OS and apps hold — the part engines can never use, so the
    planner starts from usable - baseline instead of assuming a free
    machine. Measured live (Activity Monitor's Memory Used) only while no
    benchmark engine is loaded; during a run the last idle reading is used,
    because measuring then counts the engine's own weights as 'OS' (the
    planner showed 0 users for every engine mid-run)."""
    if not PROCS and not STATE.get("running"):
        free, total = free_ram()
        if total:
            note_idle_baseline(round((total - free) / (1024 ** 3), 1),
                               can_raise=True)
    return _IDLE_BASELINE["gb"]


ENGINE_OVERHEAD_GB = {   # rough per-engine runtime overhead, estimates
    "omlx": 3.0, "mtplx": 3.0, "mlxvlm": 2.0,
    "mlxserve": 3.0, "llamacpp": 2.0,
}


_MACHINE = {}


def _percentile(xs, q):
    xs = sorted(xs)
    if not xs:
        return None
    i = min(len(xs) - 1, max(0, round(q * (len(xs) - 1))))
    return round(xs[i], 2)


def _repeat_stats(rows):
    """p50/p90/p99 + mean for latency/tok/s over the repeat set of each
    (framework, harness, task) group. n=1 groups are skipped — a single
    sample has no percentiles."""
    groups = {}
    for r in rows:
        if r.get("status") != "done":
            continue
        k = (r.get("framework"), r.get("harness"), r.get("task_id"))
        g = groups.setdefault(k, {"latency": [], "tps": []})
        if r.get("latency") is not None:
            g["latency"].append(float(r["latency"]))
        if r.get("tps"):
            g["tps"].append(float(r["tps"]))
    out = {}
    for k, g in groups.items():
        if len(g["latency"]) < 2 and len(g["tps"]) < 2:
            continue
        out["%s/%s/%s" % k] = {
            "n": max(len(g["latency"]), len(g["tps"])),
            "latency_s": {p: _percentile(g["latency"], q)
                          for p, q in (("p50", .5), ("p90", .9), ("p99", .99))},
            "tps": {p: _percentile(g["tps"], q)
                    for p, q in (("p50", .5), ("p90", .9), ("p99", .99))},
            "mean_tps": round(sum(g["tps"]) / len(g["tps"]), 1) if g["tps"] else None}
    return out


def _drain_memory(target_gb, timeout_s=90, what=""):
    """Wait for the previous engine's memory to actually release after its
    port went free (teardown of an 80 GB model lags 30-60 s). Without this,
    back-to-back runs collide: the next engine loads on top of the old one
    and the memory watchdog stops a run that would have fit. Returns the
    used-GB when done (drained or timed out)."""
    t0 = time.monotonic()
    logged = False
    prev, flat = None, 0
    while time.monotonic() - t0 < timeout_s:
        u = used_ram_gb()
        if u is None or u <= target_gb:
            if logged and u is not None:
                log(f"memory released ({u} GB in use after "
                    f"{time.monotonic() - t0:.0f}s) — continuing"
                    f"{' ' + what if what else ''}")
            return u
        # the target comes from the idle baseline, which may be unknown or
        # stale (right after a backend start it defaults low): once memory
        # has stopped falling for three samples (15 s) it has drained — what is left
        # is the OS and apps, and waiting out the timeout gains nothing
        flat = flat + 1 if prev is not None and prev - u < 0.5 else 0
        if flat >= 3:
            if logged:
                log(f"memory settled at {u} GB — continuing"
                    f"{' ' + what if what else ''}")
            note_idle_baseline(u)
            return u
        prev = u
        if not logged:
            log(f"waiting for the previous engine's memory to release "
                f"({u} GB in use, target ≤ {target_gb} GB, up to "
                f"{timeout_s}s){' ' + what if what else ''}", level="err")
            logged = True
        if not RUN_FLAG.is_set():
            return u
        time.sleep(5)
    u = used_ram_gb()
    log(f"memory did not drain within {timeout_s}s — still {u} GB in use"
        f"; continuing{' ' + what if what else ''}", level="err")
    return u


def _repro_metadata():
    """Everything needed to interpret a run later: interpreter, OS, chip,
    the code revision, pinned seeds and the exact engine commands. The
    expanded argv is in hand at start; seeds live in qa.py."""
    commit = None
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=ROOT, capture_output=True, text=True,
            timeout=5).stdout.strip() or None   # read-only query
    except Exception:
        pass
    m = _machine() or {}
    return {
        "benchtest_version": __version__,
        "methodology": METHODOLOGY_VERSION,
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "chip": m.get("chip"), "ram_gb": m.get("total_gb"),
        "commit": commit,
        "seeds": {"mmlu": 20261115, "ruler": 20261110},
        "engines": {fw: {"model": c.get("model"),
                         "start_cmd": c.get("start_cmd")}
                    for fw, c in FRAMEWORKS.items() if c.get("model")},
    }


def _stop_reason():
    """Human phrase for whoever cleared RUN_FLAG: the memory watchdog
    (system at the memory cliff, partial results saved) or the user."""
    return ("stopped by the memory watchdog (system at the memory cliff — "
            "completed cells saved)"
            if _RUN_STATE.get("watchdog_stop") else "stopped by user")



def _machine():
    """discovery.machine_profile() memoized — RAM and chip do not change
    while the backend runs, and each call spawns two sysctl processes."""
    if not _MACHINE:
        _MACHINE.update(discovery.machine_profile())
    return _MACHINE


# ---- parallel-users recommendation -----------------------------------------
# One formula, replicable on any machine, shown verbatim in the UI:
#
#   room      = usable RAM - OS/apps baseline - weights - draft - engine overhead
#   per user  = KV(ctx x fill) — or the measured GB/user from past parallel
#               runs on this engine+model, scaled to the requested ctx,
#               whichever is larger (engines allocate beyond raw KV)
#   max users = floor(room / per user), capped at MAX_USERS_CAP
#
# fill: an agent session is budgeted at its FULL window (tool output and
# reasoning pile up), a raw API call at half. Engines that reserve the KV
# for every slot at start (llama.cpp: -c ctx_total --parallel N) always pay
# the full window, whatever the harness.
#
# Evidence from past runs is reported next to the number ("ran N cleanly at
# this ctx") but never overrides it: a run that completed at a lower OS
# baseline is not proof that the same count fits today, and the previous
# 'floor' let a run where 1 of 9 sessions finished pin the budget at 9.
CTX_FILL = {"agent": 1.0, "raw": 0.5}
LOAD_ERROR_CLASSES = ("dropped", "timeout", "engine", "agent_exit")
MAX_USERS_CAP = 64
# engines whose KV cache for ALL slots is allocated when the server starts
PREALLOC_KV_ENGINES = {"llamacpp"}
RAW_HARNESS_LABELS = ("Raw (api)", "raw+")


def _capacity_failures_by_fw():
    """Capacity/load-related failed cells per framework, counted across the
    newest run JSONs (rows flagged capacity_related or
    timeout_under_parallel_load by the runner)."""
    files = sorted(glob.glob(os.path.join(RUNS_DIR, "*.json")),
                   key=os.path.getmtime)[-10:]
    counts = {}
    for f in files:
        try:
            with open(f, encoding="utf-8") as fh:
                d = json.load(fh)
        except (OSError, json.JSONDecodeError):
            continue
        if (d.get("parallel") or {}).get("users", 1) > 1 \
                and d.get("cleanup_scope") != "cell":
            continue
        for r in d.get("results", []):
            if r.get("status") != "error":
                continue
            if (r.get("capacity_related") or r.get("timeout_under_parallel_load")
                    or (r.get("user") is not None
                        and cell_error_class(r) in LOAD_ERROR_CLASSES)):
                fwid = r.get("framework")
                counts[fwid] = counts.get(fwid, 0) + 1
    return counts



def cell_error_class(row):
    """Coarse class of a failed cell: dropped (agent session produced
    nothing — the typical casualty of load), timeout, engine (server error),
    model (model-side: hallucinated URL, aider edit-format clash) or
    agent_exit (agent CLI quit early)."""
    e = row.get("error") or ""
    if "no output" in e:
        return "dropped"
    if "timeout after" in e:
        return "timeout"
    if "Scraping" in e or "Page.goto" in e:
        return "model"
    if "Unexpected server error" in e or "Internal Server Error" in e:
        return "engine"
    if row.get("harness") == "Aider":
        return "model"
    return "agent_exit"



def _model_key(model):
    return (model or "").split("/")[-1].split("--")[-1].lower()



_MEM_RESIDENT_CACHE = {"key": None, "data": None}
_MEM_PERUSER_CACHE = {"key": None, "data": None}
_OBS_USERS_CACHE = {"key": None, "data": None}


def _capacity_for(fw, users, ctx, cls="agent"):
    """Memory verdict for `users` parallel sessions at `ctx` tokens on `fw`,
    from the same engine plan the parallel-users table uses (one formula,
    one set of inputs — the two panels used to disagree):
        OS/apps baseline + weights (+ draft) + engine overhead
        + users x per-user memory   vs   usable RAM
    tight = within 10% of usable."""
    p = _engine_plan(fw, ctx)
    usable = p["usable_gb"]
    per = p["per_user_gb"][cls]
    kv_total = users * per
    total = p["fixed_gb"] + kv_total
    headroom = usable - total
    if headroom >= usable * 0.10:
        verdict = "fits"
    elif headroom >= 0:
        verdict = "tight"
    else:
        verdict = "exceeds"
    return {
        "users": users, "ctx": ctx, "weights_gb": p["weights_gb"],
        "kv_per_tok_mib": round(p["kv_bpt"] / (1024 * 1024), 3),
        "kv_total_gb": round(kv_total, 1), "overhead_gb": p["overhead_gb"],
        "baseline_gb": p["baseline_gb"], "draft_gb": p["draft_gb"],
        "total_gb": round(total, 1), "usable_gb": usable,
        "headroom_gb": round(headroom, 1), "verdict": verdict,
        "kv_source": p["kv_source"], "engine_overhead": p["overhead_source"]}


def _max_users_for(fw, ctx, cap=64, cls="agent"):
    """Largest user count whose total memory stays within usable RAM —
    the same number the parallel-users table shows for this ctx/class."""
    return min(cap, _engine_plan(fw, ctx)["max_users"][cls])


def _capacity_report():
    """Planner payload for the 'memory detail' panel: per selected engine,
    total GB for 1..6 parallel agent sessions at the model-set context,
    plus the max-users budget at set-ctx and at the 64K parallel profile.
    Every number comes from _engine_plan, so it always agrees with the
    parallel-users table."""
    usable = _machine().get("usable_gb")
    cap_failures = _capacity_failures_by_fw()
    out = {"usable_gb": usable, "frameworks": {}}
    for fw, cfg in FRAMEWORKS.items():
        model = cfg.get("model")
        ctx = cfg.get("ctx_tokens") or 131072
        entry = {"name": cfg.get("name"), "model": model,
                 "selected": bool(cfg.get("model_available", True) and model),
                 "ctx_tokens": ctx}
        if model:
            p = _engine_plan(fw, ctx)
            entry.update({
                "weights_gb": p["weights_gb"],
                "weights_source": p["weights_source"],
                "baseline_gb": p["baseline_gb"],
                "capacity_failures": cap_failures.get(fw, 0),
                "kv_per_tok_mib": round(p["kv_bpt"] / (1024 * 1024), 3),
                "kv_source": p["kv_source"],
                "users_table": [
                    {"users": n, "total_gb": c["total_gb"],
                     "verdict": c["verdict"]}
                    for n in range(1, 7)
                    for c in [_capacity_for(fw, n, ctx)]],
                "max_users_set_ctx": p["max_users"]["agent"],
                "max_users_64k": _engine_plan(fw, 65536)["max_users"]["agent"],
            })
        out["frameworks"][fw] = entry
    return out


def _polluted_baseline(gb):
    """A phase baseline far above the machine's idle level means the
    PREVIOUS engine was still resident when it was sampled. The cutoff is
    a quarter of physical RAM (32 GB on a 128 GB Mac), 30 GB when unknown."""
    total = _machine().get("total_gb")
    return gb > (total * 0.25 if total else 30)


def _run_files():
    """Saved runs in chronological order. By filename (YYYYMMDD-HHMMSS-…),
    not mtime: a copy, sync or restore rewrites mtimes, and the planner
    lets newer evidence supersede older."""
    return sorted(glob.glob(os.path.join(RUNS_DIR, "*.json")),
                  key=os.path.basename)


def _runs_key(files):
    try:
        newest = max(os.path.getmtime(f) for f in files) if files else 0
    except OSError:
        newest = 0
    return (len(files), newest)


def _iter_runs(files):
    for f in files:
        try:
            with open(f, encoding="utf-8") as fh:
                yield json.load(fh)
        except (OSError, json.JSONDecodeError):
            continue


def _clean_run_baseline(d):
    """The idle OS+apps level of one run: the lowest phase baseline that
    was not polluted by a still-resident previous engine. None if no phase
    of the run had a clean baseline."""
    vals = [m["baseline_gb"] for m in (d.get("memory") or {}).values()
            if m.get("baseline_gb") and not _polluted_baseline(m["baseline_gb"])]
    return min(vals) if vals else None


def _phase_baseline(d, m):
    """Baseline to subtract for one engine phase. A polluted phase baseline
    (previous engine still releasing when it was sampled — common before the
    inter-engine drain always ran) is replaced by the run's clean idle level,
    but only when the engine's own 'loaded' reading came in BELOW that
    polluted value, i.e. the old engine had finished releasing by then.
    Otherwise the phase cannot be measured and None is returned. (Discarding
    every polluted phase left MLX-Serve with no measurement at all and the
    planner fell back to its 100 GB disk size, against ~65 GB resident.)"""
    b, loaded = m.get("baseline_gb"), m.get("loaded_gb")
    if not b or not loaded:
        return None
    if not _polluted_baseline(b):
        return b
    if loaded < b:
        return _clean_run_baseline(d) or os_baseline_gb()
    return None


def _measured_resident():
    """{(fw, model_key): resident_gb} — RAM the engine holds once loaded:
    the MEDIAN over runs of (loaded - idle baseline). Median, not minimum:
    one reading taken while part of the model was paged out made the
    planner optimistic. For engines that allocate the KV of every slot at
    start (llama.cpp) that preallocation is subtracted, or the planner would
    count those users' KV twice. Readings far above the model's size on
    disk (an engine that kept ANOTHER model resident) are discarded."""
    files = _run_files()
    key = _runs_key(files)
    if _MEM_RESIDENT_CACHE["key"] == key:
        return _MEM_RESIDENT_CACHE["data"]
    acc = {}
    for d in _iter_runs(files):
        par = d.get("parallel") or {}
        for fw, m in (d.get("memory") or {}).items():
            base = _phase_baseline(d, m)
            if base is None or (m.get("loaded_gb") or 0) < 20:
                continue
            model = ((d.get("frameworks") or {}).get(fw) or {}).get("model")
            res = m["loaded_gb"] - base
            if fw in PREALLOC_KV_ENGINES:
                users = m.get("users") or par.get("users") or 1
                ctx = par.get("ctx_per_user") or PARALLEL_CTX
                bpt, _src = discovery.kv_bytes_per_token_for(model, None)
                res -= users * ctx * bpt / (1024 ** 3)
            disk = disk_gb_for_model(model)
            if disk and res > disk * 1.3 + 4:
                continue
            if res > 5:
                acc.setdefault((fw, _model_key(model)), []).append(res)
    # a 'loaded' sample taken while the previous engine was still unloading
    # overstates residency: drop readings > 30% above the smallest, then
    # take the median of the rest (one lucky low reading cannot decide)
    out = {}
    for k, v in acc.items():
        lo = min(v)
        out[k] = round(_median([x for x in v if x <= lo * 1.3]), 1)
    _MEM_RESIDENT_CACHE.update(key=key, data=out)
    return out


def _observed_max_users():
    """{(fw, model_key): {"agent": N, "agent_ctx": C, "raw": N, "raw_ctx": C,
    "shed": N, "shed_ctx": C}} from past parallel runs, judged on MEMORY:

    proven  — the engine logged no out-of-memory events during the phase,
              the memory watchdog did not stop the run, and at least 75% of
              that harness class's cells completed. Agent CLIs fail for
              reasons unrelated to memory (a model that reasons without
              answering, opencode's 'no output', a 30-min task timeout); the
              old all-cells-clean rule threw away runs that proved the fit.
    shed    — the smallest user count at which the engine DID log memory
              events (MTPLX: 14 allocation-failure sheds at 5 users)."""
    files = _run_files()
    key = _runs_key(files)
    if _OBS_USERS_CACHE["key"] == key:
        return _OBS_USERS_CACHE["data"]
    out = {}
    for d in _iter_runs(files):
        par = d.get("parallel") or {}
        users = par.get("users") or 0
        if users < 2:
            continue
        ctx = par.get("ctx_per_user") or PARALLEL_CTX
        fwmap = d.get("frameworks") or {}
        for fw, m in (d.get("memory") or {}).items():
            if not m.get("loaded_gb"):
                continue          # the engine never ran in this phase
            k = (fw, _model_key((fwmap.get(fw) or {}).get("model")))
            e = out.setdefault(k, {"agent": 0, "raw": 0, "agent_ctx": 0,
                                   "raw_ctx": 0, "agent_base": None,
                                   "raw_base": None, "shed": 0, "shed_ctx": 0})
            if m.get("memory_events"):
                # count it against the engine only when the previous engine
                # was gone: events in a phase that started on top of a
                # still-resident model (e.g. MTPLX at 3 users with 93.8 GB
                # already in use) are the stacking, not this engine's limit
                if _phase_baseline(d, m) is not None and \
                        (not e["shed"] or users < e["shed"]):
                    e["shed"], e["shed_ctx"] = users, ctx
                continue
            # a LATER run that carried at least as many users at the same
            # or larger window without memory events supersedes an older
            # shed (engines get updated: MTPLX shed at 3 users on 11-09 and
            # ran 3-5 users cleanly from 11-17 on)
            if e["shed"] and users >= e["shed"] and ctx >= e["shed_ctx"]:
                e["shed"], e["shed_ctx"] = 0, 0
            if d.get("watchdog_stop"):
                continue
            for cls in ("agent", "raw"):
                cells = [r for r in d.get("results", [])
                         if r.get("framework") == fw
                         and (r.get("harness") in RAW_HARNESS_LABELS) == (cls == "raw")]
                if not cells:
                    continue
                done = sum(1 for r in cells if r.get("status") == "done")
                if done / len(cells) >= 0.75 and \
                        (users, ctx) > (e[cls], e[cls + "_ctx"]):
                    e[cls], e[cls + "_ctx"] = users, ctx
                    e[cls + "_base"] = _clean_run_baseline(d)
    _OBS_USERS_CACHE.update(key=key, data=out)
    return out


def _measured_per_user():
    """{(fw, model_key): {"agent": GB, "raw": GB|None, "ctx": C}} — memory
    each parallel user added on top of the loaded engine, from run
    telemetry: (peak - loaded) / users, split by harness class (agent CLIs
    hold their own process memory on top of the engine's KV). Median over
    runs, normalized to a 64K window so the planner can scale it to any
    requested context. A phase whose baseline was polluted still counts
    when the engine's loaded reading shows the previous engine had gone."""
    files = _run_files()
    key = _runs_key(files)
    if _MEM_PERUSER_CACHE["key"] == key:
        return _MEM_PERUSER_CACHE["data"]
    acc = {}
    for d in _iter_runs(files):
        par = d.get("parallel") or {}
        users = par.get("users") or 0
        if users < 2:
            continue
        ctx = par.get("ctx_per_user") or PARALLEL_CTX
        for fw, m in (d.get("memory") or {}).items():
            if not m.get("peak_gb") or _phase_baseline(d, m) is None:
                continue
            model = ((d.get("frameworks") or {}).get(fw) or {}).get("model")
            bh = m.get("by_harness") or {}
            raw_peak = max([v for h, v in bh.items()
                            if h in RAW_HARNESS_LABELS and v] or [0])
            agent_peak = max([v for h, v in bh.items()
                              if h not in RAW_HARNESS_LABELS and v] or [0])
            if not bh:
                agent_peak = m["peak_gb"]
            k = (fw, _model_key(model))
            slot = acc.setdefault(k, {"agent": [], "raw": []})
            for cls, peak in (("agent", agent_peak), ("raw", raw_peak)):
                per = (peak - m["loaded_gb"]) / users if peak else 0
                if per >= 0.5:
                    slot[cls].append(per * PARALLEL_CTX / ctx)
    out = {}
    for k, v in acc.items():
        if not v["agent"] and not v["raw"]:
            continue
        out[k] = {"agent": round(_median(v["agent"]), 2) if v["agent"] else None,
                  "raw": round(_median(v["raw"]), 2) if v["raw"] else None,
                  "ctx": PARALLEL_CTX}
    _MEM_PERUSER_CACHE.update(key=key, data=out)
    return out


def _median(xs):
    # numbers only: missing metrics (None) are skipped, not sorted
    xs = sorted(x for x in xs if isinstance(x, (int, float))
                and not isinstance(x, bool))
    if not xs:
        return None
    m = len(xs) // 2
    return xs[m] if len(xs) % 2 else (xs[m - 1] + xs[m]) / 2




def _max_survived_used():
    """Highest system-wide used-GB any recent run survived (peak telemetry
    over clean-baseline phases). Informational only: macOS can ride past
    the wired-limit estimate by compressing, but planning against a peak
    that once survived is how a 9-user run kernel-panicked this machine."""
    best = 0.0
    for d in _iter_runs(_run_files()[-30:]):
        for m in (d.get("memory") or {}).values():
            if m.get("peak_gb") and not _polluted_baseline(
                    m.get("baseline_gb", 99)):
                best = max(best, m["peak_gb"])
    return round(best, 1)




def _draft_gb(cfg):
    """Weights of the speculative-decoding draft model the start command
    loads next to the main model ({draft} placeholder), 0 when none."""
    draft = (cfg.get("draft_model") or "").strip()
    if not draft or "{draft}" not in (cfg.get("start_cmd") or []):
        return 0.0
    model_l = (cfg.get("model") or "").lower()
    if any(p in model_l for p in cfg.get("draft_skip_patterns", [])):
        return 0.0
    snap = discovery.snapshot_dir(draft)
    return (discovery.dir_size_gb(snap) or 0.0) if snap else 0.0


def _baseline_estimate():
    """(gb, source) for the OS + apps share of RAM. Live idle reading when
    available; otherwise a conservative default of 10% of RAM (min 6 GB)
    so a missing reading never plans against an empty machine."""
    b = os_baseline_gb()
    if b:
        return b, "measured"
    total = _machine().get("total_gb") or 0
    return round(max(6.0, total * 0.10), 1), "estimated"


def _engine_plan(fw, ctx):
    """Every input and output of the memory formula for one engine at one
    per-user context — the single source for both planner panels."""
    cfg = FRAMEWORKS[fw]
    model = cfg.get("model") or ""
    machine = _machine()
    usable = machine.get("usable_gb") or 0
    baseline, baseline_src = _baseline_estimate()
    disk = model_weights_gb(fw)
    weights = disk
    weights_source = ("disk" if disk != float(cfg.get("model_gb") or 30)
                      else "config")
    measured = _measured_resident().get((fw, _model_key(model)))
    if measured:
        weights, weights_source = measured, "measured RAM"
    draft = round(_draft_gb(cfg), 1)
    if cfg.get("overhead_gb") is not None:
        overhead, overhead_src = float(cfg["overhead_gb"]), "config"
    else:
        overhead, overhead_src = ENGINE_OVERHEAD_GB.get(fw, 2.0), "estimate"
    kv_bpt, kv_src = discovery.kv_bytes_per_token_for(model, disk)
    prealloc = fw in PREALLOC_KV_ENGINES
    m = _measured_per_user().get((fw, _model_key(model)))
    if m is not None and not isinstance(m, dict):   # legacy float shape
        m = {"agent": float(m), "raw": None, "ctx": PARALLEL_CTX}
    scale = ctx / ((m or {}).get("ctx") or PARALLEL_CTX)
    per_user, theory, source = {}, {}, {}
    for cls, fill in CTX_FILL.items():
        f = 1.0 if prealloc else fill
        theory[cls] = ctx * f * kv_bpt / (1024 ** 3)
        meas = None
        if m:
            meas = m.get(cls)
            if meas is None and cls == "raw" and m.get("agent"):
                meas = m["agent"] * fill      # half-window shape
            meas = meas * scale if meas else None
        if prealloc:
            # KV is reserved at start; the measured growth is what each
            # session adds on top of it (buffers, the harness process)
            per_user[cls] = theory[cls] + (meas or 0)
            source[cls] = "KV reserved + measured" if meas else "KV reserved"
        elif meas and meas > theory[cls]:
            per_user[cls], source[cls] = meas, "measured"
        else:
            per_user[cls], source[cls] = theory[cls], "KV theory"
    fixed = baseline + weights + draft + overhead
    room = usable - fixed
    max_users, math = {}, {}
    for cls in CTX_FILL:
        u = per_user[cls]
        n = min(MAX_USERS_CAP, int(room // u)) if u > 0 and room >= u else 0
        max_users[cls] = n
        math[cls] = (
            f"floor(({usable} usable - {baseline} OS/apps"
            f" - {round(weights, 1)} model ({weights_source})"
            + (f" - {draft} draft" if draft else "")
            + f" - {overhead} engine) / {u:.2f} GB per user"
            f" ({source[cls]}; KV theory {theory[cls]:.2f})) = {n}")
    return {"fw": fw, "model": model, "usable_gb": usable,
            "baseline_gb": baseline, "baseline_source": baseline_src,
            "weights_gb": round(weights, 1), "weights_source": weights_source,
            "disk_gb": disk, "draft_gb": draft,
            "overhead_gb": overhead, "overhead_source": overhead_src,
            "kv_bpt": kv_bpt, "kv_source": kv_src, "prealloc_kv": prealloc,
            "fixed_gb": round(fixed, 1), "room_gb": round(room, 1),
            "per_user_gb": per_user, "per_user_theory_gb": theory,
            "per_user_source": source, "max_users": max_users,
            "math": math}


def parallel_users_report(ctx=None):
    """The planner payload: per engine, the parallel-user budget for agent
    and raw-API sessions. The headline is the memory formula, raised to what
    past runs PROVED fits (no engine memory events, >= 75% of cells done,
    same or larger context, similar idle load), and capped below any count
    at which the engine logged out-of-memory events. `basis_<cls>` says
    which of the three decided; the formula and its math are always
    included."""
    ctx = ctx or PARALLEL_CTX
    machine = _machine()
    usable = machine.get("usable_gb") or 0
    baseline, baseline_src = _baseline_estimate()
    observed = _observed_max_users()
    engines = []
    for fw, cfg in FRAMEWORKS.items():
        model = cfg.get("model")
        if not model:
            continue
        p = _engine_plan(fw, ctx)
        warnings = []
        if "flash-next" in model.lower() \
                and p["weights_source"] != "measured RAM":
            warnings.append(
                f"Flash-Next on {cfg.get('name') or fw} has no measured "
                f"SSD offload — plan for the full {p['weights_gb']} GB "
                "resident in RAM. A 9-user MLX-VLM + Flash-Next run "
                "kernel-panicked a 128 GB Mac; prefer OMLX/MTPLX (which "
                "stream part of it from SSD) or a 27B build here. The "
                "memory watchdog stops a run before it takes the machine "
                "down.")
        if p["baseline_source"] == "estimated":
            warnings.append(
                "OS/apps baseline not measured yet (an engine is loaded or "
                "the backend just started) — using 10% of RAM.")
        entry = {"fw": fw, "name": cfg.get("name"), "model": model,
                 "weights_gb": p["weights_gb"],
                 "weights_source": p["weights_source"],
                 "disk_gb": p["disk_gb"], "draft_gb": p["draft_gb"],
                 "overhead_gb": p["overhead_gb"],
                 "kv_kib_per_token": round(p["kv_bpt"] / 1024, 1),
                 "kv_source": p["kv_source"],
                 "prealloc_kv": p["prealloc_kv"],
                 "kv_gb_per_user": round(p["per_user_gb"]["agent"], 2),
                 "kv_gb_per_user_raw": round(p["per_user_gb"]["raw"], 2),
                 "kv_gb_per_user_source": p["per_user_source"]["agent"],
                 "kv_gb_per_user_theory": round(
                     p["per_user_theory_gb"]["agent"], 2),
                 "room_gb": p["room_gb"],
                 "warnings": warnings}
        ran = observed.get((fw, _model_key(model))) or {}
        entry["fixed_gb"] = p["fixed_gb"]
        for cls in CTX_FILL:
            formula = p["max_users"][cls]
            entry[f"formula_{cls}"] = formula
            entry[f"math_{cls}"] = p["math"][cls]
            entry[f"per_user_{cls}_gb"] = round(p["per_user_gb"][cls], 2)
            # proven: ran at >= this window without memory events, and the
            # machine's idle load today is not much heavier than it was then
            n_ran = ran.get(cls) or 0
            run_base = ran.get(cls + "_base")
            proven = n_ran if ((ran.get(cls + "_ctx") or 0) >= ctx and (
                run_base is None or p["baseline_gb"] <= run_base + 10)) else 0
            entry[f"ran_{cls}"] = proven
            n, basis = formula, "formula"
            if proven > n:
                n, basis = proven, "proven"
            # shed: the engine logged out-of-memory events at this count or
            # fewer users, at this window or a smaller one — stay below it
            shed = ran.get("shed") or 0
            if shed and (ran.get("shed_ctx") or 0) <= ctx and n >= shed:
                n, basis = max(1, shed - 1), "capped"
            entry[f"max_users_{cls}"] = n
            entry[f"basis_{cls}"] = basis
        entry["shed_at"] = ran.get("shed") or 0
        if entry["basis_agent"] == "proven":
            warnings.append(
                f"{entry['max_users_agent']} agent users ran without memory "
                f"errors at this context, more than the {entry['formula_agent']}"
                f" that fit in usable RAM: macOS compresses memory above the "
                f"limit, so each user runs somewhat slower.")
        if entry["shed_at"]:
            warnings.append(
                f"{cfg.get('name') or fw} logged out-of-memory events with "
                f"{entry['shed_at']} parallel users — the recommendation stays "
                f"below that.")
        engines.append(entry)
    survived = _max_survived_used()
    return {"machine": machine, "ctx": ctx,
            "os_baseline_gb": baseline,
            "os_baseline_source": baseline_src,
            "ceiling_gb": usable,
            "ceiling_source": "wired-limit estimate",
            "observed_peak_gb": survived or None,
            "usable_for_engines_gb": round(max(0.0, usable - baseline), 1),
            "fill": CTX_FILL, "prealloc_engines": sorted(PREALLOC_KV_ENGINES),
            "engines": engines}


# (a duplicate RAWPLUS_MAX_ROUNDS assignment here was removed —
# TestNoDuplicateDefs only walked FunctionDef/ClassDef and never saw it)

# ---- memory-pressure watchdog -----------------------------------------------
# Graceful last resort for MULTI-USER runs. Slow is fine — compressed
# memory, swap, engines shedding requests are all valid results the run
# should keep measuring. The watchdog acts only on sustained hard
# exhaustion: hard-free RAM under WD_FREE_FLOOR while parallel cells are in
# flight, for WD_TRIGGER_SAMPLES consecutive samples — the exact state that
# kernel-panicked this Mac on 2026-11-11 (9 users on MLX-VLM + Flash-Next,
# which has no SSD offload: ~100 GB resident; telemetry showed the run
# climbing to the 121 GB wired ceiling). On trigger it clears RUN_FLAG —
# the normal stop path, so everything finished so far is saved to runs/.
# It runs when the run's Memory guard (Run tab) is on.
WD_INTERVAL_S = 12        # seconds between samples
WD_TRIGGER_SAMPLES = 8    # ~96s at the floor before acting — prefill waves
                         # (6 users x 64K ctx, RULER alone prefills 60K
                         # tokens) dip memory deep but RECOVER in ~60-90s;
                         # that is "getting by slowly", not the cliff
WD_FREE_FLOOR = 0.02      # hard-free RAM fraction (2% of 128 GB ~ 2.6 GB)


class MemoryWatchdog:
    """Stops a multi-user run gracefully at the memory cliff. Lazy by
    design (see above): single-user runs are never touched — they are the
    baseline — and the model-load phase is immune because only samples
    taken while cells are RUNNING count."""

    def __init__(self, users, sample=None, interval=WD_INTERVAL_S,
                 trigger_after=WD_TRIGGER_SAMPLES, floor=WD_FREE_FLOOR,
                 enabled=True):
        self.users = users
        self.enabled = enabled   # per-run UI switch; config is the kill switch
        self.sample = sample or self._hard_free_frac
        self.interval = interval
        self.trigger_after = trigger_after
        self.floor = floor
        self.hits = 0
        self.stopped = False
        self._stop_evt = threading.Event()
        self._thread = None

    @staticmethod
    def _hard_free_frac():
        free, total = available_ram()   # strict: free+speculative+purgeable
        return (free / total) if total else 1.0

    def _cells_running(self):
        # rows read status "running" from creation (before the engine even
        # loads), so row status cannot mean "in flight" — count the cells
        # actually executing inside _work. During model load the counter is
        # 0 and the watchdog stays silent, exactly as designed.
        return (_RUN_STATE.get("cells_active") or 0) > 0

    def observe(self, free_frac, cells_running):
        """One decision, isolated from timing for tests. Returns True when
        the run was just stopped."""
        if self.users < 2 or self.stopped:
            return False
        if free_frac < self.floor and cells_running:
            self.hits += 1
        else:
            self.hits = 0
        if self.hits >= self.trigger_after:
            self.stopped = True
            RUN_FLAG.clear()
            _RUN_STATE["watchdog_stop"] = True
            return True
        return False

    def _loop(self):
        warned = False
        while not self._stop_evt.wait(self.interval):
            try:
                frac = self.sample()
                if frac < 0.10 and not warned:
                    warned = True
                    log(f"memory: hard-free at {frac:.0%} with "
                        f"{_RUN_STATE.get('cells_active') or 0} cells "
                        "active — watching (prefill waves recover on "
                        "their own)", level="err")
                elif frac >= 0.15:
                    warned = False
                if self.observe(frac, self._cells_running()):
                    log("\U0001f6d1 memory watchdog: hard-free RAM under "
                        f"{self.floor:.0%} for ~{self.hits * self.interval}s "
                        "with parallel cells in flight — stopping the run "
                        "gracefully so results are saved (the kernel would "
                        "panic otherwise). Turn off Memory guard in the Run "
                        "tab to run without it.", level="err")
                    return
            except Exception:
                pass    # a broken probe must never kill a healthy run

    def start(self):
        if self.enabled and self.users >= 2:
            self._thread = threading.Thread(target=self._loop,
                                            daemon=True, name="mem-watchdog")
            self._thread.start()
        return self

    def stop(self):
        self._stop_evt.set()


# ---- parallel-users mode ----------------------------------------------------
# N concurrent user sessions — one per ticked task, whatever the user
# ticks. The memory planner is ADVISORY (shown in the dashboard); it never
# blocks a run — an overloaded engine answering slower or shedding requests
# is a valid benchmark result. (A former hard cap of 5 dated from when the
# tool had four built-in tasks + custom; a planner-enforced cap was removed
# the same day it started refusing runs the hardware could actually run.)
#
PARALLEL_CTX = 65536
PARALLEL_MAX_TOKENS = 65536
# context windows the dashboard offers (per user); anything else is refused
CTX_CHOICES = (16384, 32768, 65536, 131072, 262144)


def requested_ctx(settings, default):
    """The run's context window per user from the dashboard's selector
    (settings.ctx_tokens), else `default`. Values outside CTX_CHOICES are
    rejected by _validate_run before a run starts."""
    try:
        v = int((settings or {}).get("ctx_tokens") or 0)
    except (TypeError, ValueError):
        v = 0
    return v if v in CTX_CHOICES else default


def apply_ctx(frameworks, ctx):
    """Pin every selected engine to `ctx` tokens per user, with the output
    cap no larger than the window (prompt + reply must fit, and MTPLX
    rejects max_tokens > ctx outright). Returns the saved caps for
    restore_ctx — the model set's own values come back after the run."""
    saved = {fw: (FRAMEWORKS[fw].get("ctx_tokens"),
                  FRAMEWORKS[fw].get("max_tokens")) for fw in frameworks}
    for fw in frameworks:
        FRAMEWORKS[fw]["ctx_tokens"] = ctx
        FRAMEWORKS[fw]["max_tokens"] = min(
            FRAMEWORKS[fw].get("max_tokens") or PARALLEL_MAX_TOKENS,
            PARALLEL_MAX_TOKENS, ctx)
    return saved


def restore_ctx(saved):
    # a key the framework did not have before the run is removed again, so
    # a parallel run's cap never sticks to the next run
    for fw, (c, m) in (saved or {}).items():
        for key, val in (("ctx_tokens", c), ("max_tokens", m)):
            if val is None:
                FRAMEWORKS[fw].pop(key, None)
            else:
                FRAMEWORKS[fw][key] = val


# ---------------------------------------------------------------------------
# Log-report task: the only data-analysis task in the suite. Its input is a
# fixture snapshotted from the PREVIOUS run's logs (never the current run,
# whose logs don't exist yet), so every harness — and every repeat — grades
# against identical, finite input. Agent harnesses read the files from disk;
# raw/raw+ get the compact parts inlined into the prompt.
# ---------------------------------------------------------------------------

# per-cell input fixtures: copied fresh into every harness workdir so each
# cell works on its own pristine copy (agents edit theirs in place)
# Exercism ships its answers next to each exercise: .meta/example.py is the
# reference solution, .approaches/ and .articles/ are worked solutions, and
# benchtest's own .solutions/ holds one for every exercise (the grader's
# self-check reads them from fixtures/, never from a cell). None of them may
# reach an agent's cell.
FIXTURE_ANSWER_DIRS = shutil.ignore_patterns(
    ".solutions", ".meta", ".approaches", ".articles")

TASK_FIXTURES = {
    "codereview": ("review-sample.py", "review-sample.py"),
    # trailing slash = copy the whole fixture dir into the cell workdir
    "polyglot": ("exercism/", "exercism/"),
    "termfix": ("termfix/", "termfix/"),
}


HARNESS_LABELS = {
    "raw": "Raw (api)",
    "rawplus": "raw+",
    "pi": "pi",
    "opencode": "opencode",
    "aider": "Aider",
    "hart": "hart",
}

# hart harness location — bundled in this repo under hart/ (so a fresh clone
# works out of the box); override via "hart_path" in config.json. Relative
# paths resolve against the repo root; ~ is expanded.
_hart_cfg = CONFIG.get("hart_path", os.path.join(ROOT, "hart", "hart.py"))
HART_PATH = os.path.expanduser(
    _hart_cfg if os.path.isabs(_hart_cfg) else os.path.join(ROOT, _hart_cfg))

# Routing for agent harnesses (pi/opencode). True = via the local
# measurement proxy, which adds per-request PP/TGS/TTFT to their rows.
# False = straight to the framework, byte-identical to an independent harness
# run (agent rows then report TPS only — raw keeps full metrics either way).
ROUTE_VIA_PROXY = bool(CONFIG.get("route_via_proxy", False))

# pi thinking-level suffix for --model (pi supports :off…:xhigh). Empty =
# inherit the server's reasoning setting like every other harness, so all
# cells share one uniform budget.

# Reasoning level per task type, applied at framework server start (each
# framework maps a level to its own CLI flags via reasoning_flags, or to the
# omlx settings file via reasoning_file). LONG tasks get a bigger thinking
# budget than standard tasks.
REASONING_CHOICES = ("low", "medium", "high")
DEFAULT_REASONING = "medium"


def reasoning_level_for(task_id=None, settings=None):
    """The run's thinking level: the Run tab's choice (settings.reasoning),
    fixed for the whole run; medium when a run doesn't say (API callers,
    campaigns). One level for every engine — nothing in config.json."""
    chosen = (settings or {}).get("reasoning")
    return chosen if chosen in REASONING_CHOICES else DEFAULT_REASONING


def agent_base_url(fw):
    port = PROXY_PORT if ROUTE_VIA_PROXY else FRAMEWORKS[fw]["port"]
    return f"http://127.0.0.1:{port}/v1"


def _inline_ruler(prompt):
    """Swap @RULER_CONTEXT@ for the deterministic ~60K-token haystack (same
    seed every run, so scores compare across engines and runs)."""
    ph = "@RULER_CONTEXT@"
    if ph in prompt:
        ctx, _needles = qa.build_ruler()
        prompt = prompt.replace(ph, ctx)
    return prompt


def prompt_for_harness(prompt, artifact, harness):
    """Agent harnesses must deliver files, not chat text — the raw prompt's
    “return only the HTML in one code block” instruction makes them answer
    inline and stall instead of using their write tools."""
    # the file-write augmentation is written for html apps; benchmark
    # artifacts (.py/.json) carry their own write-or-fenced-block contract
    if harness in ("raw", "rawplus") or not artifact \
            or not artifact.endswith(".html"):
        return prompt
    # Drop any sentence telling the model to answer inline in a code block —
    # exact canonical phrasing first, then any edited variant.
    base = re.sub(r"Return only the full HTML file in one ```html code block\.\s*$",
                  "", prompt)
    base = re.sub(r"[^.!?\n]*```html code block[^.!?\n]*[.!\n]?\s*", "", base).strip()
    return (base + f"\n\nDo not print the file contents in chat. Write the complete, "
            f"self-contained file to '{artifact}' in the current working directory; "
            f"it must run by simply opening it in a browser. "
            f"The file will be large: create it with the FIRST section using a "
            f"write, then add the remaining sections with edit/append operations "
            f"(a few thousand characters each) instead of emitting it all in one "
            f"response — never truncate the file to fit a single reply.")

# ----------------------------------------------------------------------------
# Shared state
# ----------------------------------------------------------------------------
STATE = {
    "running": False,
    "last_run_stats": None,
    "current_step": "",
    "run_started": None,
    "framework_status": {fw: "down" for fw in FRAMEWORKS},
    "results": [],
}
ACTIVITY = []          # list of {ts, msg, fw, harness, level}
ACTIVITY_MAX = 1500
RUN_FLAG = threading.Event()
LOCK = threading.RLock()
PROCS = {}             # fw -> subprocess.Popen
FW_LOGS = {}           # fw -> open log file for the framework's stdout
FW_REASONING = {}      # fw -> reasoning level the running server was started with
FW_SLOTS = {}          # fw -> parallel-slot count the running server was started with
CURRENT = {"proc": None, "sock": None}

CUR_LOCK = threading.Lock()
PREP_LOCK = threading.Lock()   # serializes per-framework agent-harness prep
# parallel users: EVERY in-flight CLI process / streaming socket, so Stop
# reaches all of them (the singletons above only track the most recent)
CURRENT_PROCS = set()
CURRENT_SOCKS = set()


class RunStopped(Exception):
    """Raised inside a benchmark worker when the user pressed Stop."""


class CellTimeout(Exception):
    """Raised when a raw/raw+ stream outlives the per-cell wall-clock cap.
    Mirrors the CLI harnesses' timeout row ("timeout after Ns") — without it
    those harnesses ignored the dashboard's Max cell run time and ran to
    their own fixed socket timeout. `partial` carries the answer streamed
    so far: like an agent's artifact, it is graded rather than thrown away
    (2026-11-23: MLX-VLM had written ~22K tokens of HumanEval when the cap
    hit and the cell scored 0)."""

    def __init__(self, msg, partial=""):
        super().__init__(msg)
        self.partial = partial or ""


def _task_settings(settings, task):
    """`settings` with the flags that belong to `task` alone: long_task for
    the multi-hour builds, long_time for HumanEval's longer limit. Parallel
    users each get their own task's flags, as a single-user cell does."""
    s = dict(settings)
    if task and task.get("long"):
        s["long_task"] = True
    if task and task.get("long_time"):
        s["long_time"] = True
    return s


def _cell_cap(settings):
    """Per-cell wall-clock cap in seconds, clamped 1 min..6 h: the
    dashboard's Max task run time (cell_timeout_s) or CLI_TIMEOUT. LONG
    tasks (the multi-hour builds) use long_cell_timeout_s when it is set,
    so a short everyday cap does not time out every long build."""
    key = ("long_cell_timeout_s"
           if (settings.get("long_task") or settings.get("long_time"))
           and settings.get("long_cell_timeout_s")
           else "cell_timeout_s")
    try:
        return max(60, min(21600, int(settings.get(key) or CLI_TIMEOUT)))
    except (TypeError, ValueError):
        return CLI_TIMEOUT


def request_stop():
    """Stop the run: clear the flag AND actively interrupt whatever cell is
    in flight (kill the CLI process group, shut the streaming socket) so the
    worker threads wake immediately instead of at their next checkpoint."""
    RUN_FLAG.clear()
    SWEEP_STOP.set()
    with CUR_LOCK:
        procs = {p for p in CURRENT_PROCS if p is not None}
        if CURRENT["proc"]:
            procs.add(CURRENT["proc"])
        socks = {s for s in CURRENT_SOCKS if s is not None}
        if CURRENT["sock"]:
            socks.add(CURRENT["sock"])
    # parallel users: stop EVERY in-flight cell, not just the most recent
    for p in procs:
        if p.poll() is None:
            try:
                os.killpg(os.getpgid(p.pid), signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                pass
    for s in socks:
        try:
            s.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass
        try:
            s.close()
        except OSError:
            pass


# the parallel user a worker thread serves, so its log lines say which one
_LOG_CTX = threading.local()


def log(msg, fw=None, harness=None, level=""):
    user = getattr(_LOG_CTX, "user", None)
    with LOCK:
        ACTIVITY.append({"ts": time.time(), "msg": msg, "fw": fw,
                         "harness": harness, "level": level,
                         **({"user": user} if user else {})})
        if len(ACTIVITY) > ACTIVITY_MAX:
            del ACTIVITY[: len(ACTIVITY) - ACTIVITY_MAX]
    # the harness goes in the file too, so an audit can tell cells apart
    tag = (f"{fw or 'sys'}{'/' + harness if harness else ''}"
           + (f"·u{user}" if user and harness else ""))
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} [{tag}] {msg}"
    print(line, flush=True)
    try:
        lp = os.path.join(LOG_DIR, "bench.log")
        try:
            if os.path.getsize(lp) > 10 * 1024 * 1024:   # rotate at 10 MB
                for i in range(3, 0, -1):   # .2→.3, .1→.2, log→.1
                    srcp = lp if i == 1 else f"{lp}.{i - 1}"
                    if os.path.exists(srcp):
                        os.replace(srcp, f"{lp}.{i}")
        except OSError:
            pass
        with open(lp, "a", encoding="utf-8") as f:
            f.write(line + "\n")
    except (OSError, UnicodeEncodeError):
        pass


# ----------------------------------------------------------------------------
# System helpers
# ----------------------------------------------------------------------------
_TOTAL_MEM = None
_RAM_CACHE = {"t": 0.0, "free": 0, "total": 0}


def available_ram():
    """RAM a model load can claim = free + speculative + purgeable. Inactive
    (cache) pages are NOT credited, by explicit operator decision: the cache
    is fungible and dynamic — its size swings constantly — so fit verdicts
    judge against hard-free RAM only, i.e. conservative. (macOS would in
    practice evict clean cache on demand, so a borderline model may read
    tight/wont-fit and still load.) DIFFERENT from free_ram() on purpose:
    the display follows Activity Monitor (Physical − Used, cache counts
    toward free); fit judging stays strict so a borderline model is flagged
    before it swaps."""
    total = _total_mem()
    try:
        if sys.platform == "darwin":
            out = subprocess.run(["vm_stat"], capture_output=True,
                                 text=True, timeout=5).stdout
            ps = int(re.search(r"page size of (\d+) bytes", out).group(1))
            n = 0
            for k in ("Pages free", "Pages speculative", "Pages purgeable"):
                m = re.search(k + r":\s+(\d+)", out)
                if m:
                    n += int(m.group(1))
            return n * ps, total
        if os.path.isfile("/proc/meminfo"):
            with open("/proc/meminfo") as f:
                for line in f:
                    if line.startswith("MemAvailable:"):
                        return int(line.split()[1]) * 1024, total
    except Exception:
        pass
    free, _ = free_ram()
    return free, total


def _total_mem():
    """Total RAM in bytes — computed once (macOS sysctl / Linux meminfo)."""
    global _TOTAL_MEM
    if _TOTAL_MEM is None:
        _TOTAL_MEM = 0
        try:
            if sys.platform == "darwin":
                _TOTAL_MEM = int(subprocess.run(
                    ["sysctl", "-n", "hw.memsize"],
                    capture_output=True, text=True, timeout=5).stdout.strip())
            elif os.path.isfile("/proc/meminfo"):
                with open("/proc/meminfo") as f:
                    for line in f:
                        if line.startswith("MemTotal:"):
                            _TOTAL_MEM = int(line.split()[1]) * 1024
                            break
        except Exception:
            _TOTAL_MEM = 0
    return _TOTAL_MEM


def free_ram():
    """Return (free_bytes, total_bytes) for the dashboard display: Activity
    Monitor semantics — Physical memory minus Memory Used, where Used =
    active (app) + wired + compressor-occupied. Cached/inactive files are
    NOT counted as used (operator call: cache is fungible, not blocked) so
    they sit on the free side of this equation. Linux: MemAvailable."""
    now = time.monotonic()
    if _RAM_CACHE["total"] and now - _RAM_CACHE["t"] < 3.0:
        return _RAM_CACHE["free"], _RAM_CACHE["total"]
    total = _total_mem()
    free = 0
    try:
        if sys.platform == "darwin":
            out = subprocess.run(["vm_stat"], capture_output=True,
                                 text=True, timeout=5).stdout
            ps = int(re.search(r"page size of (\d+) bytes", out).group(1))
            n = 0
            for k in ("Pages active", "Pages wired down",
                      "Pages occupied by compressor"):
                m = re.search(k + r":\s+(\d+)", out)
                if m:
                    n += int(m.group(1))
            free = max(total - n * ps, 0)
        elif os.path.isfile("/proc/meminfo"):
            with open("/proc/meminfo") as f:
                mi = {}
                for line in f:
                    if ":" in line:
                        k, v = line.split(":", 1)
                        mi[k] = int(v.split()[0]) * 1024
            free = mi.get("MemAvailable", mi.get("MemFree", 0))
    except Exception:
        pass
    _RAM_CACHE.update({"t": now, "free": free, "total": total})
    return free, total



def port_open(port):
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(1.0)
        return s.connect_ex(("127.0.0.1", port)) == 0


def framework_healthy(fw):
    """Framework is up when its OpenAI-compatible /v1/models answers."""
    cfg = FRAMEWORKS[fw]
    if not port_open(cfg["port"]):
        return False
    try:
        req = urllib.request.Request(f"http://127.0.0.1:{cfg['port']}/v1/models", method="GET")
        with urllib.request.urlopen(req, timeout=3) as r:
            return r.status == 200
    except Exception:
        return False


_get_json = discovery._get_json   # single definition lives in discovery


def _prom_scrape(text):
    """Parse Prometheus text exposition into {name: value}. Labels are
    stripped and summed across series (all metrics we read are counters or
    histogram _sum/_count, for which summing is correct); _bucket lines are
    dropped."""
    out = {}
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.rsplit(" ", 1)
        if len(parts) != 2:
            continue
        name, val = parts
        if "{" in name:
            name = name.split("{", 1)[0]
        if name.endswith("_bucket"):
            continue
        try:
            out[name] = out.get(name, 0.0) + float(val)
        except ValueError:
            pass
    return out


def server_snapshot(fw):
    """Server-side metric snapshot. OMLX: totals + split prefill/generation
    seconds. MTPLX: per-request 'recent' records. MLX-LM: none (client-side
    only). These give authoritative PP/TGS for ANY harness — including pi,
    whose non-streaming calls hide timing from clients."""
    cfg = FRAMEWORKS[fw]
    if fw == "omlx":
        s = _get_json(f"http://127.0.0.1:{cfg['port']}/admin/api/stats")
        u = _get_json(f"http://127.0.0.1:{cfg['port']}/admin/api/usage")
        if s is None:
            return None
        t = (u or {}).get("totals", {})
        return {"kind": "omlx",
                "prompt": s.get("total_prompt_tokens") or 0,
                "completion": s.get("total_completion_tokens") or 0,
                "pre_s": t.get("prefill_seconds") or 0.0,
                "gen_s": t.get("generation_seconds") or 0.0,
                "cache_eff": s.get("cache_efficiency")}
    if fw == "mlxserve":   # mlx-serve exposes a vLLM-compatible metric surface
        try:
            with urllib.request.urlopen(
                    f"http://127.0.0.1:{cfg['port']}/metrics", timeout=4) as r:
                m = _prom_scrape(r.read().decode("utf-8", "replace"))
        except Exception:
            return None
        if "vllm:prompt_tokens_total" not in m:
            return None
        return {"kind": "mlxserve",
                "prompt": m.get("vllm:prompt_tokens_total", 0),
                "completion": m.get("vllm:generation_tokens_total", 0),
                "pre_s": m.get("vllm:request_prefill_time_seconds_sum", 0.0),
                "gen_s": m.get("vllm:request_decode_time_seconds_sum", 0.0),
                "ttft_s": m.get("vllm:time_to_first_token_seconds_sum", 0.0),
                "ttft_n": m.get("vllm:time_to_first_token_seconds_count", 0),
                "cache": m.get("mlx_serve:prefix_cache_tokens_total", 0),
                # mlx-serve adds a request's tokens to the counters only when
                # it FINISHES (measured 2026-12-01: generation_tokens_total
                # stayed put for a streaming request) — the stall watchdog
                # must not read a frozen counter as a hang while one runs
                "running": m.get("vllm:num_requests_running", 0),
                "counts_at_end": True}
    if fw == "mlxvlm":  # mlx_vlm.server: JSON /metrics with per-request records
        m = _get_json(f"http://127.0.0.1:{cfg['port']}/metrics")
        if m is None:
            return None
        s = m.get("summary") or {}
        return {"kind": "mlxvlm",
                "prompt": s.get("prompt_tokens_total") or 0,
                "completion": s.get("completion_tokens_total") or 0,
                "recent": m.get("recent") or []}
    if fw == "mtplx":
        m = _get_json(f"http://127.0.0.1:{cfg['port']}/metrics")
        if m is None:
            return None
        return {"kind": "mtplx", "recent": m.get("recent") or [],
                "latest": m.get("latest")}
    if fw == "llamacpp":   # llama.cpp: Prometheus /metrics (--metrics flag)
        try:
            with urllib.request.urlopen(
                    f"http://127.0.0.1:{cfg['port']}/metrics", timeout=4) as r:
                m = _prom_scrape(r.read().decode("utf-8", "replace"))
        except Exception:
            return None
        if "llamacpp:prompt_tokens_total" not in m:
            return None
        return {"kind": "llamacpp",
                "prompt": m.get("llamacpp:prompt_tokens_total", 0),
                "completion": m.get("llamacpp:tokens_predicted_total", 0),
                "pre_s": m.get("llamacpp:prompt_seconds_total", 0.0),
                "gen_s": m.get("llamacpp:tokens_predicted_seconds_total", 0.0),
                # no ttft counters exposed — stubs keep the shared
                # mlxserve delta branch below usable
                "ttft_s": 0.0, "ttft_n": 0,
                "cache": m.get("llamacpp:prompt_tokens_cached_total", 0),
                "draft": m.get("llamacpp:spec_decode_num_draft_tokens_total", 0),
                "accepted": m.get("llamacpp:spec_decode_num_accepted_tokens_total", 0)}
    return None


OMLX_FLUSH_S = 6.0   # OMLX flushes its usage counters every ~5 s


def settled_snapshot(fw, timeout=20.0):
    """A server snapshot taken once OMLX's counters have stopped moving.
    OMLX 0.8.7 flushes a request's token counts before its prefill and
    generation SECONDS: read right after a cell, the seconds lagged by one
    request, so each probe's server speed was the previous one's (Qwen4
    decode read 1,835 then 164.7 for runs that took 164.9 and 219.6 tok/s,
    2026-12-20). Two reads a full flush interval apart that agree mean the
    cell is fully counted, and the next cell's 'before' starts clean."""
    snap = server_snapshot(fw)
    if fw != "omlx" or not snap:
        return snap
    keys = ("prompt", "completion", "pre_s", "gen_s")
    deadline = time.time() + timeout
    while time.time() < deadline:
        time.sleep(OMLX_FLUSH_S)
        nxt = server_snapshot(fw)
        if not nxt:
            return snap
        if all(nxt.get(k) == snap.get(k) for k in keys):
            return nxt
        snap = nxt
    return snap


def server_cell_delta(fw, before, after):
    """Per-cell server-side metrics from a before/after snapshot diff."""
    if not before or not after or before.get("kind") != after.get("kind"):
        return {}
    out = {}
    if before["kind"] == "omlx":
        dp = after["prompt"] - before["prompt"]
        dc = after["completion"] - before["completion"]
        dpre = max(after["pre_s"] - before["pre_s"], 0.0)
        dgen = max(after["gen_s"] - before["gen_s"], 0.0)
        # usage counters flush every ~5s — a diff window that small yields
        # garbage rates (observed 134k tok/s). Require a real timing window
        # and clamp to physically plausible ranges.
        if dp > 0 and dpre >= 2.0:
            pp = dp / dpre
            out["server_pp"] = round(pp, 1)
            if pp > 10000:   # counter-flush artifact — kept, but flagged
                out["server_pp_flagged"] = True
        if dc > 0 and dgen >= 2.0:
            tgs = dc / dgen
            out["server_tgs"] = round(tgs, 1)
            if tgs > 500:    # small models legitimately decode faster
                out["server_tgs_flagged"] = True
        out["server_prompt_tokens"] = dp
        out["server_completion_tokens"] = dc
    elif before["kind"] in ("mlxserve", "llamacpp"):
        dp = after["prompt"] - before["prompt"]
        dc = after["completion"] - before["completion"]
        dpre = max(after["pre_s"] - before["pre_s"], 0.0)
        dgen = max(after["gen_s"] - before["gen_s"], 0.0)
        dttft = after["ttft_s"] - before["ttft_s"]
        dtn = after["ttft_n"] - before["ttft_n"]
        # mlx-serve's prompt counter includes prefix-cache hits, which cost
        # no prefill time: dividing ALL prompt tokens by prefill seconds gave
        # 58,000–74,000 tok/s on agent cells (2026-11-23, 98% cache hits).
        # PP is compute speed, so count only the tokens actually prefilled;
        # the cache's effect is reported separately as a hit rate.
        # (llama.cpp's prompt counter already excludes cached tokens.)
        dcache = max(after.get("cache", 0) - before.get("cache", 0), 0)
        computed = dp - dcache if before["kind"] == "mlxserve" else dp
        if before["kind"] == "mlxserve" and dp > 0:
            out["server_cache_hit_pct"] = round(100.0 * min(dcache, dp) / dp, 1)
            if dpre > 0.01:
                out["server_pp_incl_cache"] = round(dp / dpre, 1)
        if computed > 0 and dpre > 0.01:
            pp = computed / dpre
            out["server_pp"] = round(pp, 1)
            if pp > 10000:
                out["server_pp_flagged"] = True   # same clamp policy as omlx
        if dc > 0 and dgen > 0.01:
            tgs = dc / dgen
            out["server_tgs"] = round(tgs, 1)
            if tgs > 500:
                out["server_tgs_flagged"] = True
        if dtn > 0 and dttft > 0:
            out["server_ttft_avg"] = round(dttft / dtn, 3)
        out["server_prompt_tokens"] = dp
        out["server_completion_tokens"] = dc
        if before["kind"] in ("mlxserve", "llamacpp"):
            # counters can reset mid-cell — a negative delta is noise
            out["server_cached_tokens"] = max(after["cache"] - before["cache"], 0)
        if before["kind"] == "llamacpp":
            # MTP speculative-decoding effectiveness: accepted / drafted
            dd = max(after["draft"] - before["draft"], 0)
            da = max(after["accepted"] - before["accepted"], 0)
            if dd > 0:
                out["server_draft_tokens"] = dd
                out["server_accept_rate"] = round(da / dd, 3)
    elif before["kind"] == "mlxvlm":
        fresh = _fresh_requests(before["recent"], after["recent"])
        pp, pp_m = _weighted_rate(fresh, ("prefill_tok_s",),
                                  ("prompt_tokens", "prefill_tokens"),
                                  ("prefill_s", "prefill_seconds"))
        tgs, tgs_m = _weighted_rate(fresh, ("decode_tok_s",),
                                    ("completion_tokens", "decode_tokens"),
                                    ("decode_s", "decode_seconds"))
        if pp is not None:
            out["server_pp"] = pp
            out["server_pp_method"] = pp_m
        if tgs is not None:
            out["server_tgs"] = tgs
            out["server_tgs_method"] = tgs_m
        ttfts = [r["ttft_s"] for r in fresh
                 if isinstance(r.get("ttft_s"), (int, float))]
        if ttfts:
            out["server_ttft_avg"] = round(sum(ttfts) / len(ttfts), 3)
        out["server_prompt_tokens"] = after["prompt"] - before["prompt"]
        out["server_completion_tokens"] = after["completion"] - before["completion"]
        out["server_requests"] = len(fresh)
    elif before["kind"] == "mtplx":
        fresh = _fresh_requests(before["recent"], after["recent"])
        out["server_requests"] = len(fresh)
        tts = [r["ttft_s"] for r in fresh
               if isinstance(r.get("ttft_s"), (int, float))]
        if tts:
            out["server_ttft_avg"] = round(sum(tts) / len(tts), 3)
        pp, pp_m = _weighted_rate(fresh,
                                  ("prefill_tok_s", "prompt_tps", "prefill_tps", "pp_tps"),
                                  ("prompt_tokens", "prefill_tokens"),
                                  ("prefill_s", "prefill_seconds"))
        tgs, tgs_m = _weighted_rate(fresh,
                                    ("decode_tok_s", "generation_tps", "gen_tps", "tgs"),
                                    ("completion_tokens", "decode_tokens"),
                                    ("decode_s", "decode_seconds", "generation_s"))
        if pp is not None:
            out["server_pp"] = pp
            out["server_pp_method"] = pp_m
            if any(r.get(pk) for pk in ("prefill_tok_s", "prompt_tps",
                                        "prefill_tps", "pp_tps")
                   for r in fresh
                   if isinstance(r.get(pk), (int, float)) and r[pk] >= 10000):
                out["server_pp_flagged"] = True
        if tgs is not None:
            out["server_tgs"] = tgs
            out["server_tgs_method"] = tgs_m
            if any(r.get(gk) for gk in ("decode_tok_s", "generation_tps",
                                        "gen_tps", "tgs")
                   for r in fresh
                   if isinstance(r.get(gk), (int, float)) and r[gk] >= 500):
                out["server_tgs_flagged"] = True
    return out


def _fresh_requests(before, after):
    """Requests in `after` that aren't in `before`. Identity is a per-request
    timestamp when the server exposes one (identical back-to-back requests
    collapsed under the old whole-record diff); the server's `recent` buffer
    is bounded, so an agent loop longer than the buffer can still lose its
    earliest requests — the :7010 proxy is the exact counter, this is the
    fallback view when traffic isn't routed through it."""
    def key(r):
        for k in ("ts", "time", "timestamp", "started_at", "id"):
            if r.get(k) is not None:
                return (k, r[k])
        return ("json", json.dumps(r, sort_keys=True))
    seen = {key(r) for r in before}
    return [r for r in after if key(r) not in seen]


def _weighted_rate(records, rate_keys, token_keys, sec_keys):
    """(rate, method): token-weighted total-tokens/total-seconds when the
    records carry token and second counters — a 20-token request then counts
    as much as it deserves, not as much as a 20k-token one — falling back to
    the unweighted mean of per-request rates when they don't."""
    def _first(r, keys):
        return next((r[k] for k in keys
                     if isinstance(r.get(k), (int, float)) and r[k] > 0), None)
    # weighted only when EVERY record carries both counters — deciding from
    # records[0] alone made a mixed buffer raise StopIteration→RuntimeError
    if all(_first(r, token_keys) is not None and _first(r, sec_keys) is not None
           for r in records):
        tot_t = sum(_first(r, token_keys) for r in records)
        tot_s = sum(_first(r, sec_keys) for r in records)
        if tot_t > 0 and tot_s > 0:
            return round(tot_t / tot_s, 1), "weighted"
    vals = [r[k] for r in records for k in rate_keys
            if isinstance(r.get(k), (int, float)) and r[k] > 0.5]
    if not vals:
        return None, None
    return round(sum(vals) / len(vals), 1), "mean-of-requests"


def log_device_info(fw):
    """OMLX device-info: chip context for reports (one line, once per start)."""
    cfg = FRAMEWORKS[fw]
    d = _get_json(f"http://127.0.0.1:{cfg['port']}/admin/api/device-info")
    if d:
        log(f"device: {d.get('chip_name')} {d.get('chip_variant')}, "
            f"{d.get('memory_gb')} GB, {d.get('gpu_cores')} GPU cores",
            fw=cfg["name"], level="ok")


def adopt_served_meta(fw):
    """Adopt runtime metadata from the served model entry (mlx-serve exposes
    context_length per model — GUI instances may differ from config)."""
    cfg = FRAMEWORKS[fw]
    if fw != "mlxserve":
        return
    try:
        with urllib.request.urlopen(
                f"http://127.0.0.1:{cfg['port']}/v1/models", timeout=5) as r:
            for entry in json.loads(r.read()).get("data", []):
                if entry.get("id") == cfg["model"] or entry.get("loaded"):
                    cl = entry.get("context_length")
                    if cl and cl != cfg.get("ctx_tokens"):
                        log(f"{cfg['name']} served context length {cl} "
                            f"(config had {cfg.get('ctx_tokens')}) — adopting",
                            fw=fw)
                        cfg["ctx_tokens"] = cl
                    break
    except Exception:
        pass


_FW_STATUS_TS = {"t": 0.0}


def refresh_fw_status_idle(max_age=4.0):
    """Re-check framework liveness for the UI while idle. The status map is
    otherwise a stale snapshot (set at startup / during runs), so externally
    killed servers kept showing green forever. TTL-cached: the UI polls
    /api/state every ~1.2s; dead ports refuse instantly, live ones are a
    cheap TCP connect (no HTTP GET — the run path uses framework_healthy)."""
    if time.monotonic() - _FW_STATUS_TS["t"] < max_age:
        return
    _FW_STATUS_TS["t"] = time.monotonic()
    for fw in FRAMEWORKS:
        if STATE["framework_status"].get(fw) != "starting":
            set_fw_status(fw, "up" if port_open(FRAMEWORKS[fw]["port"]) else "down")


def set_fw_status(fw, status):
    with LOCK:
        STATE["framework_status"][fw] = status


# ----------------------------------------------------------------------------
# Measurement proxy — agent harnesses (pi/opencode) point here instead of at
# the framework directly. Traffic is relayed untouched while per-request
# timing (TTFT / prefill / decode, from the SSE stream) is recorded, giving
# them the same PP/TGS metrics raw gets. Runs are sequential, so a single
# stats accumulator suffices.
# ----------------------------------------------------------------------------
PROXY_PORT = 7010
PROXY_STATE = {"target": None, "fw": None, "model": None}
PROXY_LOCK = threading.Lock()
PROXY_STATS = {}   # per-run aggregates (reset before each harness dispatch)
PROXY_TOTALS = {}  # cumulative since last manual clear (Proxy Inspector)
PROXY_LOG = []     # per-request records for reporting, capped
PROXY_LOG_MAX = 500
PROXY_ZERO = {"requests": 0, "prompt_tokens": 0, "completion_tokens": 0,
              "cached_prompt_tokens": 0,
              "ttft_sum": 0.0, "decode_sum": 0.0, "wall_sum": 0.0, "length_hits": 0}
PROXY_STATS.update(PROXY_ZERO)
PROXY_TOTALS.update(PROXY_ZERO)


def proxy_reset():
    # PROXY_ZERO is the single source of truth — a rebuilt literal here once
    # omitted length_hits, so every finish=length request raised KeyError
    # inside the lock and that cell's stats were silently dropped.
    with PROXY_LOCK:
        PROXY_STATS.clear()
        PROXY_STATS.update(PROXY_ZERO)


def proxy_read():
    with PROXY_LOCK:
        return dict(PROXY_STATS)


def _proxy_record(usage, t0, first_tok, last_tok, model=None, path="", stream=False, status=200,
                  finish=None):
    # durations pair with a monotonic t0 from the caller; `ts` stays
    # wall-clock purely for display in the Proxy Inspector
    mono = time.monotonic()
    # prompt-cache hits (OpenAI-style prompt_tokens_details; some servers
    # expose a top-level cached_tokens) — recorded so PP can be read against
    # uncached work instead of silently mixing cache-hit prefill in
    cached = ((usage or {}).get("prompt_tokens_details") or {}).get("cached_tokens") \
        or (usage or {}).get("cached_tokens") or 0
    rec = {"ts": time.time(), "path": path, "model": model, "stream": stream,
           "status": status, "finish": finish,
           "prompt_tokens": (usage or {}).get("prompt_tokens") or 0,
           "completion_tokens": (usage or {}).get("completion_tokens") or 0,
           "cached_prompt_tokens": cached,
           "ttft": round(first_tok - t0, 3) if first_tok else None,
           "decode": round(last_tok - first_tok, 3)
                     if (first_tok and last_tok and last_tok > first_tok) else None,
           "wall": round(mono - t0, 3)}
    with PROXY_LOCK:
        for store in (PROXY_STATS, PROXY_TOTALS):  # per-run + since-clear
            store["requests"] += 1
            if stream and first_tok:
                store["streamed"] = store.get("streamed", 0) + 1
            store["prompt_tokens"] += rec["prompt_tokens"]
            store["completion_tokens"] += rec["completion_tokens"]
            store["cached_prompt_tokens"] += cached
            if finish == "length":
                store["length_hits"] += 1
            if first_tok:
                store["ttft_sum"] += first_tok - t0
            if first_tok and last_tok and last_tok > first_tok:
                store["decode_sum"] += last_tok - first_tok
            store["wall_sum"] += mono - t0
        PROXY_LOG.append(rec)
        if len(PROXY_LOG) > PROXY_LOG_MAX:
            del PROXY_LOG[: len(PROXY_LOG) - PROXY_LOG_MAX]


class ProxyHandler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _relay_error(self, e):
        try:
            payload = e.read()
        except Exception:
            payload = b"{}"
        self.send_response(e.code)
        ctype = e.headers.get("Content-Type", "application/json") if e.headers else "application/json"
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def _relay(self):
        target = PROXY_STATE["target"]
        if not target:
            self.send_error(503, "no framework under test")
            return
        body = self.rfile.read(int(self.headers.get("Content-Length", 0) or 0))
        headers = {k: v for k, v in self.headers.items()
                   if k.lower() in ("content-type", "authorization", "accept")}
        t0 = time.monotonic()
        try:
            payload = json.loads(body) if body else None
        except json.JSONDecodeError:
            payload = None
        model = payload.get("model") if isinstance(payload, dict) else None
        stream = bool(isinstance(payload, dict) and payload.get("stream"))
        if isinstance(payload, dict) and "messages" in payload:
            # parity check: how many agent requests carried thinking-off
            ctk = payload.get("chat_template_kwargs") or {}
            off = ctk.get("enable_thinking") is False
            eff = ctk.get("reasoning_effort") is not None
            with PROXY_LOCK:
                for store in (PROXY_STATS, PROXY_TOTALS):
                    store["thinking_off_requests"] = (
                        store.get("thinking_off_requests", 0) + int(off))
                    store["effort_requests"] = (
                        store.get("effort_requests", 0) + int(eff))
                    store["chat_requests"] = store.get("chat_requests", 0) + 1
        # Ask streaming endpoints to include token usage; some clients omit it.
        injected = False
        if isinstance(payload, dict) and payload.get("stream") and "stream_options" not in payload:
            payload["stream_options"] = {"include_usage": True}
            body = json.dumps(payload).encode()
            headers["Content-Type"] = "application/json"
            injected = True
        req = urllib.request.Request(target + self.path, data=body or None,
                                     headers=headers, method=self.command)
        try:
            resp = urllib.request.urlopen(req, timeout=1800)
        except urllib.error.HTTPError as e:
            if injected and e.code == 400:  # server rejects stream_options — retry plain
                payload.pop("stream_options", None)
                body = json.dumps(payload).encode()
                try:
                    resp = urllib.request.urlopen(urllib.request.Request(
                        target + self.path, data=body, headers=headers,
                        method=self.command), timeout=1800)
                except urllib.error.HTTPError as e2:
                    _proxy_record(None, t0, None, None, model, self.path, stream, e2.code)
                    self._relay_error(e2)
                    return
                except Exception as e2:
                    _proxy_record(None, t0, None, None, model, self.path, stream, 502)
                    self.send_error(502, str(e2))
                    return
            else:
                _proxy_record(None, t0, None, None, model, self.path, stream, e.code)
                self._relay_error(e)
                return
        except Exception:
            _proxy_record(None, t0, None, None, model, self.path, stream, 502)
            self.send_error(502, "relay failed")
            return

        ct = resp.headers.get("Content-Type", "")
        if "event-stream" in ct:
            self.send_response(resp.status)
            self.send_header("Content-Type", ct)
            self.end_headers()
            first = last = None
            usage = None
            finish = None
            try:
                for raw in resp:
                    self.wfile.write(raw)
                    self.wfile.flush()
                    line = raw.decode("utf-8", "replace").strip()
                    if not line.startswith("data:"):
                        continue
                    d = line[5:].strip()
                    if d == "[DONE]":
                        break  # some servers keep-alive after DONE — stop reading
                    if not d:
                        continue
                    try:
                        chunk = json.loads(d)
                    except json.JSONDecodeError:
                        continue
                    if chunk.get("usage"):
                        usage = chunk["usage"]
                        last = time.monotonic()
                    for ch in chunk.get("choices") or []:
                        if ch.get("finish_reason"):
                            finish = ch["finish_reason"]
                        delta = ch.get("delta") or {}
                        if delta.get("content") or delta.get("reasoning_content") or ch.get("text"):
                            now = time.monotonic()
                            if first is None:
                                first = now
                            last = now
            except Exception:
                pass  # client disconnected mid-stream; keep what we measured
            _proxy_record(usage, t0, first, last, model, self.path, True, resp.status, finish)
        else:
            data = resp.read()
            resp.close()
            usage = None
            finish = None
            try:
                j = json.loads(data)
                usage = j.get("usage")
                ch = (j.get("choices") or [{}])[0]
                finish = ch.get("finish_reason")
            except Exception:
                pass
            self.send_response(resp.status)
            self.send_header("Content-Type", ct)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            _proxy_record(usage, t0, None, None, model, self.path, False, resp.status, finish)

    do_GET = _relay
    do_POST = _relay


class BenchHTTPServer(ThreadingHTTPServer):
    """socketserver's default request_queue_size is 5 on Python < 3.15 —
    fine for a dashboard, not for 64 concurrent benchmark sessions hitting
    the proxy. 128 is what 3.15 defaults to; pin it everywhere (F6)."""
    request_queue_size = 128


def start_proxy():
    srv = BenchHTTPServer(("127.0.0.1", PROXY_PORT), ProxyHandler)
    srv.daemon_threads = True
    threading.Thread(target=srv.serve_forever, daemon=True).start()


# ----------------------------------------------------------------------------
# Framework lifecycle
# ----------------------------------------------------------------------------
def _model_display(cfg):
    """Human-readable model name for the dashboard. MLX-Serve adopts its
    snapshot-hash id as the served model (that is what requests must use);
    resolve the hash back to its HF-cache repo (org/name) for display."""
    m = cfg.get("model") or ""
    if not m or "/" in m or m.startswith("models--"):
        return m
    for d in glob.glob(os.path.join(discovery.HF_CACHE,
                                    "models--*", "snapshots", m)):
        repo = os.path.basename(os.path.dirname(os.path.dirname(d)))
        return repo[len("models--"):].replace("--", "/")
    return m


def _adopt_served_model_id(fw, retries=10, delay=2.0):
    """Align cfg['model'] with the id the server actually serves. Frameworks
    like OMLX serve cache-style ids (org--name) while the config/picker use
    repo-style (org/name); match by normalized key so requests resolve.
    Right after a start, the server's discovery scan of the HF cache may be
    only partially complete (a 225GB cache takes a while to walk) — retry
    for a while before concluding the model isn't served. Falls back to
    adopting the single served id, else warns."""
    cfg = FRAMEWORKS[fw]
    want = discovery.normalize_key(cfg["model"])
    ids = []
    for _ in range(retries):
        try:
            with urllib.request.urlopen(
                    f"http://127.0.0.1:{cfg['port']}/v1/models", timeout=5) as r:
                ids = [m.get("id") for m in json.loads(r.read()).get("data", [])]
        except Exception:
            return
        if cfg["model"] in ids:
            return
        match = next((i for i in ids
                      if discovery.normalize_key(i) == want), None)
        if match:
            log(f"{cfg['name']} serves “{cfg['model']}” as “{match}” — adopting",
                fw=fw, level="ok")
            cfg["model"] = match
            return
        time.sleep(delay)
    if len(ids) == 1 and fw in ("omlx", "llamacpp"):
        # omlx serves whichever weights are RESIDENT regardless of the id
        # a request names; adopting the leftover here renamed the selection
        # while the leftover kept serving. Keep the selection — the sweep
        # unloads the leftover and ensure_single_model loads the selection.
        # (llamacpp is the same shape: one -hf gguf, served under its own
        # file-derived id, and every request is served that model whatever
        # model name it carries — renaming would desync config.json from the
        # -hf spec baked into start_cmd.)
        log(f"{cfg['name']} serves “{ids[0]}” but “{cfg['model']}” is selected — "
            f"keeping the selection (omlx loads it on request)", fw=fw, level="err")
        return
    # a single non-matching served id is NEVER adopted: the mismatch check
    # in start_framework restarts the server with the selection instead
    elif ids:
        log(f"⚠ configured model “{cfg['model']}” not in {cfg['name']}'s list "
            f"{ids} after {retries} checks — requests may fail", fw=fw, level="err")


def _served_model_ids(cfg):
    """Model ids the framework currently reports (empty when down/unknown)."""
    try:
        with urllib.request.urlopen(
                f"http://127.0.0.1:{cfg['port']}/v1/models", timeout=5) as r:
            return [m.get("id") for m in json.loads(r.read()).get("data", [])
                    if m.get("id")]
    except Exception:
        return []


def _omlx_resident_ids(cfg):
    try:
        stats = _get_json(f"http://127.0.0.1:{cfg['port']}/admin/api/stats")
        return [m.get("id") for m in
                ((stats or {}).get("active_models") or {}).get("models", [])
                if m.get("id")]
    except Exception:
        return []


def _omlx_discovered_ids(cfg):
    try:
        d = _get_json(f"http://127.0.0.1:{cfg['port']}/admin/api/models")
        return [m.get("id") for m in (d or {}).get("models", []) if m.get("id")]
    except Exception:
        return []


def _omlx_admin_refused(cfg):
    """The HTTP status when OMLX's admin API refuses benchtest (401/403:
    OMLX asks for a login or key on its admin endpoints), else None. Without
    this check a refused admin API read as an empty model list and was
    reported as an incomplete Hugging Face download (reported 2026-12-05)."""
    try:
        urllib.request.urlopen(
            f"http://127.0.0.1:{cfg['port']}/admin/api/models",
            timeout=4).close()
    except urllib.error.HTTPError as e:
        if e.code in (401, 403):
            return e.code
    except Exception:
        pass
    return None


def ensure_single_model(fw, wait_s=360):
    """THE invariant every omlx cell runs under: the SELECTED model is the
    one RESIDENT. omlx serves whatever weights are resident regardless of
    the id a request names (proven: cells asking for the Qwen build were
    served flash-next weights while flash-next was resident), so requesting
    the right id is not enough — the selection must be made resident:
      1. unload every resident that is not the selection
      2. if the selection is not resident: it must be DISCOVERED
         (/admin/api/models — an incomplete HF-cache snapshot hides models
         from omlx's discovery), then POST the load endpoint and wait
      3. True = invariant holds, cells may run. False = the selection
         cannot be served; callers must abort rather than benchmark the
         wrong weights."""
    if fw != "omlx":
        return True
    cfg = FRAMEWORKS[fw]
    want = discovery.normalize_key(cfg["model"])
    base = f"http://127.0.0.1:{cfg['port']}"

    def is_resident():
        return any(discovery.normalize_key(i) == want
                   for i in _omlx_resident_ids(cfg))

    for mid in _omlx_resident_ids(cfg):
        if discovery.normalize_key(mid) != want:
            try:
                req = urllib.request.Request(
                    f"{base}/v1/models/{urllib.parse.quote(mid)}/unload",
                    method="POST")
                urllib.request.urlopen(req, timeout=120).close()
                log(f"unloaded non-selected resident {mid} — one model at a "
                    f"time", fw=cfg["name"])
            except Exception as e:
                log(f"unload {mid} failed: {e}", fw=cfg["name"], level="err")

    if is_resident():
        return True

    if not any(discovery.normalize_key(i) == want
               for i in _omlx_discovered_ids(cfg)):
        refused = _omlx_admin_refused(cfg)
        if refused:
            log(f"OMLX's admin API refused benchtest (HTTP {refused}) — OMLX "
                f"asks for a login or API key on its admin endpoints, and "
                f"benchtest does not send one, so it cannot check which model "
                f"is loaded. This is not a model download problem: check "
                f"OMLX's settings for an API key or admin password.",
                fw=cfg["name"], level="err")
            return False
        log(f"omlx has NOT discovered {cfg['model']} — an incomplete "
            f"HF-cache snapshot hides models from its discovery. Check the "
            f"model's snapshots/ dir: the newest one must contain its weight "
            f"shards (delete stub snapshots, keep the complete one).",
            fw=cfg["name"], level="err")
        return False

    log(f"loading {cfg['model']} on {cfg['name']} and waiting for it to "
        f"become resident…", fw=cfg["name"])
    try:
        req = urllib.request.Request(
            f"{base}/v1/models/{urllib.parse.quote(cfg['model'])}/load",
            method="POST")
        urllib.request.urlopen(req, timeout=180).close()
    except Exception as e:
        log(f"load request: {e}", fw=cfg["name"], level="err")
    deadline = time.monotonic() + wait_s
    while time.monotonic() < deadline:
        if is_resident():
            log(f"{cfg['model']} resident — benchmarking the selection",
                fw=cfg["name"], level="ok")
            return True
        if not RUN_FLAG.is_set():
            return False
        time.sleep(3)
    log(f"{cfg['model']} did not become resident within {wait_s}s",
        fw=cfg["name"], level="err")
    return False


_RUN_STATE = {"omlx_restores": []}
_RUN_JSONL = {"path": None}
_RUNS_HIST_CACHE = {"key": None, "runs": None}


CAPACITY_KEYWORDS = (
    "out of memory", "memory-guard", "oom", "not enough memory",
    "failed to allocate", "kv cache", "forced to ssd", "memoryerror",
    "memory pressure", "insufficient memory",
)


def tag_capacity_row(row):
    """Flag cells whose failure text points at memory/capacity exhaustion —
    under parallel users this is the dominant non-random failure cause and
    the community-facing signal for 'your box is maxed out'."""
    hay = (str(row.get("error") or "") + " " + str(row.get("_text") or "")).lower()
    hit = [k for k in CAPACITY_KEYWORDS if k in hay]
    if hit:
        row["capacity_related"] = True
        row["capacity_note"] = "matched: " + ", ".join(hit[:4])


def _jsonl_cell(row):
    """Append the finished cell to the run's JSONL immediately — runs/*.json
    is written only in the run's finally, so a crash or kill -9 during a
    multi-day campaign used to lose every cell of that run."""
    try:
        if row.get("status") == "error":
            tag_capacity_row(row)
        if _RUN_JSONL["path"] is None:
            os.makedirs(RUNS_DIR, exist_ok=True)
            _RUN_JSONL["path"] = os.path.join(
                RUNS_DIR, time.strftime("%Y%m%d-%H%M%S")
                + "-" + uuid.uuid4().hex[:6] + "-cells.jsonl")
        with open(_RUN_JSONL["path"], "a", encoding="utf-8") as f:
            f.write(json.dumps({k: v for k, v in row.items()
                            if k not in ("_text", "_workdir")},
                               default=str) + "\n")
    except OSError:
        pass


def omlx_reasoning_apply(fw, level):
    """omlx has no CLI reasoning flag — the level lives in its per-model
    settings file (reasoning_file), applied at request time. Rewrite the
    served model's chat_template_kwargs[reasoning_key] to `level` (and force
    it via forced_ct_kwargs) before the run. Returns a restore() closure that
    puts the original value back, or None if the file was left untouched."""
    cfg = FRAMEWORKS[fw]
    path = os.path.expanduser(
        cfg.get("reasoning_file", "~/.omlx/model_settings.json"))
    key = cfg.get("reasoning_key", "reasoning_effort")
    model = cfg["model"]
    try:
        with open(path) as f:
            data = json.load(f)
    except (OSError, json.JSONDecodeError) as e:
        log(f"reasoning: cannot read {path} ({e}) — file left untouched",
            fw=fw, level="err")
        return None
    # The settings file is keyed by cache-style ids (org--name) while the
    # config may use repo-style (org/name) — match by normalized key.
    want = discovery.normalize_key(model)
    entry_key = next((k for k, v in (data.get("models") or {}).items()
                      if isinstance(v, dict)
                      and discovery.normalize_key(k) == want), None)
    entry = (data.get("models") or {}).get(entry_key) if entry_key else None
    if entry is None:
        log(f"reasoning: no settings entry for “{model}” in {path} — file "
            f"left untouched", fw=fw, level="err")
        return None
    orig_ct = entry.get("chat_template_kwargs")
    orig_forced = entry.get("forced_ct_kwargs")
    ct = dict(orig_ct) if isinstance(orig_ct, dict) else {}
    forced = list(orig_forced) if isinstance(orig_forced, list) else []
    if level == "high":
        # High = the template's own default (its highest level): Qwen3.8's
        # template knows xhigh/medium/low and REJECTS "high"
        ct.pop(key, None)
        forced = [k for k in forced if k != key]
    else:
        ct[key] = level
        if key not in forced:
            forced.append(key)
    # "low" = thinking OFF, the one state every engine can reach (MLX-VLM,
    # MLX-Serve and llama.cpp already serve it). reasoning_effort=low only
    # ASKS the model to think briefly — it still thought 50-137K chars on
    # HumanEval while the other engines thought none (2026-11-24/25).
    if level == "low":
        ct["enable_thinking"] = False
        if "enable_thinking" not in forced:
            forced.append("enable_thinking")
    else:
        ct.pop("enable_thinking", None)
    entry["chat_template_kwargs"] = ct
    entry["forced_ct_kwargs"] = forced
    try:
        _atomic_write_json(path, data)
    except OSError as e:
        log(f"reasoning: cannot write {path} ({e})", fw=fw, level="err")
        return None
    log(f"reasoning: {os.path.basename(path)} → “{model}” {key}={level}",
        fw=fw)

    def restore():
        try:
            with open(path) as f:
                data2 = json.load(f)
            e2 = (data2.get("models") or {}).get(entry_key)
            if isinstance(e2, dict):
                if orig_ct is None:
                    e2.pop("chat_template_kwargs", None)
                else:
                    e2["chat_template_kwargs"] = orig_ct
                if orig_forced is None:
                    e2.pop("forced_ct_kwargs", None)
                else:
                    e2["forced_ct_kwargs"] = orig_forced
            _atomic_write_json(path, data2)
            log(f"reasoning: {os.path.basename(path)} restored to pre-run "
                f"value", fw=fw)
        except (OSError, json.JSONDecodeError) as e:
            log(f"reasoning: could not restore {path} ({e}) — check it "
                f"manually", fw=fw, level="err")
    return restore


def _omlx_unload_all(cfg):
    """Unload every model resident in OMLX's pool. A reused server (or the
    GUI's auto-started default) otherwise keeps its model resident, and a
    large model's load then exceeds the memory ceiling with the old weights
    still counted (observed: Flash-Next 103.94GB + resident 27B 29.34GB >
    114GB ceiling → HTTP 507 on every request)."""
    try:
        stats = _get_json(f"http://127.0.0.1:{cfg['port']}/admin/api/stats")
        loaded = ((stats or {}).get("active_models") or {}).get("models", [])
        for m in loaded:
            mid = m.get("id")
            if not mid:
                continue
            try:
                req = urllib.request.Request(
                    f"http://127.0.0.1:{cfg['port']}/v1/models/"
                    f"{urllib.parse.quote(mid)}/unload", method="POST")
                urllib.request.urlopen(req, timeout=120).close()
                log(f"unloaded resident model {mid} — freeing its memory",
                    fw=cfg["name"])
            except urllib.error.HTTPError as e:
                # 400 "Model not loaded" = discovered but not resident — fine
                body = e.read().decode("utf-8", "replace")[:100]
                if "not loaded" not in body:
                    log(f"unload {mid}: {e.code} {body}",
                        fw=cfg["name"], level="err")
            except Exception as e:
                log(f"unload {mid} failed: {e}", fw=cfg["name"], level="err")
    except Exception as e:
        log(f"omlx unload-all failed: {e}", fw=cfg["name"], level="err")


ENGINE_LOGS = {}   # fw -> log file of the engine's current/last start


def log_tail(path, max_lines=3, width=220):
    """Last meaningful lines of an engine's own log — the reason a start
    failed lives there and nowhere else."""
    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            lines = [ln.strip() for ln in f.read().splitlines() if ln.strip()]
    except OSError:
        return ""
    return " · ".join(ln[-width:] for ln in lines[-max_lines:])


DOWNLOAD_PROGRESS_RE = re.compile(r"Fetching [^\n]*?\d+%[^\n]*")


def log_download_progress(path):
    """The newest Hugging Face download progress line, so a long wait on a
    model pull reads as progress rather than as a hang."""
    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            txt = f.read()
    except OSError:
        return ""
    hits = DOWNLOAD_PROGRESS_RE.findall(txt)
    return hits[-1][-160:] if hits else ""


def will_pull_weights(cfg):
    """True when this start command has to fetch weights over the network:
    the CLI gets a repo id (it resolves `main` against the Hub and re-downloads
    the whole revision), or the local snapshot it points at is not servable."""
    if cfg.get("model_source") == "mtplx":
        # neither in the HF cache nor in MTPLX's legacy store: mtplx pulls
        repo = cfg.get("repo") or cfg.get("model") or ""
        return "/" in repo and discovery.mtplx_model_path(repo) is None
    if cfg.get("model_source") != "hf":
        return False
    if not cfg.get("allow_hub_updates") and \
            discovery.offline_ready(cfg.get("repo") or cfg.get("model") or ""):
        return False   # started with HF_HUB_OFFLINE=1 — loads from disk
    cmd = [str(a) for a in (cfg.get("start_cmd") or [])]
    if not any("{model_path}" in a for a in cmd):
        # The id reaches the CLI verbatim. Only a REPO id ("org/name") makes
        # the CLI resolve `main` against the Hub; a cache-style id
        # ("org--name", what OMLX serves from its own store) is already local,
        # and treating it as a pull would log a misleading 60-minute wait.
        return "/" in (cfg.get("model") or "")
    path = discovery.snapshot_dir(cfg.get("model", ""))
    return bool(path) and not discovery.snapshot_complete(path)


def engine_failure_reason(fw, cfg):
    """Why an engine never came up, with the engine log's own last words."""
    base = (f"{cfg['name']} never became healthy on port {cfg['port']}"
            f" (log: logs/{os.path.basename(ENGINE_LOGS.get(fw) or 'n/a')})")
    tail = log_tail(ENGINE_LOGS.get(fw, ""))
    return f"{base}: {tail}" if tail else base


def startup_error_rows(fw, cfg, harnesses, task_names, sessions,
                       reasoning_level, reason):
    """Rows for every cell an engine never ran, so the matrix shows a failure
    instead of a hole."""
    out = []
    for h in harnesses:
        for i, tid in enumerate(sessions):
            out.append({
                "framework": fw, "model": cfg["model"],
                "harness": HARNESS_LABELS.get(h, h),
                "task": task_names.get(tid, tid) if isinstance(task_names, dict)
                else task_names,
                "task_id": tid, "user": i + 1, "status": "error",
                "latency": 0.0, "tokens": 0, "tps": 0.0, "output_url": None,
                "error": reason, "engine_start_failed": True,
                "reasoning_level": reasoning_level,
                "qa_score": 0, "qa_notes": f"engine never started: {reason}"})
    return out


def engine_model_ids(cfg):
    """Every HF repo the engine's start command loads: the model (or its
    repo) and the speculative-decoding draft when one is used."""
    ids = []
    for k in ("repo", "model"):
        v = (cfg.get(k) or "").split(":")[0] if cfg.get("model_source") == "gguf" \
            else (cfg.get(k) or "")
        if v and not v.startswith("/") and v not in ids \
                and discovery.cache_dirname(v):
            ids.append(v)
            break
    if "{draft}" in (cfg.get("start_cmd") or []) and cfg.get("draft_model"):
        ids.append(cfg["draft_model"])
    return ids


def engine_env(fw):
    """Environment for an engine process. When every repo it loads is fully
    cached, HF_HUB_OFFLINE=1 stops it from asking the Hub for `main` at
    start: a benchmark must run the weights on disk, not silently begin
    downloading a revision the author pushed overnight (which is how a
    killed start left a partial snapshot that broke OMLX). Set
    "allow_hub_updates": true on the framework in config.json to opt out."""
    env = dict(os.environ)
    cfg = FRAMEWORKS[fw]
    if cfg.get("allow_hub_updates"):
        return env
    ids = engine_model_ids(cfg)
    if ids and all(discovery.offline_ready(m) for m in ids):
        env["HF_HUB_OFFLINE"] = "1"
    return env


_START_OOM = re.compile(r"insufficient\s*memory|InsufficientMemory|out of memory|"
                        r"failed to allocate|kIOGPUCommandBufferCallbackErrorOutOfMemory",
                        re.I)


def start_framework(fw, reasoning_level=None, slots=1, _oom_retry=False,
                    keep_going=None):
    """Start an engine and wait until it serves. `keep_going()` is checked
    while waiting (default: a benchmark run is active, so Stop cancels the
    start); callers outside a run (Explain) pass their own."""
    cfg = FRAMEWORKS[fw]
    if framework_healthy(fw):
        # omlx reads model_settings.json at SERVER START - if the file
        # changed after the server process started, the running server is
        # applying stale settings (observed: the oQ5e 507'd every request
        # on a pre-125GB-ceiling server). Restart instead of reusing.
        needs_restart = False
        if fw == "omlx":
            ms_path = os.path.expanduser(cfg.get("reasoning_file", ""))
            srv_pids = subprocess.run(["lsof", "-ti", f":{cfg['port']}"],
                                      capture_output=True, text=True).stdout.split()
            if ms_path and srv_pids:
                try:
                    ms_mtime = os.path.getmtime(ms_path)
                    out = subprocess.run(["ps", "-o", "lstart=", "-p",
                                          srv_pids[0].strip()],
                                         capture_output=True, text=True).stdout.strip()
                    srv_start = time.mktime(time.strptime(
                        out, "%a %b %d %H:%M:%S %Y"))
                    if ms_mtime > srv_start:
                        log(f"{cfg['name']} server predates model_settings.json "
                            f"changes - restarting for the new settings",
                            fw=cfg["name"], level="err")
                        needs_restart = True
                except Exception:
                    pass
        if fw in PROCS and FW_REASONING.get(fw) != reasoning_level:
            # We started it for a different task type — the reasoning flags
            # are baked in at start, so restart with the right level.
            log(f"{cfg['name']} is up with reasoning={FW_REASONING.get(fw)} — "
                f"restarting for reasoning={reasoning_level}", fw=fw)
            needs_restart = True
        if fw in PROCS and slots != 1 and \
                ("{slots}" in cfg.get("start_cmd", [])
                 or "{ctx_total}" in cfg.get("start_cmd", [])) \
                and FW_SLOTS.get(fw, 1) != slots:
            # slot-sensitive engines (llama.cpp --parallel/-c) bake the slot
            # split in at start — a reuse would hand 4 users a fraction of
            # the expected window each
            log(f"{cfg['name']} is up with slots={FW_SLOTS.get(fw, 1)} — "
                f"restarting for slots={slots}", fw=fw)
            needs_restart = True
        if fw not in ("omlx", "llamacpp"):
            # single-model servers run ONE model via CLI flags: if the served
            # model is not the newly selected one, a reuse would benchmark the
            # WRONG model — restart with the selection baked in. Applies to
            # externally-started healthy servers too: adopt-and-rename is how
            # wrong-model runs happened before. (llamacpp is exempt: it serves
            # one -hf gguf under its own file-derived id and serves it to any
            # request model name — a restart here would reload ~28 GB on every
            # cell for a cosmetic id mismatch.)
            served = _served_model_ids(cfg)
            want = discovery.normalize_key(cfg["model"])
            if served and not any(discovery.normalize_key(s) == want
                                  for s in served):
                log(f"{cfg['name']} serves {served} but {cfg['model']} is "
                    f"selected — restarting for the new model", fw=fw)
                needs_restart = True
        if needs_restart:
            # stop exactly once, then fall through to a clean start below —
            # the old shape hung the reuse `else` off the PROCS check, so a
            # reasoning change could log "reusing" with nothing running, and
            # a healthy reusable server got double-spawned onto its own port
            stop_framework(fw)
        else:
            log(f"{cfg['name']} already running on port {cfg['port']} — reusing"
                + (f" (reasoning={FW_REASONING.get(fw)})"
                   if FW_REASONING.get(fw) else ""), fw=fw)
            _adopt_served_model_id(fw)
            adopt_served_meta(fw)
            if fw == "omlx":
                _omlx_unload_all(cfg)
                ensure_single_model(fw)   # makes the SELECTION resident
            set_fw_status(fw, "up")
            return True
    set_fw_status(fw, "starting")
    for mid in engine_model_ids(cfg):
        issue = discovery.ref_snapshot_issue(mid)
        if issue:
            log(f"⚠ {mid}: the cache's current revision "
                f"({os.path.basename(issue['ref'])[:12]}) is a PARTIAL "
                f"download ({issue['files']} files) — engines that resolve "
                f"the repo id will not load it"
                + (f"; the complete snapshot "
                   f"{os.path.basename(issue['complete'])[:12]} is still on "
                   f"disk. Fix: python3 scripts/repair_hf_snapshot.py {mid}"
                   if issue["complete"] else
                   f". Finish the download: hf download {mid}"),
                fw=fw, level="err")
    cmd = resolve_start_cmd(cfg, reasoning_level, slots)
    if "{reasoning}" in cfg.get("start_cmd", []) and reasoning_level \
            and reasoning_level not in (cfg.get("reasoning_flags") or {}):
        log(f"⚠ no reasoning_flags for level “{reasoning_level}” — starting "
            f"without reasoning flags", fw=fw, level="err")
    log(f"starting {cfg['name']} (reasoning={reasoning_level or 'default'}): "
        f"{' '.join(cmd)}", fw=fw)
    # Server stdout/stderr goes to logs/<fw>-<ts>.log — a failed start is
    # diagnosable instead of silently discarded.
    try:
        ENGINE_LOGS[fw] = os.path.join(
            LOG_DIR, f"{fw}-{time.strftime('%Y%m%d-%H%M%S')}.log")
        logf = open(ENGINE_LOGS[fw], "w")
    except OSError:
        logf = subprocess.DEVNULL
    try:
        proc = subprocess.Popen(cmd, stdout=logf, env=engine_env(fw),
                                stderr=subprocess.STDOUT, start_new_session=True)
    except FileNotFoundError:
        log(f"{cfg['name']} CLI not found — check start_cmd in config.json", fw=fw, level="err")
        if logf not in (subprocess.DEVNULL, None):
            logf.close()
        set_fw_status(fw, "down")
        return False
    except OSError as e:
        log(f"{cfg['name']} failed to start: {e}", fw=fw, level="err")
        if logf not in (subprocess.DEVNULL, None):
            logf.close()
        set_fw_status(fw, "down")
        return False
    with LOCK:
        stale = FW_LOGS.get(fw)
        if stale not in (subprocess.DEVNULL, None) and stale is not logf:
            try:
                stale.close()
            except OSError:
                pass
        PROCS[fw] = proc
        FW_LOGS[fw] = logf
    # allow up to 5 min for a model load — but a start that has to pull the
    # weights needs far more. llama.cpp gets an hour for its ~28 GB GGUF; an
    # hf-source engine re-resolving a repo id pulls the same class of model the
    # same way and used to get 300s (observed: MLX-VLM killed at 32% of 31
    # files, which left a partial snapshot that then broke MLX-Serve).
    # (llama.cpp only pulls when its quant is not in the HF cache — with the
    # GGUF on disk it serves the local file via -m)
    pulls = will_pull_weights(cfg) or (
        fw == "llamacpp" and not discovery.offline_ready(cfg.get("model", "")))
    cap_s = 3600 if pulls else 300
    deadline = time.monotonic() + cap_s
    if cap_s > 300:
        log(f"{cfg['name']} may be pulling weights from Hugging Face — "
            f"waiting up to {cap_s // 60} min", fw=fw)
    last_note = 0.0
    while time.monotonic() < deadline and proc.poll() is None:
        if not (keep_going() if keep_going else RUN_FLAG.is_set()):
            stop_framework(fw)
            return False
        if framework_healthy(fw):
            # Adopt the model id the server actually reports (e.g. OMLX serves
            # cache-style org--name, MTPLX a normalized id) and, for mlx-serve,
            # the served context length so ctx-fill % reflects the real window.
            _adopt_served_model_id(fw)
            adopt_served_meta(fw)
            if fw == "omlx":
                _omlx_unload_all(cfg)
            FW_REASONING[fw] = reasoning_level
            FW_SLOTS[fw] = slots
            set_fw_status(fw, "up")
            log(f"{cfg['name']} healthy on port {cfg['port']} ({cfg['model']})", fw=fw, level="ok")
            return True
        if time.monotonic() - last_note > 60:
            last_note = time.monotonic()
            prog = log_download_progress(ENGINE_LOGS.get(fw, ""))
            if prog:
                log(f"{cfg['name']} still downloading: {prog}", fw=fw)
        time.sleep(2)
    detail = log_tail(ENGINE_LOGS.get(fw, ""))
    partial = ""
    if cfg.get("model_source") == "hf":
        bad = discovery.incomplete_snapshots(cfg.get("model", ""))
        if bad:
            snap, n = bad[0]
            partial = (f" — partial HF snapshot {os.path.basename(snap)[:12]}"
                       f" has {n} file(s); delete it or finish the pull")
    log(f"{cfg['name']} failed to become healthy{partial}"
        + (f" — engine log: {detail}" if detail else ""), fw=fw, level="err")
    stop_framework(fw)
    if not _oom_retry and RUN_FLAG.is_set() and _START_OOM.search(detail or ""):
        # memory still held by the previous engine (or another app): give
        # it time to drain, then try once more before failing every cell
        log(f"{cfg['name']} refused to load for lack of free memory — "
            f"waiting for memory to drain, then retrying once", fw=fw,
            level="err")
        _drain_memory((os_baseline_gb() or 0) + 15, 120,
                      f"before retrying {cfg['name']}")
        return start_framework(fw, reasoning_level, slots, _oom_retry=True,
                               keep_going=keep_going)
    return False


def stop_framework(fw):
    cfg = FRAMEWORKS[fw]
    PROXY_STATE.update({"target": None, "fw": None, "model": None})
    set_fw_status(fw, "down")
    with LOCK:
        proc = PROCS.pop(fw, None)
        logf = FW_LOGS.pop(fw, None)
        FW_REASONING.pop(fw, None)
        FW_SLOTS.pop(fw, None)
    if logf not in (None, subprocess.DEVNULL):
        try:
            logf.close()   # DEVNULL is an int — never .close() it
        except OSError:
            pass
    if proc and proc.poll() is None:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
            try:
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass
        # double check: the port must actually go quiet before the next
        # framework loads into the freed memory
        if port_open(cfg["port"]):
            log(f"⚠ {cfg['name']} port {cfg['port']} still answering after "
                f"stop — memory may not be released", fw=fw, level="err")
        else:
            log(f"{cfg['name']} shut down — port {cfg['port']} free", fw=fw)
    elif port_open(cfg["port"]):
        # Server we didn't spawn (was already running or left over from a
        # previous backend) — stop it anyway: the next framework's model
        # needs the memory, and a resident model silently skews the
        # comparison. SIGTERM the listener, then SIGKILL if it lingers.
        # -sTCP:LISTEN: only the listener — a bare `-ti :port` also lists
        # CLIENT sockets, which once matched our own health check and made
        # stop_framework kill the benchmark server itself
        pids = subprocess.run(["lsof", "-tiTCP:" + str(cfg["port"]),
                               "-sTCP:LISTEN"],
                              capture_output=True, text=True).stdout.split()
        for pid in pids:
            try:
                os.kill(int(pid), signal.SIGTERM)
            except (ValueError, ProcessLookupError, PermissionError):
                pass
        time.sleep(2)
        if port_open(cfg["port"]):
            # TERM didn't take — KILL the listener it still names (never a
            # pkill by argv substring: "port 7001" can appear in an
            # unrelated process's command line, anchored or not)
            pids = subprocess.run(["lsof", "-tiTCP:" + str(cfg["port"]),
                                   "-sTCP:LISTEN"],
                                  capture_output=True, text=True).stdout.split()
            for pid in pids:
                try:
                    os.kill(int(pid), signal.SIGKILL)
                except (ValueError, ProcessLookupError, PermissionError):
                    pass
            time.sleep(1)
        if port_open(cfg["port"]):
            log(f"⚠ {cfg['name']} port {cfg['port']} STILL answering after "
                f"pre-existing-server stop", fw=fw, level="err")
        else:
            log(f"{cfg['name']} pre-existing server on port {cfg['port']} "
                f"stopped — memory released", fw=fw)
    _stop_legacy_port_servers(fw, cfg)


def _stop_legacy_port_servers(fw, cfg):
    """A server started by an older backend on this engine's PREVIOUS port
    (llama.cpp on 7007 before it moved to 7005) is invisible to the port
    checks above but still holds its model in memory. Stop it — only when
    the listener's executable is this engine's own binary, so an unrelated
    service that happens to use the old port is never touched."""
    binary = os.path.basename(str((cfg.get("start_cmd") or [""])[0]))
    for port in cfg.get("legacy_ports") or []:
        if port == cfg.get("port") or not binary or not port_open(port):
            continue
        pids = subprocess.run(["lsof", "-tiTCP:" + str(port), "-sTCP:LISTEN"],
                              capture_output=True, text=True).stdout.split()
        for pid in pids:
            comm = subprocess.run(["ps", "-p", pid, "-o", "comm="],
                                  capture_output=True, text=True).stdout
            if os.path.basename(comm.strip()) != binary:
                continue
            try:
                os.kill(int(pid), signal.SIGTERM)
                log(f"{cfg['name']} left running on its old port {port} by "
                    f"an earlier backend — stopped", fw=fw)
            except (ValueError, ProcessLookupError, PermissionError):
                pass


# ----------------------------------------------------------------------------
# Harness execution
# ----------------------------------------------------------------------------
def _chat_request(url, payload):
    req = urllib.request.Request(url, data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"}, method="POST")
    return urllib.request.urlopen(req, timeout=7200)


def call_chat(fw, prompt, settings, messages=None, on_progress=None):
    """Streaming OpenAI-compatible chat completion. Time-to-first-token gives
    prompt-processing (prefill) speed; the remaining wall time gives token
    generation (decode) speed. Returns (text, metrics_dict). `messages`
    overrides the default single-user-message prompt (used by raw+
    continuations). `on_progress(elapsed, approx_tok, tail, think_chars)` is
    called ~every 10s while streaming so the UI tail can show generation
    progress — counters only, the way an agent TUI shows activity, not a
    firehose of the model's bytes."""
    cfg = FRAMEWORKS[fw]
    url = f"http://127.0.0.1:{cfg['port']}/v1/chat/completions"
    body = {
        "model": cfg["model"],
        "messages": messages or [{"role": "user", "content": prompt}],
        "temperature": settings.get("temperature", 0.7),
        "top_p": settings.get("top_p", 0.95),
        "top_k": run_top_k(settings),
        "max_tokens": settings.get("max_tokens", 65536),
        "stream": True,
        # a fresh seed per request: MLX-VLM returned byte-identical replies
        # at temperature 0.7 run after run (2026-11-24/25), i.e. a fixed
        # sampler seed; engines without seed support ignore the field
        "seed": cell_seed(settings),
    }
    # thinking off at Low, the template's effort switch at Medium (engines
    # that ignore it fall back to their own setting for the level)
    if request_template_kwargs(settings):
        body["chat_template_kwargs"] = request_template_kwargs(settings)
    # t0 BEFORE the request: servers that send response headers only when
    # the first chunk is ready made TTFT read ~0 when t0 was taken after
    # urlopen returned — prefill speed was wildly inflated
    t0 = time.monotonic()
    # the socket timeout below is per-operation (a trickling stream never
    # trips it), so the cell cap is enforced as a wall-clock deadline in the
    # read loop — the same cap the CLI harnesses honor
    cap = _cell_cap(settings)
    deadline = t0 + cap
    try:
        resp = _chat_request(url, dict(body, stream_options={"include_usage": True}))
    except urllib.error.HTTPError as e:
        if e.code == 400:  # server doesn't know stream_options — retry plain
            e.close()      # don't leak the failed attempt's response object
            try:
                resp = _chat_request(url, body)
            except urllib.error.HTTPError as e2:
                if e2.code != 400:
                    raise
                e2.close()   # ...or rejects an optional field: retry without
                body.pop("seed", None)
                body.pop("chat_template_kwargs", None)
                resp = _chat_request(url, body)
        else:
            raise
    if not RUN_FLAG.is_set():
        resp.close()
        raise RunStopped()

    # Register the underlying socket so Stop can shut it and wake this read.
    sock = None
    try:
        sock = resp.fp.raw._sock
        with CUR_LOCK:
            CURRENT["sock"] = sock
            CURRENT_SOCKS.add(sock)
    except (AttributeError, OSError):
        pass

    ttft = None
    parts = []
    usage = None
    finish = None
    done = False       # saw the [DONE] sentinel — a clean stream end
    think_chars = 0
    late, think_parts = [], []          # reasoning that arrives AFTER the answer started
    last_pb = 0.0
    chars = 0          # running length: progress no longer joins the buffer
    tail = ""          #   every tick (was O(n^2) over long generations)
    try:
        for raw in resp:
            if time.monotonic() > deadline:
                resp.close()
                raise CellTimeout(f"timeout after {cap}s", "".join(parts))
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                done = True
                break
            try:
                chunk = json.loads(data)
            except json.JSONDecodeError:
                continue
            if chunk.get("usage"):
                usage = chunk["usage"]
            choices = chunk.get("choices") or []
            if choices:
                delta = choices[0].get("delta") or {}
                if delta.get("content"):
                    if ttft is None:
                        ttft = time.monotonic() - t0
                    parts.append(delta["content"])
                    chars += len(delta["content"])
                    tail = (tail + delta["content"])[-70:]
                elif delta.get("reasoning_content"):
                    # Thinking models stream reasoning first — prefill is done
                    # when the first token of ANY kind arrives.
                    if ttft is None:
                        ttft = time.monotonic() - t0
                    think_chars += len(delta["reasoning_content"])
                    if parts:
                        late.append(delta["reasoning_content"])
                    elif think_chars <= REASONING_KEEP_CHARS:
                        think_parts.append(delta["reasoning_content"])
                if choices[0].get("finish_reason"):
                    finish = choices[0]["finish_reason"]
            if on_progress is not None and time.monotonic() - last_pb >= 10.0:
                last_pb = time.monotonic()
                on_progress(time.monotonic() - t0, chars // 4,
                            tail, think_chars)
    except (OSError, urllib.error.URLError) as e:
        with CUR_LOCK:
            CURRENT["sock"] = None
            CURRENT_SOCKS.discard(sock)
        if not RUN_FLAG.is_set():
            raise RunStopped() from e
        raise
    finally:
        with CUR_LOCK:
            CURRENT["sock"] = None
            CURRENT_SOCKS.discard(sock)
        resp.close()
    # Stop manifests as a clean EOF on some platforms (shutdown → EOF), so a
    # ended stream with a cleared flag is a stop, not a short response.
    if not RUN_FLAG.is_set():
        raise RunStopped()

    total = time.monotonic() - t0
    text = "".join(parts)
    # A reasoning parser can flip back to the reasoning channel MID-ANSWER
    # (observed 2026-11-20, OMLX + Flash-Next on HumanEval: the answer
    # stopped at "def truncate_number" while 44k more tokens streamed as
    # reasoning_content — the cell graded 0/164 on an 825-byte file).
    # Models do not think after they have started answering, so text that
    # arrives on the reasoning channel after the answer began is the answer:
    # keep it, and record that it happened.
    late_text = "".join(late)
    late_used = False
    if late_text.strip() and len(late_text) > len(text) // 4:
        text = text + late_text
        late_used = True
    # The other shape (2026-11-24/25, OMLX and MTPLX + Flash-Next, raw
    # HumanEval): the model writes the whole solution while THINKING, then
    # starts the answer and the stream ends after a few hundred characters
    # with an unclosed code fence (0-7/164). When the answer is an
    # unfinished code block and the reasoning holds a complete, larger one,
    # grade that block — flagged on the row, never silent.
    reasoning_text = "".join(think_parts)
    fallback_chars = 0
    if not late_used and text.count("```") % 2 == 1 and reasoning_text:
        blocks = re.findall(r"```[^\n]*\n(.*?)```", reasoning_text, re.S)
        best = max(blocks, key=len) if blocks else ""
        if len(best) > 2 * len(text):
            text = "```python\n" + best.rstrip() + "\n```\n"
            fallback_chars = len(best)
    # tokens_estimated: the stream carried no usage block, so counts fall back
    # to whitespace word-counts (a ~2-3x undercount on code) — flagged so
    # charts can separate exact from estimated rows
    tokens_est = not (usage or {}).get("prompt_tokens") \
        or not (usage or {}).get("completion_tokens")
    ptok = (usage or {}).get("prompt_tokens") or len((prompt or "").split())
    ctok = (usage or {}).get("completion_tokens") or len(text.split())
    gen_time = max(total - (ttft or 0), 1e-6)
    metrics = {
        "tokens_estimated": tokens_est,
        "pp": round(ptok / ttft, 1) if ttft else None,       # prefill tok/s
        # ctok-1: the first token's time sits inside TTFT, not gen_time
        "tgs": round(max(ctok - 1, 0) / gen_time, 1) if ctok else None,  # decode tok/s
        "tps": round(ctok / total, 1) if ctok and total else None,  # overall
        "ttft": round(ttft, 3) if ttft else None,
        "prompt_tokens": ptok,
        "wall": round(total, 3),  # total call wall time (raw+ decode math)
    }
    # A stream severed by an engine crash, MTPLX's stream-stall watchdog or
    # a proxy disconnect never emits finish_reason — that used to read as a
    # clean short answer and the cell was recorded done. Severed = truncated;
    # stream_completed keeps the two distinguishable in the saved JSON.
    metrics["severed"] = not done and finish is None
    metrics["stream_completed"] = done
    metrics["reasoning_chars"] = think_chars
    metrics["finish_reason"] = finish
    if late_used:
        metrics["answer_from_reasoning_chars"] = len(late_text)
    if fallback_chars:
        metrics["answer_from_reasoning_block_chars"] = fallback_chars
    if reasoning_text:
        metrics["_reasoning"] = reasoning_text     # saved next to the output
    return text, ctok, total, (finish == "length") or (not done and finish is None), metrics


def plausible_html(s):
    """Sanity check that a candidate string is really a self-contained HTML
    artifact (not prose, not a random snippet, not a truncated sentence)."""
    s = (s or "").strip()
    return (len(s) > 120 and "<" in s and
            re.search(r"<(html|body|head|div|canvas|script|main|section)\b", s, re.I))


def _trim_to_html_close(s):
    """Cut anything after the last </html> so outputs are html and only html."""
    i = s.rfind("</html>")
    return s[: i + 7] if i != -1 else s


def extract_html(text):
    """Pull the first plausible HTML artifact out of a model response.
    Strategies, in order: ```html-labeled fences, bare fences containing a
    full document, raw <!DOCTYPE …> blobs, and bare <html>…</html> blocks.
    Every candidate must pass plausible_html. Fence matches are GREEDY (to
    the last closing fence) and closed documents are preferred: a doc whose
    own code contains fence markers (markdown compilers, code-sample spec
    tests) would otherwise be amputated at the first internal ```. Returns
    None if nothing plausible is found."""
    candidates = []
    for m in re.finditer(r"```(?:html|htm|x-html|html4strict)\s*\n(.*)```", text, re.S | re.I):
        candidates.append(m.group(1))
    for m in re.finditer(r"```\w*\s*\n(.*)```", text, re.S):
        candidates.append(m.group(1))
    m = re.search(r"(<!DOCTYPE html.*)", text, re.S | re.I)
    if m:
        candidates.append(m.group(1))
    m = re.search(r"(<html[\s>].*</html>)", text, re.S | re.I)
    if m:
        candidates.append(m.group(1))

    parsed = []
    for cand in candidates:
        cand = cand.strip()
        # Labeled/bare fences may carry prose before the document itself.
        m = re.search(r"(<!DOCTYPE html.*)", cand, re.S | re.I)
        if m:
            cand = m.group(1)
        else:
            m = re.search(r"(<html[\s>].*)", cand, re.S | re.I)
            if m:
                cand = m.group(1)
        cand = _trim_to_html_close(cand)
        if plausible_html(cand):
            parsed.append(cand)
    if not parsed:
        return None
    # A candidate that actually closes is the real artifact; an open one is
    # a truncated document — only fall back to it when nothing is closed.
    for cand in parsed:
        if "</html>" in cand.lower():
            return cand
    return parsed[0]


CLI_TIMEOUT = 7200  # long-horizon tasks need up to 120 min per cell

PI_CONFIG_DIR = os.path.join(ROOT, "harness-configs", "pi")
OC_CONFIG_ROOT = os.path.join(ROOT, "harness-configs", "opencode")


def inline_local_scripts(html, base_dir):
    """Replace <script src="…"> tags with the referenced file's contents when
    that file exists under base_dir (agents routinely emit index.html +
    app.js; the collected single artifact must carry the JS or the
    Output button see a shell with no behaviour). Remote, protocol-relative
    and absolute-path srcs are left untouched; paths may not escape base_dir."""
    def _sub(m):
        src = (m.group(2) or "").split("?")[0].split("#")[0]
        if not src or re.match(r"^[a-z][a-z0-9+.-]*:|^//|^/", src, re.I):
            return m.group(0)
        p = os.path.realpath(os.path.join(base_dir, src))
        if not p.startswith(os.path.realpath(base_dir) + os.sep) \
                or not os.path.isfile(p):
            return m.group(0)
        try:
            with open(p, encoding="utf-8", errors="replace") as fh:
                code = fh.read()
        except OSError:
            return m.group(0)
        log(f"inlined local script {src} ({len(code)}B) into artifact")
        return f"<script{m.group(1)}{m.group(3)}>\n{code}\n</script>"
    return re.sub(r"<script([^>]*?)\ssrc=[\"']([^\"']+)[\"']([^>]*)>(.*?)</script>",
                  _sub, html, flags=re.S | re.I)


def _hart_result_error(out):
    """The "error" field of hart's closing HART_RESULT JSON line, if any."""
    m = re.search(r"HART_RESULT (\{.*\})", out or "", re.S)
    if not m:
        return None
    try:
        e = json.loads(m.group(1)).get("error")
    except (json.JSONDecodeError, AttributeError):
        return None
    return str(e).strip() if e else None


def _hit_context_window(text, prompt_tokens, out_tokens, ctx):
    """True when a raw reply ended because the context window filled:
    prompt + reply within 3% of the window, or an unclosed code fence once
    the window is mostly used. An odd fence count alone proves nothing: a
    Markdown compiler's own JavaScript contains a literal ``` (2026-11-23:
    a complete 14K-token MLX-VLM reply in a 131K window was marked cut off,
    so raw+ never continued and the cell lost its +10)."""
    try:
        ctx = int(ctx or 0)
        used = int(prompt_tokens or 0) + int(out_tokens or 0)
    except (TypeError, ValueError):
        return False
    if not ctx or not used:
        return False
    if prompt_tokens and used >= 0.97 * ctx:
        return True
    return bool(text) and text.count("```") % 2 == 1 and used >= 0.85 * ctx


def aider_model_metadata(workdir, cfg, settings=None):
    """Write the litellm model-metadata file Aider reads, so it uses the
    model's real context window rather than a guessed default. Lives in the
    cell folder (cleaned with it). Returns its path."""
    ctx = int(cfg.get("ctx_tokens") or 131072)
    out = int((settings or {}).get("max_tokens") or min(65536, ctx // 2))
    meta = {"openai/" + cfg["model"]: {
        "max_input_tokens": ctx, "max_tokens": min(out, ctx),
        "max_output_tokens": min(out, ctx),
        "input_cost_per_token": 0.0, "output_cost_per_token": 0.0,
        "litellm_provider": "openai", "mode": "chat"}}
    path = os.path.join(workdir, ".aider.model.metadata.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=1)
    return path


def aider_model_settings(workdir, cfg, settings=None):
    """Aider model settings carrying the run's temperature and output cap.
    Aider sends no max_tokens of its own, so each engine applied its own
    default: OMLX 32,768, llama.cpp 65,536 — Qwen4's Aider HumanEval cell was
    cut off at 32,768 on OMLX only (2026-12-05)."""
    t = run_temperature(settings)
    ctx = int(cfg.get("ctx_tokens") or 131072)
    out = min(int((settings or {}).get("max_tokens") or min(65536, ctx // 2)),
              ctx)
    path = os.path.join(workdir, ".aider.model.settings.yml")
    with open(path, "w", encoding="utf-8") as f:
        f.write(f"- name: openai/{cfg['model']}\n"
                f"  use_temperature: {t}\n"
                f"  extra_params:\n    temperature: {t}\n"
                f"    max_tokens: {out}\n"
                f"    top_p: {run_top_p(settings)}\n"
                f"    seed: {cell_seed(settings)}\n"
                + _aider_extra_body(request_template_kwargs(settings),
                                    run_top_k(settings)))
    return path


def _aider_extra_body(kwargs, top_k=None):
    """The YAML lines that put top_k and `kwargs` into Aider's request body
    (neither is an OpenAI field, so they ride in extra_body)."""
    if not kwargs and top_k is None:
        return ""
    out = "    extra_body:\n"
    if top_k is not None:
        out += f"      top_k: {int(top_k)}\n"
    if kwargs:
        out += "      chat_template_kwargs:\n"
        for k, v in kwargs.items():
            out += f"        {k}: {json.dumps(v)}\n"
    return out


# files the harnesses themselves write into the workdir — never an answer
HARNESS_OWN_FILES = {"REPORT.md", "hart-metrics.json", "AGENTS.md",
                     "CLAUDE.md", "README.md"}


def hart_reported_artifact(text, workdir):
    """The first file hart reports writing (its final JSON line lists them),
    when it exists in the cell: hart names files after its own plan step
    (step1-output.md), so neither the declared name nor its extension
    finds them (OMLX/hart MMLU, 2026-11-27: answers graded from the log,
    0/40)."""
    if not workdir:
        return None
    for line in reversed((text or "").splitlines()):
        line = line.strip()
        # hart prints it as "HART_RESULT {...}" (the first version of this
        # looked only for a bare "{" line and never matched: OMLX/hart MMLU
        # graded from the log again, 0/40, 2026-12-02)
        if line.startswith("HART_RESULT "):
            line = line[len("HART_RESULT "):].strip()
        if not (line.startswith("{") and '"artifacts"' in line):
            continue
        try:
            names = json.loads(line).get("artifacts") or []
        except (ValueError, AttributeError):
            return None
        for name in names:
            if os.path.basename(str(name)) in ("README.md", "REPORT.md"):
                continue
            p = os.path.realpath(os.path.join(workdir, str(name)))
            if (p.startswith(os.path.realpath(workdir) + os.sep)
                    and os.path.isfile(p) and os.path.getsize(p) > 0):
                return p
        return None
    return None


def newest_with_ext(workdir, since, declared):
    """Newest non-empty file with the declared artifact's extension that the
    agent created during its run, when it saved under another name."""
    ext = os.path.splitext(declared)[1].lower()
    if not ext:
        return None
    cands = []
    for dirpath, dirnames, filenames in os.walk(workdir):
        dirnames[:] = [d for d in dirnames if not d.startswith(".")]
        for fn in filenames:
            if (fn in HARNESS_OWN_FILES or fn.startswith(".")
                    or os.path.splitext(fn)[1].lower() != ext):
                continue
            p = os.path.join(dirpath, fn)
            try:
                st = os.stat(p)
            except OSError:
                continue
            if st.st_mtime >= since and st.st_size > 0:
                cands.append((st.st_mtime, p))
    return max(cands)[1] if cands else None


def newest_html(workdir, since):
    """Newest .html file an agent harness created during its run (agents
    like opencode/pi write artifacts to disk instead of answering in chat)."""
    cands = []
    for dirpath, dirnames, filenames in os.walk(workdir):
        dirnames[:] = [d for d in dirnames if not d.startswith(".")]
        for fn in filenames:
            if not fn.endswith((".html", ".htm")):
                continue
            p = os.path.join(dirpath, fn)
            try:
                mt = os.path.getmtime(p)
            except OSError:
                continue   # one vanishing file must not abort the scan
            if mt >= since:
                cands.append((mt, p))
    # newest-first until one is PLAUSIBLE: a stray stub newer than the real
    # artifact (observed) used to make this return None and fail a cell
    # that had actually built the app
    for _mt, p in sorted(cands, reverse=True):
        try:
            with open(p, encoding="utf-8", errors="replace") as f:
                if plausible_html(f.read(20000)):
                    return p
        except OSError:
            continue
    return None


def _arg_summary(args, cap=70):
    """Compact one-line summary of a tool call's arguments: the path when
    there is one (write/edit/read), else the command, else truncated JSON."""
    if not isinstance(args, dict) or not args:
        return ""
    for key in ("path", "filePath", "file"):
        if args.get(key):
            return os.path.basename(str(args[key]))
    if args.get("command"):
        return str(args["command"]).replace("\n", " ")[:cap]
    try:
        return json.dumps(args)[:cap]
    except (TypeError, ValueError):
        return ""


def _result_text(result, cap=110):
    """First text chunk of a pi tool result, for ✓/⚠ tail lines."""
    try:
        for c in result.get("content", []):
            if c.get("type") == "text" and c.get("text"):
                return c["text"].replace("\n", " ")[:cap]
    except (TypeError, AttributeError):
        pass
    return ""




def harness_stream_format(line, harness=""):
    """Render one line of a harness stream as a compact TUI-style tail line —
    pi/opencode JSON events become the same
    vocabulary (🔧 tool calls, ◌ thinking, ● replies, ⟳ steps, ✓/⚠ results):
    the same event stream their TUIs render. Returns None for high-frequency
    deltas and banner noise (they would drown the tail); returns the raw line
    (truncated) when nothing specific matches, so plain-text narration (hart)
    passes through unchanged."""
    s = line.strip()
    if not s:
        return None
    if not s.startswith("{"):
        return s[:300]
    try:
        ev = json.loads(s)
    except json.JSONDecodeError:
        return s[:300]
    t = ev.get("type", "")

    if t == "tool_execution_start":                      # pi
        return f"🔧 {ev.get('toolName')} {_arg_summary(ev.get('args'))}"
    if t == "tool_execution_end":                        # pi
        name = ev.get("toolName", "tool")
        if ev.get("isError"):
            return f"⚠ {name} failed: {_result_text(ev.get('result') or {})}"
        return f"  ✓ {_result_text(ev.get('result') or {})}"
    if t == "message_update":                            # pi (assistantMessageEvent)
        # Semantic events only — what pi's TUI shows as readable activity.
        # The raw thinking/text deltas are the model's byte stream, not
        # activity; the end-of-phase summaries carry the same information
        # in one clean line.
        ame = ev.get("assistantMessageEvent") or {}
        st = ame.get("type", "")
        if st == "thinking_start":
            return "◌ thinking…"
        if st == "thinking_end":
            n = len(ame.get("content") or "")
            return f"◌ thinking done · {n:,} chars" if n > 200 else None
        if st == "text_start":
            return "● composing reply…"
        if st == "text_end":
            body = (ame.get("content") or "").strip()
            return f"● {body[:140]}" if body else None
        if st == "toolcall_start":
            return f"🔧 {ame.get('toolName', 'tool')}…"
        if st == "toolcall_end":
            tc = ame.get("toolCall") or {}
            return f"🔧 {tc.get('name', 'tool')} {_arg_summary(tc.get('arguments'))}"
        return None                                       # deltas: not activity
    if t in ("step_start", "session", "agent_start", "turn_start",
             "turn_end", "agent_settled"):
        return None
    if t == "agent_end":                                 # pi
        return None                                       # finalization handles it

    part = ev.get("part") or {}                          # opencode events
    if t == "tool_use":
        state = part.get("state") or {}
        status = state.get("status", "")
        if status not in ("completed", "error"):
            return None                                  # pending/running: skip
        name = part.get("tool", "tool")
        if status == "error":
            return f"⚠ {name} failed: {str(state.get('output'))[:110]}"
        return f"🔧 {name} {_arg_summary(state.get('input'))} ✓"
    if t == "text":
        body = (part.get("text") or "").strip()
        return f"● {body[:140]}" if body else None
    if t == "step_finish":
        tok = (part.get("tokens") or {})
        return (f"⟳ step {part.get('reason')} · "
                f"in {tok.get('input', '?')} / out {tok.get('output', '?')} tok")
    return None


def finalize_harness_stream(harness, out):
    """Extract (text, exact_output_tokens, extra_metrics) from a pi/opencode
    JSON event stream. Text = the assistant's chat
    reply (artifacts come from disk); tokens = the model's real output tokens
    summed per assistant message/step — far more honest than the word-count
    estimate. Falls back to (raw output, None, {}) when nothing parses."""
    if not out or not out.lstrip().startswith("{"):
        return out, None, {}
    text_parts, tokens, steps, last_input = [], 0, 0, None
    parsed_any = False
    errors, plain = [], []
    for line in out.splitlines():
        s = line.strip()
        if not s.startswith("{"):
            if s:
                plain.append(s)   # stderr is merged in: crash messages
            continue
        try:
            ev = json.loads(s)
        except json.JSONDecodeError:
            plain.append(s)
            continue
        parsed_any = True
        t = ev.get("type", "")
        msg = _event_error(ev)
        if msg:
            errors.append(msg)
        if harness == "pi":
            if t == "message_end" and \
                    (ev.get("message") or {}).get("role") == "assistant":
                steps += 1   # one per completed model response — iterations
            if t == "agent_end":
                for m in ev.get("messages", []):
                    if m.get("role") == "assistant":
                        for c in m.get("content", []):
                            if isinstance(c, dict) and c.get("type") == "text" \
                                    and c.get("text", "").strip():
                                text_parts.append(c["text"])
                        u = m.get("usage") or {}
                        tokens += u.get("output") or 0
                        last_input = u.get("input") or last_input
        else:                                            # opencode
            part = ev.get("part") or {}
            if t == "text" and (part.get("text") or "").strip():
                text_parts.append(part["text"])
            if t == "step_finish":
                steps += 1
                tok = part.get("tokens") or {}
                tokens += tok.get("output") or 0
                last_input = tok.get("input") or last_input
    if not parsed_any:
        return out, None, {}
    # A parsed stream with NO reply text is a real outcome (e.g. the final
    # turn hit the token cap mid-thinking and produced no text/action):
    # return "" so the cell records an honest empty-response failure instead
    # of dumping megabytes of JSON events as a fake .txt artifact.
    text = "".join(text_parts).strip()
    metrics = {}
    if steps:
        metrics["calls"] = steps
    if last_input:
        metrics["prompt_tokens"] = last_input
    # why the CLI failed, for the cell's error: the stream's own error event,
    # else the last plain (stderr) lines — the reply text is empty when the
    # CLI crashes, and "no output" told the user nothing
    why = errors[-1] if errors else " | ".join(plain[-3:])
    if why:
        metrics["stream_error"] = why[:400]
    return text, (tokens or None), metrics


def _event_error(ev):
    """The error message carried by one pi/opencode JSON event, if any."""
    err = ev.get("error")
    if ev.get("type") == "error" and not err:
        err = ev.get("message") or ev.get("part")
    if not err:
        msg = ev.get("message") if isinstance(ev.get("message"), dict) else {}
        if msg.get("stopReason") == "error" or msg.get("errorMessage"):
            err = msg.get("errorMessage") or "model call failed"
    if not err:
        return None
    if isinstance(err, dict):
        data = err.get("data") if isinstance(err.get("data"), dict) else {}
        err = (data.get("message") or err.get("message")
               or err.get("name") or json.dumps(err)[:300])
    return str(err).strip() or None


def cell_seed(settings):
    """A fresh sampler seed for one cell (or the run's fixed "seed" setting).
    MLX-VLM samples with a fixed seed unless the request carries one: its
    agent cells returned byte-identical artifacts run after run."""
    s = (settings or {}).get("seed")
    return int(s) if s is not None else random.randrange(1, 2**31 - 1)


def agent_thinking_off(settings):
    """True when agent requests must carry the thinking-off switch: raw
    requests send chat_template_kwargs.enable_thinking=false, but agents
    build their own requests — MTPLX agents thought ~8K chars a step (78K in
    one HumanEval cell, which then answered nothing) and MLX-Serve agents up
    to 1,024 tokens, while every other engine was already off (2026-11-28)."""
    return (settings or {}).get("reasoning_level") == "low"


# Low: the thinking-off switch AND the template's lowest effort level.
# Templates with an effort switch but no enable_thinking (Muse Glimmer 1.5)
# ignored the switch and fell back to their default effort, xhigh: a
# llama.cpp Low run thought 24-38K chars per MMLU reply (2026-12-19), and
# that llama.cpp build ignored --reasoning-budget 0 for the model too.
# Templates without the effort key ignore the extra entry.
THINKING_OFF_KWARGS = {"enable_thinking": False, "reasoning_effort": "low"}
# Medium sets the chat template's own effort switch on EVERY request, from
# raw and from every agent. Qwen3.8's template defaults to
# reasoning_effort "xhigh" ("think carefully ... consider plausible
# alternatives"): engines with no effort setting of their own served Medium
# runs at xhigh — MLX-VLM thought 65,536 tokens on HumanEval and answered
# nothing — while OMLX and MTPLX ran at medium (2026-11-29). High sends
# nothing: the template's default is its highest level. Templates without
# the switch ignore the extra key.
EFFORT_KWARGS = {"medium": {"reasoning_effort": "medium"}}


def effort_kwargs(settings):
    """The chat-template effort switch for the run's level ({} if none)."""
    return dict(EFFORT_KWARGS.get((settings or {}).get("reasoning_level")) or {})


def request_template_kwargs(settings):
    """chat_template_kwargs every request of this run carries ({} = none)."""
    if agent_thinking_off(settings):
        return dict(THINKING_OFF_KWARGS)
    return effort_kwargs(settings)


def run_temperature(settings):
    """The run's sampling temperature, applied to EVERY harness. Left to
    themselves the agents sent their own (2026-11-25 engine logs: pi and
    opencode 1.0, Aider 0, hart 0.4) while raw used the run's 0.7."""
    try:
        return float((settings or {}).get("temperature", 0.7))
    except (TypeError, ValueError):
        return 0.7


def run_top_p(settings):
    """The run's top_p, sent by EVERY harness (raw always sent 0.95; agents
    sent none, so they got each engine's own default — 2026-11-29)."""
    try:
        return float((settings or {}).get("top_p", 0.95))
    except (TypeError, ValueError):
        return 0.95


def run_top_k(settings):
    """The run's top_k (default 20, Qwen's published setting), sent by EVERY
    harness: engines that read the model's generation_config apply 20, the
    others sample the whole vocabulary — not the same sampler."""
    try:
        return int((settings or {}).get("top_k", 20))
    except (TypeError, ValueError):
        return 20


def _pi_suffix(thinking_off):
    """pi's thinking level on --model: ":off" when the run has thinking off;
    otherwise pi follows the engine's own level (the run's Thinking level)."""
    return ":off" if thinking_off else ""


PI_MAX_TOKENS = 49152


def prep_pi(fw, temperature=0.7, thinking_off=False, effort=None, top_p=0.95,
            top_k=20):
    """Point pi at this framework via an ISOLATED config dir (PI_CODING_AGENT_DIR)
    so the user's global ~/.pi/agent/models.json is never touched — safe for
    concurrent pi use and for multi-user deployments. Returns (cmd, env)."""
    cfg = FRAMEWORKS[fw]
    os.makedirs(PI_CONFIG_DIR, exist_ok=True)
    models = {"providers": {"bench": {
        "baseUrl": agent_base_url(fw),
        "api": "openai-completions",
        "apiKey": "bench",
        "models": [{
            "id": cfg["model"],
                # pi's input budget = contextWindow - maxTokens. On the
                # Flash-Next set (131072 window) pi's input reached 79,850
                # tokens; a 65536 output reserve made the request 145K >
                # the window -> the engine cut the reply mid-action and the
                # step looped. At Medium thinking a 32768 cap was too small:
                # MTPLX thought ~34K tokens on HumanEval and answered nothing.
                # 49152 still leaves an 82K input budget (above the 79,850
                # seen) and room for thinking plus the answer.
                "maxTokens": min(PI_MAX_TOKENS,
                                 (cfg.get("ctx_tokens") or 131072) // 2),
                # pi compacts against the window it believes - declare the model's REAL
                # served window (adopted at start) or a rounding mismatch
                # (served 131000 vs declared 131072) aborts mid-generation
                "contextWindow": cfg.get("ctx_tokens") or 131072,
                # merged into every request body
                "samplingParams": {"temperature": temperature,
                                   "top_p": top_p,
                                   "top_k": top_k,
                                   "seed": AGENT_RUN_SEED["seed"]},
                # thinking off: pi sends chat_template_kwargs.enable_thinking
                # =false for this format at thinking level "off" (the :off
                # suffix below) — the same switch raw requests send
                # (both switches, as chat_template_kwargs on every request:
                # the qwen format sent enable_thinking alone)
                **({"reasoning": True,
                    "compat": {"thinkingFormat": "chat-template",
                               "chatTemplateKwargs": dict(THINKING_OFF_KWARGS)}}
                   if thinking_off else
                   # Medium: the template's effort switch, sent as a plain
                   # chat_template_kwargs entry on every request
                   {"reasoning": True,
                    "compat": {"thinkingFormat": "chat-template",
                               "chatTemplateKwargs": dict(effort)}}
                   if effort else {}),
            }],
        }}}
    # atomic + skip-if-unchanged: pi HOT-RELOADS this file — rewriting it
    # while a sibling parallel pi instance is mid-task crashed that instance
    # ("no output", omlx/pi u2). Identical content -> no write -> no reload.
    body = json.dumps(models, indent=2)
    models_path = os.path.join(PI_CONFIG_DIR, "models.json")
    try:
        with open(models_path, encoding="utf-8") as f:
            if f.read() == body:
                cmd = ["pi", "--print", "--provider", "bench",
                       "--model", cfg["model"] + _pi_suffix(thinking_off),
                       "--no-session",
                       "--mode", "json"]
                return cmd, dict(os.environ, PI_CODING_AGENT_DIR=PI_CONFIG_DIR)
    except OSError:
        pass
    fd, tmp = tempfile.mkstemp(dir=PI_CONFIG_DIR, suffix=".tmp")
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        f.write(body)
    os.replace(tmp, models_path)
    cmd = ["pi", "--print", "--provider", "bench",
           "--model", cfg["model"] + _pi_suffix(thinking_off), "--no-session",
           "--mode", "json"]
    env = dict(os.environ, PI_CODING_AGENT_DIR=PI_CONFIG_DIR)
    return cmd, env


def wipe_opencode_state(xdg):
    """Empty one opencode XDG root of everything a session leaves: the
    session DB, logs and snapshots (data/) and anything a tool downloaded
    into the cache — keeping only opencode's own cache/opencode (its tool
    binaries). Sessions hold earlier answers, and another cell found a
    downloaded HumanEval dataset in one (2026-11-28)."""
    shutil.rmtree(os.path.join(xdg, "data"), ignore_errors=True)
    cache = os.path.join(xdg, "cache")
    if os.path.isdir(cache):
        for name in os.listdir(cache):
            if name == "opencode":
                continue
            p = os.path.join(cache, name)
            if os.path.isdir(p) and not os.path.islink(p):
                shutil.rmtree(p, ignore_errors=True)
            else:
                try:
                    os.remove(p)
                except OSError:
                    pass


def purge_agent_state():
    """At run start (no cell is running): wipe every opencode XDG root under
    harness-configs/opencode — single-user and parallel-user ones alike —
    so no cell can find a session or download left by an earlier run."""
    if not os.path.isdir(OC_CONFIG_ROOT):
        return
    for fw in os.listdir(OC_CONFIG_ROOT):
        base = os.path.join(OC_CONFIG_ROOT, fw)
        if not os.path.isdir(base):
            continue
        wipe_opencode_state(base)
        users = os.path.join(base, "opencode")
        if os.path.isdir(users):
            for u in os.listdir(users):
                if u.startswith("user-"):
                    wipe_opencode_state(os.path.join(users, u))


def prep_opencode(fw, user_tag=None, temperature=0.7, thinking_off=False,
                  effort=None, top_p=0.95, top_k=20):
    """Generate an isolated opencode config pointing at this framework.
    Returns the XDG_CONFIG_HOME dir to run opencode from (verified working:
    opencode sends the configured model id through unchanged, even with
    slashes in the id). user_tag isolates PARALLEL users from each other:
    opencode keeps its session DB (SQLite) under the XDG dirs, and N
    concurrent instances sharing one dir lock each other out
    ("database is locked" observed with 3 parallel users)."""
    cfg = FRAMEWORKS[fw]
    # each user gets its OWN XDG root: config at <xdg>/opencode/opencode.json,
    # session DB under <xdg>/data — a shared root was the "database is locked"
    # root cause (XDG_CONFIG_HOME/XDG_DATA_HOME were identical for all users)
    base = os.path.join(OC_CONFIG_ROOT, fw)
    if user_tag:
        xdg = os.path.join(base, "opencode", "user-" + user_tag)
        cfgdir = os.path.join(xdg, "opencode")
    else:
        xdg = base
        cfgdir = os.path.join(base, "opencode")
    os.makedirs(cfgdir, exist_ok=True)
    with open(os.path.join(cfgdir, "opencode.json"), "w") as f:
        json.dump({
            "$schema": "https://opencode.ai/config.json",
            # a benchmark answer must come from the model, not the web
            # (2026-11-25: opencode webfetched openai/simple-evals in MMLU)
            "tools": {"webfetch": False, "websearch": False},
            "permission": {"webfetch": "deny"},
            # the run's temperature, not the engine's default (opencode
            # sends none of its own); "opencode_temperature": false skips it
            **({"agent": {"build": {"temperature": temperature,
                                    "top_p": top_p}}}
               if CONFIG.get("opencode_temperature", True) else {}),
            "provider": {
                "bench": {
                    "npm": "@ai-sdk/openai-compatible",
                    "name": f"Bench {cfg['name']}",
                    "options": {"baseURL": agent_base_url(fw),
                                "apiKey": "bench"},
                    "models": {cfg["model"]: {
                "name": cfg["model"],
                # without a declared limit opencode caps each step at 32k
                # output and abandons the run on a mid-generation length stop
                "limit": {"context": cfg.get("ctx_tokens") or 131072,
                          "output": cfg.get("max_tokens") or 65536},
                # model options go into the request body: the thinking-off
                # switch raw requests send
                # model options are merged into every request body
                "options": {"top_k": top_k,
                            **({"chat_template_kwargs": THINKING_OFF_KWARGS}
                               if thinking_off else
                               {"chat_template_kwargs": dict(effort)}
                               if effort else {})},
            }},
                }
            },
        }, f, indent=2)
    return xdg


ANSI_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")


def _strip_leading_fence(chunk):
    m = re.match(r"^\s*```(?:html|htm|xml|js|javascript|json)?\s*\n?", chunk)
    return chunk[m.end():] if m else chunk


def _seam_overlap(buf, chunk, window=600, min_overlap=8):
    """Longest suffix of buf that equals a prefix of chunk (model repeats)."""
    tail, head = buf[-window:], chunk[:window]
    for size in range(min(len(tail), len(head)), min_overlap, -1):
        if tail.endswith(head[:size]):
            return size
    return 0


CONTINUATION_PREAMBLE = (
    "\n\n---\nBEGINNING OF PREVIOUS OUTPUT (cut off mid-generation):\n"
    "{tail}\n---END OF PREVIOUS OUTPUT (cut mid-content).\n\n"
    "CONTINUATION: continue the file EXACTLY at the cut point — begin with "
    "the very next character. Do NOT repeat any prior content, do NOT "
    "re-open a code fence, do NOT summarize or re-introduce. Output only the "
    "remaining file content through to the very end."
    "\n```{lang}\n")


def _open_fence_lang(text):
    """The language tag of the code block `text` is cut inside ("" if none
    or untagged) — a continuation of HumanEval's Python must not be primed
    with an ```html fence."""
    lang, inside = "", False
    for ln in (text or "").splitlines():
        t = ln.strip()
        if t.startswith("```"):
            inside = not inside
            lang = t[3:].strip().split()[0] if inside and t[3:].strip() else ""
    if inside and lang:
        return lang
    low = (text or "")[:4000].lower()
    return "html" if ("<!doctype" in low or "<html" in low) else ""


def open_code_fence(text):
    """True when `text` ends inside a ``` block it opened (an odd count of
    fence lines): the reply stopped before its code was finished."""
    fences = sum(1 for ln in (text or "").splitlines()
                 if ln.lstrip().startswith("```"))
    return fences % 2 == 1


def rawplus_generate(fw, prompt, settings, on_progress=None):
    """raw+ : one-shot generation with automatic continuation. The model's
    output already streams; the per-call max_tokens ceiling is a GENERATION
    limit, so when finish_reason=length, raw+ re-issues the request with the
    accumulated tail and continues the SAME artifact — streaming-buffer
    generation across calls. Per-chunk cap unchanged (uniform settings);
    total budget = RAWPLUS_MAX_ROUNDS x cap. Returns (text, tokens, wall,
    truncated, metrics, rounds)."""
    t0 = time.monotonic()
    buffer = ""
    total_ctok = 0
    total_ptok = 0
    decode_s = 0.0
    first_metrics = {}
    last_finish = None
    rounds = 0
    truncated = True
    think_chars = moved_chars = 0
    for rnd in range(RAWPLUS_MAX_ROUNDS):
        rounds = rnd + 1
        if rnd == 0:
            msgs = None
        else:
            tail = buffer[-3000:]
            msgs = [{"role": "user",
                     "content": prompt + CONTINUATION_PREAMBLE.format(
                         tail=tail, lang=_open_fence_lang(buffer))}]
        try:
            text, ntok, gen, trunc, met = call_chat(fw, prompt, settings,
                                                    messages=msgs,
                                                    on_progress=on_progress)
        except CellTimeout as e:
            # keep every round written so far plus the cut-off one
            tail_chunk = e.partial
            if rnd > 0 and tail_chunk:
                tail_chunk = _strip_leading_fence(tail_chunk)
                tail_chunk = tail_chunk[_seam_overlap(buffer, tail_chunk):]
            e.partial = buffer + tail_chunk
            raise
        chunk = text
        cut = 0
        if rnd > 0:
            chunk = _strip_leading_fence(chunk)
            cut = _seam_overlap(buffer, chunk)
            if cut:
                chunk = chunk[cut:]
        buffer += chunk
        if trunc and not chunk:
            log("raw+ continuation returned no text — stopping rounds",
                fw=FRAMEWORKS[fw]["name"], harness="raw+", level="err")
            break
        total_ctok += ntok
        total_ptok += met.get("prompt_tokens") or 0
        think_chars += met.get("reasoning_chars") or 0
        moved_chars += met.get("answer_from_reasoning_chars") or 0
        decode_s += max((met.get("wall") or 0) - (met.get("ttft") or 0), 0.01)
        if rnd == 0:
            first_metrics = met
        last_finish = met.get("finish_reason")
        # a "stop" inside a code block it never closed is a cut-off reply
        # too (OMLX HumanEval 2026-11-30: stopped mid-docstring, 117/164)
        early = (not trunc and chunk and open_code_fence(buffer)
                 and rnd + 1 < RAWPLUS_MAX_ROUNDS)
        log(f"raw+ round {rounds}: +{ntok} tok"
            + (f", seam −{cut} chars" if cut else "")
            + (", finish=length → continuing" if trunc else
               ", finish=stop inside an open code block → continuing" if early
               else ", finish=stop ✓"),
            fw=FRAMEWORKS[fw]["name"], harness="raw+")
        if early:
            metrics_early = first_metrics.setdefault("_early_stops", 0)
            first_metrics["_early_stops"] = metrics_early + 1
            continue
        if not trunc:
            truncated = False
            break
    wall = time.monotonic() - t0
    metrics = {"pp": first_metrics.get("pp"), "ttft": first_metrics.get("ttft"),
               "tgs": round(total_ctok / decode_s, 1) if decode_s > 0 else None,
               "prompt_tokens": total_ptok, "continuations": rounds - 1,
               "reasoning_chars": think_chars}
    if moved_chars:
        metrics["answer_from_reasoning_chars"] = moved_chars
    for k in ("_reasoning", "answer_from_reasoning_block_chars"):
        if first_metrics.get(k):
            metrics[k] = first_metrics[k]
    metrics["finish_reason"] = last_finish
    if first_metrics.get("_early_stops"):
        metrics["early_stop_continuations"] = first_metrics["_early_stops"]
    return buffer, total_ctok, wall, truncated, metrics, rounds


def _cwd_in_scope(path, root, include_root):
    """True when `path` lies inside `root` (or IS root, when include_root)."""
    return path.startswith(root + os.sep) or (include_root and path == root)


def sweep_stray_processes(root=None):
    """Kill processes whose working directory is under `root` — by default
    the whole run-scratch WORK_DIR (run end: nothing a cell spawned outlives
    the run). Agent harnesses spawn helper scripts (node/python/...) during
    cells; most die with their process group, but ones that detach (observed:
    a `node pause2.js` pinning a core for hours after its cell ended) escape
    the group kill.

    After a single cell, pass that cell's OWN workdir. In parallel runs the
    sibling users' agents are still working under WORK_DIR, and sweeping all
    of it after every cell SIGKILLed them mid-task: 477 agent sessions in the
    2/3/5-user runs ('exited -9'), which looked like agents dropping under
    load and skewed every parallel reliability number."""
    protected = {os.getpid()}
    pp = os.getpid()
    for _ in range(8):   # our shell/editor ancestry is never swept
        try:
            pp = int(subprocess.run(["ps", "-o", "ppid=", "-p", str(pp)],
                                    capture_output=True, text=True,
                                    timeout=5).stdout.strip() or 0)
        except Exception:
            break
        if pp <= 1:
            break
        protected.add(pp)
    scope = os.path.realpath(root or WORK_DIR)   # symlinked checkouts too
    try:
        out = subprocess.run(["lsof", "-a", "-d", "cwd", "-Fn"],
                             capture_output=True, text=True, timeout=20).stdout
    except Exception:
        return
    chunks = out.split("\np")
    if chunks and chunks[0].startswith("p"):
        chunks[0] = chunks[0][1:]   # the first record keeps its leading "p"
    for chunk in chunks:
        lines = chunk.split("\n")
        if not lines or not lines[0].isdigit():
            continue
        pid = int(lines[0])
        if pid in protected:
            continue
        for l in lines[1:]:
            if l.startswith("n") and _cwd_in_scope(
                    os.path.realpath(l[1:]), scope, root is not None):
                try:
                    os.kill(pid, signal.SIGKILL)
                    log(f"swept stray process {pid} (cwd {l[1:]})",
                        level="err")
                except (ProcessLookupError, PermissionError):
                    pass
                break


OUT_LINE_CAP = 100_000   # bounded agent-stdout buffer (head+tail kept)
LOOP_REPEATS = 12        # identical tool calls in a row = the agent is stuck


# ---- benchmark-integrity watch ----------------------------------------------
# Observed 2026-11-24/25: agents read benchtest's own answer keys
# (fixtures/benchmarks/humaneval.jsonl carries canonical solutions and
# tests), grep'd the grader (qa.py), curl'ed localhost:7090/api/state and
# downloaded the HumanEval/MMLU datasets from the internet. The sandbox now
# blocks those reads and all non-engine network access; this watch is the
# second line: any tool call that so much as names one of them marks the
# cell "contaminated", and contaminated cells are left out of scores.
_INTEGRITY_RULES = [
    ("answer key", re.compile(r"fixtures[/\\]benchmarks|humaneval\.jsonl|"
                              r"mmlu[-_]test|HumanEval\.jsonl", re.I)),
    ("grader", re.compile(r"(^|[/\\\s\"'])qa\.py\b")),
    ("benchmark data", re.compile(r"openai_humaneval|cais/mmlu|human-eval|"
                                  r"simple-evals|evalplus|datasets--", re.I)),
    ("benchtest results", re.compile(r"benchtest[/\\](runs|outputs|logs|"
                                     r"results|community-results)\b")),
    ("benchtest API", re.compile(r"(localhost|127\.0\.0\.1):7090\b")),
    ("web access", re.compile(r"\b(webfetch|web_fetch|websearch|web_search)\b",
                              re.I)),
    ("internet download", re.compile(
        r"(curl|wget|urllib|requests\.get|fetch\(|httpx)[^\n]{0,200}?"
        r"https?://(?!(localhost|127\.0\.0\.1)[:/])", re.I)),
    ("package install", re.compile(r"\bpip3?\s+install\b|\bnpm\s+(i|install)\s+\S",
                                   re.I)),
]
# What an answer key LOOKS like when an agent got one on screen anyway — the
# sandbox hides files by name and place, and a hash-named Hugging Face blob
# slipped through both (2026-11-28: MTPLX/opencode printed HumanEval's
# canonical solutions from another cell's cache and the cell was scored).
# Evidence, not words: the model may WRITE "canonical_solution" in a checker
# script it drafts (2026-11-30 false alarm on MTPLX/pi), so a hit needs the
# dataset itself — the key plus two of HumanEval's own solution lines, or
# three MMLU rows with their answers.
_MMLU_ROW_RX = re.compile(
    r"[\"']choices[\"']\s*:\s*\[[^\]]*\]\s*,\s*[\"']answer[\"']\s*:\s*\d")
_HE_LINES = None


def _humaneval_evidence_lines():
    """(solution lines, test lines) unique to HumanEval's answer key: long
    lines of the canonical solutions, and of the official tests that are not
    in the prompts the agents get."""
    global _HE_LINES
    if _HE_LINES is None:
        sol, tst, prompts = {}, {}, ""
        try:
            with open(os.path.join(ROOT, "fixtures", "benchmarks",
                                   "humaneval.jsonl"), encoding="utf-8") as f:
                rows = [json.loads(ln) for ln in f if ln.strip()]
        except (OSError, ValueError):
            rows = []
        for r in rows:
            prompts += r.get("prompt", "")
            for key, store in (("canonical_solution", sol), ("test", tst)):
                for line in r.get(key, "").splitlines():
                    t = line.strip()
                    if len(t) >= 40:
                        store[t] = store.get(t, 0) + 1
        _HE_LINES = ([t for t, n in sol.items() if n == 1],
                     [t for t, n in tst.items() if n == 1 and t not in prompts])
    return _HE_LINES


def answer_key_seen(text):
    """True when `text` (a tool's output) holds benchmark answers."""
    if not text:
        return False
    sol, tst = _humaneval_evidence_lines()
    if sum(1 for t in tst if t in text) >= 3:
        return True     # the official tests printed
    if "canonical_solution" in text:
        if "'canonical_solution', 'test'" in text or '"canonical_solution", "test"' in text:
            return True     # the dataset's column list printed
        if sum(1 for t in sol if t in text) >= 2:
            return True
    if len(_MMLU_ROW_RX.findall(text)) >= 3:
        return True
    if "'choices', 'answer'" in text or '"choices", "answer"' in text:
        return True     # a dataset's column list printed (parquet/arrow)
    return False


_INTEGRITY = threading.local()


def integrity_scan(text):
    """Integrity findings (labels) for one tool call's text."""
    return [lab for lab, rx in _INTEGRITY_RULES if rx.search(text or "")]


class IntegrityWatch:
    """Collects integrity findings from a cell's tool calls (JSON events of
    pi/opencode, rendered "🔧" lines of hart/Aider)."""

    def __init__(self):
        self.hits = {}           # label -> first offending call (trimmed)
        self.leak = None         # first tool output that showed answer-key content

    def feed_line(self, raw, rendered):
        s = (raw or "").strip()
        text = None
        output = None
        if s.startswith("{"):
            try:
                ev = json.loads(s)
            except (json.JSONDecodeError, ValueError):
                ev = None
            if isinstance(ev, dict):
                t = ev.get("type")
                if t == "tool_execution_start":                        # pi
                    text = f"{ev.get('toolName')} " + json.dumps(ev.get("args"), default=str)
                elif t == "tool_execution_end":                        # pi
                    output = json.dumps(ev.get("result"), default=str)
                elif t == "tool_use":                                  # opencode
                    part = ev.get("part") or {}
                    st = part.get("state") or {}
                    text = f"{part.get('tool')} " + json.dumps(
                        st.get("input"), default=str)
                    output = str(st.get("output") or "")
                elif t is None:
                    output = s   # a bare JSON object: data a tool printed
            else:
                output = s       # not an event: plain text that starts with "{"
            # any other event is the model's own message: not evidence
        elif s:
            output = s           # hart / Aider print tool results as text
        if output and self.leak is None:
            # MMLU rows can arrive one printed line at a time: count them
            self.mmlu_rows = getattr(self, "mmlu_rows", 0) + len(
                _MMLU_ROW_RX.findall(output))
            if answer_key_seen(output) or self.mmlu_rows >= 3:
                self.leak = output[:200]
        if text is None and rendered and rendered.lstrip().startswith("🔧"):
            text = rendered
        if not text:
            return
        for lab in integrity_scan(text):
            self.hits.setdefault(lab, text[:200])

    def result(self):
        return ([{"kind": k, "call": v} for k, v in self.hits.items()]
                if self.hits else None)


class ToolLoopGuard:
    """Stops an agent that repeats the same tool call over and over.

    Observed 2026-11-22: MLX-VLM in opencode ran `node -e "console.log(
    'probeN')"` 40+ times in a row and would have burned the whole cell.

    A call is compared on its FULL arguments, read from the harness's JSON
    event (pi: tool_execution_start, opencode: a completed tool_use), and
    counted once per call id. Comparing the one-line summary instead stopped
    a working agent: pi editing tetris.html with a different change each
    time renders identically as "edit tetris.html" (and pi reports every
    call twice). Digits are ignored only for shell commands — probe17 and
    probe18, t129.py and t130.py are the same call — while file edits must
    match exactly, so tuning a constant is never mistaken for a loop. Plain-
    text harnesses (hart, Aider) fall back to the rendered line."""

    SHELL_TOOLS = {"bash", "shell", "sh", "run_shell", "exec", "command"}

    def __init__(self, limit=LOOP_REPEATS):
        self.limit, self.last, self.count, self.reason = limit, None, 0, None
        self.seen = set()

    @staticmethod
    def _norm(text, shell):
        if shell:
            text = re.sub(r"\d+", "#", text)
        return re.sub(r"\s+", " ", text).strip()

    def _count(self, sig, label):
        self.count = self.count + 1 if sig == self.last else 1
        self.last = sig
        if self.count >= self.limit:
            self.reason = (f"agent stuck in a loop: the same tool call "
                           f"{self.count} times in a row ({label[:120]})")
        return self.reason

    def _from_event(self, line):
        """(call id, tool name, args) for a tool call event; None for any
        other JSON event; False when the line is not JSON."""
        s = (line or "").strip()
        if not s.startswith("{"):
            return False
        try:
            ev = json.loads(s)
        except (json.JSONDecodeError, ValueError):
            return False
        t = ev.get("type")
        if t == "tool_execution_start":                    # pi
            return (ev.get("toolCallId"), ev.get("toolName") or "tool",
                    ev.get("args"))
        if t == "tool_use":                                # opencode
            part = ev.get("part") or {}
            state = part.get("state") or {}
            if state.get("status") not in ("completed", "error"):
                return None
            return (part.get("callID") or part.get("id"),
                    part.get("tool") or "tool", state.get("input"))
        return None

    def feed_line(self, raw, rendered):
        if self.reason:
            return self.reason
        call = self._from_event(raw)
        if call is None:
            return None                   # a JSON event that is not a call
        if call is False:                 # plain-text harness: summary line
            return self.feed(rendered)
        cid, name, args = call
        if cid:
            if cid in self.seen:
                return None
            self.seen.add(cid)
        shell = str(name).lower() in self.SHELL_TOOLS
        body = json.dumps(args, sort_keys=True, default=str)[:8000]
        sig = f"{name}|{self._norm(body, shell)}"
        return self._count(sig, f"{name} {self._norm(body, shell)[:100]}")

    def feed(self, rendered):
        """Plain-text fallback: the rendered "🔧 tool args" line."""
        if self.reason or not rendered or not rendered.lstrip().startswith("🔧"):
            return self.reason
        # "🔧 <tool> <args> ✓ [s3]": the step tag never counts; digits are
        # ignored only for shell tools (probe17 == probe18), never for file
        # reads, where "L1-200" and "L201-400" are different calls
        line = re.sub(r"\s*✓?\s*\[s\d+\]\s*$", "", rendered.strip())
        tool = (line.lstrip("🔧 ").split() or [""])[0].lower()
        sig = self._norm(line, tool in self.SHELL_TOOLS).strip(" ✓")[:240]
        if sig.endswith("…"):          # "🔧 bash…" announces the call; the
            return None                # full line with arguments follows
        return self._count(sig, sig)


def _stall_why(stop_info):
    """The stop reason when the stall watchdog, not the cell cap, ended an
    agent (2026-11-23: a pi shell command hung for 11 min; the cell was
    reported as 'timed out after 2700s' at 887 s)."""
    s = (stop_info or {}).get("stalled_s")
    return (f"stalled: no harness output and no model generation for {s}s"
            if s else None)


def run_cli_abortable(cmd, env, cwd, timeout, line_cb=None, fw=None,
                      abort_check=None, stop_info=None):
    """Run a harness CLI so that Stop works mid-flight AND its output streams
    live: each stdout line (stderr merged) is forwarded to line_cb as it is
    produced — the harness narration lands in the activity feed in real time
    instead of being swallowed by a captured pipe. The process is polled in
    short slices; on stop (or timeout or stall) its whole process group is
    killed. fw enables the stall watchdog for engines that expose a
    per-token completion counter (omlx, mlxserve): ~5 min of output silence
    plus a frozen counter means the model stream hung (observed on hybrid
    models whose abort path doesn't close the stream) — the harness is
    stopped and any artifact it wrote is kept. Returns
    (out, err, returncode, stopped, timed_out)."""
    # errors="replace": agent output containing one invalid UTF-8 byte (an
    # agent cat-ing a binary) used to kill the reader thread, leaving the
    # pipe undrained and the child blocked forever on a full pipe.
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                         text=True, encoding="utf-8", errors="replace",
                         env=env, cwd=cwd, start_new_session=True,
                         bufsize=1)
    with CUR_LOCK:
        CURRENT["proc"] = p
        CURRENT_PROCS.add(p)

    import queue as _queue
    lines_q = _queue.Queue()

    def _reader():
        try:
            for line in p.stdout:
                lines_q.put(line)
        except (OSError, ValueError):
            pass
        finally:
            lines_q.put(None)

    reader = threading.Thread(target=_reader, daemon=True)
    reader.start()

    deadline = time.monotonic() + timeout
    stopped = timed_out = False
    out_lines = []
    last_line_ts = time.monotonic()
    last_probe = 0.0
    probe_base = None
    while True:
        # stop/timeout checked on EVERY iteration — steady CLI output can no
        # longer starve them (they previously ran only on idle ticks)
        if not RUN_FLAG.is_set():
            stopped = True
        elif time.monotonic() >= deadline:
            timed_out = True
        elif abort_check and abort_check():
            # e.g. ToolLoopGuard: the agent repeats itself — stop it like a
            # timeout (its artifact, if any, is kept); the caller says why
            timed_out = True
        # stall watchdog: ~10 min of output silence plus a frozen per-token
        # completion counter = the model stream hung; stop the harness and
        # keep whatever it delivered. 10 min (not 5) so a harness running a
        # legitimately silent local command is not killed mid-work.
        if (not stopped and not timed_out and fw in ("omlx", "mlxserve")
                and time.monotonic() - last_line_ts > 600
                and time.monotonic() - last_probe > 60):
            now = time.monotonic()
            snap = server_snapshot(fw) if fw in FRAMEWORKS else None
            cur = (snap or {}).get("completion") if snap else None
            if snap and snap.get("counts_at_end") and snap.get("running"):
                # a request is in flight and the counter only moves when it
                # ends: silence here is a long reply (an opencode step that
                # thinks for 10+ min), not a hang — the cell's time limit
                # still bounds it (MLX-Serve/opencode killed at 660 s,
                # 2026-11-30)
                cur = None
                probe_base = None
            if cur is not None:
                if probe_base is not None and cur == probe_base:
                    timed_out = True
                    if stop_info is not None:   # caller reports the real cause
                        stop_info["stalled_s"] = int(now - last_line_ts)
                    log(f"{cli_name(cmd)} stream stalled — no harness output for "
                        f"{int(now - last_line_ts)}s and no model generation — "
                        f"stopping it (any artifact written is kept)",
                        level="err")
                probe_base = cur
            last_probe = now
        if stopped or timed_out:
            break
        try:
            line = lines_q.get(timeout=2)
        except _queue.Empty:
            line = "__poll__"
        if line is None:
            # reader finished (EOF — or it died): wait bounded and keep
            # honoring stop/deadline instead of a bare p.wait() that hangs
            # forever if the child is still alive.
            while p.poll() is None:
                if not RUN_FLAG.is_set():
                    stopped = True
                    break
                if time.monotonic() >= deadline:
                    timed_out = True
                    break
                time.sleep(0.2)
            break
        if line != "__poll__":
            out_lines.append(line)
            last_line_ts = time.monotonic()
            if line_cb:
                try:
                    clean = ANSI_RE.sub("", line).rstrip()
                    if clean:
                        line_cb(clean)
                except Exception:
                    pass
            continue
        if p.poll() is not None:
            # drain anything the reader has left, then finish
            reader.join(timeout=2)
            while True:
                try:
                    line = lines_q.get(timeout=0.5)
                except _queue.Empty:
                    line = None
                if line is None:
                    break
                out_lines.append(line)
                if line_cb:
                    clean = ANSI_RE.sub("", line).rstrip()
                    if clean:
                        line_cb(clean)
            p.wait()
            break
    # stop / timeout / stall: kill the whole process group
    if stopped or timed_out:
        try:
            os.killpg(os.getpgid(p.pid), signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            p.kill()
        try:
            p.wait(timeout=30)
        except subprocess.TimeoutExpired:
            pass
    with CUR_LOCK:
        CURRENT["proc"] = None
        CURRENT_PROCS.discard(p)
    if not timed_out and not RUN_FLAG.is_set():
        stopped = True
    # a chatty agent can stream hundreds of MB of JSON events over a 2h cell;
    # bound the buffer keeping head (early events frame the session) and tail
    # (the artifact-bearing final events)
    if len(out_lines) > OUT_LINE_CAP:
        keep_tail = OUT_LINE_CAP - 500
        out_lines[:] = (out_lines[:500]
                        + [f"…[benchtest: output truncated — kept first 500 "
                           f"and last {keep_tail} of {len(out_lines)} lines]…\n"]
                        + out_lines[-keep_tail:])
    return "".join(out_lines), "", p.returncode, stopped, timed_out


def run_harness(fw, harness, task_name, prompt, settings, task=None,
                user_tag=None):
    """run_harness_inner plus the integrity watch: a cell whose tool calls
    touched an answer key, the grader, benchtest's results/API or the
    internet comes back with "contaminated" set (and is left out of
    scores)."""
    if (harness not in ("raw", "rawplus") and SANDBOX.get("on")
            and SANDBOX.get("isolated") is False
            and not CONFIG.get("allow_unisolated_agents")):
        return {"status": "error", "latency": 0, "tokens": 0, "tps": 0.0,
                "error": "agent sandbox could not block answer keys / "
                         "internet on this Mac (see the startup log) — agent "
                         "cells are refused so scores stay honest; set "
                         "allow_unisolated_agents in config.json to override"}
    # A per-cell nonce as the very first line: engines with prefix caching
    # served the SAME prompt from cache when a second harness sent it (raw+
    # after raw, 2026-11-26: 10,632-10,659 of 10,663 prefill tokens cached,
    # "prefill" 120K-380K tok/s). Every cell now prefills its own prompt.
    prompt = f"[benchtest cell {uuid.uuid4().hex[:12]}]\n\n{prompt}"
    _INTEGRITY.watch = IntegrityWatch()
    try:
        r = _run_harness_inner(fw, harness, task_name, prompt, settings,
                               task=task, user_tag=user_tag)
        found = _INTEGRITY.watch.result()
        leak = _INTEGRITY.watch.leak
        if leak and isinstance(r, dict):
            # it SAW answer-key content: whatever the sandbox refused, this
            # one got through — never scored
            found = (found or []) + [{"kind": "answer key content seen",
                                      "call": leak}]
            r["contaminated"] = found
            log("⚠ integrity: a tool result showed this cell's agent "
                "answer-key content — result kept but left out of scores",
                fw=FRAMEWORKS[fw]["name"],
                harness=HARNESS_LABELS.get(harness, harness), level="err")
        elif found and isinstance(r, dict):
            lab = HARNESS_LABELS.get(harness, harness)
            if SANDBOX.get("on") and SANDBOX.get("isolated"):
                # the sandbox (proven at startup) refused every one of
                # these: the agent tried, learned nothing — score stands
                r["integrity_attempts"] = found
                log("integrity: the agent tried to reach "
                    + ", ".join(f["kind"] for f in found)
                    + " — blocked by the sandbox; score kept, attempt noted",
                    fw=FRAMEWORKS[fw]["name"], harness=lab)
            else:
                r["contaminated"] = found
                log("⚠ integrity: this cell's agent reached "
                    + ", ".join(f["kind"] for f in found)
                    + " with no sandbox to stop it — result kept but left "
                      "out of scores", fw=FRAMEWORKS[fw]["name"], harness=lab,
                    level="err")
        return r
    finally:
        _INTEGRITY.watch = None


def _run_harness_inner(fw, harness, task_name, prompt, settings, task=None,
                       user_tag=None):
    """Run one harness test against the framework. pi and opencode are routed
    via generated per-framework configs; their stderr is captured and shown
    in the activity log so failures are diagnosable. user_tag isolates
    parallel users' shared-state dirs (opencode DB)."""
    cfg = FRAMEWORKS[fw]
    label = HARNESS_LABELS.get(harness, harness)
    # per-cell wall-clock cap: dashboard "Max cell run time" (cell_timeout_s,
    # seconds) or the global CLI_TIMEOUT default; clamped to 1 min..6 h
    t_cap = _cell_cap(settings)
    truncated = False
    artifact = None
    probe_artifact = None
    if task and task.get("probe") and harness not in ("raw", "rawplus"):
        # Agents answered the probes their own way (2026-11-24/25): HART
        # saved "OK" as a FILE NAME, pi/opencode wrote 1..1200 with a script
        # and "counted to 0". Same probe, one explicit delivery contract.
        probe_artifact = PROBE_ANSWER_FILE
        prompt = prompt + PROBE_AGENT_SUFFIX
    metrics = {}
    exact_tokens = None   # real model output tokens from pi/opencode streams
    workdir = None        # agent cells mint one; benchmark graders use it

    if harness in ("raw", "rawplus"):
        cell_t0 = time.monotonic()
        # Raw is a single one-shot request with no agent to budget context —
        # give it its own (higher) token cap so thinking models can finish.
        # raw+ adds automatic continuation when the generation cap is hit.
        s = dict(settings)
        if settings.get("max_tokens_raw"):
            s["max_tokens"] = settings["max_tokens_raw"]
        else:
            s.setdefault("max_tokens", cfg.get("max_tokens") or 65536)
        if task and task.get("max_tokens"):
            # per-task cap (e.g. RULER answers 4 numbers): keeps
            # prompt + output inside engines that validate the window
            s["max_tokens"] = min(s["max_tokens"], task["max_tokens"])
        # tool-aligned models sometimes respond to fixture tasks by CALLING a
        # tool they do not have (observed: a Qwen checkpoint emitting an XML
        # Bash tool-call to "cat" the file that is already inlined). Raw has
        # no tool executor, so say so explicitly.
        if "<source>" in prompt or (task and task.get("id") in TASK_FIXTURES):
            prompt += ("\n\nNote: you have NO tools, shell, or file access in "
                       "this mode. Everything you need — including the complete "
                       "source inside the <source> block above — is already in "
                       "this conversation. Do not attempt tool calls or file "
                       "operations; produce your answer directly.")
        log(f"single streaming request · max_tokens {s.get('max_tokens')}",
            fw=cfg["name"], harness=label)

        def _raw_progress(el, approx_tok, tail, think_chars):
            # semantic progress into the activity feed — phase + counters,
            # never the model's byte stream (the artifact is the Output
            # button's job)
            if think_chars and not tail:
                log(f"◌ thinking… {el:.0f}s · {think_chars // 1000}k chars",
                    fw=cfg["name"], harness=label)
            else:
                log(f"⏳ writing… {el:.0f}s · ~{approx_tok:,} tok",
                    fw=cfg["name"], harness=label)

        try:
            if harness == "rawplus":
                text, ntok, gen, truncated, metrics, _rnds = \
                    rawplus_generate(fw, prompt, s, on_progress=_raw_progress)
            else:
                text, ntok, gen, truncated, metrics = call_chat(
                    fw, prompt, s, on_progress=_raw_progress)
        except CellTimeout as e:
            if not e.partial.strip():
                # nothing written: same row shape the CLI harnesses produce
                log(f"{label} {e}", fw=cfg["name"], harness=label, level="err")
                return {"status": "error",
                        "latency": round(time.monotonic() - cell_t0, 2),
                        "tokens": 0, "tps": 0.0, "error": str(e)}
            # the reply so far is graded, like an agent's delivered artifact
            text = e.partial
            ntok = max(1, len(text) // 4)
            gen = time.monotonic() - cell_t0
            truncated = True
            metrics = {"timed_out": True, "tokens_estimated": True}
            log(f"{label} {e} — grading the {len(text):,} chars written "
                f"so far", fw=cfg["name"], harness=label, level="err")
        if not truncated and _hit_context_window(
                text, metrics.get("prompt_tokens"), ntok,
                cfg.get("ctx_tokens")):
            # some engines end a full-window stream with finish=stop: an
            # answer cut mid code block would otherwise look complete
            truncated = True
            metrics["ctx_full"] = True
            log(f"⚠ the reply stopped at the context window "
                f"({cfg.get('ctx_tokens'):,} tokens: prompt "
                f"{metrics.get('prompt_tokens') or '?'} + reply {ntok:,}) — "
                f"marked truncated", fw=cfg["name"], harness=label,
                level="err")
        log(f"stream complete · {ntok} tokens · truncated={truncated}",
            fw=cfg["name"], harness=label)
        if metrics.get("answer_from_reasoning_chars"):
            log(f"⚠ the engine routed {metrics['answer_from_reasoning_chars']:,} "
                f"chars of the ANSWER to its reasoning channel after the answer "
                f"started — kept them as answer text", fw=cfg["name"],
                harness=label, level="err")
        if metrics.get("answer_from_reasoning_block_chars"):
            log(f"⚠ the answer stopped inside an unfinished code block "
                f"(finish={metrics.get('finish_reason')}) while the reasoning "
                f"held the complete code ({metrics['answer_from_reasoning_block_chars']:,} "
                f"chars) — grading that block; flagged on the row",
                fw=cfg["name"], harness=label, level="err")
        if not text.strip() and metrics.get("reasoning_chars"):
            why = ("the stream ended before an answer"
                   if truncated else "the model ended without answering")
            row = {"status": "error",
                   "latency": round(time.monotonic() - cell_t0, 2),
                   "tokens": ntok, "tps": 0.0}
            # keep the thinking of a no-answer cell too: it is the only
            # evidence of WHY the model never answered
            if metrics.get("_reasoning"):
                oid = uuid.uuid4().hex[:12]
                os.makedirs(OUTPUT_DIR, exist_ok=True)
                with open(os.path.join(OUTPUT_DIR, f"{oid}.reasoning.txt"),
                          "w", encoding="utf-8", errors="replace") as f:
                    f.write(metrics["_reasoning"])
                row["reasoning_url"] = f"/output/{oid}.reasoning.txt"
            return {**row,
                    "error": f"no answer — {ntok:,} tokens spent reasoning "
                             f"({metrics['reasoning_chars'] // 1000}k chars); "
                             f"{why}"}
    else:
        agent_conf = None    # the agent's own harness-configs/ folder
        if harness == "pi":
            with PREP_LOCK:
                cmd, env = prep_pi(fw, run_temperature(settings),
                                   agent_thinking_off(settings),
                                   effort_kwargs(settings), run_top_p(settings),
                                   run_top_k(settings))
            cmd = cmd + [prompt]
            agent_conf = PI_CONFIG_DIR
        elif harness == "opencode":
            # --dir: opencode resolves its project dir itself and ignores the
            # subprocess cwd, so file artifacts must be routed explicitly.
            workdir = new_cell_dir(fw, harness)
            os.makedirs(workdir, exist_ok=True)
            cmd = ["opencode", "run", "--dir", workdir,
                   "--format", "json",
                   "--model", f"bench/{cfg['model']}", prompt]
            with PREP_LOCK:
                xdg_cfg = prep_opencode(fw, user_tag, run_temperature(settings),
                                        agent_thinking_off(settings),
                                        effort_kwargs(settings),
                                        run_top_p(settings),
                                        run_top_k(settings))
                wipe_opencode_state(xdg_cfg)   # a fresh session store per cell
                agent_conf = xdg_cfg
                env = dict(os.environ,
                           XDG_CONFIG_HOME=xdg_cfg,
                           # opencode's session DB lives in the DATA dir —
                           # isolate it per user too or the instances lock
                           XDG_DATA_HOME=os.path.join(xdg_cfg, "data"),
                           # and the CACHE dir: instances rewrite the shared
                           # models.json (~/.cache/opencode, several MB) and a
                           # sibling reading it mid-write died with "no output"
                           XDG_CACHE_HOME=os.path.join(xdg_cfg, "cache"),
                           # opencode caps every step at min(limit.output,
                           # 32000) unless this is set: at Medium thinking a
                           # HumanEval step thought for the full 32000 and
                           # ended with no output. Give it the same output cap
                           # as the raw rows.
                           OPENCODE_EXPERIMENTAL_OUTPUT_TOKEN_MAX=str(
                               cfg.get("max_tokens") or 65536))
        elif harness == "aider":
            # model MUST carry the openai/ prefix (litellm routing) or aider
            # fails model configuration; whole edit format = unattended edits.
            # aider edits files in its CWD and --llm-history-file lands in
            # the workdir — create it HERE (the generic block below must not
            # mint a second, different workdir for this harness)
            workdir = new_cell_dir(fw, harness)
            os.makedirs(workdir, exist_ok=True)
            cmd = ["aider", "--model", "openai/" + cfg["model"],
                   "--openai-api-base", agent_base_url(fw),
                   "--openai-api-key", "bench",
                   "--edit-format", "whole",
                   "--llm-history-file", os.path.join(
                       workdir, ".aider-llm-history.jsonl"),
                   "--message", prompt,
                   "--yes-always", "--no-auto-commits", "--no-git",
                   "--no-check-update", "--no-show-release-notes",
                   "--analytics-disable",
                   # Aider does not know local model names: it warned
                   # "Unknown context window" and, under --yes-always,
                   # answered yes to opening aider.chat/docs/llms/warnings
                   # .html in the user's browser on EVERY cell. Declare the
                   # model's real window instead and skip the warning.
                   "--model-metadata-file",
                   aider_model_metadata(workdir, cfg, settings),
                   # Aider sends temperature 0 unless told otherwise
                   "--model-settings-file",
                   aider_model_settings(workdir, cfg, settings),
                   "--no-show-model-warnings"]
            # aider detects the benchtest repo as the git root and warns that
            # in-chat paths resolve against it — ceiling its search so it
            # can never treat files outside the per-cell workdir as project
            # files (observed: helper files written into the repo root)
            # aider keeps caches and its analytics opt-out in ~/.aider:
            # give it a home under harness-configs so nothing lands in ~
            aider_home = os.path.join(ROOT, "harness-configs", "aider-home")
            os.makedirs(aider_home, exist_ok=True)
            conf = os.path.join(aider_home, ".aider.conf.yml")
            if not os.path.exists(conf):
                with open(conf, "w", encoding="utf-8") as f:
                    f.write("# Written by benchtest: no model-warning page "
                            "opened in the browser by unattended runs.\n"
                            "show-model-warnings: false\n")
            # BROWSER=true: nothing Aider runs can open a browser window
            env = dict(os.environ, HOME=aider_home,
                       GIT_CEILING_DIRECTORIES=str(ROOT), BROWSER="true")
            agent_conf = aider_home
        elif harness == "hart":
            if not os.path.isfile(HART_PATH):
                return {"status": "error", "latency": 0, "tokens": 0, "tps": 0.0,
                        "error": f"hart harness not found at {HART_PATH}"}
            workdir = new_cell_dir(fw, harness)
            os.makedirs(workdir, exist_ok=True)
            agent_conf = os.environ.get("HART_HOME")
            # Cell bounds scale with the cell cap: standard tasks
            # 2 × cap·5/24 (7200 → 2×1500s); long-horizon tasks 3 × cap/3
            # (7200 → 3×2400s ≈ the whole cap). hart's internal defaults
            # (50 epochs) are for standalone use only.
            if settings.get("long_task"):
                t_budget, epochs = str(max(60, t_cap // 3)), "3"
            else:
                t_budget, epochs = str(max(60, round(t_cap * 5 / 24 / 10) * 10)), "2"
            cmd = [sys.executable, HART_PATH,
                   "--base-url", agent_base_url(fw),
                   "--model", cfg["model"],
                   "--workdir", workdir,
                   # uniform model settings: 64k per-call cap for every task
                   "--per-call-tokens", "65536",
                   "--time-budget", t_budget, "--epochs", epochs,
                   "--temperature", str(run_temperature(settings)),
                   "--top-p", str(run_top_p(settings)),
                   "--top-k", str(run_top_k(settings)),
                   "--seed", str(cell_seed(settings)),
                   *(["--no-thinking"] if agent_thinking_off(settings) else []),
                   *(["--chat-template-kwargs",
                      json.dumps(request_template_kwargs(settings))]
                     if request_template_kwargs(settings) else []),
                   prompt]
            env = dict(os.environ)
        else:
            return {"status": "error", "latency": 0, "tokens": 0, "tps": 0.0,
                    "error": f"unknown harness {harness}"}

        if not shutil.which(cmd[0]):
            # an agent row must BE an agent row: the old silent raw-API
            # fallback recorded raw numbers under the agent's label and
            # quietly skewed the comparison
            log(f"{label} CLI not found ({cmd[0]}) — install it or untick the "
                f"harness", fw=cfg["name"], harness=label, level="err")
            return {"status": "error", "latency": 0, "tokens": 0, "tps": 0.0,
                    "error": f"{label} CLI not found on PATH: {cmd[0]}"}
        else:
            log(f"dispatching via CLI: {cmd[0]}", fw=cfg["name"], harness=label)
            if harness not in ("opencode", "hart", "aider"):  # these set their own workdir
                workdir = new_cell_dir(fw, harness)
                os.makedirs(workdir, exist_ok=True)
            if task and task.get("id") in TASK_FIXTURES and workdir:
                # per-cell copy: each harness works on its own pristine fixture
                src_name, dst_name = TASK_FIXTURES[task["id"]]
                if src_name.endswith("/"):   # whole-directory fixture
                    shutil.copytree(
                        os.path.join(ROOT, "fixtures", src_name.rstrip("/")),
                        os.path.join(workdir, dst_name.rstrip("/")),
                        dirs_exist_ok=True,
                        ignore=FIXTURE_ANSWER_DIRS)
                else:
                    shutil.copy2(os.path.join(ROOT, "fixtures", src_name),
                                 os.path.join(workdir, dst_name))
            proxy_reset()
            t0 = time.monotonic()
            # file mtimes are wall-clock: comparing them with the monotonic
            # t0 matched every file, fixture copies included
            t0_wall = time.time()

            loop_guard = ToolLoopGuard()

            def _line_handler(line):
                # JSON event streams (pi/opencode) render as compact semantic
                # activity lines; other plain text (hart, aider) passes
                # through. Delta-class events return None and
                # are skipped so the feed stays readable.
                rendered = harness_stream_format(line, harness)
                if rendered is None:
                    return
                w = getattr(_INTEGRITY, "watch", None)
                if w is not None:
                    w.feed_line(line, rendered)
                if not loop_guard.reason and loop_guard.feed_line(line, rendered):
                    log(f"⚠ {loop_guard.reason} — stopping it (any artifact "
                        f"written is kept)", fw=cfg["name"], harness=label,
                        level="err")
                if harness == "hart":
                    if (line.startswith(("[", "AGEDIN", "resum", "[epoch"))
                            or line.startswith(("⚠", "⏳", "🔧"))):
                        log(rendered[:160], fw=cfg["name"], harness=label)
                else:
                    log(rendered[:160], fw=cfg["name"], harness=label)

            stop_info = {}
            out, errtext, rc, stopped, timed_out = run_cli_abortable(
                sandbox_wrap(cmd, workdir, agent_conf), env, workdir, t_cap,
                line_cb=_line_handler, fw=fw,
                abort_check=lambda: loop_guard.reason, stop_info=stop_info)
            if workdir:   # THIS cell's detached helpers — siblings keep running
                sweep_stray_processes(workdir)
            if harness == "opencode":   # leave no session for a later cell
                wipe_opencode_state(agent_conf)
            gen = time.monotonic() - t0
            if stopped:
                log(f"{label} {_stop_reason()} after {gen:.0f}s",
                    fw=cfg["name"], harness=label, level="err")
                raise RunStopped()
            # Structured streams carry the assistant's chat reply and the
            # model's REAL token counts — replace the raw stdout blob and the
            # word-count estimate with them (artifacts still come from disk).
            stream_error = None
            if harness in ("pi", "opencode"):
                out, exact_tokens, ev_metrics = finalize_harness_stream(harness, out)
                stream_error = ev_metrics.pop("stream_error", None)
                metrics.update(ev_metrics)
            if harness == "aider" and workdir:
                hist = os.path.join(workdir, ".aider-llm-history.jsonl")
                if os.path.isfile(hist):
                    # text transcript: one "TO LLM <ts>" block per request
                    n = sum(1 for line in open(hist, encoding="utf-8",
                                               errors="replace")
                            if line.startswith("TO LLM "))
                    if n:
                        metrics["calls"] = n   # exact model-request count
            text = out
            # Model-side timing measured by the proxy across all the
            # agent's calls (the CLIs don't expose timing internals).
            st = proxy_read()
            if st["requests"]:
                # UPDATE — a rebind here threw away the stream's `calls` (the
                # Iterations column) and the harness's parsed timing whenever the
                # proxy saw traffic
                streamed = st.get("streamed") or 0
                metrics.update({"prompt_tokens": st["prompt_tokens"]})
                # ttft/pp are only defined over STREAMED calls — a
                # non-streaming request contributes tokens but no timing;
                # dividing by all requests mixed the two regimes (C6)
                if streamed:
                    metrics["ttft"] = round(st["ttft_sum"] / streamed, 3)
                    if st["ttft_sum"] > 0:
                        metrics["pp"] = round(
                            st["prompt_tokens"] / st["ttft_sum"], 1)
                if st.get("cached_prompt_tokens"):
                    metrics["cached_prompt_tokens"] = st["cached_prompt_tokens"]
                if st["decode_sum"] > 0 and st["completion_tokens"] > 0:
                    metrics["tgs"] = round(st["completion_tokens"] / st["decode_sum"], 1)
                log(f"model traffic: {st['requests']} call(s), "
                    f"{st['prompt_tokens']}→{st['completion_tokens']} tok"
                    + (f", thinking-off sent on {st.get('thinking_off_requests', 0)}"
                       f"/{st['chat_requests']}" if st.get("chat_requests")
                       and agent_thinking_off(settings) else "")
                    + (f", effort switch sent on {st.get('effort_requests', 0)}"
                       f"/{st['chat_requests']}" if st.get("chat_requests")
                       and effort_kwargs(settings) else "")
                    + (f", {st['length_hits']} hit the harness token cap"
                       if st.get("length_hits") else ""),
                    fw=cfg["name"], harness=label)
            if st.get("length_hits"):
                truncated = True
                log(f"⚠ {st['length_hits']} model call(s) ended finish=length — the HARNESS's "
                    f"per-call token cap (not the framework) cut the answer; thinking models "
                    f"spend the budget on reasoning first",
                    fw=cfg["name"], harness=label, level="err")
            # Agent harnesses deliver results as files. Tasks with a declared
            # NON-HTML artifact (SKILL.md, mcp_server.py) are collected by
            # exact name — newest_html only knows .html, and grading the
            # agent's chat summary instead of its written file produced
            # false 17-50 scores on the builder tasks.
            artifact = None
            declared = (task or {}).get("artifact") or probe_artifact
            if declared and not declared.endswith(".html") and workdir:
                cand = os.path.join(workdir, os.path.basename(declared))
                if os.path.isfile(cand):
                    artifact = cand
                else:
                    # the prompt never names the file, so an agent may pick
                    # its own (hart wrote answers.txt for mmlu_answers.txt
                    # and the grader read its log: 0/40)
                    artifact = newest_with_ext(workdir, t0_wall, declared)
                    if not artifact and harness == "hart":
                        artifact = hart_reported_artifact(text, workdir)
                    if artifact:
                        log(f"expected {os.path.basename(declared)}; using "
                            f"{os.path.basename(artifact)} the agent wrote "
                            f"instead", fw=cfg["name"], harness=label)
            if not artifact:
                artifact = newest_html(workdir, t0_wall)
            if not artifact and declared and workdir and os.path.isdir(workdir):
                # the cell folder is removed after grading: say what WAS
                # there, so a 0 from a misnamed answer file can be traced
                # (MLX-VLM/hart MMLU 2026-11-30: 0/40, hart said result.md)
                found = []
                for dp, dns, fns in os.walk(workdir):
                    dns[:] = [d for d in dns if d not in (".git",)]
                    for fn in fns:
                        fp = os.path.join(dp, fn)
                        try:
                            found.append(f"{os.path.relpath(fp, workdir)} "
                                         f"({os.path.getsize(fp)} B)")
                        except OSError:
                            pass
                log(f"⚠ no {os.path.basename(declared)} found; the cell held: "
                    + (", ".join(found[:20]) or "nothing"),
                    fw=cfg["name"], harness=label, level="err")
            if not artifact and not declared and workdir \
                    and (task or {}).get("probe"):
                # probes name no file, but some agents still write their
                # answer to one (HART: numbers.txt, step1-output.md); grading
                # the session log instead scored them 0 (or 100 for its size)
                artifact = (newest_with_ext(workdir, t0_wall, "a.txt")
                            or newest_with_ext(workdir, t0_wall, "a.md"))
            if artifact:
                with open(artifact, encoding="utf-8", errors="replace") as f:
                    ntok = len(text.split()) + len(f.read().split())
                log(f"agent wrote artifact → {os.path.basename(artifact)}",
                    fw=cfg["name"], harness=label)
            else:
                ntok = len(text.split())
            if exact_tokens:
                # The stream reported the model's real output token count —
                # beats the word-count heuristic (artifacts included only as
                # a fallback when the stream didn't parse).
                ntok = exact_tokens
            metrics["tokens_estimated"] = not (exact_tokens
                                               or st.get("completion_tokens"))
            if timed_out:
                extra = (f"; model traffic so far: {st['requests']} call(s), "
                         f"{st['completion_tokens']} tok") if st["requests"] else ""
                if artifact:
                    # The killed process may still have delivered its artifact.
                    with open(artifact, encoding="utf-8", errors="replace") as f:
                        ntok = len(f.read().split())
                    truncated = True
                    metrics["timed_out"] = True
                    if loop_guard.reason:
                        metrics["looped"] = True
                    if stop_info.get("stalled_s"):
                        metrics["stalled"] = True
                    why = (loop_guard.reason
                           or _stall_why(stop_info)
                           or f"timed out after {t_cap}s")
                    log(f"{label} {why} but the artifact "
                        f"was delivered — keeping it{extra}",
                        fw=cfg["name"], harness=label, level="err")
                else:
                    why = (loop_guard.reason or _stall_why(stop_info)
                           or f"timeout after {t_cap}s")
                    log(f"{label} {why}{extra}",
                        fw=cfg["name"], harness=label, level="err")
                    return {"status": "error", "latency": round(time.monotonic() - t0, 2),
                            "tokens": 0, "tps": 0.0,
                            "looped": bool(loop_guard.reason),
                            "stalled": bool(stop_info.get("stalled_s")),
                            "error": f"{why}{extra}"}
            elif rc != 0:
                err = (out or stream_error
                       or f"{cmd[0]} exited {rc} without printing an "
                          f"error").strip()[-300:]
                if stream_error and out:
                    err = f"{stream_error[:200]} — {out.strip()[-100:]}"
                hart_err = _hart_result_error(out)
                if hart_err:
                    # hart's last line is a JSON summary; its tail is a
                    # fragment of that JSON, its "error" field the reason
                    err = f"hart: {hart_err}"[:300]
                if artifact:
                    # The agent finished the task (file delivered) but a
                    # later call failed — keep the artifact, don't fail.
                    log(f"{label} exited {rc} after delivering the "
                        f"artifact — keeping it ({err[:120]})",
                        fw=cfg["name"], harness=label, level="err")
                else:
                    log(f"{label} exited {rc}: {err}",
                        fw=cfg["name"], harness=label, level="err")
                    return {"status": "error", "latency": round(gen, 2), "tokens": 0,
                            "tps": 0.0, "error": err}

    # An agent may deliver the artifact as a file and print nothing to stdout
    # — that is a success, not an empty response. Only fail when there is
    # neither text nor a collected artifact.
    if not text.strip() and not artifact:
        return {"status": "error", "latency": gen, "tokens": 0, "tps": 0.0,
                "error": "empty response"}

    # hart reports accurate totals on its last stdout line — prefer them
    # over word-count estimates (applies after artifact/ntok fallback logic).
    if harness == "hart":
        m = re.search(r"HART_RESULT (\{.*\})", text, re.S)
        if m:
            try:
                ar = json.loads(m.group(1))
                if ar.get("tokens"):
                    ntok = ar["tokens"]
                metrics.update({"calls": ar.get("calls"),
                                "hart_status": ar.get("status")})
            except json.JSONDecodeError:
                pass

    if harness == "aider" and "has hit a token limit" in text:
        truncated = True
        # Aider prints "Input tokens: ~N of WINDOW". Its counts leave out
        # thinking, so input far below the window means the OUTPUT cap was
        # spent (on reasoning), not the context window (2026-11-30: MLX-VLM
        # at ~23.5K of 131K input was reported as a full context)
        m_in = re.search(r"Input tokens:\s*~?([\d,]+)\s+of\s+([\d,]+)", text)
        used, window = ((int(m_in.group(1).replace(",", "")),
                         int(m_in.group(2).replace(",", ""))) if m_in else (0, 0))
        if window and used < window * 0.8:
            metrics["output_cap_hit"] = True
            log("⚠ aider stopped at the output cap (the model's thinking used "
                f"it up; input was only {used:,} of {window:,}) — the answer "
                "is incomplete", fw=cfg["name"], harness=label, level="err")
        else:
            # aider re-sends the whole file every turn; it says so and stops
            metrics["ctx_full"] = True
            log("⚠ aider hit the context window (it re-sends the whole file "
                "each turn) — the answer is incomplete", fw=cfg["name"],
                harness=label, level="err")

    result = {"status": "done", "latency": round(gen, 2), "tokens": ntok,
              "tps": round(ntok / gen, 1) if gen > 0 else 0.0,
              "truncated": truncated, **metrics}
    if workdir:
        # benchmark graders run the model's written files from its workdir
        result["_workdir"] = workdir
    # iterations = how many model requests the harness needed. Sources per
    # harness: calls (pi/hart step counts), 1+continuations (raw+ rounds),
    # server_requests (opencode via the framework's own counter),
    # 1 for raw. None when nothing measured (e.g. mlxvlm cells).
    iters = (metrics.get("calls")
             or (1 + metrics["continuations"] if metrics.get("continuations")
                 else None)
             or metrics.get("server_requests")
             or (1 if harness in ("raw", "rawplus") else None))
    if iters:
        result["iterations"] = iters

    # Every successful run gets an Output button: the agent's written HTML
    # file if one was collected, else extracted HTML, else the response text.
    oid = uuid.uuid4().hex[:12]
    declared_md = (task or {}).get("artifact", "").endswith(".md")
    if artifact:
        with open(artifact, encoding="utf-8", errors="replace") as f:
            content = f.read()
        ext = os.path.splitext(artifact)[1] or ".html"
        if ext == ".html":
            content = inline_local_scripts(content, os.path.dirname(artifact))
        # keep the artifact's real extension: a review.md served as .html
        # renders as broken markup in the browser (observed on codereview)
        fname = f"{oid}{ext}"
    else:
        html = extract_html(text)
        if html:
            content, fname = html, f"{oid}.html"
        elif declared_md:
            content, fname = text, f"{oid}.md"
        else:
            content, fname = text, f"{oid}.txt"
    os.makedirs(OUTPUT_DIR, exist_ok=True)   # fresh clone / tests
    with open(os.path.join(OUTPUT_DIR, fname), "w", encoding="utf-8",
              errors="replace") as f:
        f.write(content)
    result["output_url"] = f"/output/{fname}"
    reasoning = result.pop("_reasoning", None)
    if reasoning:
        # the model's thinking, kept for diagnosis (never graded)
        with open(os.path.join(OUTPUT_DIR, f"{oid}.reasoning.txt"), "w",
                  encoding="utf-8", errors="replace") as f:
            f.write(reasoning)
        result["reasoning_url"] = f"/output/{oid}.reasoning.txt"

    result["_text"] = text[:5000]  # kept internally, not sent wholesale to UI
    return result


# ----------------------------------------------------------------------------
# Orchestration
# ----------------------------------------------------------------------------
def _validate_run(req):
    """Validate a /api/run body. Raises ValueError with a user-readable
    message on the first problem — keeps bad input from 500-ing the server."""
    if not isinstance(req, dict):
        raise ValueError("body must be a JSON object")
    harnesses = req.get("harnesses")
    if not isinstance(harnesses, list) or not harnesses:
        raise ValueError("harnesses: non-empty list required")
    bad = [h for h in harnesses if h not in HARNESS_LABELS]
    if bad:
        raise ValueError(f"unknown harness(es): {', '.join(map(str, bad))}")
    task_ids = req.get("task_ids")
    if task_ids is not None:
        if not isinstance(task_ids, list) or not task_ids:
            raise ValueError("task_ids: non-empty list required")
        known = {t["id"] for t in TASKS} | {"__custom__"}
        bad = [t for t in task_ids if t not in known]
        if bad:
            raise ValueError(f"unknown task(s): {', '.join(map(str, bad))}")
        if "__custom__" in task_ids \
                and not str(req.get("prompt") or "").strip():
            raise ValueError("the custom task requires a non-empty 'prompt'")
        dupes = sorted({t for t in task_ids if task_ids.count(t) > 1})
        if dupes:
            # rows are keyed by task_id while futures submit per entry —
            # a duplicate id silently discarded all but one cell
            raise ValueError("task_ids must be unique; repeat cells via the "
                             f"repeats setting, not duplication: "
                             f"{', '.join(map(str, dupes))}")
    else:
        # the single-task field gets the same known-set check as task_ids —
        # an unknown id here used to fall through to an empty prompt and run
        # a real cell against the model set (observed: task "nope", 200 OK)
        task_id = req.get("task_id")
        if not isinstance(task_id, str) or not task_id:
            raise ValueError("task_id (or task_ids): required")
        known = {t["id"] for t in TASKS} | {"__custom__"}
        if task_id not in known:
            raise ValueError(f"unknown task: {task_id!r} — known tasks: "
                             f"{', '.join(sorted(known))}")
        if task_id == "__custom__" \
                and not str(req.get("prompt") or "").strip():
            raise ValueError("the custom task requires a non-empty 'prompt'")
    sw = parse_sweep((req.get("settings") or {}).get("sweep_users"))
    if sw and not req.get("parallel"):
        raise ValueError("a users sweep needs Parallel users mode")
    rl = (req.get("settings") or {}).get("reasoning")
    if rl not in (None, "") and rl not in REASONING_CHOICES:
        raise ValueError("settings.reasoning must be one of "
                         + ", ".join(REASONING_CHOICES))
    ctx = (req.get("settings") or {}).get("ctx_tokens")
    if ctx not in (None, "", 0):
        try:
            ok = int(ctx) in CTX_CHOICES
        except (TypeError, ValueError):
            ok = False
        if not ok:
            raise ValueError("settings.ctx_tokens must be one of "
                             + ", ".join(map(str, CTX_CHOICES)))
    parallel = req.get("parallel")
    if parallel:
        if not isinstance(parallel, bool):
            raise ValueError("parallel: boolean required")
        if task_ids is None:
            raise ValueError("parallel mode runs ticked tasks concurrently — "
                             "tick 2-4 tasks (a single task is a normal run)")
        try:
            n_users = int(req.get("users")
                          or (req.get("settings") or {}).get("users") or 0)
        except (TypeError, ValueError):
            n_users = 0
        if len(task_ids) < 2 and n_users < 2 and not sw:
            raise ValueError("parallel mode needs at least 2 tasks, a "
                             "Parallel users count above 1, or a users sweep "
                             "(a single task alone is just a normal run)")
    # the prompt matters only for the custom task — named tasks use their
    # canonical prompt from TASKS
    if "__custom__" in ([req.get("task_id")] + (task_ids or [])) and \
            (not isinstance(req.get("prompt"), str) or not req["prompt"].strip()):
        raise ValueError("prompt: non-empty string required for the custom task")
    settings = req.get("settings") or {}
    if not isinstance(settings, dict):
        raise ValueError("settings: object required")
    for k in ("temperature", "top_p", "max_tokens", "max_tokens_raw", "repeats",
              "cell_timeout_s", "long_cell_timeout_s"):
        if k in settings and settings[k] is not None \
                and not isinstance(settings[k], (int, float)):
            raise ValueError(f"settings.{k}: number required")
    if "frameworks" in req and req["frameworks"] is not None \
            and not isinstance(req["frameworks"], list):
        raise ValueError("frameworks: list required")


def run_benchmark_batch(req):
    """Run several ticked tasks sequentially under one run claim (the
    dashboard's multi-task Run Benchmark). Stop breaks the chain cleanly;
    a failed task is logged and the remaining tasks still run."""
    # one id ties the batch's per-task run files together, so the Results
    # report can show the whole batch (each task is saved as its own run)
    batch_id = time.strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:6]
    try:
        for tid in req["task_ids"]:
            # no RUN_FLAG pre-check here — the flag is only set INSIDE
            # run_benchmark, so a pre-check broke the batch silently on the
            # first task and left the run claim stuck. run_benchmark's own
            # checks + the RunStopped handler below honor Stop.
            r = dict(req)
            r["task_id"] = tid
            r["batch_id"] = batch_id
            try:
                # manage_slot=False: the endpoint claimed the slot for the
                # WHOLE batch — if each task released it in its own finally,
                # a second POST landing between tasks would be accepted and
                # two workers would share RUN_FLAG/STATE (silently wrong
                # numbers). The batch's finally releases the claim once.
                run_benchmark(r, manage_slot=False)
            except RunStopped:
                log(f"batch {_stop_reason()} — remaining tasks skipped",
                    level="err")
                break
            except Exception as e:
                log(f"batch task {tid} failed: {e}", level="err")
            if not RUN_FLAG.is_set():   # request_stop() CLEARS the flag —
                break                   # cleared = a stop was requested
    finally:
        with LOCK:
            STATE["running"] = False   # the claim never outlives the batch


def run_benchmark(req, manage_slot=True):
    """Run one task across the selected frameworks. `manage_slot=False` when
    called from run_benchmark_batch — the batch owns the run claim for its
    whole duration (see the loop above)."""
    _validate_run(req)
    harnesses = req["harnesses"]
    # optional framework subset (e.g. compare just two); unknown ids ignored,
    # empty/missing → all
    frameworks = [fw for fw in (req.get("frameworks") or list(FRAMEWORKS))
                  if fw in FRAMEWORKS] or list(FRAMEWORKS)
    task_id = req["task_id"]
    # named tasks always run their canonical prompt (no per-task editor in
    # the multi-task UI); the editable prompt box belongs to the custom task
    if task_id == "__custom__":
        prompt = req.get("prompt") or ""
    else:
        prompt = next((t["prompt"] for t in TASKS if t["id"] == task_id),
                      req.get("prompt") or "")
    settings = req.get("settings", {})
    try:
        repeats = max(1, min(5, int(settings.get("repeats", 1))))
    except (TypeError, ValueError):
        repeats = 1
    task_name = next((t["name"] for t in TASKS if t["id"] == task_id),
                     "Custom prompt" if task_id == "__custom__" else task_id)
    artifact = next((t.get("artifact") for t in TASKS if t["id"] == task_id), None)
    long_task = any(t.get("long") for t in TASKS if t["id"] == task_id)
    if long_task:
        settings = dict(settings, long_task=True)
    if any(t.get("long_time") for t in TASKS if t["id"] == task_id):
        settings = dict(settings, long_time=True)   # time limit only
    # The thinking level is baked into each engine at start (CLI flags or
    # omlx's settings file): one level, chosen in the Run tab, for the run.
    reasoning_level = reasoning_level_for(task_id, settings)
    settings = dict(settings, reasoning_level=reasoning_level)
    AGENT_RUN_SEED["seed"] = cell_seed(settings)   # pi's per-run seed
    log(f"reasoning level for this run: {reasoning_level} "
        f"({'LONG' if long_task else 'standard'} task"
        + ("; thinking off on every engine" if reasoning_level == "low"
           else "") + ")", level="ok")

    _RUN_JSONL["path"] = None
    with LOCK:
        STATE["running"] = True
        STATE["results"] = []
        STATE["run_started"] = time.time()
    RUN_FLAG.set()
    POWER["sampler"] = PowerSampler().start()   # no-op without energy setup
    purge_agent_state()   # no session or download from an earlier run
    # scratch dirs from prior runs — but never delete the overnight
    # monitor's state file (work/watch-state.json): losing its "done" flag
    # made the monitor wake up confused and start stop-fix-restart loops
    # against in-flight runs
    if os.path.isdir(WORK_DIR):
        for entry in os.listdir(WORK_DIR):
            if entry == "watch-state.json":
                continue
            if entry == TMP_DIR_NAME:
                # empty it, keep it: tempfile and TMPDIR point here
                for t in os.listdir(os.path.join(WORK_DIR, entry)):
                    tp = os.path.join(WORK_DIR, entry, t)
                    if os.path.isdir(tp):
                        shutil.rmtree(tp, ignore_errors=True)
                    else:
                        try:
                            os.remove(tp)
                        except OSError:
                            pass
                continue
            p = os.path.join(WORK_DIR, entry)
            try:
                if os.path.isdir(p):
                    shutil.rmtree(p, ignore_errors=True)
                else:
                    os.remove(p)
            except OSError:
                pass

    # data-analysis tasks get their input fixture snapshotted from the
    # PREVIOUS run's logs before anything else touches the work dir
    if task_id == "codereview":
        # inline the fixture source; if the user edited the prompt and removed
        # the placeholder, append it anyway so the model always sees the code
        fname = "review-sample.py"
        ph = "@CODE_REVIEW_SOURCE@"
        try:
            with open(os.path.join(ROOT, "fixtures", fname), encoding="utf-8") as fh:
                body = fh.read()
        except OSError:
            body = "(fixture file missing)"
        if ph in prompt:
            prompt = prompt.replace(ph, body)
        elif "<source>" not in prompt:
            prompt += "\n\n<source>\n" + body + "\n</source>"
    prompt = _inline_ruler(prompt)

    # omlx-style frameworks keep the reasoning level in a per-model settings
    # file (applied at request time) — rewrite it for the run, restore after.
    reasoning_restores = []
    _RUN_STATE["omlx_restores"] = reasoning_restores   # signal-path access
    fw_failed = {}
    ran_fw = []
    # the dashboard's context selector: unset = each model set's own window
    run_ctx = requested_ctx(settings, None)
    saved_caps = apply_ctx(frameworks, run_ctx) if run_ctx else {}
    if run_ctx:
        log(f"single-user run: ctx {run_ctx} / max tokens "
            f"{min(PARALLEL_MAX_TOKENS, run_ctx)} (dashboard setting)",
            level="ok")
    for fw in frameworks:
        if FRAMEWORKS[fw].get("reasoning_file"):
            r = omlx_reasoning_apply(fw, reasoning_level)
            if r:
                reasoning_restores.append(r)

    try:
        for fw in frameworks:
            if not RUN_FLAG.is_set():
                log(f"benchmark {_stop_reason()}", level="err")
                break
            cfg = FRAMEWORKS[fw]
            with LOCK:
                STATE["current_step"] = f"starting {cfg['name']}…"
            if not FRAMEWORKS[fw].get("model_available", True):
                log(f"{cfg['name']} is not available for the active model set "
                    f"({CONFIG.get('model_set')}) — skipping", level="err")
                continue
            if run_ctx:
                # a server already up (left over, or started outside the
                # tool) would keep serving its old window
                stop_framework(fw)
            if not start_framework(fw, reasoning_level):
                # not a silent skip: error rows, a name in frameworks_failed,
                # and no longer counted as an engine that ran
                reason = engine_failure_reason(fw, cfg)
                fw_failed[fw] = reason
                rows = startup_error_rows(fw, cfg, harnesses, task_name,
                                          [task_id], reasoning_level, reason)
                with LOCK:
                    STATE["results"].extend(rows)
                for row in rows:
                    _jsonl_cell(row)
                log(f"{cfg['name']}: {len(rows)} cells recorded as errors — "
                    f"{reason}", fw=cfg["name"], level="err")
                continue
            ran_fw.append(fw)
            PROXY_STATE.update({"target": f"http://127.0.0.1:{cfg['port']}",
                                "fw": cfg["name"], "model": cfg["model"]})
            log_device_info(fw)

            # Warmup so first-request overhead (graph compile, cache fill)
            # doesn't skew the first measured row.
            log("warmup request (not measured)…", fw=cfg["name"])
            try:
                call_chat(fw, "Say OK.", {"temperature": 0.1, "max_tokens": 16})
                # huge models carry a large N-gram/PLE component that only
                # offloads to SSD under memory pressure - a big-prompt
                # warmup creates that pressure BEFORE the measured cells,
                # so the resident drops to the model-card level first
                # (observed: pi's 80k-token prefill failed with 135GB
                # resident on the oQ5e until the PLE offload engaged)
                if (cfg.get("model_gb") or 0) >= 90:
                    log("memory pre-shrink warmup (large model: forces the "
                        "PLE SSD offload)…", fw=cfg["name"])
                    call_chat(fw, "word " * 14000,
                              {"temperature": 0.1, "max_tokens": 1})
            except RunStopped:
                raise
            except Exception as e:
                # a failed warmup usually means the reused server just died
                # (observed: the oMLX GUI quit 2s before the cell started -
                # the health check passed during its final moments, then
                # every request hit a dead port). Restart the framework ONCE
                # and retry the warmup instead of failing the first cell.
                log(f"warmup failed ({e}) - restarting "
                    f"{cfg['name']} once and retrying", fw=cfg["name"],
                    level="err")
                stop_framework(fw)
                if start_framework(fw, reasoning_level):
                    try:
                        call_chat(fw, "Say OK.",
                                  {"temperature": 0.1, "max_tokens": 16})
                        log("warmup ok after restart", fw=cfg["name"],
                            level="ok")
                    except Exception as e2:
                        log(f"warmup failed after restart too ({e2}) - "
                            f"continuing", fw=cfg["name"], level="err")

            skip_fw = False
            for rep in range(repeats):
                for h in harnesses:
                    if not RUN_FLAG.is_set():
                        break
                    if skip_fw:
                        break
                    label = HARNESS_LABELS.get(h, h)
                    row = {"framework": fw, "model": cfg["model"], "harness": label,
                           "task": task_name + (f" #{rep + 1}" if repeats > 1 else ""),
                           # task_id is the BENCH_GRADERS dispatch key —
                           # omitting it made every benchmark grader fall
                           # through to the generic heuristic single-user
                           "task_id": task_id,
                           "status": "running", "latency": None, "tokens": None,
                           "tps": None, "output_url": None}
                    with LOCK:
                        STATE["results"].append(row)
                        STATE["current_step"] = f"{cfg['name']} / {label} / {task_name}"
                    log(f"running task “{task_name}”", fw=cfg["name"], harness=label)
                    if not ensure_single_model(fw):
                        # never benchmark the wrong weights: record one honest
                        # error row and skip this framework's remaining cells
                        row.update({"status": "error",
                                    "error": f"selected model {cfg['model']} "
                                             f"could not be made resident on "
                                             f"{cfg['name']} — cells skipped"})
                        _jsonl_cell(row)
                        log(f"skipping {cfg['name']} for this task", fw=cfg["name"],
                            level="err")
                        skip_fw = True
                        break
                    snap_before = server_snapshot(fw)
                    try:
                        cell_t0 = time.time()
                        r = run_harness(fw, h, task_name,
                                        prompt_for_harness(prompt, artifact, h), settings,
                                        task=next((t for t in TASKS if t["id"] == task_id), None))
                        # keep _workdir for QA: graders read row["_workdir"]
                        row.update({k: v for k, v in r.items() if k != "_text"})
                        row["_text"] = r.get("_text", "")
                        en = cell_energy(cell_t0, time.time(), r.get("tokens"))
                        if en:
                            row["energy"] = en
                        snap_after = settled_snapshot(fw)
                        srv = server_cell_delta(fw, snap_before, snap_after)
                        if fw == "omlx" and snap_after and \
                                not srv.get("server_tgs") and not srv.get("server_pp"):
                            # usage counters flush every ~5s — the diff window
                            # may have caught a flush boundary; settle + retry
                            time.sleep(6)
                            try:
                                srv = server_cell_delta(fw, snap_before,
                                                        server_snapshot(fw))
                            except Exception as e:
                                # a metrics bug must never overwrite a
                                # completed cell (the 'cache' KeyError
                                # erased every result in its first run)
                                log(f"cell metrics unavailable: {e}",
                                    fw=cfg["name"], harness=label, level="err")
                                srv = {}
                        if srv:
                            row.update(srv)
                        # agent cells whose stream gave no exact tokens (a
                        # harness that writes its artifact to disk or narrates
                        # short chat lines) undercount massively — the server-side
                        # completion delta counts EVERY token the model
                        # produced in the cell window. Use it as the truth.
                        # …and when the harness's own count is SHORT of it:
                        # opencode stopped at the time limit reports only
                        # the steps it finished (4,757 vs 38,756 counted by
                        # the engine, 2026-12-01). Single-user cells only —
                        # the engine count is engine-wide.
                        if (row.get("tokens_estimated")
                                or (row.get("tokens") or 0)
                                < (srv.get("server_completion_tokens") or 0)) \
                                and srv.get("server_completion_tokens"):
                            row["tokens"] = srv["server_completion_tokens"]
                            row["tokens_source"] = "server"
                            row["tokens_estimated"] = False
                            if row.get("latency"):
                                row["tps"] = round(
                                    row["tokens"] / row["latency"], 1)
                        row.update(qa.evaluate(row, os.path.join(
                            OUTPUT_DIR, row["output_url"].rsplit("/", 1)[-1])
                            if row.get("output_url") else None,
                            task_artifact(row.get("task_id"))))
                        # context fill % and effective-bandwidth estimate
                        if row.get("prompt_tokens") and cfg.get("ctx_tokens"):
                            row["ctx_fill_pct"] = round(
                                100.0 * row["prompt_tokens"] / cfg["ctx_tokens"], 1)
                        tgs_source = row.get("server_tgs") or row.get("tgs")
                        # measured weight size — hand-entered model_gb was
                        # 3.6x off on this machine (C7)
                        w_gb = model_weights_gb(fw) or cfg.get("model_gb")
                        if tgs_source and w_gb:
                            row["est_gbps"], note = est_bandwidth_gbps(
                                tgs_source, w_gb)
                            row["est_gbps_weight_gb"] = w_gb
                            if note:
                                row["est_gbps_note"] = note
                        if srv or row.get("ctx_fill_pct") is not None:
                            log(f"cell metrics: server pp={srv.get('server_pp')} "
                                f"tgs={srv.get('server_tgs')}"
                                + (f" | ctx fill {row.get('ctx_fill_pct')}%"
                                   if row.get("ctx_fill_pct") is not None else "")
                                + (f" | ~{row.get('est_gbps')} GB/s est"
                                   if row.get("est_gbps") else ""),
                                fw=cfg["name"], harness=label)
                        log(f"done in {row['latency']}s @ {row['tps']} tok/s"
                            + (" — ⚠ stopped at the cell time limit"
                               if row.get("timed_out") else
                               " — ⚠ truncated at max_tokens, raise the cap and rerun"
                               if row.get("truncated") else ""),
                            fw=cfg["name"], harness=label,
                            level="ok" if row["status"] == "done" else "err")
                    except RunStopped:
                        row.update({"status": "error",
                                    "error": _stop_reason()})
                        log(f"{label} {_stop_reason()}", fw=cfg["name"],
                            harness=label, level="err")
                        raise
                    except Exception as e:
                        row.update({"status": "error", "error": str(e)[:300]})
                        log(f"failed: {e}", fw=cfg["name"], harness=label, level="err")
                    _jsonl_cell(row)   # survive crashes/power loss per cell

            if skip_fw:
                log(f"{cfg['name']} skipped (selection not servable)",
                    fw=cfg["name"], level="err")
            # framework's tests complete → shut it down before next framework
            with LOCK:
                STATE["current_step"] = f"stopping {cfg['name']}…"
            stop_framework(fw)
            # ALWAYS let the previous engine's memory drain before the next
            # one loads, guard or not: this is engine handoff, not a safety
            # feature. Skipping it with the guard off made MLX-Serve start
            # 1 s after MLX-VLM freed its port while ~60 GB was still being
            # released — its preflight saw 67.5 GB free and refused to load
            # (2026-11-22). The drain returns once memory stops falling.
            _drain_memory((os_baseline_gb() or 0) + 15, 90,
                          f"after {cfg['name']}")
    finally:
        for r in reasoning_restores:
            r()
        _RUN_STATE["omlx_restores"] = []
        for fw in list(PROCS):
            stop_framework(fw)
        sweep_stray_processes()   # nothing a cell spawned outlives the run
        restore_ctx(saved_caps)
        if POWER.get("sampler"):
            POWER["sampler"].stop()
            POWER["sampler"] = None
        with LOCK:
            if manage_slot:
                STATE["running"] = False   # a batch task must NOT free the
                # claim — run_benchmark_batch releases it once, after the
                # last task (otherwise a second POST between tasks is
                # accepted and two workers share RUN_FLAG/STATE)
            STATE["current_step"] = ""
            STATE["run_started"] = None
            rows = [{k: v for k, v in r.items() if k not in ("_text", "_workdir")} for r in STATE["results"]]
        # Persist run history so the community can compare across runs/days.
        if rows:
            try:
                os.makedirs(RUNS_DIR, exist_ok=True)
                fname = os.path.join(
                    RUNS_DIR, time.strftime("%Y%m%d-%H%M%S")
                    + "-" + uuid.uuid4().hex[:6] + ".json")
                stats = _repeat_stats(rows)
                with LOCK:
                    STATE["last_run_stats"] = stats
                with open(fname, "w") as f:
                    json.dump({"ts": time.time(), "task_id": task_id,
                               "task_name": task_name,
                               "batch_id": req.get("batch_id"),
                               "reasoning_level": reasoning_level,
                               "model_set": CONFIG.get("model_set"),
                               "harnesses": harnesses,
                               # frameworks_run = the engines that actually
                               # produced cells; frameworks = full config
                               # snapshot (the UI's history view reads this
                               # one). A failed start used to be counted here.
                               "frameworks_requested": frameworks,
                               "frameworks_run": [f for f in frameworks
                                                  if f in ran_fw],
                               "frameworks_failed": fw_failed,
                               "settings": settings,
                               "env": _repro_metadata(),
                               "stats": stats,
                               "frameworks": {k: {"port": v["port"], "model": v["model"]}
                                              for k, v in FRAMEWORKS.items()},
                               "results": rows}, f, indent=2)
                log(f"run history saved → {fname}", level="ok")
            except OSError as e:
                log(f"could not save run history: {e}", level="err")
        log("benchmark complete" + (f" — {len(fw_failed)} engine(s) failed to "
                                    f"start: " + "; ".join(
                                        f"{FRAMEWORKS[f]['name']}: "
                                        f"{r[:140]}" for f, r in fw_failed.items())
                                    if fw_failed else ""), level="ok")


# Out-of-memory signatures in engine logs: MTPLX's memory guard shedding
# requests, MLX/Metal allocation failures, llama.cpp allocation errors.
MEMORY_EVENT_RE = re.compile(
    r"allocation_failure_shed|Insufficient Memory|out of memory|OutOfMemory"
    r"|failed to allocate|MemoryError|ErrorOutOfMemory", re.I)


def memory_events_in(path):
    """(count, first matching line) of out-of-memory events in a log file."""
    n, first = 0, None
    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            for line in f:
                if MEMORY_EVENT_RE.search(line):
                    n += 1
                    first = first or line.strip()[:200]
    except OSError:
        pass
    return n, first


def used_ram_gb():
    """System memory in use now (Activity Monitor's Memory Used: app +
    wired + compressed), GB."""
    free, total = free_ram()
    return round((total - free) / (1024 ** 3), 1) if total else None


class RamRecorder:
    """Peak system memory in use while one engine phase runs, sampled every
    few seconds — the measured side of the capacity planner (first-principles
    memory math missed the real model size and the OS share)."""

    def __init__(self, interval=4.0):
        self.interval = interval
        self.peak = None
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True)

    def _sample(self):
        u = used_ram_gb()
        if u is not None and (self.peak is None or u > self.peak):
            self.peak = u

    def _loop(self):
        while not self._stop.wait(self.interval):
            self._sample()

    def __enter__(self):
        self._sample()
        self._thread.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self._sample()
        return False


def run_benchmark_parallel(req):
    """Parallel-users mode: all ticked tasks run CONCURRENTLY as separate
    user sessions against each framework (frameworks still run one at a
    time — RAM isolation). The parallel profile pins each framework's
    context/output caps to 64K per user, because four users at 131K does
    not fit on one Mac (Qwen3.8-27B alone needs 128 GB of KV for 4×131K;
    4×64K = 64 GB, which does). Slot-aware engines (llama.cpp
    --parallel/-c) are started with users × ctx as their total window so
    every user keeps the full 64K share."""
    _validate_run(req)
    # a leftover engine that refused to die keeps its weights resident: the
    # fresh start then thrashes or 507s every request (observed: 47-107 GB
    # held by a zombie mlx-serve). Refuse with the numbers instead.
    base, total = free_ram()
    usable = (_machine().get("usable_gb") or 0) * (1024 ** 3)
    if total and usable and base < usable * 0.55:
        # advisory only: a leftover engine holding memory makes the run
        # slower or shed requests — observable results, not a reason to
        # refuse the run
        log(f"⚠ only {base / (1024 ** 3):.0f} GB free of ~"
            f"{usable / (1024 ** 3):.0f} GB usable — a model or app is "
            f"holding memory; the engine may shed or slow requests",
            level="err")
    harnesses = req["harnesses"]
    frameworks = [fw for fw in (req.get("frameworks") or list(FRAMEWORKS))
                  if fw in FRAMEWORKS] or list(FRAMEWORKS)
    task_ids = req["task_ids"]
    # explicit user count decouples concurrency from the task list: sessions
    # cycle through the tasks, so one task CAN run N-wide (the 1→64 sweep
    # the load path already handles). Absent = one user per ticked task.
    try:
        # the dashboard sends its Parallel users field as settings.users —
        # it used to be ignored here, so every run used one user per task
        users = max(1, min(64, int(req.get("users")
                                   or (req.get("settings") or {}).get("users")
                                   or len(task_ids))))
    except (TypeError, ValueError):
        users = len(task_ids)
    settings = req.get("settings", {})
    try:
        repeats = max(1, min(5, int(settings.get("repeats", 1))))
    except (TypeError, ValueError):
        repeats = 1

    tasks_by_id = {t["id"]: t for t in TASKS}
    prompts, task_names, artifacts = {}, {}, {}
    for tid in task_ids:
        t = tasks_by_id.get(tid)
        if tid == "__custom__":
            prompts[tid] = req.get("prompt") or ""
        else:
            prompts[tid] = t["prompt"] if t else ""
        task_names[tid] = t["name"] if t else (
            "Custom prompt" if tid == "__custom__" else tid)
        artifacts[tid] = t.get("artifact") if t else None
        # long_time is per task here (applied in each user's cell below):
        # run-wide, it gave EVERY parallel user HumanEval's 45 min, so a
        # Tetris cell ran 45 min in parallel but 30 single-user (2026-11-30)
        if tid == "codereview":
            # inline the fixture source (same rule as serial runs)
            fname = "review-sample.py"
            ph = "@CODE_REVIEW_SOURCE@"
            try:
                with open(os.path.join(ROOT, "fixtures", fname),
                          encoding="utf-8") as fh:
                    body = fh.read()
            except OSError:
                body = "(fixture file missing)"
            if ph in prompts[tid]:
                prompts[tid] = prompts[tid].replace(ph, body)
            elif "<source>" not in prompts[tid]:
                prompts[tid] += "\n\n<source>\n" + body + "\n</source>"
        prompts[tid] = _inline_ruler(prompts[tid])
    # long_task, like long_time, is set per user's task below

    # one thinking level for the run, chosen in the Run tab
    reasoning_level = reasoning_level_for(None, settings)
    settings = dict(settings, reasoning_level=reasoning_level)
    AGENT_RUN_SEED["seed"] = cell_seed(settings)   # pi's per-run seed
    # the memory guard module (graceful stop at the cliff + inter-engine
    # drain) is a per-run UI switch so its impact can be measured run over
    # run
    guard_on = bool(settings.get("memory_guard", False))
    log(f"memory guard {'ON' if guard_on else 'OFF — the out-of-memory watchdog is disabled for this run'}"
        " (engines always wait for the previous one's memory to drain)")
    run_ctx = requested_ctx(settings, PARALLEL_CTX)
    # a task that needs a bigger window than the run's per-user one is cut
    # off mid-answer (2026-11-25: HumanEval at 64K/user truncated whenever
    # the model reasoned at length) — raise the window to what the tasks need
    need = max([run_ctx] + [t.get("min_ctx") or 0 for t in TASKS
                            if t["id"] in task_ids])
    if need > run_ctx:
        log(f"context raised to {need} per user (was {run_ctx}): "
            + ", ".join(t["name"] for t in TASKS if t["id"] in task_ids
                        and (t.get("min_ctx") or 0) > run_ctx)
            + " needs it", level="ok")
        run_ctx = need
    run_max = min(PARALLEL_MAX_TOKENS, run_ctx)
    log(f"parallel run: {users} users × {harnesses} — reasoning level "
        f"{reasoning_level}; ctx {run_ctx} / max tokens "
        f"{run_max} per user", level="ok")
    log("⚡ parallel configuration — per-engine concurrency: "
        + ", ".join(f"{FRAMEWORKS[fw]['name']}={users}"
                    for fw in frameworks)
        + " (each start command below carries it explicitly)", level="ok")

    _RUN_JSONL["path"] = None
    _RUN_STATE["watchdog_stop"] = False
    _RUN_STATE["cells_active"] = 0
    fw_failed = {}
    with LOCK:
        STATE["running"] = True
        STATE["results"] = []
        STATE["run_started"] = time.time()
    RUN_FLAG.set()
    watchdog = MemoryWatchdog(users, enabled=guard_on).start()
    POWER["sampler"] = PowerSampler().start()   # no-op without energy setup
    purge_agent_state()   # no session or download from an earlier run
    # scratch dirs from prior runs — but never delete the overnight
    # monitor's state file (work/watch-state.json): losing its "done" flag
    # made the monitor wake up confused and start stop-fix-restart loops
    # against in-flight runs
    if os.path.isdir(WORK_DIR):
        for entry in os.listdir(WORK_DIR):
            if entry == "watch-state.json":
                continue
            if entry == TMP_DIR_NAME:
                # empty it, keep it: tempfile and TMPDIR point here
                for t in os.listdir(os.path.join(WORK_DIR, entry)):
                    tp = os.path.join(WORK_DIR, entry, t)
                    if os.path.isdir(tp):
                        shutil.rmtree(tp, ignore_errors=True)
                    else:
                        try:
                            os.remove(tp)
                        except OSError:
                            pass
                continue
            p = os.path.join(WORK_DIR, entry)
            try:
                if os.path.isdir(p):
                    shutil.rmtree(p, ignore_errors=True)
                else:
                    os.remove(p)
            except OSError:
                pass

    reasoning_restores = []
    _RUN_STATE["omlx_restores"] = reasoning_restores
    for fw in frameworks:
        if FRAMEWORKS[fw].get("reasoning_file"):
            r = omlx_reasoning_apply(fw, reasoning_level)
            if r:
                reasoning_restores.append(r)
    phase_mem = {}

    # per-user caps: save + restore around the run (llama.cpp-style engines
    # bake them into their start command; OMLX applies ctx per request)
    saved_caps = apply_ctx(frameworks, run_ctx)

    def _finish_row(fw, label, row, r):
        """Row post-processing shared by every user (client metrics + QA;
        server-side deltas are recorded per PHASE below, not per user)."""
        # keep _workdir for QA: graders read row["_workdir"]
        row.update({k: v for k, v in r.items() if k != "_text"})
        row["_text"] = r.get("_text", "")
        row.update(qa.evaluate(row, os.path.join(
            OUTPUT_DIR, row["output_url"].rsplit("/", 1)[-1])
            if row.get("output_url") else None,
            task_artifact(row.get("task_id"))))
        cfg = FRAMEWORKS[fw]
        if row.get("prompt_tokens") and cfg.get("ctx_tokens"):
            row["ctx_fill_pct"] = round(
                100.0 * row["prompt_tokens"] / cfg["ctx_tokens"], 1)
        tgs_source = row.get("server_tgs") or row.get("tgs")
        w_gb = model_weights_gb(fw) or cfg.get("model_gb")
        if tgs_source and w_gb:
            row["est_gbps"], note = est_bandwidth_gbps(tgs_source, w_gb)
            row["est_gbps_weight_gb"] = w_gb
            if note:
                row["est_gbps_note"] = note

    try:
        for fw in frameworks:
            if not RUN_FLAG.is_set():
                log(f"benchmark {_stop_reason()}", level="err")
                break
            cfg = FRAMEWORKS[fw]
            with LOCK:
                STATE["current_step"] = f"starting {cfg['name']}…"
            if not FRAMEWORKS[fw].get("model_available", True):
                log(f"{cfg['name']} is not available for the active model set "
                    f"({CONFIG.get('model_set')}) — skipping", level="err")
                continue
            # fresh start so the per-user context caps and the slot count are baked into
            # the server (a reused server would serve its old window)
            stop_framework(fw)
            # memory measured around the phase: before the engine starts
            # (OS + apps + anything a previous engine failed to release),
            # loaded and idle, and the peak while the users run. DRAIN
            # first: the previous engine's teardown lags its port going
            # free, and stacking engines is what kept stopping runs
            _drain_memory((os_baseline_gb() or 0) + 15, 90,
                          f"before {cfg['name']}")
            mem = phase_mem[fw] = {"users": users, "baseline_gb": used_ram_gb()}
            note_idle_baseline(mem["baseline_gb"])
            if not start_framework(fw, reasoning_level,
                                   slots=users):
                # `phase_mem` keys are what `ran` and `engines_started` are
                # built from, and it was written BEFORE the start attempt — so
                # an engine that never came up still counted as an engine that
                # ran. Drop it, then give its cells error rows.
                phase_mem.pop(fw, None)
                reason = engine_failure_reason(fw, cfg)
                fw_failed[fw] = reason
                rows = startup_error_rows(
                    fw, cfg, harnesses, task_names,
                    [task_ids[i % len(task_ids)] for i in range(users)],
                    reasoning_level, reason)
                with LOCK:
                    STATE["results"].extend(rows)
                for row in rows:
                    _jsonl_cell(row)
                log(f"{cfg['name']}: {len(rows)} cells recorded as errors — "
                    f"{reason}", fw=cfg["name"], level="err")
                continue
            PROXY_STATE.update({"target": f"http://127.0.0.1:{cfg['port']}",
                                "fw": cfg["name"], "model": cfg["model"]})
            log_device_info(fw)

            log("warmup request (not measured)…", fw=cfg["name"])
            try:
                call_chat(fw, "Say OK.", {"temperature": 0.1, "max_tokens": 16})
            except RunStopped:
                raise
            except Exception as e:
                log(f"warmup failed ({e}) - restarting {cfg['name']} once "
                    f"and retrying", fw=cfg["name"], level="err")
                stop_framework(fw)
                if start_framework(fw, reasoning_level,
                                   slots=users):
                    try:
                        call_chat(fw, "Say OK.",
                                  {"temperature": 0.1, "max_tokens": 16})
                        log("warmup ok after restart", fw=cfg["name"], level="ok")
                    except Exception as e2:
                        log(f"warmup failed after restart too ({e2}) - "
                            f"continuing", fw=cfg["name"], level="err")

            skip_fw = False
            mem["loaded_gb"] = used_ram_gb()
            mem["by_harness"] = {}
            # one session per parallel user; tasks cycle when users exceed
            # the ticked list (the 1→64 sweep decouples concurrency from
            # task count)
            sessions = [task_ids[i % len(task_ids)] for i in range(users)]
            for rep in range(repeats):
                for h in harnesses:
                    if not RUN_FLAG.is_set() or skip_fw:
                        break
                    label = HARNESS_LABELS.get(h, h)
                    rows = [
                        {"framework": fw, "model": cfg["model"],
                         "harness": label,
                         "task": task_names[tid]
                                 + (f" #{rep + 1}" if repeats > 1 else ""),
                         "task_id": tid, "user": i + 1,
                         "status": "running", "latency": None,
                         "tokens": None, "tps": None, "output_url": None}
                        for i, tid in enumerate(sessions)]
                    with LOCK:
                        for row in rows:
                            STATE["results"].append(row)
                        STATE["current_step"] = (
                            f"{cfg['name']} / {label} / {users} parallel users")
                    log(f"running {users} tasks in parallel (“"
                        + "”, “".join(task_names[t] for t in task_ids)
                        + "”)", fw=cfg["name"], harness=label)
                    if not ensure_single_model(fw):
                        err = (f"selected model {cfg['model']} could not be "
                               f"made resident on {cfg['name']} — cells skipped")
                        for row in rows:
                            row.update({"status": "error", "error": err})
                            _jsonl_cell(row)
                        log(f"skipping {cfg['name']} for this task",
                            fw=cfg["name"], level="err")
                        skip_fw = True
                        break
                    snap_before = server_snapshot(fw)
                    phase_t0 = time.time()

                    # user_no FIRST after tid (positional from submit); the
                    # rest are keyword-only so an ordering mistake can never
                    # silently bind a user number into fw/h/rep
                    def _work(tid, user_no=0, *, fw=fw, h=h, rep=rep):
                        _RUN_STATE["cells_active"] = \
                            _RUN_STATE.get("cells_active", 0) + 1
                        _LOG_CTX.user = user_no or None
                        try:
                            t = tasks_by_id.get(tid)
                            return run_harness(
                                fw, h, task_names[tid],
                                prompt_for_harness(prompts[tid],
                                                   artifacts[tid], h),
                                _task_settings(settings, t),
                                task=t,
                                user_tag=f"u{user_no}" if user_no else None)
                        finally:
                            _LOG_CTX.user = None
                            _RUN_STATE["cells_active"] -= 1

                    with RamRecorder() as ram, \
                            ThreadPoolExecutor(max_workers=users) as pool:
                        futs = {pool.submit(_work, tid, i + 1): i
                                for i, tid in enumerate(sessions)}
                        for fut in as_completed(futs):
                            row = rows[futs[fut]]
                            try:
                                r = fut.result()
                            except CellTimeout as e:
                                row.update({"status": "error",
                                            "error": str(e),
                                            "timeout_under_parallel_load": True})
                                _jsonl_cell(row)
                                continue
                            except RunStopped:
                                row.update({"status": "error",
                                            "error": _stop_reason()})
                                _jsonl_cell(row)
                                continue
                            except Exception as e:
                                row.update({"status": "error",
                                            "error": str(e)[:300]})
                                log(f"user {futs[fut] + 1} "
                                    f"({task_names[sessions[futs[fut]]]}) "
                                    f"failed: {e}", fw=cfg["name"],
                                    harness=label, level="err")
                                _jsonl_cell(row)
                                continue
                            _finish_row(fw, label, row, r)
                            # the task THIS future ran — `tid` here was the
                            # last loop value, so every user was logged as
                            # the last task (rows themselves were correct)
                            tname = task_names[sessions[futs[fut]]]
                            if row["status"] == "done":
                                cut = (" — ⚠ stopped at the cell time limit"
                                       if row.get("timed_out") else
                                       " — ⚠ truncated at max_tokens"
                                       if row.get("truncated") else "")
                                log(f"user {row['user']} ({tname}) done in "
                                    f"{round(row['latency'] or 0, 1)}s @ "
                                    f"{row['tps']} tok/s{cut}",
                                    fw=cfg["name"], harness=label, level="ok")
                            else:
                                log(f"user {row['user']} ({tname}) failed "
                                    f"after {round(row.get('latency') or 0, 1)}s"
                                    f": {row.get('error') or 'unknown error'}",
                                    fw=cfg["name"], harness=label, level="err")
                            _jsonl_cell(row)

                    if ram.peak is not None:
                        mem["by_harness"][label] = max(
                            ram.peak, mem["by_harness"].get(label) or 0)
                        mem["peak_gb"] = max(ram.peak, mem.get("peak_gb") or 0)
                    # one server-side snapshot pair covers the WHOLE phase —
                    # per-user attribution is impossible with shared batching,
                    # so the delta is recorded as the phase aggregate
                    phase_t1 = time.time()      # before any metrics settle wait
                    snap_after = settled_snapshot(fw)
                    srv_phase = server_cell_delta(fw, snap_before, snap_after) or {}
                    if fw == "omlx" and snap_after and not srv_phase.get(
                            "server_tgs") and not srv_phase.get("server_pp"):
                        # omlx flushes its usage counters every ~5 s — the
                        # same settle-and-retry the single-user cells use
                        # (a parallel phase lost its PP/TGS on 2026-11-25)
                        time.sleep(6)
                        try:
                            srv_phase = server_cell_delta(
                                fw, snap_before, server_snapshot(fw)) or {}
                        except Exception as e:
                            log(f"phase metrics unavailable: {e}",
                                fw=cfg["name"], level="err")
                    # aggregate throughput of the phase: Σ completion tokens
                    # over the concurrent wall (max cell latency) — the
                    # number vLLM/genai-perf report, distinct from the mean
                    # of per-cell rates (which is always higher)
                    done_rows = [x for x in rows
                                 if x.get("status") == "done"]
                    if done_rows:
                        # every token the engine generated in the phase, over
                        # the phase's real length. Agents under-report their
                        # own tokens and a timed-out user still ran the whole
                        # phase (2026-11-27: OMLX+pi showed 7.9 tok/s, the
                        # engine had made 82,057 tokens in 2,702 s = 30.4).
                        agg_tok = (srv_phase.get("server_completion_tokens")
                                   or sum(x.get("tokens") or 0 for x in rows))
                        agg_wall = (phase_t1 - phase_t0) or max(
                            x.get("latency") or 0 for x in rows)
                        agg = {"agg_tokens": int(agg_tok),
                               "agg_wall_s": round(agg_wall, 2),
                               "agg_tok_s": round(agg_tok / agg_wall, 1)
                               if agg_wall else None,
                               "agg_source": "engine counter"
                               if srv_phase.get("server_completion_tokens")
                               else "harness reports"}
                    else:
                        agg = {}
                    agg.update(srv_phase)
                    # energy per token: the phase's energy was spent on every
                    # token the engine generated, failed users' included —
                    # dividing by done users' tokens only inflated J/token
                    # (MTPLX raw+ 1.91 vs ~0.5, 2026-11-25). The engine's own
                    # counter is the full total; else every row's tokens.
                    energy_tokens = (srv_phase.get("server_completion_tokens")
                                     or sum(x.get("tokens") or 0 for x in rows)
                                     or agg.get("agg_tokens"))
                    if agg:
                        agg["users"] = users
                        agg["aggregate"] = True
                        # whole-chip power is shared by every user in the
                        # phase: one energy figure for the phase's tokens
                        en = cell_energy(phase_t0, phase_t1, energy_tokens)
                        for row in rows:
                            row["phase_agg"] = dict(agg)
                            if en:
                                row["energy"] = dict(en, scope="phase")
                            # the PP/TGS columns read these keys — in parallel
                            # mode they carry the PHASE AGGREGATE (shared
                            # engine, per-user attribution impossible), flagged
                            # so analysis can tell them apart from solo cells
                            row["server_pp"] = agg.get("server_pp")
                            row["server_tgs"] = agg.get("server_tgs")
                            row["server_metrics"] = (f"phase aggregate over "
                                                     f"{users} users")
                        log(f"⚡ parallel phase ({users} users): aggregate "
                            f"server pp={agg.get('server_pp')} "
                            f"tgs={agg.get('server_tgs')}",
                            fw=cfg["name"], harness=label)

            if skip_fw:
                log(f"{cfg['name']} skipped (selection not servable)",
                    fw=cfg["name"], level="err")
            ev, first = memory_events_in(ENGINE_LOGS.get(fw, ""))
            mem.update(memory_events=ev, memory_event_sample=first)
            log(f"memory: {mem.get('baseline_gb')} GB in use before start, "
                f"{mem.get('loaded_gb')} GB loaded, peak {mem.get('peak_gb')} GB "
                f"with {users} users"
                + (f" — ⛔ {ev} out-of-memory event(s) in the engine log"
                   if ev else ""), fw=cfg["name"],
                level="err" if ev else "ok")
            with LOCK:
                STATE["current_step"] = f"stopping {cfg['name']}…"
            stop_framework(fw)
            _drain_memory((os_baseline_gb() or 0) + 15, 90,
                          f"after {cfg['name']} (next engine starts clean)")
    finally:
        watchdog.stop()
        _RUN_STATE["cells_active"] = 0
        for r in reasoning_restores:
            r()
        _RUN_STATE["omlx_restores"] = []
        for fw in list(PROCS):
            stop_framework(fw)
        sweep_stray_processes()   # nothing a cell spawned outlives the run
        restore_ctx(saved_caps)
        if POWER.get("sampler"):
            POWER["sampler"].stop()
            POWER["sampler"] = None
        with LOCK:
            STATE["running"] = False
            STATE["current_step"] = ""
            STATE["run_started"] = None
            rows = [{k: v for k, v in r.items() if k not in ("_text", "_workdir")}
                    for r in STATE["results"]]
        if rows:
            try:
                os.makedirs(RUNS_DIR, exist_ok=True)
                fname = os.path.join(
                    RUNS_DIR, time.strftime("%Y%m%d-%H%M%S")
                    + "-" + uuid.uuid4().hex[:6] + ".json")
                stats = _repeat_stats(rows)
                with LOCK:
                    STATE["last_run_stats"] = stats
                with open(fname, "w") as f:
                    json.dump({"ts": time.time(),
                               "task_id": "+".join(task_ids),
                               "task_name": f"parallel ×{users}: "
                                            + ", ".join(task_names[t]
                                                        for t in task_ids),
                               # a parallel run is one batch of its own:
                               # the Results report groups by this id
                               "batch_id": req.get("batch_id") or (
                                   "par-" + time.strftime("%Y%m%d-%H%M%S",
                                                          time.localtime(STATE["run_started"] or time.time()))),
                               "parallel": {"users": users,
                                            "ctx_per_user": run_ctx,
                                            "max_tokens_per_user": run_max},
                               "reasoning_level": reasoning_level,
                               "model_set": CONFIG.get("model_set"),
                               "harnesses": harnesses,
                               # what actually produced rows, not what was
                               # asked for — the two differed silently
                               "frameworks_requested": frameworks,
                               "frameworks_run": [f for f in frameworks
                                                  if f in phase_mem],
                               "frameworks_failed": fw_failed,
                               "settings": settings,
                               "frameworks": {k: {"port": v["port"],
                                                  "model": v["model"]}
                                              for k, v in FRAMEWORKS.items()},
                               # evidence quality: siblings are no longer
                               # killed by the per-cell cleanup (pre-fix
                               # parallel agent failures are excluded from
                               # the recommendation)
                               "cleanup_scope": "cell",
                               "watchdog_stop": _RUN_STATE.get(
                                   "watchdog_stop", False),
                               "memory_guard": guard_on,
                               "engines_started": list(phase_mem),
                               "task_params": {t["id"]: t.get("max_tokens")
                                               for t in TASKS
                                               if t.get("max_tokens")},
                               "env": _repro_metadata(),
                               "stats": stats,
                               "memory": phase_mem,
                               "results": rows}, f, indent=2)
                log(f"run history saved → {fname}", level="ok")
            except OSError as e:
                log(f"could not save run history: {e}", level="err")
        ran = list(phase_mem)
        left = [FRAMEWORKS[f]["name"] for f in frameworks if f not in phase_mem]
        if _RUN_STATE.get("watchdog_stop"):
            log(f"run stopped by the memory watchdog — {len(ran)}/{len(frameworks)} "
                f"engines ran ({', '.join(FRAMEWORKS[f]['name'] for f in ran)}); "
                f"never started: {', '.join(left) or 'none'} — completed cells "
                "are saved; re-run the remaining engines when memory allows",
                level="err")
        elif left:
            why = "; ".join(
                f"{FRAMEWORKS[f]['name']}: "
                f"{(fw_failed.get(f) or 'never started')[:140]}"
                for f in frameworks if f not in phase_mem)
            log(f"benchmark finished — {len(ran)}/{len(frameworks)} engines "
                f"ran; failed: {why}", level="err")
        else:
            log(f"benchmark complete — {len(ran)}/{len(frameworks)} engines",
                level="ok")


# ----------------------------------------------------------------------------
# HTTP
# ----------------------------------------------------------------------------
# ---- energy: Apple silicon package power while engines generate -----------
# macOS's powermetrics reports CPU+GPU+ANE power once a second, but only as
# root. `make energy-setup` adds one sudoers line that lets this user run
# exactly /usr/bin/powermetrics without a password; without it, runs simply
# record no energy. Power is whole-chip, so parallel users share one figure.

POWERMETRICS = "/usr/bin/powermetrics"
_POWER_LINE = re.compile(
    r"(?:Combined Power \(CPU \+ GPU \+ ANE\)|Package Power)[^:]*:\s*(\d+)\s*mW")
_POWER_OK = {}


def power_available():
    """True when powermetrics can run non-interactively (cached)."""
    if "ok" not in _POWER_OK:
        ok = False
        if sys.platform == "darwin" and os.path.exists(POWERMETRICS):
            try:
                ok = subprocess.run(
                    ["sudo", "-n", POWERMETRICS, "-n", "1", "-i", "200",
                     "--samplers", "cpu_power"],
                    capture_output=True, timeout=10).returncode == 0
            except (OSError, subprocess.SubprocessError):
                ok = False
        _POWER_OK["ok"] = ok
    return _POWER_OK["ok"]


class PowerSampler:
    """Background powermetrics reader: (wall time, watts) once a second."""

    def __init__(self):
        self.samples = []
        self.proc = None
        self._lock = threading.Lock()

    def start(self):
        if not power_available():
            return self
        try:
            self.proc = subprocess.Popen(
                ["sudo", "-n", POWERMETRICS, "-i", "1000",
                 "--samplers", "cpu_power,gpu_power,ane_power"],
                stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True,
                start_new_session=True)
        except OSError:
            self.proc = None
            return self
        threading.Thread(target=self._read, daemon=True).start()
        return self

    def _read(self):
        for line in self.proc.stdout:
            m = _POWER_LINE.search(line)
            if m:
                with self._lock:
                    self.samples.append((time.time(), int(m.group(1)) / 1000))

    def stop(self):
        if self.proc and self.proc.poll() is None:
            try:
                os.killpg(self.proc.pid, signal.SIGTERM)
            except (ProcessLookupError, PermissionError):
                # the root powermetrics child outlives a refused signal to
                # the group; sudo still forwards SIGTERM to it
                self.proc.terminate()
        return self

    def energy(self, t0, t1, tokens):
        """Energy over [t0, t1] for `tokens` output tokens, or None when no
        sample fell inside the window."""
        with self._lock:
            ws = [w for t, w in self.samples if t0 <= t <= t1]
        if not ws or t1 <= t0:
            return None
        mean_w = sum(ws) / len(ws)
        joules = mean_w * (t1 - t0)
        out = {"mean_w": round(mean_w, 1), "joules": round(joules, 1),
               "samples": len(ws)}
        if tokens:
            out["j_per_tok"] = round(joules / tokens, 3)
            out["tok_per_w"] = round(tokens / joules, 3)   # (tok/s) per W
        return out


POWER = {"sampler": None}


def cell_energy(t0, t1, tokens):
    sp = POWER.get("sampler")
    return sp.energy(t0, t1, tokens) if sp else None


# ---- Results report: one batch of task runs as three tables -----------------
# A dashboard run of several tasks is saved as one run file per task; the
# report puts them back together: task x engine, an engine summary, and task
# x harness. Energy is summed per engine and harness; the dashboard turns it
# into money with the electricity rate the user sets.
LEGACY_BATCH_GAP_S = 6 * 3600   # runs saved before batch ids existed


def _report_runs(batch=None):
    """(batch label, [run dicts]) for one batch: the named batch id, or the
    newest single-user batch. Runs saved before batch ids existed are
    grouped by walking back from the newest while engines and harnesses
    match, no task repeats and the gap between saves stays under 6 h."""
    loaded = []
    for f in _run_files():
        try:
            with open(f, encoding="utf-8") as fh:
                d = json.load(fh)
        except (OSError, ValueError):
            continue
        if d.get("parallel"):
            continue
        d["_file"] = os.path.basename(f)
        loaded.append(d)
    if not loaded:
        return None, []
    if batch:
        runs = [d for d in loaded if d.get("batch_id") == batch]
        return batch, runs
    last = loaded[-1]
    if last.get("batch_id"):
        bid = last["batch_id"]
        return bid, [d for d in loaded if d.get("batch_id") == bid]
    key = lambda d: (tuple(d.get("frameworks_requested") or ()),
                     tuple(d.get("harnesses") or ()))
    group, seen = [last], {last.get("task_id")}
    for d in reversed(loaded[:-1]):
        if (d.get("batch_id") or key(d) != key(last)
                or d.get("task_id") in seen
                or group[0]["ts"] - d.get("ts", 0) > LEGACY_BATCH_GAP_S):
            break
        group.insert(0, d)
        seen.add(d.get("task_id"))
    return "legacy-" + group[0]["_file"].split(".")[0], group


def _mean(xs):
    xs = [float(x) for x in xs if isinstance(x, (int, float))
          and not isinstance(x, bool)]
    return round(sum(xs) / len(xs), 1) if xs else None


# ---- cell history: every saved run of one engine/harness/task cell ----
_CELL_HIST_CACHE = {"key": None, "rows": None}

# what makes two cells comparable, in the order the UI lists differences
CELL_SIGNATURE = (
    ("model", "Model"), ("reasoning_level", "Reasoning"),
    ("temperature", "Temperature"), ("users", "Parallel users"),
    ("methodology", "Methodology"),
    ("time_limit_s", "Time limit"))


def _cell_records():
    """One flat record per saved cell, across every run file (cached on the
    files' names and mtimes)."""
    import glob as _g
    files = sorted(_g.glob(os.path.join(RUNS_DIR, "*.json")))
    try:
        key = tuple((f, os.path.getmtime(f)) for f in files)
    except OSError:
        key = None
    if key is not None and _CELL_HIST_CACHE["key"] == key:
        return _CELL_HIST_CACHE["rows"]
    out = []
    for f in files:
        try:
            with open(f) as fh:
                d = json.load(fh)
        except (OSError, ValueError):
            continue
        st = d.get("settings") or {}
        env = d.get("env") or {}
        users = (d.get("parallel") or {}).get("users") or 1
        for r in d.get("results") or []:
            if not isinstance(r, dict) or not r.get("framework"):
                continue
            long_t = st.get("long_time") or r.get("task_id") == "humaneval"
            limit = (st.get("long_cell_timeout_s") if long_t
                     else st.get("cell_timeout_s"))
            e = r.get("energy") or {}
            out.append({
                "file": os.path.basename(f), "ts": d.get("ts"),
                "batch_id": d.get("batch_id"),
                "framework": r["framework"], "harness": r.get("harness"),
                "task_id": r.get("task_id") or d.get("task_id"),
                "task": r.get("task") or d.get("task_name"),
                "user": r.get("user"),
                "sig": {"model": r.get("model"),
                        # runs saved before 2026-11-29 could pin an engine
                        # (reasoning_override): it ran at its own level
                        "reasoning_level": ((d.get("reasoning_overrides") or {})
                                            .get(r["framework"])
                                            or d.get("reasoning_level")),
                        "temperature": st.get("temperature"),
                        "users": users,
                        "methodology": env.get("methodology", 0),
                        "time_limit_s": limit},
                "status": r.get("status"), "error": r.get("error"),
                "score": r.get("qa_score"), "qa_notes": r.get("qa_notes"),
                "tps": r.get("tps"),
                "tgs": r.get("server_tgs") or r.get("tgs"),
                "pp": r.get("server_pp") or r.get("pp"),
                "latency": r.get("latency"), "tokens": r.get("tokens"),
                "j_per_tok": e.get("j_per_tok"),
                "wh": round(e["joules"] / 3600, 3) if e.get("joules") else None,
                "timed_out": bool(r.get("timed_out")),
                "truncated": bool(r.get("truncated")),
                "contaminated": bool(r.get("contaminated")),
                "attempts": [a.get("kind") for a in r.get("integrity_attempts") or []
                             if isinstance(a, dict)],
                "output_url": r.get("output_url"),
                "bench": ({"passed": (r.get("bench") or {}).get("passed"),
                           "total": (r.get("bench") or {}).get("total"),
                           "failed": [p.get("id") for p in
                                      (r.get("bench") or {}).get("problems") or []
                                      if isinstance(p, dict) and not p.get("pass")][:40]}
                          if r.get("bench") else None),
            })
    _CELL_HIST_CACHE.update(key=key, rows=out)
    return out


def cell_history(fw, harness, task_id, ref_file=None, user=None):
    """The reference cell (this run's, or the newest saved), every earlier
    run with the same settings (like for like) and every run of the same
    engine/harness/task with different settings (variations, each naming
    the settings that differ)."""
    recs = [r for r in _cell_records()
            if r["framework"] == fw and r["harness"] == harness
            and r["task_id"] == task_id]
    if not recs:
        return {"ok": False, "error": "no saved runs of this cell yet"}
    recs.sort(key=lambda r: r["ts"] or 0)
    ref = None
    if ref_file:
        cands = [r for r in recs if r["file"] == os.path.basename(ref_file)]
        if user is not None:
            cands = [r for r in cands if str(r["user"]) == str(user)] or cands
        ref = cands[-1] if cands else None
    ref = ref or recs[-1]
    same, diff = [], []
    for r in recs:
        if r is ref:
            continue
        changed = [label for k, label in CELL_SIGNATURE
                   if r["sig"].get(k) != ref["sig"].get(k)]
        if changed:
            diff.append(dict(r, differs=changed,
                             differs_detail={label: [r["sig"].get(k),
                                                     ref["sig"].get(k)]
                                             for k, label in CELL_SIGNATURE
                                             if label in changed}))
        else:
            same.append(r)
    clean = [r for r in same + [ref]
             if not r["contaminated"] and r["status"] != "error"]

    def spread(key):
        vals = [r[key] for r in clean if isinstance(r[key], (int, float))]
        if not vals:
            return None
        md = _median(vals)
        return {"median": md, "min": min(vals), "max": max(vals), "n": len(vals)}
    stats = {k: spread(k) for k in ("score", "tps", "tgs", "j_per_tok", "latency")}
    verdict = None
    s = stats["score"]
    if s and s["n"] >= 3 and isinstance(ref["score"], (int, float)):
        others = [r["score"] for r in clean
                  if r is not ref and isinstance(r["score"], (int, float))]
        if others and (ref["score"] < min(others) or ref["score"] > max(others)):
            verdict = ("better" if ref["score"] > max(others) else "worse") + \
                " than every earlier like-for-like run"
        else:
            verdict = "within the range of earlier like-for-like runs"
    for d in diff:
        if isinstance(d["score"], (int, float)) and isinstance(ref["score"], (int, float)):
            d["score_delta"] = round(d["score"] - ref["score"], 1)
        if d.get("tps") and ref.get("tps"):
            d["tps_delta_pct"] = round(100 * (d["tps"] - ref["tps"]) / ref["tps"], 1)
    return {"ok": True, "cell": {"framework": fw, "harness": harness,
                                 "task_id": task_id, "task": ref["task"]},
            "signature_labels": [label for _k, label in CELL_SIGNATURE],
            "reference": ref, "like_for_like": same[::-1], "variations": diff[::-1],
            "stats": stats, "verdict": verdict,
            "methodology_now": METHODOLOGY_VERSION}


# ---- Explain: a local model reads a cell's history after a run ----
EXPLAIN = {"fw": None, "starting": False, "error": None}


def explain_status():
    with LOCK:
        running = bool(STATE["running"])
    fw = EXPLAIN["fw"]
    return {"run_active": running, "fw": fw,
            "name": FRAMEWORKS[fw]["name"] if fw in FRAMEWORKS else None,
            "model": FRAMEWORKS[fw]["model"] if fw in FRAMEWORKS else None,
            "ready": bool(fw and not EXPLAIN["starting"] and framework_healthy(fw)),
            "starting": EXPLAIN["starting"], "error": EXPLAIN["error"],
            "engines": [{"id": k, "name": v.get("name", k), "model": v.get("model"),
                         "model_gb": round(model_weights_gb(k), 1)}
                        for k, v in FRAMEWORKS.items() if v.get("model")],
            "default": "omlx" if "omlx" in FRAMEWORKS else next(iter(FRAMEWORKS), None)}


def explain_start(fw):
    """Start one engine for Explain, after stopping the others so its model
    fits in memory. Refused while a benchmark runs."""
    with LOCK:
        if STATE["running"]:
            return {"ok": False, "error": "a benchmark run is in progress — "
                    "Explain is available once it has finished"}
    if fw not in FRAMEWORKS:
        return {"ok": False, "error": f"unknown engine {fw!r}"}
    if EXPLAIN["starting"]:
        return {"ok": False, "error": "an engine is already starting"}
    EXPLAIN.update(fw=fw, starting=True, error=None)

    def go():
        try:
            for other in FRAMEWORKS:
                if other != fw and framework_healthy(other):
                    stop_framework(other)
            # outside a run: keep waiting unless a benchmark starts meanwhile
            start_framework(fw, reasoning_level="low",
                            keep_going=lambda: not STATE["running"])
            if not framework_healthy(fw):
                EXPLAIN["error"] = f"{FRAMEWORKS[fw]['name']} did not start — see its log in logs/"
        except Exception as e:   # surfaced to the UI, never raised
            EXPLAIN["error"] = f"{FRAMEWORKS[fw]['name']} did not start: {e}"[:300]
        finally:
            EXPLAIN["starting"] = False
    threading.Thread(target=go, daemon=True).start()
    return {"ok": True}


def _output_excerpt(url, head=1200, tail=800):
    """Start and end of a cell's saved output (outputs/<file>)."""
    if not url or not url.startswith("/output/"):
        return ""
    p = os.path.join(OUTPUT_DIR, os.path.basename(url))
    try:
        with open(p, encoding="utf-8", errors="replace") as f:
            t = f.read()
    except OSError:
        return ""
    return t if len(t) <= head + tail else t[:head] + "\n[…]\n" + t[-tail:]


EXPLAIN_SYSTEM = (
    "You explain benchmark results for one cell of a local-LLM benchmark "
    "(one engine, one harness, one task). Use ONLY the data given. Each cell "
    "runs once per run, so a difference may be noise: say how confident you "
    "are. Name the settings that differ when comparing with variations. Be "
    "brief: at most 6 short bullet points, then one line 'Most likely:'.")


def _explain_compact(r):
    keep = ("file", "ts", "status", "error", "score", "qa_notes", "tps", "tgs",
            "pp", "latency", "tokens", "j_per_tok", "timed_out", "truncated",
            "contaminated", "attempts", "bench", "differs_detail",
            "score_delta", "tps_delta_pct", "user")
    out = {k: r.get(k) for k in keep if r.get(k) not in (None, [], False, "")}
    if out.get("ts"):
        out["ts"] = time.strftime("%Y-%m-%d %H:%M", time.localtime(out["ts"]))
    return out


def explain_cell(fw, harness, task_id, ref_file=None, user=None):
    with LOCK:
        if STATE["running"]:
            return {"ok": False, "error": "a benchmark run is in progress — "
                    "Explain is available once it has finished"}
    eng = EXPLAIN["fw"]
    if not eng or not framework_healthy(eng):
        return {"ok": False, "error": "start an engine for Explain first",
                "need_engine": True}
    h = cell_history(fw, harness, task_id, ref_file, user)
    if not h.get("ok"):
        return h
    ref = h["reference"]
    prev = h["like_for_like"][:1]
    data = {
        "cell": h["cell"], "settings": ref["sig"],
        "this_run": _explain_compact(ref),
        "this_run_output": _output_excerpt(ref.get("output_url")),
        "like_for_like_runs": [_explain_compact(r) for r in h["like_for_like"][:8]],
        "previous_like_for_like_output": (_output_excerpt(prev[0].get("output_url"))
                                          if prev else ""),
        "variations": [_explain_compact(r) for r in h["variations"][:8]],
        "spread": h["stats"], "verdict": h["verdict"],
    }
    cfg = FRAMEWORKS[eng]
    body = {"model": cfg["model"], "stream": False, "temperature": 0.2,
            "max_tokens": 1500,
            "chat_template_kwargs": dict(THINKING_OFF_KWARGS),
            "messages": [{"role": "system", "content": EXPLAIN_SYSTEM},
                         {"role": "user", "content":
                          "Explain how this run of the cell compares with its "
                          "history.\n\n" + json.dumps(data, indent=1)[:60000]}]}
    try:
        req = urllib.request.Request(
            f"http://127.0.0.1:{cfg['port']}/v1/chat/completions",
            data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json"}, method="POST")
        with urllib.request.urlopen(req, timeout=300) as resp:
            out = json.loads(resp.read())
        msg = (out.get("choices") or [{}])[0].get("message") or {}
        text = (msg.get("content") or "").strip()
    except Exception as e:
        return {"ok": False, "error": f"{cfg['name']} did not answer: {e}"[:300]}
    if not text:
        return {"ok": False, "error": f"{cfg['name']} returned an empty answer"}
    return {"ok": True, "text": text, "engine": cfg["name"],
            "model": cfg["model"], "history": h}


# ---- setup wizard: machine, recommended models, installs, apply ----
_SETUP_MACHINE = {"ts": 0, "info": None}


def setup_machine():
    if not _SETUP_MACHINE["info"] or time.time() - _SETUP_MACHINE["ts"] > 300:
        _SETUP_MACHINE.update(ts=time.time(), info=setup_wizard.machine())
    return _SETUP_MACHINE["info"]


def setup_apply(tier_id, engines):
    """Make the wizard's choice the active model set: one model set named
    after the tier, with each chosen engine's model, its MTP draft or head,
    and the tier's context window."""
    with LOCK:
        if STATE["running"]:
            return {"ok": False, "error": "a run is in progress"}
    cat = setup_wizard.load_catalog()
    tier = next((t for t in cat["tiers"] if t["id"] == tier_id), None)
    if not tier:
        return {"ok": False, "error": f"unknown tier {tier_id!r}"}
    chosen = [e for e in (engines or tier["models"]) if e in tier["models"]
              and e in FRAMEWORKS]
    if not chosen:
        return {"ok": False, "error": "choose at least one engine"}
    models = {}
    for fw in chosen:
        e = tier["models"][fw]
        models[fw] = (f"{e['repo']}:{e['quant']}" if e.get("quant") else e["repo"])
        cfg = FRAMEWORKS[fw]
        if fw == "mlxvlm":
            cfg["draft_model"] = e.get("draft") or ""
        if fw == "llamacpp":
            if e.get("mtp_draft"):
                cfg["mtp_draft"] = e["mtp_draft"]
            else:
                cfg.pop("mtp_draft", None)
            if e.get("llama_bin"):
                cfg["llama_bin"] = e["llama_bin"]
    name = "wizard-" + tier["id"]
    CONFIG.setdefault("model_sets", {})[name] = {
        "label": f"{tier['family']} (setup wizard, {tier['label']})",
        "group": tier["family"], "ctx_tokens": tier["ctx_tokens"],
        "max_tokens": tier["max_tokens"], "models": models}
    apply_model_set(name)
    log(f"setup wizard: model set {name} applied for "
        + ", ".join(FRAMEWORKS[f]["name"] for f in chosen), level="ok")
    return {"ok": True, "set": name, "models": models}


def run_report(batch=None):
    label, runs = _report_runs(batch)
    if not runs:
        return {"ok": False, "error": "no saved single-user runs yet"}
    tasks, engines, harnesses = [], [], []
    cells = []
    for d in runs:
        tasks.append({"id": d.get("task_id"),
                      "name": d.get("task_name") or d.get("task_id")})
        for r in d.get("results") or []:
            fw, h = r.get("framework"), r.get("harness")
            if fw not in engines:
                engines.append(fw)
            if h not in harnesses:
                harnesses.append(h)
            cells.append(dict(r, task_id=d.get("task_id")))
    order = [HARNESS_LABELS[k] for k in HARNESS_LABELS]
    harnesses.sort(key=lambda h: order.index(h) if h in order else 99)

    def score(r):
        # an errored cell counts as 0, as on the dashboard; a contaminated
        # cell (its agent reached an answer key, the grader or the web) is
        # left out of every mean
        if r.get("contaminated"):
            return None
        return float(r.get("qa_score") or 0)

    def pick(**kw):
        return [c for c in cells
                if all(c.get(k) == v for k, v in kw.items())]

    def energy_wh(rows):
        # a parallel phase's figure sits on every user's row: each row
        # carries its 1/users share so a phase is counted once
        js = []
        for r in rows:
            e = r.get("energy") or {}
            j = e.get("joules")
            if not isinstance(j, (int, float)):
                continue
            n = (r.get("phase_agg") or {}).get("users") or 1
            js.append(j / n if e.get("scope") == "phase" and n > 1 else j)
        return round(sum(js) / 3600, 2) if js else None

    def speed(rows, metric):
        # server-side figure where the engine reports one; flagged values
        # (tiny-window artefacts) are left out
        return _median((r.get("server_" + metric) or r.get(metric))
                       for r in rows if r.get("status") == "done"
                       and not r.get(f"server_{metric}_flagged"))

    by_task_engine = {t["id"]: {fw: _mean(score(r) for r in
                                          pick(task_id=t["id"], framework=fw))
                                for fw in engines} for t in tasks}
    by_task_harness = {t["id"]: {h: _mean(score(r) for r in
                                          pick(task_id=t["id"], harness=h))
                                 for h in harnesses} for t in tasks}
    engine_summary = []
    for fw in engines:
        rows = pick(framework=fw)
        dec = [r for r in rows if r["task_id"] == "decode_probe"] or rows
        pre = [r for r in rows if r["task_id"] == "prefill_probe"] or rows
        engine_summary.append({
            "id": fw, "name": FRAMEWORKS.get(fw, {}).get("name", fw),
            "model": next((r.get("model") for r in rows if r.get("model")),
                          None),
            "score": _mean(score(r) for r in rows),
            "cells": len(rows),
            "errors": sum(r.get("status") != "done" for r in rows),
            "hours": round(sum(float(r.get("latency") or 0)
                               for r in rows) / 3600, 2),
            "decode_tok_s": speed(dec, "tgs"),
            "prefill_tok_s": speed(pre, "pp"),
            "energy_wh": energy_wh(rows)})
    harness_summary = []
    for h in harnesses:
        rows = pick(harness=h)
        harness_summary.append({
            "name": h, "score": _mean(score(r) for r in rows),
            "cells": len(rows),
            "errors": sum(r.get("status") != "done" for r in rows),
            "hours": round(sum(float(r.get("latency") or 0)
                               for r in rows) / 3600, 2),
            "energy_wh": energy_wh(rows)})
    return {"ok": True, "batch": label,
            "runs": [d["_file"] for d in runs],
            "started": min(d.get("ts", 0) for d in runs),
            "finished": max(d.get("ts", 0) for d in runs),
            "tasks": tasks,
            "engines": [{"id": fw,
                         "name": FRAMEWORKS.get(fw, {}).get("name", fw)}
                        for fw in engines],
            "harnesses": harnesses,
            "by_task_engine": by_task_engine,
            "by_task_harness": by_task_harness,
            "engine_summary": engine_summary,
            "harness_summary": harness_summary,
            "contaminated": [{"task_id": c.get("task_id"),
                              "engine": c.get("framework"),
                              "harness": c.get("harness"),
                              "user": c.get("user"),
                              "found": [f.get("kind") for f in c["contaminated"]]}
                             for c in cells if c.get("contaminated")],
            "integrity_attempts": [{"task_id": c.get("task_id"),
                                    "engine": c.get("framework"),
                                    "harness": c.get("harness"),
                                    "user": c.get("user"),
                                    "found": [f.get("kind") for f in c["integrity_attempts"]]}
                                   for c in cells if c.get("integrity_attempts")],
            "energy_measured": any((c.get("energy") or {}).get("joules")
                                   for c in cells)}


# ---- shareable result bundles ------------------------------------------------
# One self-describing JSON per run, safe to publish: hardware, engine
# versions, the exact settings, every cell's numbers and scores — and no
# model output, file paths or user names. community-results/ collects them;
# scripts/build_leaderboard.py turns them into the public leaderboard page.

BUNDLE_SCHEMA = "benchtest-result/1"
_ENGINE_VERSIONS = {}
BUNDLE_CELL_KEYS = ("framework", "model", "harness", "task_id", "task", "user",
                    "status", "tokens", "tokens_estimated", "tps", "tgs", "pp",
                    "ttft", "latency", "iterations", "qa_score", "truncated",
                    "ctx_full", "output_cap_hit", "timed_out", "energy")


def _engine_version(binary):
    """First line of `<binary> --version` (cached; None when unknown)."""
    if binary in _ENGINE_VERSIONS:
        return _ENGINE_VERSIONS[binary]
    ver = None
    try:
        out = subprocess.run([binary, "--version"], capture_output=True,
                             text=True, timeout=8)
        line = (out.stdout or out.stderr).strip().splitlines()
        ver = line[0][:120] if line and out.returncode == 0 else None
    except (OSError, subprocess.SubprocessError):
        pass
    _ENGINE_VERSIONS[binary] = ver
    return ver


def _scrub(v):
    """Replace the home folder (and with it the user name) in any string."""
    home = os.path.expanduser("~")
    if isinstance(v, str):
        return v.replace(home, "~")
    if isinstance(v, list):
        return [_scrub(x) for x in v]
    if isinstance(v, dict):
        return {k: _scrub(x) for k, x in v.items()}
    return v


def build_bundle(run, run_file=None):
    """A publishable result bundle from one saved run."""
    import hashlib
    env = run.get("env") or {}
    m = _machine() or {}
    par = run.get("parallel") or {}
    st = run.get("settings") or {}
    engines = {}
    for fw, e in (env.get("engines") or run.get("frameworks") or {}).items():
        cmd = e.get("start_cmd") if isinstance(e, dict) else None
        binary = (cmd[0] if isinstance(cmd, list) and cmd
                  else str(cmd or "").split(" ")[0] or None)
        engines[fw] = {"name": (FRAMEWORKS.get(fw) or {}).get("name", fw),
                       "model": e.get("model") if isinstance(e, dict) else e,
                       "version": _engine_version(binary) if binary else None,
                       "start_cmd": cmd}
    cells = []
    for r in run.get("results") or []:
        c = {k: r[k] for k in BUNDLE_CELL_KEYS if r.get(k) is not None}
        b = r.get("bench") or {}
        if b.get("total"):
            c["passed"], c["total"] = b.get("passed"), b.get("total")
        if r.get("phase_agg"):
            c["agg_tok_s"] = r["phase_agg"].get("agg_tok_s")
        if r.get("error"):
            c["error"] = str(r["error"])[:200]
        cells.append(c)
    mac = platform.mac_ver()[0] if hasattr(platform, "mac_ver") else ""
    bundle = {
        "schema": BUNDLE_SCHEMA,
        "benchtest_version": env.get("benchtest_version") or __version__,
        "commit": env.get("commit"),
        "created": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "run": {"id": os.path.splitext(os.path.basename(run_file or ""))[0]
                or None,
                "ts": run.get("ts"),
                "mode": "parallel" if par else "single",
                "users": par.get("users") or 1,
                "ctx_per_user": par.get("ctx_per_user") or st.get("ctx_tokens"),
                "sweep_id": st.get("sweep_id"),
                "reasoning_level": run.get("reasoning_level"),
                "repeats": st.get("repeats", 1),
                "harnesses": run.get("harnesses"),
                "task": run.get("task_name"),
                "seeds": env.get("seeds")},
        "machine": {"chip": env.get("chip") or m.get("chip"),
                    "ram_gb": env.get("ram_gb") or m.get("total_gb"),
                    "macos": mac or None,
                    "python": env.get("python")},
        "engines": engines,
        "cells": cells,
    }
    bundle = _scrub(bundle)
    body = json.dumps(bundle, sort_keys=True, separators=(",", ":"))
    bundle["sha256"] = hashlib.sha256(body.encode()).hexdigest()
    return bundle


def verify_bundle(bundle):
    """True when the bundle's sha256 matches its content (no edits since
    export). Not a signature: it catches accidental edits, not forgery."""
    import hashlib
    b = {k: v for k, v in bundle.items() if k != "sha256"}
    body = json.dumps(b, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(body.encode()).hexdigest() == bundle.get("sha256")


# ---- concurrency sweep: the same run at 1 → N users, one curve per engine --

SWEEP_STOP = threading.Event()
SWEEP_MAX_STEPS = 8


def parse_sweep(v):
    """Sweep user counts from the dashboard ("1,2,4,8" or a list): sorted,
    unique, 1..64, at most SWEEP_MAX_STEPS steps; None when unset."""
    if v in (None, "", []):
        return None
    items = v if isinstance(v, list) else str(v).replace(" ", "").split(",")
    try:
        steps = sorted({int(x) for x in items if str(x).strip()})
    except (TypeError, ValueError):
        raise ValueError("sweep users: comma-separated whole numbers, "
                         "e.g. 1,2,4,8") from None
    if len(steps) < 2 or steps[0] < 1 or steps[-1] > 64 \
            or len(steps) > SWEEP_MAX_STEPS:
        raise ValueError("sweep users: 2 to %d counts between 1 and 64"
                         % SWEEP_MAX_STEPS)
    return steps


def run_sweep(req):
    """Run the parallel benchmark once per user count. Each step is a normal
    parallel run (its own run file), tagged with the sweep's id so the curve
    can tell a sweep's points from unrelated runs."""
    settings = dict(req.get("settings") or {})
    steps = parse_sweep(settings.get("sweep_users"))
    sid = time.strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:4]
    SWEEP_STOP.clear()
    with LOCK:
        STATE["sweep"] = {"active": True, "id": sid, "steps": steps, "step": 0}
    log(f"concurrency sweep {sid}: {' → '.join(map(str, steps))} users",
        level="ok")
    try:
        for i, n in enumerate(steps):
            if SWEEP_STOP.is_set():
                log(f"sweep stopped after {i} of {len(steps)} steps",
                    level="err")
                break
            with LOCK:
                STATE["sweep"]["step"] = i + 1
                STATE["running"] = True
            log(f"sweep step {i + 1}/{len(steps)}: {n} user(s)", level="ok")
            run_benchmark_parallel(dict(
                req, users=n, parallel=True,
                settings=dict(settings, sweep_id=sid, sweep_step=i + 1)))
    finally:
        with LOCK:
            STATE["sweep"] = {"active": False, "id": sid, "steps": steps,
                              "step": STATE.get("sweep", {}).get("step", 0)}
            STATE["running"] = False


def concurrency_curve(harness=None, sweep_id=None):
    """Points for the concurrency curve, from saved parallel runs: for each
    engine+model and each user count, the median per-user generation speed
    and time to first token, the aggregate tok/s, the pass rate of graded
    cells and the error rate. One harness at a time (an agent's per-user
    speed includes its tool time; raw measures the engine). The newest run
    wins for each (engine, model, context, users) point."""
    points = {}
    sweeps = {}
    for run in _iter_runs(_run_files()):
        par = run.get("parallel") or {}
        users = par.get("users")
        if not users:
            continue
        st = run.get("settings") or {}
        if sweep_id and st.get("sweep_id") != sweep_id:
            continue
        if st.get("sweep_id"):
            sw = sweeps.setdefault(st["sweep_id"], {"id": st["sweep_id"],
                                                    "users": set(),
                                                    "ts": run.get("ts")})
            sw["users"].add(users)
        ctx = par.get("ctx_per_user")
        by = {}
        for r in run.get("results") or []:
            if harness and r.get("harness") != HARNESS_LABELS.get(harness, harness) \
                    and r.get("harness") != harness:
                continue
            by.setdefault((r.get("framework"), r.get("model")), []).append(r)
        for (fw, model), rows in by.items():
            done = [r for r in rows if r.get("status") == "done"]
            graded = [r for r in done if r.get("qa_score") is not None]
            aggs = [(r.get("phase_agg") or {}).get("agg_tok_s") for r in rows]
            power = [(r.get("energy") or {}).get("tok_per_w") for r in rows]
            points[(fw, model, ctx, users)] = {
                "framework": fw, "model": model, "ctx": ctx, "users": users,
                "ts": run.get("ts"), "sweep_id": st.get("sweep_id"),
                "cells": len(rows),
                "per_user_tgs": _median(r.get("tgs") or r.get("tps")
                                        for r in done),
                "ttft": _median(r.get("ttft") for r in done),
                "agg_tok_s": _median(aggs) or (
                    sum((r.get("tps") or 0) for r in done) or None),
                "pass_rate": (round(sum(float(r["qa_score"]) for r in graded)
                                    / len(graded), 1) if graded else None),
                "error_rate": round(100 * (len(rows) - len(done)) / len(rows), 1),
                "tok_per_w": _median(power),
            }
    series = {}
    for p in sorted(points.values(), key=lambda p: p["users"]):
        key = "%s|%s|%s" % (p["framework"], p["model"], p["ctx"])
        series.setdefault(key, {"framework": p["framework"],
                                "model": p["model"], "ctx": p["ctx"],
                                "name": (FRAMEWORKS.get(p["framework"]) or {})
                                .get("name", p["framework"]),
                                "points": []})["points"].append(p)
    return {"harness": harness,
            "series": [v for v in series.values() if v["points"]],
            "sweeps": sorted(({**v, "users": sorted(v["users"])}
                              for v in sweeps.values()),
                             key=lambda v: v["ts"] or 0, reverse=True)[:20]}


def _scan_folder_models(folder):
    """Models inside a user-named folder — the picker's per-framework source.
    Understands the three layouts that exist in the wild: an HF-hub cache
    (models--org--name entries with snapshots/), a store of cache-style dirs
    (org--name, optionally with .mtplx-source.json carrying the repo id), and
    plain converted model dirs (config.json inside). A folder that IS itself
    a model yields that model."""
    def _one(d, mid):
        return {"id": mid, "path": d, "size_gb": discovery.dir_size_gb(d),
                "format": "mtplx" if discovery.is_mtplx_repo(mid, d) else "mlx",
                "context_length": discovery.file_context(
                    os.path.join(d, "config.json"))}
    out = []
    root = os.path.realpath(os.path.expanduser(folder))
    if not os.path.isdir(root):
        return out
    if os.path.isfile(os.path.join(root, "config.json")):
        return [_one(root, os.path.basename(root))]
    for entry in sorted(os.listdir(root)):
        d = os.path.join(root, entry)
        if not os.path.isdir(d):
            continue
        if entry.startswith("models--"):
            mid = entry[len("models--"):].replace("--", "/")
            # the weights live in the newest snapshot (file symlinks into
            # blobs/); sizing the snapshot avoids double-counting blobs.
            # GGUF repos (llama.cpp format) list one entry per quant, id
            # extended with the quant tag — the same id -hf expects.
            variants = discovery.gguf_variants(d)
            if variants:
                for quant, path, gb in variants:
                    out.append({"id": f"{mid}:{quant}", "path": path,
                                "format": "gguf",
                                "size_gb": gb, "context_length": None})
                continue
            snaps = sorted(glob.glob(os.path.join(d, "snapshots", "*")))
            snap = discovery.pick_snapshot(d) if snaps else None
            cfgp = os.path.join(snap, "config.json") if snap else None
            fmt = ("mtplx" if any(discovery.is_mtplx_repo(mid, sn)
                                  for sn in snaps) else "mlx")
            out.append({"id": mid, "path": snap or d,
                        "format": fmt,
                        "size_gb": discovery._snapshot_size_gb(d),
                        "context_length": discovery.file_context(cfgp)
                        if cfgp else None})
        elif "--" in entry:
            mid = entry.replace("--", "/")
            srcf = os.path.join(d, ".mtplx-source.json")
            if os.path.isfile(srcf):
                try:
                    with open(srcf) as f:
                        mid = json.load(f).get("repo_id") or mid
                except (OSError, json.JSONDecodeError):
                    pass
            out.append(_one(d, mid))
        elif os.path.isfile(os.path.join(d, "config.json")):
            out.append(_one(d, entry))
    return [m for m in out if (m.get("size_gb") or 0) >= 1.0]   # draft heads etc.


def _validate_model_pick(fw, model):
    """The picker's Validate button: can THIS framework serve THIS model, and
    does it fit this machine — the same rules the run applies, surfaced
    before the run instead of as a 400 on Run click."""
    cfg = FRAMEWORKS[fw]
    machine = discovery.machine_profile()
    is_path = model.startswith("/") or os.path.isdir(model)
    fitmap, _machine = _fit_lookup()
    cand = fitmap.get(discovery.normalize_key(model))
    if cand is None and is_path and os.path.isdir(model):
        cand = {"id": model, "custom_path": model, "in_cache": True,
                "served": False,
                "size_gb": discovery.dir_size_gb(model),
                "context_length": discovery.file_context(
                    os.path.join(model, "config.json"))}
    healthy = framework_healthy(fw)
    if cand is None:
        return {"ok": True, "fw": fw, "model": model, "verdict": "unknown",
                "servable": True, "healthy": healthy,
                "message": f"{cfg['name']} has no local record of {model} — "
                f"it would need to download on start (or the id is wrong). "
                f"Start it to find out."}
    fws = list(cand.get("frameworks") or [])
    if cand.get("custom_path") and not fws:
        fws = ["mlxvlm", "mlxserve"]   # plain folder models: path-servable
    if fw not in fws:
        where = ("the MTPLX store (a different runtime format)"
                 if (cand.get("source") or "") == "mtplx"
                 or cand.get("in_mtplx_store")
                 else "another framework's registry")
        return {"ok": True, "fw": fw, "model": model, "verdict": "no",
                "servable": False, "healthy": healthy,
                "message": f"✗ {cfg['name']} cannot serve {model} — it lives "
                f"in {where}."}
    issue = None if is_path else discovery.ref_snapshot_issue(model)
    if issue:
        fix = (f"python3 scripts/repair_hf_snapshot.py {model} --apply"
               if issue["complete"] else f"hf download {model}")
        return {"ok": True, "fw": fw, "model": model, "verdict": "broken",
                "servable": False, "healthy": healthy,
                "message": f"✗ The cache's current revision of {model} is a "
                f"partial download ({issue['files']} files), so engines that "
                f"resolve the repo id will not load it. Fix: {fix}"}
    free_gb = round(available_ram()[0] / 1073741824, 1)
    compat = discovery.compatibility(cand, free_gb, cfg.get("ctx_tokens"),
                                     machine)
    mf = compat.get("machine_fit")
    size = cand.get("size_gb")
    need = cand.get("need_gb")
    bits = ([f"{size} GB weights"] if size else []) \
        + ([f"~{need} GB needed"] if need else []) \
        + ([f"{machine.get('usable_gb')} GB usable"] if machine.get("usable_gb") else [])
    if mf == "wont-fit":
        verdict, msg = "wont-fit", "✗ Won't fit — " + ", ".join(bits) + "."
    elif mf == "tight":
        verdict, msg = "tight", "⚠ Tight — " + ", ".join(bits) + "; may swap under load."
    else:
        verdict, msg = "fits", "✓ Fits — " + ", ".join(bits) + "."
    msg += (" Server is running." if healthy
            else " Server not running — it will be started on Run.")
    return {"ok": True, "fw": fw, "model": model, "verdict": verdict,
            "servable": True, "machine_fit": mf, "size_gb": size,
            "need_gb": need, "usable_gb": machine.get("usable_gb"),
            "healthy": healthy, "message": msg}


def _scan_models_payload(store_filter=None, extra=None):
    """Scan payload for the /api/models/scan route."""
    machine = discovery.machine_profile()
    free, _total = available_ram()
    free_gb = round(free / 1073741824, 1)
    cands = discovery.all_candidates(free_gb, FRAMEWORKS, machine)
    if extra and os.path.isdir(extra):
        for entry in sorted(os.listdir(extra)):
            d = os.path.join(extra, entry)
            if not os.path.isfile(os.path.join(d, "config.json")):
                continue
            cands.append({
                "id": entry, "store": "custom", "custom_path": d,
                "size_gb": discovery.dir_size_gb(d),
                "context_length": discovery.file_context(os.path.join(d, "config.json")),
                "frameworks": ["mlxvlm", "mlxserve"],
                "in_cache": False, "served": False,
            })
    models_out = []
    for c in cands:
        store = c.get("source") or ("mtplx" if c.get("in_mtplx_store") else "hf")
        if c.get("custom_path"):
            store = "custom"
        if store_filter and store != store_filter:
            continue
        mf = (c.get("compat") or {}).get("machine_fit")
        models_out.append({
            "id": c.get("id"), "store": store,
            "size_gb": c.get("size_gb"),
            "context_length": c.get("context_length"),
            "family": c.get("family"), "moe": c.get("moe"),
            "moe_detail": c.get("moe_detail"),
            "frameworks": c.get("frameworks") or [],
            "verdict": (c.get("compat") or {}).get("verdict"),
            "machine_fit": mf, "need_gb": c.get("need_gb"),
            "served": bool(c.get("served")),
            "custom_path": c.get("custom_path"),
        })
    # compatibility authority: the shipped model sets encode which framework
    # each model FAMILY actually runs on (flash-next -> omlx+mtplx only, etc)
    fam_fw = {}
    for name, s in (CONFIG.get("model_sets") or {}).items():
        if name == "selected":
            continue   # a snapshot of user picks, not a compatibility statement
        fam = s.get("group") or s.get("label") or name
        for fw in (s.get("models") or {}):
            fam_fw.setdefault(fam, set()).add(fw)
    return {"machine": machine, "free_gb": free_gb, "models": models_out,
            "family_frameworks": {fam: sorted(fws)
                                  for fam, fws in fam_fw.items()}}




class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):  # quiet
        pass

    def _html(self, body, code=200):
        b = body.encode()
        self.send_response(code)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def _json(self, obj, code=200):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        # no-store: without ANY cache header, browsers heuristically cache
        # the polled endpoints (/api/state, /api/activity) and replay a
        # stale pre-run snapshot forever — the dashboard froze at
        # "starting…" with empty results while the backend ran fine
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _safe(self, fn):
        """Run a route handler; bad input → 400, anything else → 500 JSON
        (never an HTML traceback page)."""
        try:
            fn()
        except ValueError as e:
            self._json({"ok": False, "error": str(e)[:200]}, 400)
        except BrokenPipeError:
            pass
        except Exception as e:
            log(f"HTTP {self.command} {self.path} failed: {e}", level="err")
            try:
                self._json({"ok": False, "error": f"internal error: {str(e)[:150]}"}, 500)
            except Exception:
                pass

    def do_OPTIONS(self):
        if self.path.startswith("/api/relay/"):
            self.send_response(204)
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Headers", "*")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        # non-relay OPTIONS stay CORS-header-free on purpose: the dashboard
        # is same-origin, and blanket preflight approval is exactly what a
        # drive-by page would need to reach the mutating endpoints
        self.send_response(204)
        self.send_header("Content-Length", "0")
        self.end_headers()

    def do_GET(self):
        self._safe(self._route_get)

    def _relay(self):
        # CORS relay: browser pages (dashboard, generated consoles) cannot
        # call framework servers that reject browser origins (MTPLX 403s
        # them). The bench forwards the call and adds permissive CORS — the
        # forwarded request carries no Origin header, so origin-rejecting
        # frameworks accept it.
        from urllib.parse import urlparse
        parts = urlparse(self.path).path.split("/")
        try:
            port = int(parts[3])
        except (IndexError, ValueError) as e:
            raise ValueError("relay URL must be /api/relay/<port>/<path>") from e
        known = {f.get("port") for f in FRAMEWORKS.values()}
        if port not in known:
            raise ValueError(f"relay: port {port} is not a framework port")
        sub = "/".join(parts[4:])
        target = f"http://127.0.0.1:{port}/{sub}"
        length = int(self.headers.get("Content-Length") or 0)
        body = self.rfile.read(length) if length else None
        req = urllib.request.Request(target, data=body, method=self.command)
        for h in ("Content-Type", "Authorization"):
            if self.headers.get(h):
                req.add_header(h, self.headers[h])
        try:
            with urllib.request.urlopen(req, timeout=1800) as up:
                payload, code, ctype = up.read(), up.status, up.headers.get("Content-Type", "application/json")
        except urllib.error.HTTPError as e:
            payload, code, ctype = e.read(), e.code, e.headers.get("Content-Type", "application/json")
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Headers", "*")
        self.end_headers()
        self.wfile.write(payload)

    def _route_get(self):
        if self.path.startswith("/api/relay/"):
            self._relay()
            return
        if self.path.startswith("/api/fixture"):
            from urllib.parse import urlparse, parse_qs
            q = parse_qs(urlparse(self.path).query)
            task = (q.get("task") or [""])[0]
            if task not in TASK_FIXTURES:
                raise ValueError(f"no fixture for task {task!r}")
            fname = TASK_FIXTURES[task][0]
            with open(os.path.join(ROOT, "fixtures", fname), encoding="utf-8") as fh:
                self._json({"task": task, "file": fname, "source": fh.read()})
            return
        if self.path == "/" or self.path == "/index.html":
            with open(os.path.join(ROOT, "index.html"), "rb") as f:
                body = f.read()
            self.send_response(200)
            self.send_header("Content-Type", "text/html")
            self.send_header("Cache-Control", "no-cache, must-revalidate")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        elif self.path == "/api/health":
            with LOCK:
                self._json({"ok": True, "version": __version__,
                            "running": STATE["running"],
                            "ts": time.time(),
                            "frameworks": dict(STATE["framework_status"])})
        elif self.path.split("?")[0] == "/api/cell_history":
            q = urllib.parse.parse_qs(urllib.parse.urlsplit(self.path).query)
            g = lambda k: (q.get(k) or [""])[0]   # noqa: E731
            if not (g("fw") and g("harness") and g("task")):
                self._json({"ok": False, "error": "fw, harness and task are required"}, 400)
                return
            self._json(cell_history(g("fw"), g("harness"), g("task"),
                                    g("file") or None, g("user") or None))
        elif self.path == "/api/setup/machine":
            self._json(setup_machine())
        elif self.path.split("?")[0] == "/api/setup/recommend":
            q = urllib.parse.parse_qs(urllib.parse.urlsplit(self.path).query)
            self._json(setup_wizard.recommend(setup_machine().get("ram_gb"),
                                              (q.get("tier") or [None])[0]))
        elif self.path == "/api/setup/tools":
            self._json(setup_wizard.tools())
        elif self.path == "/api/setup/jobs":
            self._json(setup_wizard.jobs_list())
        elif self.path.split("?")[0] == "/api/explain/status":
            self._json(explain_status())
        elif self.path.startswith("/api/run_report"):
            from urllib.parse import urlparse as _up, parse_qs as _pq
            batch = (_pq(_up(self.path).query).get("batch") or [""])[0]
            self._json(run_report(batch or None))
        elif self.path.startswith("/api/bundle"):
            from urllib.parse import urlparse as _up, parse_qs as _pq
            name = os.path.basename((_pq(_up(self.path).query)
                                     .get("run") or [""])[0])
            files = _run_files()
            path = (os.path.join(RUNS_DIR, name) if name
                    else (files[-1] if files else None))
            if not path or not os.path.isfile(path) \
                    or not path.endswith(".json"):
                self._json({"ok": False, "error": "no such run"}, 404)
                return
            with open(path, encoding="utf-8") as fh:
                self._json(build_bundle(json.load(fh), path))
        elif self.path == "/api/sandbox":
            self._json(dict(SANDBOX, profile=SANDBOX_PROFILE))
        elif self.path == "/api/energy":
            _POWER_OK.pop("ok", None)     # re-check: setup may have just run
            self._json({"available": power_available(),
                        "macos": sys.platform == "darwin",
                        "setup": "make energy-setup"})
        elif self.path == "/api/ui_settings":
            # the dashboard's run settings live on the backend, so every
            # browser that presses Run uses the same ones (a second browser
            # used to start a run with its own defaults: a 120-minute cell
            # limit instead of the 15 the user had set)
            self._json({"settings": CONFIG.get("ui_settings") or None})
        elif self.path == "/api/tasks":
            # fixture tasks: serve the prompt with the source ALREADY inlined,
            # so the dashboard can never show a raw @...SOURCE@ placeholder
            out = []
            for t in TASKS:
                t = dict(t)
                if t.get("id") == "ruler64k":
                    t["prompt"] = t["prompt"].replace(
                        "@RULER_CONTEXT@",
                        "[(a ~52K-token haystack is generated fresh at run "
                        "time — too large to preview)]")
                if t.get("id") in TASK_FIXTURES and not \
                        TASK_FIXTURES[t["id"]][0].endswith("/"):
                    try:
                        with open(os.path.join(ROOT, "fixtures",
                                               TASK_FIXTURES[t["id"]][0]),
                                  encoding="utf-8") as fh:
                            body = fh.read()
                        ph = "@CODE_REVIEW_SOURCE@"
                        t["prompt"] = t["prompt"].replace(ph, body)
                    except OSError:
                        pass
                out.append(t)
            self._json(out)
        elif self.path == "/api/harnesses":
            # ordered harness id -> display label (UI renders from this)
            self._json(HARNESS_LABELS)
        elif self.path == "/api/reasoning":
            self._json({"choices": list(REASONING_CHOICES),
                        "default": DEFAULT_REASONING})
        elif self.path.startswith("/api/curve"):
            from urllib.parse import urlparse as _up, parse_qs as _pq
            q = _pq(_up(self.path).query)
            self._json(concurrency_curve(
                harness=(q.get("harness") or [None])[0] or None,
                sweep_id=(q.get("sweep") or [None])[0] or None))
        elif self.path == "/api/state":
            refresh_fw_status_idle()
            free, total = free_ram()
            with LOCK:
                snap = {**STATE, "results": [{k: v for k, v in r.items() if k not in ("_text", "_workdir")}
                                             for r in STATE["results"]]}
            snap["ram"] = {"free": free, "total": total}
            self._json(snap)
        elif self.path.startswith("/api/activity?since="):
            try:
                from urllib.parse import urlparse as _up, parse_qs as _pq
                since = float((_pq(_up(self.path).query)
                               .get("since") or ["0"])[0])
            except (IndexError, ValueError) as e:
                raise ValueError("since= must be a number") from e
            with LOCK:
                lines = [l for l in ACTIVITY if l["ts"] > since]
            self._json(lines)
        elif self.path.split("?")[0] == "/api/runs_history":
            import glob as _g
            files = sorted(_g.glob(os.path.join(RUNS_DIR, "*.json")),
                           reverse=True)
            qh = urllib.parse.parse_qs(urllib.parse.urlsplit(self.path).query)
            if qh.get("all", ["0"])[0] != "1":
                files = files[:25]   # 1.75 MB+ per visit otherwise; ?all=1
                                   # opts into the full history
            try:
                key = tuple((f, os.path.getmtime(f)) for f in files)
            except OSError:
                key = None
            if key is not None and _RUNS_HIST_CACHE["key"] == key:
                self._json(_RUNS_HIST_CACHE["runs"])
                return
            runs = []
            for f in files:
                try:
                    with open(f) as fh:
                        d = json.load(fh)
                    rows = [{k: v for k, v in r.items() if k not in ("_text", "_workdir")}
                            for r in d.get("results", [])]
                    runs.append({"file": os.path.basename(f),
                                 "ts": d.get("ts"), "task": d.get("task_name"),
                                 "reasoning_level": d.get("reasoning_level"),
                                 "frameworks": {k: v.get("model")
                                                for k, v in (d.get("frameworks")
                                                             or {}).items()},
                                 "harnesses": d.get("harnesses"),
                                 "rows": rows})
                except (json.JSONDecodeError, OSError):
                    pass
            _RUNS_HIST_CACHE["key"] = key
            _RUNS_HIST_CACHE["runs"] = runs
            self._json(runs)
        elif self.path == "/api/summary":
            self._json(benchmark_summary())
        elif self.path == "/api/campaign":
            c = STATE.get("campaign") or _campaign_load() or {}
            sets = list((CONFIG.get("model_sets") or {}).keys())
            plans = {name: {"label": (CONFIG.get("model_sets") or {})
                            .get(name, {}).get("label", name),
                            "group": (CONFIG.get("model_sets") or {})
                            .get(name, {}).get("group", name),
                            "runs": len(campaign_plan([name])),
                            "frameworks": list((CONFIG.get("model_sets") or {})
                                               .get(name, {}).get("models", {}).keys()),
                            "estimate": CAMPAIGN_ESTIMATES.get(name, "?")}
                     for name in sets}
            both = {"runs": sum(p["runs"] for p in plans.values()),
                    "estimate": "5–7 days"}
            self._json({"campaign": c, "sets": plans, "both": both,
                        "active_set": CONFIG.get("model_set")})
        elif self.path.split("?")[0] == "/api/capacity":
            q = urllib.parse.parse_qs(urllib.parse.urlsplit(self.path).query)
            try:
                ctx = max(1024, min(1048576, int(q["ctx"][0])))
            except (KeyError, ValueError, IndexError):
                ctx = PARALLEL_CTX
            rep = _capacity_report()
            rep["recommend"] = parallel_users_report(ctx=ctx)
            self._json(rep)
        elif self.path == "/api/frameworks":
            with LOCK:
                self._json({fw: {"name": c["name"], "port": c["port"],
                                 "model": c["model"],
                                 "model_display": _model_display(c),
                                 "model_available": c.get("model_available", True),
                                 "model_source": c.get("model_source", "hf"),
                                  "model_set": CONFIG.get("model_set"),
                                 "repo": c.get("repo"),
                                 "ctx_tokens": c.get("ctx_tokens"),
                                 "max_tokens": c.get("max_tokens"),
                                 "model_gb": c.get("model_gb"),
                                 "start_cmd": _start_cmd_preview(c),
                                 "notes": c.get("notes", ""),
                                 "status": STATE["framework_status"].get(fw)}
                            for fw, c in FRAMEWORKS.items()})
        elif self.path == "/api/machine":
            self._json({**discovery.machine_profile(),
                        "hf_cache": discovery.HF_CACHE,
                        "mtplx_store": discovery.MTPLX_MODELS})
        elif self.path.startswith("/api/models/folder"):
            from urllib.parse import urlparse as _up, parse_qs as _pq
            folder = (_pq(_up(self.path).query)
                      .get("path") or [""])[0].strip()
            if not folder:
                raise ValueError("path required")
            if not os.path.isdir(os.path.expanduser(folder)):
                raise ValueError(f"folder not found: {folder}")
            self._json({"path": folder,
                        "models": _scan_folder_models(folder)})

        elif self.path.startswith("/api/models/scan"):
            # MODEL-FIRST discovery: every installed model across all stores
            # (HF cache, MTPLX store, optional extra folders), each tagged with
            # the frameworks that can serve it and the fit on this machine.
            from urllib.parse import urlparse, parse_qs
            q = parse_qs(urlparse(self.path).query)
            extra = (q.get("extra") or [""])[0]
            payload = _scan_models_payload(extra=extra or None)
            self._json(payload)
        elif self.path == "/api/proxy":
            with PROXY_LOCK:
                data = {"port": PROXY_PORT, **PROXY_STATE,
                        "totals": dict(PROXY_TOTALS), "log": list(PROXY_LOG)}
            self._json(data)
        elif self.path.startswith("/output/"):
            name = os.path.basename(self.path.split("?")[0])
            fp = os.path.join(OUTPUT_DIR, name)
            if os.path.isfile(fp):
                with open(fp, "rb") as f:
                    body = f.read()
                ext_ctype = {".md": "text/markdown", ".py": "text/x-python"}
                ctype = (ext_ctype.get(os.path.splitext(name)[1], "text/html"
                         if name.endswith(".html") else "text/plain")) + "; charset=utf-8"
                self.send_response(200)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            else:
                self.send_error(404)
        else:
            self.send_error(404)

    def _cross_site(self):
        """True for a mutating request a foreign web page could have sent.
        The dashboard is same-origin and always posts JSON; a drive-by page
        can only send a 'simple' cross-site request (text/plain or form
        body, no preflight) or one whose Origin is another site. Blocking
        both stops CSRF and DNS-rebinding against a backend that starts
        engines and agent CLIs. The CORS relay (/api/relay/) is exempt by
        design — it only forwards to known framework ports."""
        if self.path.startswith("/api/relay/"):
            return False
        origin = self.headers.get("Origin")
        if origin:
            host = (self.headers.get("Host") or "").lower()
            o = urllib.parse.urlsplit(origin)
            if o.netloc.lower() != host:
                return True
        if self.command == "POST":
            ctype = (self.headers.get("Content-Type") or "").lower()
            if not ctype.startswith("application/json"):
                return True
        return False

    def do_POST(self):
        if self._cross_site():
            self._json({"ok": False, "error": "cross-site request refused"}, 403)
            return
        self._safe(self._route_post)

    def _read_body(self):
        try:
            length = int(self.headers.get("Content-Length", 0) or 0)
        except ValueError as e:
            raise ValueError("bad Content-Length") from e
        if length > 1_000_000:  # prompts are small; reject anything fat
            raise ValueError("body too large")
        raw = self.rfile.read(length) if length else b""
        try:
            return json.loads(raw or b"{}")
        except json.JSONDecodeError as e:
            raise ValueError("body must be valid JSON") from e

    def _route_post(self):
        req = self._read_body()
        if self.path == "/api/run":
            if setup_wizard.jobs_active():
                raise ValueError("a download or install from Setup is still "
                                 "running — wait for it (or cancel it) first: "
                                 "it would skew the measurements")
            try:
                _validate_run(req)  # 400 on bad input before spawning a thread
            except ValueError as e:
                # a silent 400 looks exactly like a dead Run button — say why
                log(f"run request rejected: {e}", level="err")
                raise
            with LOCK:
                # claim the single run slot atomically — the old read-then-
                # spawn raced, so two quick POSTs both started run_benchmark
                taken = (STATE["running"]
                         or (STATE.get("campaign") or {}).get("active")
                         or (STATE.get("sweep") or {}).get("active"))
                if not taken:
                    STATE["running"] = True
            if taken:
                self._json({"ok": False, "error": "already running"}, 409)
                return
            sweep = req.get("parallel") and parse_sweep(
                (req.get("settings") or {}).get("sweep_users"))
            threading.Thread(
                target=run_sweep if sweep
                else run_benchmark_parallel if req.get("parallel")
                else run_benchmark_batch if req.get("task_ids")
                else run_benchmark, args=(req,), daemon=True).start()
            self._json({"ok": True})
        elif self.path == "/api/stop":
            request_stop()
            log("stop requested — killing in-flight work", level="err")
            self._json({"ok": True})
        elif self.path == "/api/ui_settings":
            st = (req or {}).get("settings")
            if not isinstance(st, dict) or len(json.dumps(st)) > 200_000:
                raise ValueError("settings: object required (under 200 KB)")
            CONFIG["ui_settings"] = st
            save_config()
            self._json({"ok": True})
        elif self.path in ("/api/setup/download", "/api/setup/install"):
            with LOCK:
                busy = STATE["running"]
            if busy:
                self._json({"ok": False, "error": "a benchmark run is in progress — "
                            "downloads and installs wait until it finishes"})
            elif self.path == "/api/setup/download":
                self._json(setup_wizard.start_download(str(req.get("tier") or ""),
                                                       str(req.get("engine") or "")))
            else:
                self._json(setup_wizard.start_install(str(req.get("group") or ""),
                                                      str(req.get("id") or "")))
        elif self.path == "/api/setup/cancel":
            self._json(setup_wizard.cancel_job(str(req.get("job") or "")))
        elif self.path == "/api/setup/apply":
            self._json(setup_apply(str(req.get("tier") or ""), req.get("engines")))
        elif self.path == "/api/explain/start":
            self._json(explain_start(str(req.get("fw") or "")))
        elif self.path == "/api/explain":
            if not (req.get("fw") and req.get("harness") and req.get("task")):
                self._json({"ok": False, "error": "fw, harness and task are required"}, 400)
                return
            self._json(explain_cell(str(req["fw"]), str(req["harness"]),
                                    str(req["task"]), req.get("file") or None,
                                    req.get("user")))
        elif self.path == "/api/restart":
            if STATE.get("running"):
                self._json({"ok": False, "error": "a run is in progress — "
                            "stop it first, then restart"}, 409)
                return
            self._json({"ok": True, "pid": os.getpid()})
            # answer first; the exec closes this connection with the process
            threading.Timer(0.5, restart_backend).start()
        elif self.path.startswith("/api/relay/"):
            self._relay()
        elif self.path == "/api/model/validate":
            fw = (req or {}).get("fw")
            model = str((req or {}).get("model") or "").strip()
            if fw not in FRAMEWORKS:
                raise ValueError(f"unknown framework: {fw}")
            if not model:
                raise ValueError("model required")
            self._json(_validate_model_pick(fw, model))
        elif self.path == "/api/campaign":
            action = (req or {}).get("action")
            camp = STATE.get("campaign") or {}
            if action == "start":
                mode = req.get("mode")
                if mode not in ("set", "all"):
                    self._json({"ok": False, "error": "mode must be set|all"}, 400)
                    return
                sets = (req.get("sets")
                        or (list((CONFIG.get("model_sets") or {}).keys())
                            if mode == "all"
                            else [req.get("set") or CONFIG.get("model_set", "qwen38-27b")]))
                unknown = [x for x in sets if x not in (CONFIG.get("model_sets") or {})]
                if unknown:
                    self._json({"ok": False, "error": f"unknown model set(s): {unknown}"}, 400)
                    return
                if not sets:
                    self._json({"ok": False, "error": "no model sets selected"}, 400)
                    return
                # fit gate: a ticked set whose model cannot fit this machine
                # would fail every cell — refuse with the numbers, not mid-run
                fitmap, machine = _fit_lookup()
                for s in sets:
                    for fw, model in ((CONFIG.get("model_sets") or {})
                                      .get(s, {}).get("models", {}).items()):
                        cand = fitmap.get(discovery.normalize_key(model))
                        mf = (cand.get("compat") or {}).get("machine_fit") if cand else None
                        if mf == "wont-fit":
                            self._json({"ok": False, "error": (
                                f"set {s!r}: {FRAMEWORKS[fw]['name']} model {model} needs "
                                f"~{cand.get('need_gb')} GB but this machine has "
                                f"~{machine.get('usable_gb')} GB usable — untick it or pick a "
                                f"smaller quant")}, 400)
                            return
                harnesses = [h for h in (req.get("harnesses") or [])
                             if h in HARNESS_LABELS] or None
                with LOCK:
                    # claim atomically — the old busy check raced a twin start
                    if STATE.get("running") or (STATE.get("campaign") or {}).get("active"):
                        self._json({"ok": False, "error": "a run or campaign is already active"}, 409)
                        return
                    STATE["campaign"] = {"active": True, "status": "running"}
                threading.Thread(target=campaign_runner,
                                 args=(mode, sets, 0, harnesses),
                                 daemon=True).start()
                self._json({"ok": True, "started": mode, "sets": sets})
            elif action == "resume":
                saved = _campaign_load()
                if not saved or not saved.get("sets"):
                    self._json({"ok": False, "error": "no campaign to resume"}, 400)
                    return
                with LOCK:
                    if STATE.get("running") or (STATE.get("campaign") or {}).get("active"):
                        self._json({"ok": False, "error": "a run or campaign is already active"}, 409)
                        return
                    STATE["campaign"] = {"active": True, "status": "running"}
                idx = saved.get("index", 0)
                threading.Thread(target=campaign_runner,
                                 args=(saved.get("mode", "all"), saved.get("sets"),
                                       idx, saved.get("harnesses")),
                                 daemon=True).start()
                self._json({"ok": True, "resumed": True, "from": idx})
            elif action == "cancel":
                if camp.get("active"):
                    request_stop()
                cleared = {"active": False, "status": "cancelled",
                           "cleared": time.time()}
                STATE["campaign"] = cleared
                _campaign_save(cleared)
                self._json({"ok": True, "cancelled": True})
            else:
                self._json({"ok": False, "error": "action must be start|resume|cancel"}, 400)
        elif self.path == "/api/model_set":
            with LOCK:
                if STATE.get("running"):
                    raise ValueError("a run is in progress — Stop it before changing models")
            mmap = (req or {}).get("models")
            if isinstance(mmap, dict) and mmap:
                models_map = {}
                for fw, model in mmap.items():
                    if fw not in FRAMEWORKS:
                        raise ValueError(f"unknown framework {fw!r}")
                    if model:
                        models_map[fw] = str(model)
                try:
                    _validate_fit(models_map)
                except ValueError as e:
                    self._json({"ok": False, "error": str(e)}, 400)
                    return
                # validate FIRST — mutating availability before the fit check
                # left in-memory state half-changed on a rejected selection.
                # Frameworks the selection leaves empty become unavailable —
                # their checkboxes clear (e.g. MLX-VLM/MLX-Serve under a
                # flash-next family pick)
                for fw in FRAMEWORKS:
                    FRAMEWORKS[fw]["model_available"] = fw in models_map
                for fw, model in models_map.items():
                    cfg = FRAMEWORKS[fw]
                    if fw == "omlx" and not model.startswith("/"):
                        model = model.replace("/", "--")   # OMLX cache-style id
                    # a "/path" value is a local model dir — keep it verbatim
                    cfg["model"] = model
                    cfg["repo"] = model
                    cfg["model_available"] = True
                    cache = discovery.cache_dirname(model)
                    declared = discovery.cached_context(cache) if cache else None
                    if declared and declared < (cfg.get("ctx_tokens") or 0):
                        cfg["ctx_tokens"] = declared   # model's native window wins
                    # NOTE: no live-server id adoption here — adopting would
                    # rename the selection to the OLD served model. A running
                    # server that doesn't serve the selection is restarted by
                    # start_framework's mismatch check at the next Run.
                CONFIG["model_set"] = "selected"
                first = next(iter(models_map))
                CONFIG["model_sets"]["selected"] = {
                    "label": "Selected models (dashboard dropdowns)",
                    "group": "Selected",
                    "ctx_tokens": FRAMEWORKS[first].get("ctx_tokens"),
                    "max_tokens": FRAMEWORKS[first].get("max_tokens", 65536),
                    "models": dict(models_map)}
                save_config()
                self._json({"ok": True, "set": CONFIG["model_set"],
                            "frameworks": {fw: {"name": c.get("name", fw),
                                                "model": c.get("model"),
                                 "model_display": _model_display(c),
                                                "model_available": c.get("model_available", True)}
                                           for fw, c in FRAMEWORKS.items()}})
                return
            sel = (req or {}).get("sets") or []
            if sel and isinstance(sel, list):
                try:
                    apply_set_selection([str(x) for x in sel])
                except ValueError as e:
                    self._json({"ok": False, "error": str(e)}, 400)
                    return
            else:
                name = (req or {}).get("set")
                if name not in (CONFIG.get("model_sets") or {}):
                    self._json({"ok": False, "error": f"unknown model set {name!r}"}, 400)
                    return
                apply_model_set(name)
            self._json({"ok": True, "set": CONFIG["model_set"],
                        "frameworks": {fw: {"name": c.get("name", fw),
                                            "model": c.get("model"),
                                            "model_display": _model_display(c),
                                            "model_available": c.get("model_available", True)}
                                       for fw, c in FRAMEWORKS.items()}})
        elif self.path == "/api/proxy/clear":
            with PROXY_LOCK:
                PROXY_LOG.clear()
                PROXY_TOTALS.clear()
                PROXY_TOTALS.update(PROXY_ZERO)
            self._json({"ok": True})
        else:
            self.send_error(404)

    def do_DELETE(self):
        if self._cross_site():
            self._json({"ok": False, "error": "cross-site request refused"}, 403)
            return
        self._safe(self._route_delete)

    def _route_delete(self):
        # /api/runs/<name>.json — permanently remove one saved run: its JSON
        # file plus any /output artifacts referenced only by it. Run files
        # are <YYYYmmdd-HHMMSS>-<6-hex>.json (the hex suffix disambiguates
        # same-second runs); the optional suffix group keeps older names
        # deletable too.
        m = re.fullmatch(r"/api/runs/(\d{8}-\d{6}(?:-[0-9a-f]{6})?\.json)",
                         self.path)
        if not m:
            self._json({"ok": False, "error": "bad request"}, 400)
            return
        name = m.group(1)
        fp = os.path.join(RUNS_DIR, name)
        if not os.path.isfile(fp):
            self._json({"ok": False, "error": "no such run"}, 404)
            return
        try:
            with open(fp) as fh:
                refs = _run_output_refs(json.load(fh))
        except (json.JSONDecodeError, OSError):
            refs = set()
        os.remove(fp)
        # keep any output file another surviving run still points at
        removed = 0
        for n in sorted(refs - _referenced_outputs()):
            op = os.path.join(OUTPUT_DIR, n)
            if os.path.isfile(op):
                try:
                    os.remove(op)
                    removed += 1
                except OSError:
                    pass
        log(f"deleted run {name}"
            + (f" + {removed} orphaned output file(s)" if removed else ""),
            level="ok")
        self._json({"ok": True, "deleted_outputs": removed})


_SUMMARY_CACHE = {"key": None, "data": None}


def benchmark_summary():
    """Every completed or failed cell across ALL saved runs, slimmed to the
    fields the Benchmarks tab compares (engine x model x harness x task x
    mode). Model ids are normalized so the same build served under two id
    styles (org/name vs org--name) lands in one row, and grouped into a
    family (quant/runtime tokens stripped) so different builds of one model
    compare head-to-head across engines. Parallel cells carry their user
    count: their per-user rates are not comparable with serial cells."""
    files = sorted(glob.glob(os.path.join(RUNS_DIR, "*.json")))
    try:
        key = tuple((f, os.path.getmtime(f)) for f in files)
    except OSError:
        key = None
    if key is not None and _SUMMARY_CACHE["key"] == key:
        return _SUMMARY_CACHE["data"]
    cells, names, fam_names = [], {}, {}
    tasks = {t["id"]: t["name"] for t in TASKS}
    by_name = {t["name"]: t["id"] for t in TASKS}
    for f in files:
        try:
            with open(f, encoding="utf-8") as fh:
                d = json.load(fh)
        except (OSError, json.JSONDecodeError):
            continue
        users = (d.get("parallel") or {}).get("users") or 1
        ts = d.get("ts")
        run_tid = d.get("task_id") if "+" not in str(d.get("task_id")) else None
        for r in d.get("results", []):
            if r.get("status") not in ("done", "error"):
                continue
            # older rows carry only the task NAME; custom prompts differ
            # from run to run, so they never enter a comparison
            tid = (r.get("task_id") or by_name.get(r.get("task"))
                   or run_tid or r.get("task"))
            if tid in ("__custom__", None) or r.get("task") == "Custom prompt":
                continue
            fw = r.get("framework") or "?"
            model = r.get("model") or \
                ((d.get("frameworks") or {}).get(fw) or {}).get("model") or "?"
            build = model if "/" in model else model.replace("--", "/", 1)
            fam = discovery.family_for(
                re.sub(r"(?i)^mtplx-", "", build.split(":")[0]))
            fam_key = re.sub(r"[^a-z0-9]+", "-", fam.lower().replace(".", ""))
            fam_names.setdefault(fam_key, {}).setdefault(fam, 0)
            fam_names[fam_key][fam] += 1
            bench = r.get("bench") or {}
            agg = (r.get("phase_agg") or {}) if users > 1 else {}
            cells.append({
                "fw": fw, "model": build, "family": fam_key,
                "harness": r.get("harness"), "task_id": tid,
                "task": tasks.get(tid) or r.get("task"),
                "users": users, "status": r.get("status"),
                "error_class": (cell_error_class(r)
                                if r.get("status") == "error" else None),
                "tps": r.get("tps"),
                # serial cells: server-measured rates when captured; parallel
                # cells: the client per-user rate (server numbers there are
                # phase aggregates over all users)
                "tgs": (r.get("tgs") if users > 1
                        else r.get("server_tgs") or r.get("tgs")),
                "pp": (r.get("pp") if users > 1
                       else r.get("server_pp") or r.get("pp")),
                "ttft": r.get("ttft"),
                "latency": r.get("latency"), "tokens": r.get("tokens"),
                "qa": r.get("qa_score"),
                "bench": bench.get("score") if bench else None,
                "agg_tps": agg.get("agg_tok_s"),
                "ts": ts, "run": os.path.basename(f)})
            names.setdefault(fw, (FRAMEWORKS.get(fw) or {}).get("name") or fw)
    # display name per family key: its most-used spelling with a dot
    # (Qwen3.8-27B over qwen38-27b)
    families = {k: max(v.items(), key=lambda kv: ("." in kv[0], kv[1]))[0]
                for k, v in fam_names.items()}
    data = {"cells": cells, "frameworks": names, "tasks": tasks,
            "families": families, "runs": len(files)}
    _SUMMARY_CACHE.update(key=key, data=data)
    return data


def _run_output_refs(d):
    """Basenames of the /output artifacts a run-JSON dict references."""
    out = set()
    for r in d.get("results", []):
        u = r.get("output_url")
        if u and "/output/" in u:
            out.add(os.path.basename(u.split("?")[0]))
    return out


def _referenced_outputs():
    """Union of /output artifact names referenced by every surviving run JSON."""
    refs = set()
    for f in glob.glob(os.path.join(RUNS_DIR, "*.json")):
        try:
            with open(f) as fh:
                refs |= _run_output_refs(json.load(fh))
        except (json.JSONDecodeError, OSError):
            continue
    return refs


def prune_orphan_outputs():
    """Delete /output files that no surviving run JSON references. Returns
    the number removed. Exposed as `make prune` (scripts/prune_outputs.py);
    the DELETE /api/runs/<name> route keeps the same guarantee per run."""
    refs = _referenced_outputs()
    removed = 0
    for f in glob.glob(os.path.join(OUTPUT_DIR, "*")):
        if os.path.basename(f) in refs:
            continue
        try:
            os.remove(f)
            removed += 1
        except OSError:
            pass
    return removed


def _restore_omlx_settings():
    """Signal/atexit path: the run worker is a daemon thread whose finally
    never runs on SIGTERM/Ctrl-C — without this the user's global
    ~/.omlx/model_settings.json stays modified after a killed run."""
    restores, _RUN_STATE["omlx_restores"] = _RUN_STATE["omlx_restores"], []
    for r in restores:
        try:
            r()
        except Exception:
            pass


def _shutdown(signum, _frame):
    log(f"received signal {signum} — stopping run and shutting down frameworks",
        level="err")
    try:
        request_stop()   # wake in-flight agent CLIs (own sessions) + streams
    except Exception:
        pass
    _restore_omlx_settings()
    for fw in list(PROCS):
        try:
            stop_framework(fw)
        except Exception:
            pass
    sys.exit(0)


def restart_backend():
    """Replace this process with a fresh copy of the backend (same PID, same
    arguments, same stdout/log redirection): the dashboard's Restart button,
    so code updates load without a terminal. Engines this backend started
    are stopped first and omlx settings restored, exactly as on Ctrl-C."""
    log("restarting the backend to load the current code", level="ok")
    try:
        request_stop()
    except Exception:
        pass
    _restore_omlx_settings()
    for fw in list(PROCS):
        try:
            stop_framework(fw)
        except Exception:
            pass
    try:
        sys.stdout.flush()
        sys.stderr.flush()
    except Exception:
        pass
    args = [a for a in sys.argv[1:] if a != "--force"]
    # the lock file holds this same PID, which the new image treats as its
    # own (not a second instance) — no --force needed
    os.execv(sys.executable, [sys.executable, os.path.join(ROOT, "server.py")]
             + args)


LOCKFILE = os.path.join(ROOT, ".benchtest.lock")


def _acquire_instance_lock(force=False):
    """Refuse to start a second backend. Two instances fight over the shared
    framework ports (7001–7005), kill each other's servers, and rewrite the
    same global ~/.omlx/model_settings.json — observed live when a review
    copy on port 7399 stopped a running OMLX server on 7001. A stale lock
    (pid no longer alive) is replaced; --force overrides a live one."""
    while True:
        try:
            fd = os.open(LOCKFILE, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            pid = 0
            try:
                with open(LOCKFILE) as f:
                    pid = int(f.read().strip() or 0)
            except (OSError, ValueError):
                pass
            alive = False
            if pid and pid != os.getpid():
                try:
                    os.kill(pid, 0)
                    alive = True
                except ProcessLookupError:
                    alive = False
                except OSError:
                    alive = True   # EPERM — alive, owned by another user
            if not alive:
                if pid != os.getpid():   # our own pid = a Restart (execv)
                    log(f"stale instance lock (pid {pid} gone) — replacing",
                        level="err")
                try:
                    os.remove(LOCKFILE)
                except OSError:
                    pass
                continue
            if not force:
                raise SystemExit(
                    f"\n  ✗ another benchtest backend is already running (pid {pid}).\n"
                    f"    Stop it first (dashboard ▸ Stop, or kill {pid}),\n"
                    f"    or start a deliberate second instance with --force.\n") from None
            log(f"--force: starting despite instance lock (pid {pid} alive)",
                level="err")
            try:
                os.remove(LOCKFILE)
            except OSError:
                pass
            continue
        else:
            with os.fdopen(fd, "w") as f:
                f.write(str(os.getpid()))
            atexit.register(_release_instance_lock)
            return


def _release_instance_lock():
    """Remove the lockfile only if it is still OURS (never a successor's)."""
    try:
        with open(LOCKFILE) as f:
            if int(f.read().strip() or 0) == os.getpid():
                os.remove(LOCKFILE)
    except (OSError, ValueError):
        pass


def _startup():
    """Process-start side effects: create runtime dirs, seed a missing
    config.json, apply the saved model set. main() only — importing this
    module must never touch disk state (used to mutate config.json on a
    bare `import server`)."""
    global CONFIG, FRAMEWORKS, WORK_DIR
    if not _inside_root(WORK_DIR):
        log(f"⚠ work folder {WORK_DIR} is outside the benchtest folder; "
            f"everything benchtest creates stays under {ROOT}, so using "
            f"{DEFAULT_WORK_DIR}", level="err")
        WORK_DIR = DEFAULT_WORK_DIR
    _remove_legacy_work_dirs()
    for _d in (OUTPUT_DIR, LOG_DIR, WORK_DIR, RUNS_DIR):
        os.makedirs(_d, exist_ok=True)
    contain_temp_files()
    # the bundled hart keeps its config and run index here, not in ~/.hart
    os.environ["HART_HOME"] = os.path.join(ROOT, "harness-configs", "hart")
    os.makedirs(os.environ["HART_HOME"], exist_ok=True)
    sb = sandbox_selftest()
    log(("agent sandbox on: " if sb["on"] else "⚠ agent sandbox OFF: ")
        + sb["why"], level="ok" if sb["on"] and sb.get("isolated", True)
        else "err")
    log(f"agent work folder: {WORK_DIR} (one folder per harness, each cell "
        f"its own git repo; temp files in {tmp_dir()}; emptied at the "
        f"start of every run)")
    if not os.path.isfile(CONFIG_PATH):
        CONFIG = _seed_config()
        FRAMEWORKS = CONFIG["frameworks"]
    apply_model_set()   # apply the active set (or merged "+a+b" selection)


_AWAKE = {"proc": None}


def _run_active():
    camp = STATE.get("campaign") or {}
    return bool(STATE.get("running")) or camp.get("status") == "running"


def _keep_awake_tick():
    """Hold a macOS sleep assertion while a run (or campaign) is active and
    release it when idle. Without it the Mac idle-slept mid-run: on
    2026-11-21 a parallel run spent hours in 15-minute dark-wake slices
    (progress ticks 10 s apart in process time, 15 min apart on the clock),
    stretching a ~3 h run past 14 h. -i: no idle sleep, -s: no system sleep
    on AC power, -m: no disk sleep. The display may still sleep. -w ties
    the assertion to this backend's PID so it can never outlive us. Closing
    the lid on battery still sleeps the Mac — macOS does not allow
    overriding that."""
    if sys.platform != "darwin" or not shutil.which("caffeinate"):
        return
    p = _AWAKE["proc"]
    alive = p is not None and p.poll() is None
    if _run_active() and not alive:
        try:
            _AWAKE["proc"] = subprocess.Popen(
                ["caffeinate", "-i", "-s", "-m", "-w", str(os.getpid())],
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            log("keeping the Mac awake while the run is active "
                "(display may sleep; closing the lid on battery still sleeps)")
        except OSError as e:
            log(f"could not hold a sleep assertion ({e}) — the Mac may sleep "
                "mid-run", level="err")
    elif not _run_active() and alive:
        p.terminate()
        _AWAKE["proc"] = None


def _keep_awake_loop():
    while True:
        try:
            _keep_awake_tick()
        except Exception:
            pass
        time.sleep(10)


def main():
    argv = [a for a in sys.argv[1:] if a != "--force"]
    force = "--force" in sys.argv[1:]
    port = int(argv[0]) if argv else int(CONFIG.get("port", 7090))
    global SANDBOX_API_PORT
    SANDBOX_API_PORT = port        # agents must not reach the dashboard
    _acquire_instance_lock(force=force)
    _startup()
    host = CONFIG.get("host", "127.0.0.1")
    if ROUTE_VIA_PROXY:
        start_proxy()
    # reflect real status of any servers already listening
    for fw in FRAMEWORKS:
        set_fw_status(fw, "up" if framework_healthy(fw) else "down")
    threading.Thread(target=_keep_awake_loop, daemon=True).start()
    signal.signal(signal.SIGTERM, _shutdown)
    signal.signal(signal.SIGINT, _shutdown)    # Ctrl-C cleans up, no traceback
    if hasattr(signal, "SIGHUP"):
        signal.signal(signal.SIGHUP, _shutdown)   # terminal/window closed
    atexit.register(_restore_omlx_settings)
    # auto-resume an interrupted campaign (week-long runs span restarts)
    saved = _campaign_load()
    if saved and saved.get("active") and saved.get("status") == "running" \
            and saved.get("sets"):
        log(f"resuming interrupted campaign at run "
            f"{(saved.get('index') or 0) + 1}/{saved.get('plan_total')} "
            f"({', '.join(saved['sets'])})", level="ok")
        if not saved.get("harnesses"):
            log("campaign.json has no harnesses recorded — NOT auto-resuming "
                "(a resume would silently widen to ALL harnesses). Resume "
                "from the dashboard with the intended set instead.",
                level="err")
        else:
            threading.Thread(target=campaign_runner,
                             args=(saved.get("mode", "all"), saved.get("sets"),
                                   saved.get("index", 0),
                                   saved.get("harnesses")),
                             daemon=True).start()
    log("benchmark server ready"
        + (f" (measurement proxy on :{PROXY_PORT})" if ROUTE_VIA_PROXY else ""))
    if host in ("0.0.0.0", "::"):
        log("⚠ listening on ALL interfaces — anyone on your network can start "
            "runs and delete data. Use host 127.0.0.1 unless you know why.",
            level="err")
    print(f"\n  ➜ Open http://{'localhost' if host in ('127.0.0.1', '::1') else host}:{port}\n")
    try:
        BenchHTTPServer((host, port), Handler).serve_forever()
    except OSError as e:
        print(f"\n  ✗ Could not bind {host}:{port} — {e}\n"
              f"    Is another benchtest server (or a framework) already using it?\n"
              f"    Change 'port' in config.json or pass a different port: python3 server.py <port>",
              file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        for fw in list(PROCS):
            stop_framework(fw)
