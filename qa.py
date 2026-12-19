"""Reliability-only QA for benchmark cells — the deterministic half of the
old quality gate, in its own file so the rest of the tool touches it with a
single call (server.py: `row.update(qa.evaluate(row, path, expected))`).

Design rules (learned from the flaky-gate era, 13 regressions):
- NO probes, NO browsers, NO heuristics about how a game "should" look.
  Only structural facts about the cell and the artifact file on disk.
- Every component is transparent: qa_notes names each check and its result
  so a score can be audited without re-running anything.
- Error cells score 0 — an error row is a failed delivery, by definition.

Score components (100 max):
  20  delivered     — artifact file exists and is non-empty (and is HTML
                      when the task asks for an .html file)
  20  substantial   — size in a plausible range for a working app/report
  20  complete      — HTML closes (</html> present near the end); text
                      artifacts pass when long enough to be whole
  30  self-test     — "N/M passed" line: 30 * passed/M. Artifacts WITHOUT a
                      self-test line are normalized over the remaining 70
                      points, so a clean no-self-test artifact scores 100
                      and problems still visibly dent the score
  10  untruncated   — the cell did not hit the token cap
"""
import json
import os
import random
import re
import shutil
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.abspath(__file__))
FIXTURES = os.path.join(ROOT, "fixtures")
RUN_TIMEOUT_S = 25      # model-written code gets a hard wall-clock cap

_SELF_TEST = re.compile(r"(\d+)\s*/\s*(\d+)\s*passed", re.I)


def _self_test_result(text, path):
    """The artifact's reported self-test result, or None. In a web page only
    the visible text counts: code inside <script> such as
    box.innerHTML += "0/5 passed" is a placeholder, not a result (2026-11-23:
    a llama.cpp/pi Agent Console scored 70 for it). In other files a match
    counts only on a line that is output, not code: no quotes, no assignment."""
    if os.path.splitext(path or "")[1].lower() in (".html", ".htm"):
        # page text only: scripts and styles are code, tags are markup
        vis = re.sub(r"(?is)<(script|style)\b.*?(</\1\s*>|$)", " ", text or "")
        vis = re.sub(r"(?s)<[^>]*>", "\n", vis)
        return _SELF_TEST.search(vis)
    for m in _SELF_TEST.finditer(text or ""):
        a = text.rfind("\n", 0, m.start()) + 1
        b = text.find("\n", m.end())
        line = text[a:b if b >= 0 else len(text)]
        if not re.search(r"[\"'`]|\+=|=\s|print\(|console\.log", line):
            return m
    return None


def _artifact_checks(path, notes, expected=None):
    """(delivered, substantial, complete) as 0/1 for the artifact file.
    `expected` is the file the task asks for (e.g. tetris.html): when it is
    an HTML file, a non-HTML artifact is not a delivery. An agent that wrote
    no page leaves only its session log, and grading that log as a text
    artifact gave refusals full marks (2026-12-18: NemoChonk/Aider said it
    had no file tools and scored 100 on Markdown and Tetris)."""
    if not path or not os.path.isfile(path):
        notes.append("artifact: missing on disk")
        return 0, 0, 0
    try:
        size = os.path.getsize(path)
        with open(path, encoding="utf-8", errors="replace") as f:
            head = f.read(204800)
            # `complete` is a judgement about the END of the file — the
            # tail must actually be read; a head-only window made every
            # artifact larger than 200 KB look truncated (C8)
            if size > 204800:
                f.seek(max(0, size - 4096))
            tail = f.read()
        body = head + tail
    except OSError as e:
        notes.append(f"artifact: unreadable ({e})")
        return 0, 0, 0
    if size == 0:
        notes.append("artifact: empty file")
        return 0, 0, 0
    is_html = bool(re.search(r"<html[\s>]|<!doctype html", body[:2000], re.I))
    if not is_html and (expected or "").lower().endswith((".html", ".htm")):
        notes.append(f"artifact: no HTML file — the task asks for "
                     f"{os.path.basename(expected)}, the output is "
                     f"{size} bytes of text")
        return 0, 0, 0
    delivered = 1
    if is_html:
        substantial = 1 if size >= 5000 else 0
        closed = body.rstrip()[-20:].lower().find("</html>") != -1 or \
            "</html>" in body[-2000:].lower()
        complete = 1 if closed else 0
        if not substantial:
            notes.append(f"substantial: html only {size} bytes")
        if not complete:
            notes.append("complete: no closing </html> near end — likely cut off")
    else:
        substantial = 1 if size >= 1000 else 0
        complete = 1 if substantial else 0
        if not substantial:
            notes.append(f"substantial: text only {size} bytes")
    notes.append(f"artifact: {size} bytes, {'html' if is_html else 'text'}")
    return delivered, substantial, complete


def evaluate(row, artifact_path=None, expected=None):
    """Return {qa_score, qa_notes} for one finished cell. Deterministic:
    same row + same artifact file always yield the same score."""
    notes = []
    if row.get("status") != "done":
        return {"qa_score": 0,
                "qa_notes": "cell error: " + (row.get("error") or "unknown")[:90]}
    grader = BENCH_GRADERS.get(row.get("task_id"))
    if grader:
        return grader(row, artifact_path)

    delivered, substantial, complete = _artifact_checks(artifact_path, notes,
                                                        expected)
    earned = 20 * delivered + 20 * substantial + 20 * complete
    untruncated = 0 if row.get("truncated") else 10
    earned += untruncated
    notes.append("untruncated (+10)" if untruncated else
                 "stopped: the agent repeated one tool call (+0)"
                 if row.get("looped") else
                 "stopped: the agent stalled (no output, no generation) (+0)"
                 if row.get("stalled") else
                 "cut off: the cell hit its time limit (+0)"
                 if row.get("timed_out") else
                 "truncated: reply hit the token cap (+0)")

    self_test = None
    st_note = ""
    if artifact_path and os.path.isfile(artifact_path):
        try:
            with open(artifact_path, encoding="utf-8", errors="replace") as f:
                tail = f.read(200000)
            m = _self_test_result(tail, artifact_path)
        except OSError:
            m = None
        if m:
            passed, total = int(m.group(1)), int(m.group(2))
            if total > 0:
                self_test = round(30 * passed / total)
                st_note = f"self-test: {passed}/{total} passed (+{self_test})"
                notes.append(st_note)
                earned += self_test
                score = min(earned, 100)
            else:
                st_note = "self-test: 0/0 passed line is malformed"
                notes.append(st_note)
                score = round(earned / 70 * 100)
        else:
            st_note = "self-test: no N/M passed line — normalized over 70"
            notes.append(st_note)
            score = round(earned / 70 * 100)
    else:
        score = round(earned / 70 * 100)

    return {"qa_score": min(score, 100), "qa_notes": "; ".join(notes)}


# ----------------------------------------------------------------------------
# Industry-benchmark tasks — deterministic graders. Each returns
# {qa_score, qa_notes, bench}; "bench" rides along in the run row and the
# dashboard renders a per-problem drilldown from it. Model-written code runs
# in a subprocess with a hard timeout (same trust model as the agent
# harnesses, which already execute model-written files).
# ----------------------------------------------------------------------------

def _run(cmd, cwd, timeout=RUN_TIMEOUT_S):
    """(rc, last_output_line) of a grader command, killed at `timeout`."""
    try:
        p = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True,
                           timeout=timeout)
        out = (p.stdout + p.stderr).strip().splitlines()
        return p.returncode, (out[-1][:160] if out else "")
    except subprocess.TimeoutExpired:
        return 124, "timeout after %ss" % timeout
    except OSError as e:
        return 127, str(e)[:160]


def _fenced(text, lang):
    """The last fenced ```lang block in `text`, else None."""
    blocks = re.findall(r"```" + lang + r"\b[^\n]*\n(.*?)```",
                        text or "", re.S)
    return blocks[-1] if blocks else None


def _cell_text(row, path):
    """The model's answer: the artifact file when present, else the
    response text."""
    if path and os.path.isfile(path):
        try:
            with open(path, encoding="utf-8", errors="replace") as f:
                return f.read(400000)
        except OSError:
            pass
    return row.get("_text") or ""


def _literal_escapes(text):
    """Probe answers written with escape sequences as plain characters (a
    file holding `OK\\n` or `1\\n2\\n3`: MLX-VLM/hart, 2026-11-28) read as
    the whitespace they stand for."""
    return re.sub(r"\\[nrt]", lambda m: {"n": "\n", "r": "\n", "t": " "}[m.group(0)[1]],
                  text or "")


def _bench_result(passed, total, problems, notes):
    out = {"qa_score": round(100 * passed / total) if total else 0,
           "qa_notes": "; ".join(notes)[:400]}
    out["bench"] = {"score": out["qa_score"], "passed": passed,
                    "total": total, "problems": problems}
    return out


# ---- HumanEval (official OpenAI benchmark, 164 problems) ---------------
# fixtures/benchmarks/humaneval.jsonl — the real dataset, MIT license:
# task_id, prompt (signature + docstring), canonical_solution, test.
# Grading = the official protocol: exec the completion, exec the canonical
# test, call check(). The canonical solutions MUST score 100 through this
# exact path (tests/test_pure.py), which is what proves the grader works.


def _humaneval_problems():
    with open(os.path.join(FIXTURES, "benchmarks", "humaneval.jsonl"),
              encoding="utf-8") as f:
        return [json.loads(ln) for ln in f if ln.strip()]


def humaneval_prompt():
    ps = _humaneval_problems()
    parts = ["HumanEval: %d problems from the official OpenAI benchmark."
             % len(ps),
             "For EACH problem, write the complete Python function. Keep "
             "the exact signature from the docstring; stdlib only; no "
             "input(), no printing, no tests.",
             "Write ONE file 'humaneval_solutions.py' containing all %d "
             "functions. If you cannot write files, return the complete "
             "file in a single ```python code block.", ""]
    for p in ps:
        parts.append("### %s" % p["task_id"])
        parts.append(p["prompt"].rstrip())
    return "\n".join(parts)


def _humaneval_grade_code(code, problems, fast_n=None):
    """Shared by the model grader and the reference validation: run each
    problem's official test against the solution code."""
    problems = problems[:fast_n] if fast_n else problems
    from concurrent.futures import ThreadPoolExecutor
    rebind = _duplicate_entry_rebinds(code, problems)
    with tempfile.TemporaryDirectory() as td:
        sol = os.path.join(td, "sol.py")
        with open(sol, "w") as f:
            f.write(code + "\n")

        def one(i_p):
            # one process per problem, as before (a crash, hang or sys.exit
            # in one solution cannot touch another) — just several at once
            i, p = i_p
            runner = "t%d.py" % i
            pre = "from sol import *\n"
            if i in rebind:
                # this problem shares its function name with another one:
                # bind the name to THIS problem's definition
                pre += ("import sol as _sol\nexec(compile(%r, 'sol.py', 'exec'),"
                        " _sol.__dict__)\nfrom sol import %s\n"
                        % (rebind[i], p["entry_point"]))
            with open(os.path.join(td, runner), "w") as f:
                f.write(pre + p["test"]
                        + "\ncheck(%s)\n" % p["entry_point"])
            rc, detail = _run(["python3", runner], td, timeout=15)
            return {"id": p["task_id"], "pass": rc == 0,
                    "detail": "tests pass" if rc == 0 else detail}

        with ThreadPoolExecutor(max_workers=min(8, os.cpu_count() or 4)) as ex:
            rows = list(ex.map(one, enumerate(problems)))
    return sum(r["pass"] for r in rows), rows


def _duplicate_entry_rebinds(code, problems):
    """HumanEval reuses six function names (triangle_area for problems 45
    and 71, add for 53 and 85, …). In one shared module the later definition
    replaces the earlier, so even perfect answers capped at 158/164. Map each
    problem index whose name repeats to the source of ITS definition: the
    k-th definition of that name for the k-th problem using it (the last one
    when the answer defines it fewer times)."""
    import ast
    names = [p["entry_point"] for p in problems]
    dup = {n for n in names if names.count(n) > 1}
    if not dup:
        return {}
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return {}
    defs = {}
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) \
                and node.name in dup:
            src = ast.get_source_segment(code, node)
            if node.decorator_list:
                src = "\n".join("@" + ast.get_source_segment(code, d)
                                for d in node.decorator_list) + "\n" + src
            defs.setdefault(node.name, []).append(src)
    out, seen = {}, {}
    for i, n in enumerate(names):
        if n in dup and defs.get(n):
            k = seen.get(n, 0)
            seen[n] = k + 1
            out[i] = defs[n][min(k, len(defs[n]) - 1)]
    return out


def _open_fence_body(text, lang):
    """Code after an opening ```lang fence that never closes — a reply cut
    off by its token or context limit mid-block."""
    m = re.search(r"```" + lang + r"\b[^\n]*\n", text or "")
    return text[m.end():] if m and "```" not in text[m.end():] else None


def _top_level(line):
    return bool(line) and not line[0].isspace() and not line.startswith(
        ("#", ")", "]", "}", '"""', "'''"))


def _salvage_python(code, max_drops=200):
    """Make `code` parse by dropping only the top-level blocks that do not
    (a truncated last function, one malformed def). Every other function is
    graded on its own merits instead of one syntax error failing the whole
    file. Returns (code, names of dropped blocks); code is None if nothing
    could be salvaged."""
    import ast
    lines, dropped = code.split("\n"), []
    for _ in range(max_drops):
        try:
            ast.parse("\n".join(lines))
            return "\n".join(lines), dropped
        except SyntaxError as e:
            bad = min(max((e.lineno or len(lines)) - 1, 0), len(lines) - 1)
        start = bad
        while start > 0 and not _top_level(lines[start]):
            start -= 1
        end = bad + 1
        while end < len(lines) and not _top_level(lines[end]):
            end += 1
        m = re.match(r"(?:async\s+)?(?:def|class)\s+(\w+)", lines[start])
        dropped.append(m.group(1) if m else "line %d" % (start + 1))
        del lines[start:end]
        if not any(ln.strip() for ln in lines):
            break
    return None, dropped


def grade_humaneval(row, path):
    probs = _humaneval_problems()
    code = _cell_text(row, path)
    block = (_fenced(code, "python") or _open_fence_body(code, "python")
             or (code if "def " in code else ""))
    if not block.strip():
        return _bench_result(0, len(probs), [], ["no solution code found"])
    notes = []
    fixed, dropped = _salvage_python(block)
    if fixed is None:
        return _bench_result(0, len(probs), [],
                             ["no parseable solution code found"])
    if dropped:
        notes.append("%d incomplete or malformed block(s) skipped (%s)"
                     % (len(dropped), ", ".join(dropped[:5])
                        + ("…" if len(dropped) > 5 else "")))
    passed, rows = _humaneval_grade_code(fixed, probs)
    return _bench_result(passed, len(probs), rows,
                         ["humaneval: %d/%d problems pass"
                          % (passed, len(probs))] + notes)


def validate_humaneval_reference(fast_n=10):
    """The official canonical solutions must pass the official tests through
    THIS grader — the proof the grading pipeline is correct."""
    probs = _humaneval_problems()
    code = "\n\n".join(p["prompt"] + p["canonical_solution"]
                         for p in probs[:fast_n])
    passed, _rows = _humaneval_grade_code(code, probs, fast_n=fast_n)
    return passed == min(fast_n, len(probs))


# ---- BFCL-style function calling --------------------------------------------

def _bfcl_sample():
    with open(os.path.join(FIXTURES, "bfcl-sample.json"),
              encoding="utf-8") as f:
        return json.load(f)


def bfcl_prompt():
    d = _bfcl_sample()
    parts = ["You have these functions available:", ""]
    for t in d["tools"]:
        params = "; ".join("%s: %s" % (k, v)
                           for k, v in t["parameters"].items())
        parts.append("- %s(%s) — %s" % (t["name"], params, t["description"]))
    parts += ["", "For EACH user query below, decide the single function "
               "call that answers it.",
              "Answer with ONE JSON array, one object per query, in order:",
              '[{"case": "<id>", "name": "<function>", "arguments": {…}}]',
              "Use only the keys shown in the function's parameters, with "
              "concrete values from the query. Dates as YYYY-MM-DD.",
              "Write the array to 'bfcl_answers.json' in the current "
              "working directory; if you cannot write files, return it in "
              "one ```json code block.", ""]
    for c in d["cases"]:
        parts.append("%s: %s" % (c["id"], c["query"]))
    return "\n".join(parts)


def _args_match(exp, got):
    if not isinstance(got, dict):
        return False, "arguments is not an object"
    for k, v in exp.items():
        if k not in got:
            return False, "missing argument %s" % k
        g = got[k]
        same = ((isinstance(v, (int, float)) and isinstance(g, (int, float))
                 and not isinstance(v, bool) and not isinstance(g, bool)
                 and float(v) == float(g))
                or (isinstance(v, bool) and isinstance(g, bool) and v == g)
                or (isinstance(v, str) and isinstance(g, str)
                    and v.strip() == g.strip()))
        if not same:
            return False, "argument %s: expected %r, got %r" % (k, v, g)
    return True, ""


def _parse_json_shell(text, open_ch, close_ch):
    """First balanced JSON array/object embedded in model text."""
    i = (text or "").find(open_ch)
    if i < 0:
        return None
    depth = 0
    for j in range(i, len(text)):
        if text[j] == open_ch:
            depth += 1
        elif text[j] == close_ch:
            depth -= 1
            if depth == 0:
                try:
                    return json.loads(text[i:j + 1])
                except json.JSONDecodeError:
                    return None
    return None


def grade_bfcl(row, path):
    d = _bfcl_sample()
    text = _cell_text(row, path)
    calls = _parse_json_shell(_fenced(text, "json") or text, "[", "]")
    problems, passed = [], 0
    if not isinstance(calls, list):
        return _bench_result(0, len(d["cases"]), [],
                             ["no JSON array of calls found"])
    by_id = {c.get("case"): c for c in calls if isinstance(c, dict)}
    for cs in d["cases"]:
        got = by_id.get(cs["id"])
        if got is None:
            problems.append({"id": cs["id"], "pass": False,
                             "detail": "no answer for this case"})
            continue
        exp = cs["expect"]
        ok = got.get("name") == exp["name"]
        detail = "call matches" if ok else \
            "called %r, expected %r" % (got.get("name"), exp["name"])
        if ok:
            ok, why = _args_match(exp["arguments"], got.get("arguments"))
            detail = "call matches" if ok else why
        passed += ok
        problems.append({"id": cs["id"], "pass": ok,
                         "expected": "%s(%s)" % (exp["name"],
                                                 exp["arguments"]),
                         "got": "%s(%s)" % (got.get("name"),
                                            got.get("arguments")),
                         "detail": detail})
    return _bench_result(passed, len(d["cases"]), problems,
                         ["bfcl: %d/%d calls correct"
                          % (passed, len(d["cases"]))])


# ---- MMLU (official CAIS/Hendrycks test set, 14,042 questions) -----------
# fixtures/benchmarks/mmlu-test.jsonl — the real test split across all 57
# subjects. Grading = exact answer-letter match against the key (the
# official protocol's deterministic core). A fixed-seed stratified sample
# keeps a cell short; the seed makes the sample identical on every run, so
# scores compare across engines and harnesses.
MMLU_N = 40          # questions per cell (stratified, seed-pinned)
_MMLU_CACHE = {}


def _mmlu_questions():
    if not _MMLU_CACHE:
        with open(os.path.join(FIXTURES, "benchmarks", "mmlu-test.jsonl"),
                  encoding="utf-8") as f:
            qs = [json.loads(ln) for ln in f if ln.strip()]
        rng = random.Random(20261115)
        by_subj = {}
        for q in qs:
            by_subj.setdefault(q["subject"], []).append(q)
        sample = []
        # round-robin across subjects so every subject is represented
        order = sorted(by_subj)
        while len(sample) < MMLU_N:
            for s in order:
                if len(sample) >= MMLU_N:
                    break
                pool = by_subj[s]
                if pool:
                    i = rng.randrange(len(pool))
                    sample.append(pool.pop(i))
        _MMLU_CACHE["sample"] = sample
    return _MMLU_CACHE["sample"]


def mmlu_prompt():
    qs = _mmlu_questions()
    parts = ["MMLU: %d multiple-choice questions across %d subjects from "
             "the official test set." % (len(qs), len({q["subject"] for q in qs})),
             "Answer EVERY question. Output EXACTLY %d lines, one per "
             "question in order, each just '<number>. <LETTER>' (A, B, C "
             "or D). Nothing else." % len(qs), ""]
    for i, q in enumerate(qs, 1):
        parts.append("%d. [%s] %s" % (i, q["subject"].replace("_", " "),
                                      q["question"].strip()))
        for letter, choice in zip("ABCD", q["choices"]):
            parts.append("   %s. %s" % (letter, str(choice).strip()))
        parts.append("")
    return "\n".join(parts)


# the letter must not start a sentence: "1. A generator of …" is prose
_ANS_LINE = re.compile(r"^(\d+)\s*[.):\-]\s*\(?([A-D])\b(?!\s+[a-z])")
# "33 C" — a markdown list the harness re-rendered without its period (aider
# prints numbered lists that way). Whole line only, so reasoning prose such
# as "3 A generator of ..." can never be read as an answer.
_ANS_BARE = re.compile(r"^(\d+)\s+\(?([A-D])\)?$")


def _norm_answer_line(ln):
    """Strip the markdown a model wraps answers in — **bold**, `code`, a
    table row, a "Q"/"Question" prefix — so "**1.** C", "Q1: C" and
    "| 1 | C |" read like "1. C"."""
    s = re.sub(r"[*`]", "", ln).strip()
    if s.startswith("|"):
        s = re.sub(r"\s*\|\s*", " ", s.strip("|")).strip()
    return re.sub(r"^(?:question|q)\s*(?=\d)", "", s, flags=re.I)

def _parse_mmlu_answers(text, n):
    """(number -> letter) from the model's answer block; accepts the strict
    format and common drift (bare letters in order, trailing text)."""
    got = {}
    sequential = []
    for ln in (text or "").splitlines():
        n_ln = _norm_answer_line(ln)
        m = _ANS_LINE.match(n_ln) or _ANS_BARE.match(n_ln)
        if m:
            got[int(m.group(1))] = m.group(2)
            continue
        m2 = re.match(r"^([ABCD])\b[.):]?", ln.strip())
        if m2:
            sequential.append(m2.group(1))
    if not got and len(sequential) >= n:
        got = {i + 1: l for i, l in enumerate(sequential[:n])}
    if len(got) < n:
        # worked answers: "7. **Ksp of PbI2**: … Answer: **D**." — one
        # numbered paragraph per question with an explicit "Answer: X"; the
        # LAST such marker in the paragraph is the model's final choice
        # (MTPLX/opencode 2026-12-01: 40 clear answers graded 0/40)
        for num, body in re.findall(r"(?ms)^\s*\**(\d+)\**\s*[.):]\s*(.*?)(?=^\s*\**\d+\**\s*[.):]|\Z)",
                                    text or ""):
            i = int(num)
            if i in got or not 1 <= i <= n:
                continue
            marks = re.findall(r"(?i)\banswer\s*(?:is)?\s*[:=]?\s*\**\s*\(?([A-D])\)?\b",
                               body.replace("*", ""))
            if marks:
                got[i] = marks[-1].upper()
    return got


def grade_mmlu(row, path):
    qs = _mmlu_questions()
    text = _fenced(_cell_text(row, path), "text") or _cell_text(row, path)
    got = _parse_mmlu_answers(text, len(qs))
    problems, passed = [], 0
    for i, q in enumerate(qs, 1):
        correct = "ABCD"[q["answer"]]
        ans = got.get(i)
        ok = ans == correct
        passed += ok
        problems.append({"id": "Q%02d %s" % (i, q["subject"]),
                         "pass": ok, "expected": correct,
                         "got": ans or "(no answer)",
                         "detail": "%s"
                                   % (q["question"][:60] + "…")})
    return _bench_result(passed, len(qs), problems,
                         ["mmlu: %d/%d correct" % (passed, len(qs))])


def validate_mmlu_reference():
    """The dataset's own answer key must score 100 through this grader."""
    qs = _mmlu_questions()
    text = "\n".join("%d. %s" % (i, "ABCD"[q["answer"]])
                      for i, q in enumerate(qs, 1))
    got = _parse_mmlu_answers(text, len(qs))
    return all(got.get(i) == "ABCD"[q["answer"]]
               for i, q in enumerate(qs, 1))


# ---- RULER needle-in-a-haystack ---------------------------------------------

RULER_KEYS = ("alpha-gate", "river-lock", "ember-queue", "stone-vault")
RULER_CHARS_PER_TOKEN = 3.2


def build_ruler(seed=20261110, target_tokens=52000):
    """Deterministic NIAH context (~target_tokens) + the 4 hidden values.
    Same seed -> byte-identical haystack, so scores compare across engines
    and runs. Returns (context_text, {key: value})."""
    rng = random.Random(seed)
    needles = {k: str(rng.randrange(100000, 999999)) for k in RULER_KEYS}
    words = {
        "adj": "amber blunt clever drowsy eager fickle glossy hasty "
               "irate jolly keen lucid mellow nimble".split(),
        "noun": "harbor meadow lantern cinder prism thicket kettle "
                "compass ravine mosaic obelisk drift".split(),
        "verb": "settled circled traced lifted folded bridged "
                "measured crowned hidden carried".split(),
    }
    # 3.2 chars/token, measured: the old 4.0 guess built a 208K-char haystack
    # that engines reported as 64,759 prompt tokens — it overflowed the 64K
    # window the task is sized for, leaving <800 tokens for the answer
    chars, target = 0, int(target_tokens * RULER_CHARS_PER_TOKEN)
    lines, count = [], 0
    placed = set()   # each key gets exactly ONE needle line (C9)
    while chars < target:
        count += 1
        s = ("Note %d: the %s %s %s the %s %s of the %s %s."
             % (count, rng.choice(words["adj"]), rng.choice(words["noun"]),
                rng.choice(words["verb"]), rng.choice(words["adj"]),
                rng.choice(words["noun"]), rng.choice(words["adj"]),
                rng.choice(words["noun"])))
        frac = chars / target
        slot = int(frac * 4)
        if 0 <= slot <= 3 and count % 37 == 0 \
                and RULER_KEYS[slot] not in placed:
            key = RULER_KEYS[slot]
            placed.add(key)
            s = "One of the special magic numbers for %s is: %s." \
                % (key, needles[key])
        lines.append(s)
        chars += len(s) + 1
    return "\n".join(lines), needles


def ruler_prompt():
    return (
        "You will be given a very long document. Hidden inside it are "
        "exactly four lines of the form 'One of the special magic numbers "
        "for <key> is: <number>.'\n\n"
        "Find all four and answer with ONLY a JSON object mapping each key "
        "to its number, e.g. {\"alpha-gate\": \"123456\", …}. No "
        "explanations.\n\n"
        "Write the object to 'ruler_answers.json' in the current working "
        "directory; if you cannot write files, return it in one ```json "
        "code block.\n\n<document>\n@RULER_CONTEXT@\n</document>")


def grade_ruler(row, path):
    _ctx, needles = build_ruler()
    text = _cell_text(row, path)
    ans = _parse_json_shell(_fenced(text, "json") or text, "{", "}")
    problems, passed = [], 0
    if not isinstance(ans, dict):
        return _bench_result(0, len(needles), [],
                             ["no JSON object found in the answer"])
    for k, v in needles.items():
        ok = str(ans.get(k, "")).strip() == v
        passed += ok
        problems.append({"id": k, "pass": ok, "expected": v,
                         "got": str(ans.get(k))[:40],
                         "detail": "found" if ok else "wrong or missing"})
    return _bench_result(passed, len(needles), problems,
                         ["ruler: %d/%d needles found"
                          % (passed, len(needles))])


# ---- workdir fixture tasks: polyglot editing + terminal fix -----------------

def _fixture_dir(name):
    return os.path.join(FIXTURES, name)


def _grade_dir_fixture(row, path, fixture, plan, extract_langs):
    """Shared grader for workdir-fixture tasks. Agent cells: the model
    edited files inside its workdir copy — restore the GRADERS from the
    pristine fixture first (a model that rewrote the tests cannot grade
    itself), then run them. Raw cells: extract the fenced code blocks and
    materialize them over a pristine fixture copy."""
    workdir = row.get("_workdir")
    tmp = None
    if workdir and os.path.isdir(os.path.join(workdir, fixture)):
        target = os.path.join(workdir, fixture)
        for fn in plan["restore"]:
            src = os.path.join(_fixture_dir(fixture), fn)
            if os.path.isfile(src):
                shutil.copy2(src, os.path.join(target, fn))
    else:
        tmp = tempfile.mkdtemp(prefix="bench-")
        target = os.path.join(tmp, fixture)
        shutil.copytree(_fixture_dir(fixture), target)
        text = _cell_text(row, path)
        if callable(extract_langs):
            # task-specific extractor: {path relative to the fixture: code}
            files = extract_langs(text)
        else:
            files = {}
            for fn, lang, guard in extract_langs:
                block = _fenced(text, lang)
                if block and guard in block:
                    files[fn] = block
        for fn, code in files.items():
            dest = os.path.join(target, fn)
            os.makedirs(os.path.dirname(dest), exist_ok=True)
            with open(dest, "w") as f:
                f.write(code)
    # shell graders call each other as ./script.sh: a zip download, a
    # Windows checkout or a copy tool can drop the exec bit — restore it
    for dirpath, _dirs, files in os.walk(target):
        for fn in files:
            if fn.endswith(".sh"):
                fp = os.path.join(dirpath, fn)
                try:
                    os.chmod(fp, os.stat(fp).st_mode | 0o111)
                except OSError:
                    pass
    problems, passed = [], 0
    cwd_of = plan.get("cwd") or (lambda name: ".")
    try:
        for name, cmd in plan["run"]:
            # suites often live one level below the fixture root; running
            # from the parent makes `python3 -m unittest x_test` an
            # unresolvable import
            rc, detail = _run(cmd, os.path.join(target, cwd_of(name)))
            ok = rc == 0
            passed += ok
            problems.append({"id": name, "pass": ok,
                             "detail": "all checks pass" if ok else detail})
        return _bench_result(passed, len(plan["run"]), problems,
                             ["%s: %d/%d suites pass"
                              % (fixture, passed, len(plan["run"]))])
    finally:
        if tmp:
            shutil.rmtree(tmp, ignore_errors=True)


EXERCISM_STUBS = {   # exercise -> (module file, stub marker line)
    "two-fer": "two_fer.py", "leap": "leap.py",
    "raindrops": "raindrops.py", "hamming": "hamming.py"}


def grade_polyglot(row, path):
    """Real Exercism exercises (the exercises aider's polyglot benchmark
    uses): official unittest suites, graded by running them unchanged. The
    .solutions/ directory holds validated reference implementations — the
    grader's own proof."""
    # restore the *_test.py GRADERS from the pristine fixture — NOT the
    # solution modules (the old expression restored the stubs themselves,
    # overwriting every model answer with `pass`)
    plan = {"restore": ["%s/%s_test.py" % (d, f[:-3])
                        for d, f in EXERCISM_STUBS.items()],
            "run": [], "cwd": lambda name: name}
    for d, f in EXERCISM_STUBS.items():
        # sys.executable, not "python3": a submission must be graded under
        # the interpreter running the benchmark (min-note o)
        plan["run"].append((d, [sys.executable, "-m", "unittest",
                                f.replace(".py", "_test")]))
    return _grade_dir_fixture(row, path, "exercism", plan,
                              _polyglot_extract)


def _stub_functions(exercise, module):
    with open(os.path.join(_fixture_dir("exercism"), exercise, module),
              encoding="utf-8") as fh:
        return re.findall(r"^def (\w+)", fh.read(), re.M)


def _polyglot_extract(text):
    """Map a raw answer's ```python blocks onto exercism/<ex>/<module>.

    Each exercise gets the LAST block that defines every function its stub
    declares (a model that revises an answer is graded on the revision).
    When that leaves exercises unmatched and the answer holds exactly one
    block per exercise, fall back to the order the prompt asked for."""
    blocks = re.findall(r"```(?:python|py)\b[^\n]*\n(.*?)```",
                        text or "", re.S)
    out = {}
    for d, f in EXERCISM_STUBS.items():
        names = _stub_functions(d, f)
        for b in reversed(blocks):
            if names and all(re.search(r"^\s*def %s\b" % re.escape(n), b,
                                       re.M) for n in names):
                out["%s/%s" % (d, f)] = b
                break
    if len(out) < len(EXERCISM_STUBS) and len(blocks) == len(EXERCISM_STUBS):
        for (d, f), b in zip(EXERCISM_STUBS.items(), blocks):
            out.setdefault("%s/%s" % (d, f), b)
    return out


def validate_polyglot_reference():
    """Copy the validated reference solutions over the stubs and run the
    official suites — they must all pass through the grading path."""
    import shutil
    root = _fixture_dir("exercism")
    with tempfile.TemporaryDirectory() as td:
        target = os.path.join(td, "exercism")
        shutil.copytree(root, target,
                        ignore=shutil.ignore_patterns(".solutions"))
        for f in os.listdir(os.path.join(root, ".solutions")):
            d = f.replace(".py", "") if f != "two_fer.py" else "two-fer"
            shutil.copy2(os.path.join(root, ".solutions", f),
                         os.path.join(target, d, f))
        ok = 0
        for d, f in EXERCISM_STUBS.items():
            rc, _ = _run(["python3", "-m", "unittest",
                          f.replace(".py", "_test")],
                         os.path.join(target, d))
            ok += rc == 0
        return ok == len(EXERCISM_STUBS)


def polyglot_prompt():
    parts = ["Real Exercism exercises with FAILING stubs: two-fer, leap, "
             "raindrops, hamming (Python). Replace each stub with a working "
             "implementation that passes the exercise's official unittest "
             "suite. Do NOT modify any *_test.py file.",
             "Your working directory contains exercism/<exercise>/ with "
             "the stub module and its official tests. Run a suite with: "
             "cd exercism/<exercise> && python3 -m unittest",
             "If you cannot write files, return EXACTLY four ```python "
             "code blocks, each the COMPLETE module, in this order: "
             "two_fer.py, leap.py, raindrops.py, hamming.py.", ""]
    for d, f in EXERCISM_STUBS.items():
        with open(os.path.join(_fixture_dir("exercism"), d, f),
                  encoding="utf-8") as fh:
            parts.append("### %s (exercism/%s/%s)" % (d, d, f))
            parts.append(fh.read().rstrip())
            parts.append("")
    return "\n".join(parts)


def grade_termfix(row, path):
    plan = {"restore": ["data.csv", "run_tests.sh"],
            "run": [("checks", ["bash", "run_tests.sh"])]}
    return _grade_dir_fixture(row, path, "termfix", plan,
                              [("pipeline.sh", "bash", "avg=")])


def termfix_prompt():
    with open(os.path.join(FIXTURES, "termfix", "pipeline.sh"),
              encoding="utf-8") as f:
        sh = f.read()
    return (
        "The shell script pipeline.sh in your working directory (termfix/) "
        "has 3 bugs. Spec: './pipeline.sh <csv> <host>' prints "
        "'<host> avg=<integer> max=<integer>' where avg is the ROUNDED "
        "mean of field 4 (cpu) over rows whose field 2 (host) matches, and "
        "a host with no rows prints '<host> avg=0 max=0'. The graders are "
        "termfix/run_tests.sh and the data is termfix/data.csv — do NOT "
        "modify them; make them pass.\n\n"
        "If you cannot write files, return the complete fixed script in "
        "one ```bash code block.\n\nBuggy pipeline.sh:\n```bash\n" + sh +
        "\n```")



# ---- Code review · planted-defect recall ------------------------------------
# fixtures/review-sample.py carries 7 planted defects. A defect counts as
# found when one finding section names its function AND describes the
# defect (any of its concept patterns). Sections under "done well" are
# ignored, so praise never scores. Deterministic, no LLM judge.
CODEREVIEW_DEFECTS = [
    ("sql-injection", "get_user",
     r"inject|parameteri[sz]|placeholder|bound param|bind|\?\s*,\s*\(user_id"),
    ("mutable-default", "add_tag",
     r"mutable default|default (arg|param|value|list)|tags\s*=\s*\[\]|"
     r"tags\s*=\s*None|shared (across|between|list)|evaluated once"),
    ("off-by-one", "find_price",
     r"off[- ]by[- ]one|len\(rows\)\s*-\s*1|(skips?|miss(es|ing)?|ignores?|"
     r"never (checks|reaches|sees))\s+(the\s+)?(last|final)|last (row|element|item)"),
    ("bare-except", "load_config",
     r"bare\s+`?except|except\s*:|swallow|catch(es)?[- ]all|catches (every|all|any)|"
     r"keyboardinterrupt|systemexit|baseexception|broad except|too broad"),
    ("config-file-leak", "load_config",
     r"never closed|not closed|close\(|with open|context manager|leak|"
     r"file (handle|descriptor)"),
    ("race-condition", "record_hit",
     r"race|thread[- ]?safe|lock|atomic|concurren|lost update|synchroni"),
    ("report-file-leak", "save_report",
     r"never closed|not closed|close\(|with open|context manager|leak|"
     r"file (handle|descriptor)|flush"),
]
_MD_HEADING = re.compile(r"^\s{0,3}#{1,6}\s+(.*)$")


def _review_sections(text):
    """Finding sections of a review: split at markdown headings (or at
    numbered / bold-led items when the review has no headings), dropping
    the 'done well' part so praise of the code never counts as a finding."""
    lines = (text or "").splitlines()
    heads = [i for i, ln in enumerate(lines) if _MD_HEADING.match(ln)]
    if len(heads) < 3:
        heads = [i for i, ln in enumerate(lines)
                 if re.match(r"^\s*(\d+[.)]|[-*]\s+\*\*|\*\*\d)", ln)]
    if not heads:
        return [text or ""]
    bounds = heads + [len(lines)]
    out = [] if heads[0] == 0 else ["\n".join(lines[:heads[0]])]
    for a, b in zip(bounds, bounds[1:]):
        out.append("\n".join(lines[a:b]))
    kept, praise = [], False
    for sec in out:
        first = sec.strip().splitlines()[0] if sec.strip() else ""
        m = _MD_HEADING.match(first)
        level = len(first) - len(first.lstrip().lstrip("#")) if m else None
        if re.search(r"done well|strengths|positives|what('s| is) good",
                     first, re.I):
            praise, praise_level = True, level
            continue
        if praise and m and praise_level is not None and \
                (first.lstrip().count("#", 0, 7) <= praise_level):
            praise = False         # a new section at the same/higher level
        if not praise:
            kept.append(sec)
    return kept


def grade_codereview(row, path):
    text = _cell_text(row, path)
    sections = _review_sections(text)
    problems, found = [], 0
    for did, fn, concept in CODEREVIEW_DEFECTS:
        cx = re.compile(concept, re.I)
        hit = next((sec for sec in sections
                    if re.search(r"\b" + fn + r"\b", sec) and cx.search(sec)),
                   None)
        found += bool(hit)
        problems.append({"id": f"{did} ({fn})", "pass": bool(hit),
                         "expected": "reported", "got":
                         "reported" if hit else "not reported",
                         "detail": (hit.strip().splitlines()[0][:80]
                                    if hit else "")})
    notes = [f"code review: {found}/{len(CODEREVIEW_DEFECTS)} planted "
             f"defects reported"]
    if row.get("truncated"):
        notes.append("truncated: reply hit the token cap")
    return _bench_result(found, len(CODEREVIEW_DEFECTS), problems, notes)


# ---- probes: graded on what they ask for, not on artifact size ----------
def grade_prefill_probe(row, path):
    """The answer is the single word OK; a 2-byte reply is correct (the
    generic delivery check scored it 43 as 'not substantial')."""
    text = _literal_escapes(_cell_text(row, path) or "").strip()
    # agent artifacts are session transcripts: the answer is any line that
    # is just the word OK (markup and punctuation aside)
    ok = any(re.fullmatch(r"[\W_]*ok[\W_]*", ln.strip(), re.I)
             for ln in text.splitlines() if ln.strip())
    return _bench_result(int(ok), 1, [{"id": "repeat OK", "pass": ok,
                                       "expected": "OK",
                                       "got": text[:40] or "(empty)"}],
                         ["prefill probe: " + ("answered OK" if ok else
                                               "did not answer OK")])


# 1..1200 one per line is ~4,900 tokens by the engine's count (Aider's own
# count read 2,499 for a list it typed); an agent that wrote the file with
# `seq` or a loop generated ~200-300. The probe measures decoding, so a list
# the model did not generate itself is not a pass.
DECODE_PROBE_MIN_TOKENS = 1500


def grade_decode_probe(row, path, target=1200):
    """Share of the integers 1..1200 written in order, one per line."""
    harness = (row.get("harness") or "").lower()
    toks = row.get("server_completion_tokens") or row.get("tokens") or 0
    if harness not in ("raw (api)", "raw+", "raw", "rawplus") and \
            not row.get("tokens_estimated") and 0 < toks < DECODE_PROBE_MIN_TOKENS:
        return _bench_result(0, target, [{"id": "1..%d in order" % target,
                                          "pass": False, "expected": target,
                                          "got": f"{toks} tokens generated"}],
                             ["decode probe: the list was not generated by "
                              f"the model ({toks} tokens < "
                              f"{DECODE_PROBE_MIN_TOKENS}) — written by a tool"])
    nums = re.findall(r"(?m)^\s*(\d+)\s*$", _literal_escapes(_cell_text(row, path)))
    # longest in-order run from 1, anywhere (agent transcripts carry other
    # lines before the answer); a skipped or repeated number ends a run
    n = best = 0
    for tok in nums:
        v = int(tok)
        n = n + 1 if v == n + 1 else (1 if v == 1 else 0)
        best = max(best, n)
    n = min(best, target)
    return _bench_result(n, target, [{"id": "1..%d in order" % target,
                                      "pass": n == target,
                                      "expected": target, "got": n}],
                         ["decode probe: counted to %d of %d" % (n, target)])

BENCH_GRADERS = {
    "codereview": grade_codereview,
    "prefill_probe": grade_prefill_probe,
    "decode_probe": grade_decode_probe,
    "humaneval": grade_humaneval,
    "bfcl": grade_bfcl,
    "ruler64k": grade_ruler,
    "mmlu": grade_mmlu,
    "polyglot": grade_polyglot,
    "termfix": grade_termfix,
}


# ---- length-controlled probes ----------------------------------------------
# Two synthetic tasks that isolate one regime each, llama-bench style:
# prefill_probe pins a big prompt and a tiny answer (PP-bound), decode_probe
# pins a tiny prompt and a long answer (TGS-bound). Deterministic filler
# (seeded), no grader beyond delivery — these are load probes, not accuracy.


def _probe_filler(seed, target_tokens):
    rng = random.Random(seed)
    words = ("alpha bridge candle delta ember forest granite harbor ivory "
             "jigsaw kernel lantern marble nectar orbit pebble quartz ribbon "
             "saddle tumble umber violet wicker xenon yonder zephyr").split()
    out, chars, i = [], 0, target_tokens * 4
    n = 0
    while chars < i:
        n += 1
        s = "Line %d: %s %s %s %s %s." % (
            n, rng.choice(words), rng.choice(words), rng.choice(words),
            rng.choice(words), rng.choice(words))
        out.append(s)
        chars += len(s) + 1
    return "\n".join(out)


def prefill_probe_prompt():
    return ("Repeat back the single word OK and nothing else. Do not "
            "summarize, do not comment.\n\n" +
            _probe_filler(20261117, 8192))


def decode_probe_prompt():
    return ("Write the integers from 1 to 1200, one per line, nothing "
            "else. Continue until you reach 1200 — do not stop early and "
            "do not add commentary.")
