"""Grader proof suite — evidence that every score benchtest reports is right.

For each graded task this proves three things through the SAME code path a
benchmark cell uses (qa.BENCH_GRADERS):

  1. the reference answer scores 100%   (the grader can give full credit)
  2. known-bad answers score 0          (it cannot be fooled)
  3. every answer format a harness really produces grades correctly
     — synthetic variants below, plus real outputs captured from runs in
       tests/grader_proof/ with hand-checked expected scores.

Each bug that once made a correct answer score 0 has a case here: Exercism
blocks written to the wrong folder, Aider's period-less list, hart's
answers.txt, a reply cut off mid code block. METHODOLOGY.md describes the
graders; this file is their proof.

Run: make check (fast subset) · make proof (all 164 HumanEval problems)
"""
import json
import os
import shutil
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("BENCHTEST_LOG_DIR",
                      tempfile.mkdtemp(prefix="benchtest-test-logs-"))

import qa  # noqa: E402

PROOF = os.path.join(os.path.dirname(os.path.abspath(__file__)), "grader_proof")
FULL = os.environ.get("BENCHTEST_PROOF_FULL") == "1"


def grade(task, text=None, path=None, **row):
    """Grade an answer exactly as a benchmark cell would."""
    if path is None:
        d = tempfile.mkdtemp(prefix="proof-")
        path = os.path.join(d, "answer.txt")
        with open(path, "w", encoding="utf-8") as f:
            f.write(text)
    try:
        return qa.BENCH_GRADERS[task](dict(row, task_id=task), path)["bench"]
    finally:
        if text is not None:
            shutil.rmtree(os.path.dirname(path), ignore_errors=True)


def fence(lang, body):
    return "```%s\n%s\n```" % (lang, body)


class TestCapturedOutputs(unittest.TestCase):
    """Real harness outputs must keep their hand-checked scores."""

    def test_every_captured_output(self):
        with open(os.path.join(PROOF, "expected.json"), encoding="utf-8") as f:
            expected = {k: v for k, v in json.load(f).items()
                        if not k.startswith("_")}
        on_disk = {f for f in os.listdir(PROOF) if f != "expected.json"}
        self.assertEqual(on_disk, set(expected),
                         "every captured output needs an expected score")
        for name, exp in sorted(expected.items()):
            task = name.split("__")[0]
            with self.subTest(name):
                b = grade(task, path=os.path.join(PROOF, name))
                self.assertEqual((b["passed"], b["total"]),
                                 (exp["passed"], exp["total"]), exp["why"])


class TestHumanEval(unittest.TestCase):
    N = 164 if FULL else 12

    @classmethod
    def setUpClass(cls):
        cls.probs = qa._humaneval_problems()
        cls.ref = ["%s%s" % (p["prompt"], p["canonical_solution"])
                   for p in cls.probs]

    def _passed(self, text):
        b = grade("humaneval", text)
        return b["passed"], [p["id"] for p in b["problems"] if p["pass"]]

    def test_reference_scores_full_marks(self):
        # answers share one module, so a helper an earlier PROMPT defines can
        # satisfy a later problem (problem 10's prompt carries is_palindrome,
        # problem 48's entry point) — hence "at least", not "exactly"
        _passed, ids = self._passed(fence("python", "\n\n".join(self.ref[:self.N])))
        self.assertTrue({p["task_id"] for p in self.probs[:self.N]} <= set(ids))

    def test_full_reference_is_164(self):
        if not FULL:
            self.skipTest("make proof runs all 164")
        self.assertEqual(self._passed(fence("python", "\n\n".join(self.ref)))[0], 164)

    def test_reused_function_names_graded_separately(self):
        # triangle_area is problem 45 (base, height) AND problem 71 (a, b, c)
        i45, i71 = 45, 71
        p45, p71 = self.probs[i45], self.probs[i71]
        self.assertEqual(p45["entry_point"], p71["entry_point"])
        right45 = self.ref[i45]
        wrong71 = p71["prompt"] + "    return -1\n"
        b = grade("humaneval", fence("python", right45 + "\n\n" + wrong71))
        ok = {p["id"] for p in b["problems"] if p["pass"]}
        self.assertIn(p45["task_id"], ok, "45 graded against its own definition")
        self.assertNotIn(p71["task_id"], ok)
        both = grade("humaneval", fence("python", right45 + "\n\n" + self.ref[i71]))
        ok = {p["id"] for p in both["problems"] if p["pass"]}
        self.assertTrue({p45["task_id"], p71["task_id"]} <= ok)

    def test_known_bad_scores_zero(self):
        stubs = "\n\n".join(p["prompt"] + "    return None\n" for p in self.probs)
        self.assertEqual(self._passed(fence("python", stubs))[0], 0)
        self.assertEqual(self._passed("I could not solve these.")[0], 0)

    def test_formats(self):
        n, code = 6, "\n\n".join(self.ref[:6])
        cases = {
            "fenced": fence("python", code),
            "bare code (agent file)": code,
            "prose around the fence": "Here you go:\n\n%s\n\nAll done." % fence("python", code),
        }
        for label, text in cases.items():
            with self.subTest(label):
                self.assertEqual(self._passed(text)[0], n)

    def test_reply_cut_off_mid_function(self):
        code = "\n\n".join(self.ref[:6])
        cut = "```python\n" + code + "\n\n" + self.probs[6]["prompt"] + "    x = ("
        passed, ids = self._passed(cut)
        self.assertEqual(passed, 6, "complete functions keep their credit")
        self.assertNotIn(self.probs[6]["task_id"], ids)

    def test_one_malformed_function_does_not_sink_the_rest(self):
        code = "\n\n".join(self.ref[:3] + ["def broken(:\n    pass"] + self.ref[3:6])
        self.assertEqual(self._passed(fence("python", code))[0], 6)


class TestMMLU(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.qs = qa._mmlu_questions()
        cls.key = ["ABCD"[q["answer"]] for q in cls.qs]
        cls.wrong = ["ABCD"[(q["answer"] + 1) % 4] for q in cls.qs]

    def _score(self, text):
        return grade("mmlu", text)["passed"]

    def test_reference_scores_full_marks(self):
        self.assertEqual(self._score("\n".join(
            "%d. %s" % (i, a) for i, a in enumerate(self.key, 1))), len(self.qs))

    def test_known_bad_scores_zero(self):
        self.assertEqual(self._score("\n".join(
            "%d. %s" % (i, a) for i, a in enumerate(self.wrong, 1))), 0)
        self.assertEqual(self._score(""), 0)
        self.assertEqual(self._score("I think the answers are A through D."), 0)

    def test_formats(self):
        n = len(self.key)
        rows = list(enumerate(self.key, 1))
        cases = {
            "1. C": "\n".join("%d. %s" % r for r in rows),
            "1) C": "\n".join("%d) %s" % r for r in rows),
            "1: C": "\n".join("%d: %s" % r for r in rows),
            "aider list '1 C'": "\n".join(" %d %s   " % r for r in rows),
            "**1.** C": "\n".join("**%d.** %s" % r for r in rows),
            "1. **C**": "\n".join("%d. **%s**" % r for r in rows),
            "Q1: C": "\n".join("Q%d: %s" % r for r in rows),
            "1. (C)": "\n".join("%d. (%s)" % r for r in rows),
            "table row": "| # | Answer |\n|---|---|\n" + "\n".join("| %d | %s |" % r for r in rows),
            "text fence": fence("text", "\n".join("%d. %s" % r for r in rows)),
            "bare letters in order": "\n".join(self.key),
            "letter then reason": "\n".join("%d. %s - because" % r for r in rows),
        }
        for label, text in cases.items():
            with self.subTest(label):
                self.assertEqual(self._score(text), n)

    def test_prose_is_not_an_answer(self):
        # reasoning with numbered headings must not be read as answers
        prose = "\n".join("%d. A generator of the group is needed here" % i
                          for i in range(1, 41))
        self.assertEqual(self._score(prose), 0)

    def test_final_list_wins_over_reasoning(self):
        reasoning = "\n".join("%d. %s" % (i, w) for i, w in enumerate(self.wrong, 1))
        final = "\n".join("%d. %s" % (i, a) for i, a in enumerate(self.key, 1))
        self.assertEqual(self._score(reasoning + "\n\nFinal answers:\n" + final),
                         len(self.key))


class TestRuler(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.needles = qa.build_ruler()[1]

    def _score(self, text):
        return grade("ruler64k", text)["passed"]

    def test_reference_and_formats(self):
        obj = json.dumps(self.needles)
        as_ints = json.dumps({k: int(v) for k, v in self.needles.items()})
        for label, text in {"json file": obj, "fenced": fence("json", obj),
                            "numbers not strings": as_ints,
                            "prose around": "Found them:\n%s\nDone." % fence("json", obj)
                            }.items():
            with self.subTest(label):
                self.assertEqual(self._score(text), 4)

    def test_known_bad(self):
        wrong = {k: str(int(v) + 1) for k, v in self.needles.items()}
        self.assertEqual(self._score(json.dumps(wrong)), 0)
        self.assertEqual(self._score("I could not find them."), 0)
        partial = dict(list(self.needles.items())[:2])
        self.assertEqual(self._score(json.dumps(partial)), 2)

    def test_haystack_fits_its_window(self):
        ctx, needles = qa.build_ruler()
        self.assertLess(len(ctx) / qa.RULER_CHARS_PER_TOKEN + 8192 + 3500, 65536)
        for k, v in needles.items():
            self.assertEqual(ctx.count("magic numbers for %s is: %s." % (k, v)), 1)


class TestBFCL(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.cases = qa._bfcl_sample()["cases"]
        cls.ref = [{"case": c["id"], "name": c["expect"]["name"],
                    "arguments": c["expect"]["arguments"]} for c in cls.cases]

    def _score(self, text):
        return grade("bfcl", text)["passed"]

    def test_reference_and_formats(self):
        arr = json.dumps(self.ref)
        for label, text in {"json file": arr, "fenced": fence("json", arr),
                            "pretty-printed": json.dumps(self.ref, indent=2),
                            "prose around": "Calls:\n%s" % fence("json", arr)
                            }.items():
            with self.subTest(label):
                self.assertEqual(self._score(text), len(self.cases))

    def test_known_bad(self):
        wrong_name = [dict(c, name="nope") for c in self.ref]
        self.assertEqual(self._score(json.dumps(wrong_name)), 0)
        no_args = [dict(c, arguments={}) for c in self.ref
                   if c["arguments"]]
        self.assertEqual(self._score(json.dumps(no_args)), 0)
        self.assertEqual(self._score("no calls"), 0)


class TestExercism(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        sol = os.path.join(qa._fixture_dir("exercism"), ".solutions")
        cls.mods = {}
        for d, f in qa.EXERCISM_STUBS.items():
            with open(os.path.join(sol, f), encoding="utf-8") as fh:
                cls.mods[d] = fh.read()

    def _score(self, order):
        return grade("polyglot", "\n\n".join(
            fence("python", self.mods[d]) for d in order))["passed"]

    def test_reference_in_prompt_order(self):
        self.assertTrue(qa.validate_polyglot_reference())
        self.assertEqual(self._score(list(qa.EXERCISM_STUBS)), 4)

    def test_any_block_order(self):
        self.assertEqual(self._score(list(reversed(list(qa.EXERCISM_STUBS)))), 4)

    def test_partial_and_bad(self):
        self.assertEqual(self._score(["leap"]), 1)
        self.assertEqual(grade("polyglot", "no code")["passed"], 0)

    def test_agent_workdir_cannot_grade_itself(self):
        # an agent that rewrote a test file is graded against the pristine one
        wd = tempfile.mkdtemp(prefix="proof-wd-")
        self.addCleanup(shutil.rmtree, wd, ignore_errors=True)
        shutil.copytree(qa._fixture_dir("exercism"), os.path.join(wd, "exercism"))
        t = os.path.join(wd, "exercism", "leap", "leap_test.py")
        with open(t, "w") as f:
            f.write("import unittest\n")      # "tests" that always pass
        b = qa.BENCH_GRADERS["polyglot"]({"task_id": "polyglot",
                                          "_workdir": wd}, None)["bench"]
        self.assertEqual(b["passed"], 0, "stubs must still fail")


class TestTermfix(unittest.TestCase):
    REF = r'''#!/bin/bash
set -u
csv="${1:-}"
host="${2:-}"
[ -f "$csv" ] || { echo "no such file: $csv" >&2; exit 1; }
vals=$(awk -F, -v h="$host" '$2 == h { s += $4; n++; if ($4 > m) m = $4 } END { printf "%d %d %d\n", s, n, m }' "$csv")
read -r sum n max <<< "$vals"
if [ "$n" -eq 0 ]; then avg=0; max=0; else avg=$(( (sum + n/2) / n )); fi
echo "$host avg=$avg max=$max"'''

    def test_reference_and_bad(self):
        self.assertEqual(grade("termfix", fence("bash", self.REF))["passed"], 1)
        with open(os.path.join(qa._fixture_dir("termfix"), "pipeline.sh")) as f:
            buggy = f.read()
        self.assertEqual(grade("termfix", fence("bash", buggy))["passed"], 0)
        self.assertEqual(grade("termfix", "no script")["passed"], 0)


if __name__ == "__main__":
    unittest.main()


class TestCodeReview(unittest.TestCase):
    FULL = """# Review
## Findings
### get_user — SQL injection
Use a parameterized query.
### add_tag — mutable default argument
tags=[] is shared across calls.
### find_price — off-by-one
range(len(rows) - 1) skips the last row.
### load_config — bare except
except: swallows KeyboardInterrupt. The file is never closed; use with open.
### record_hit — race
Not thread-safe; use a lock.
### save_report — file never closed
Use a context manager.
"""

    def test_all_seven(self):
        b = grade("codereview", self.FULL)
        self.assertEqual((b["passed"], b["total"]), (7, 7))

    def test_function_named_without_the_defect_does_not_count(self):
        b = grade("codereview", "## Findings\n### get_user\nLooks fine.\n"
                                "### add_tag\nNice naming.\n### x\n")
        self.assertEqual(b["passed"], 0)

    def test_praise_section_ignored(self):
        text = ("## Findings\n### get_user — SQL injection\nparameterize it\n"
                "## What is done well\n- record_hit is thread-safe-ish and "
                "uses a lock-free design\n")
        b = grade("codereview", text)
        got = {p["id"] for p in b["problems"] if p["pass"]}
        self.assertEqual(got, {"sql-injection (get_user)"})

    def test_empty_review_scores_zero(self):
        self.assertEqual(grade("codereview", "")["passed"], 0)

    def test_defect_list_matches_fixture_functions(self):
        with open(os.path.join(os.path.dirname(qa.__file__), "fixtures",
                               "review-sample.py"), encoding="utf-8") as f:
            src = f.read()
        for _id, fn, _rx in qa.CODEREVIEW_DEFECTS:
            self.assertIn("def %s(" % fn, src)


class TestProbes(unittest.TestCase):
    def test_prefill_ok_is_full_marks(self):
        self.assertEqual(grade("prefill_probe", "OK")["passed"], 1)
        self.assertEqual(grade("prefill_probe", "OK.")["passed"], 1)
        self.assertEqual(grade("prefill_probe", "Sure, here is a summary")["passed"], 0)

    def test_decode_counts_in_order(self):
        full = "\n".join(str(i) for i in range(1, 1201))
        self.assertEqual(grade("decode_probe", full)["passed"], 1200)
        part = "\n".join(str(i) for i in range(1, 501)) + "\n...\n"
        self.assertEqual(grade("decode_probe", part)["passed"], 500)
        self.assertEqual(grade("decode_probe", "")["passed"], 0)


class TestProbesInTranscripts(unittest.TestCase):
    def test_prefill_ok_inside_a_transcript(self):
        tr = "Aider v0.86.2\nModel: x\n\nOK\n\nTokens: 8.2k sent, 2 received.\n"
        self.assertEqual(grade("prefill_probe", tr)["passed"], 1)
        self.assertEqual(grade("prefill_probe", "**OK**")["passed"], 1)
        self.assertEqual(grade("prefill_probe", "Okay, I will say OK")["passed"], 0)

    def test_escape_sequences_written_as_text(self):
        # MLX-VLM/hart saved its answer as the characters O K \ n (2026-11-28)
        self.assertEqual(grade("prefill_probe", "OK\\n        ")["passed"], 1)
        self.assertEqual(grade("prefill_probe", "NO\\n")["passed"], 0)
        listed = "\\n".join(str(i) for i in range(1, 1201))
        self.assertEqual(grade("decode_probe", listed)["passed"], 1200)

    def test_decode_run_inside_a_transcript(self):
        tr = "[building] call 3 · 12 tok\n" + "\n".join(
            str(i) for i in range(1, 1201)) + "\nTokens: 5k\n"
        self.assertEqual(grade("decode_probe", tr)["passed"], 1200)

    def test_decode_skip_ends_the_run(self):
        seq = list(range(1, 1034)) + list(range(1035, 1201))
        self.assertEqual(grade("decode_probe", "\n".join(map(str, seq)))["passed"], 1033)

    def test_mmlu_worked_answers_are_read(self):
        # one numbered paragraph per question, final "Answer: X" wins
        import qa
        text = ("Let me answer.\n\n1. **Z_7**: maybe B? The key is C. Answer: **C**.\n\n"
                "2. **Region**: Epigastric. Answer: **A**.\n")
        self.assertEqual(qa._parse_mmlu_answers(text, 2), {1: "C", 2: "A"})
        # the strict format still wins where present
        self.assertEqual(qa._parse_mmlu_answers("1. C\n2. A", 2), {1: "C", 2: "A"})
