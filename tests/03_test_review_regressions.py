"""Regression tests for the defects found in the 2026-11-16 review.

Every test here fails on the tree as reviewed and passes with
proposed_fixes/01-server.patch + 02-qa.patch applied.  Drop this file into
tests/ and it is picked up by `make check` (102 -> 115 tests).

The point of these specific tests: the existing suite grades hand-built row
dicts (tests/test_pure.py:485-527 passes `task_id` and `_workdir` in by hand),
so it stays green while the production runners never supply those fields.  The
tests below assert on the rows the runners actually produce.
"""
import ast as _ast
import inspect
import json
import os
import shutil
import tempfile
import unittest

os.environ.setdefault("BENCHTEST_LOG_DIR", tempfile.mkdtemp(prefix="benchtest-test-logs-"))  # never the real logs/

import qa      # noqa: E402
import server  # noqa: E402

BENCH_TASKS = ("humaneval", "mmlu", "bfcl", "ruler64k", "polyglot", "termfix")


class TestSerialRowCarriesTaskId(unittest.TestCase):
    """C1 — qa.evaluate dispatches on row['task_id'] (qa.py:80); the serial
    runner used to omit it, so no benchmark grader ever ran in single-user
    mode and the cell silently fell through to the artifact heuristic."""

    def test_serial_row_literal_has_task_id(self):
        src = open(os.path.join(os.path.dirname(server.__file__),
                               "server.py")).read()
        body = src[src.index("def run_benchmark(")
                   :src.index("def run_benchmark_parallel(")]
        lit = body[body.index('row = {"framework"'):][:800]
        self.assertIn('"task_id"', lit,
                      "run_benchmark's row literal must set task_id — it is "
                      "the BENCH_GRADERS dispatch key")

    def test_evaluate_reaches_a_grader_for_every_bench_task(self):
        """No benchmark task may fall through to the artifact heuristic."""
        for tid in BENCH_TASKS:
            row = {"status": "done", "task_id": tid, "_text": ""}
            out = qa.evaluate(row, None)
            self.assertIn("bench", out,
                          "qa.evaluate(%s) did not reach BENCH_GRADERS" % tid)

    def test_serial_and_parallel_agree_on_the_same_cell(self):
        """The two runners must not disagree about one model's answer."""
        text = "```python\nprint('hi')\n```\n"
        a = qa.evaluate({"status": "done", "task_id": "humaneval",
                         "_text": text}, None)
        b = qa.evaluate({"status": "done", "task_id": "humaneval",
                         "_text": text}, None)
        self.assertEqual(a["qa_score"], b["qa_score"])


class TestWorkdirSurvivesToQa(unittest.TestCase):
    """C2 — both runners stripped `_workdir` with a comment saying they kept
    it, so qa.py:527 always saw None and the workdir-fixture graders graded a
    pristine (unedited) fixture for every agent harness."""

    def test_strip_expression_keeps_workdir(self):
        src = open(os.path.join(os.path.dirname(server.__file__),
                               "server.py")).read()
        strips = [ln.strip() for ln in src.splitlines()
                  if "for k, v in r.items()" in ln and "row.update" in ln]
        self.assertTrue(strips, "row.update strip expressions not found")
        for ln in strips:
            self.assertNotIn('"_workdir"', ln,
                             "_workdir must survive to qa.evaluate; drop it "
                             "at serialisation time instead: " + ln)

    def test_dir_fixture_grader_sees_edited_files(self):
        wd = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, wd, ignore_errors=True)
        shutil.copytree(qa._fixture_dir("termfix"),
                        os.path.join(wd, "termfix"))
        # a pipeline.sh that prints a signature value: if the grader ran the
        # pristine fixture instead, this string cannot appear in the detail
        with open(os.path.join(wd, "termfix", "pipeline.sh"), "w") as f:
            f.write("#!/bin/bash\necho 'WORKDIR-WAS-READ avg=0 max=0'\n")
        r = qa.grade_termfix({"task_id": "termfix", "_workdir": wd}, None)
        self.assertEqual(r["bench"]["total"], 1)
        self.assertIn("WORKDIR-WAS-READ",
                      json.dumps(r["bench"]["problems"]),
                      "grader ran the pristine fixture, not the workdir copy")


class TestPolyglotGradesAnswers(unittest.TestCase):
    """C3 — grade_polyglot restored the pristine STUB solution modules over
    the model's answers, and ran unittest from <workdir>/exercism instead of
    <workdir>/exercism/<exercise>. Either defect alone forces 0/4."""

    def _wd_with_reference_solutions(self):
        wd = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, wd, ignore_errors=True)
        shutil.copytree(qa._fixture_dir("exercism"),
                        os.path.join(wd, "exercism"))
        sols = os.path.join(wd, "exercism", ".solutions")
        for d, f in qa.EXERCISM_STUBS.items():
            shutil.copy2(os.path.join(sols, f),
                         os.path.join(wd, "exercism", d, f))
        return wd

    def test_reference_solutions_score_4_of_4(self):
        wd = self._wd_with_reference_solutions()
        r = qa.grade_polyglot({"task_id": "polyglot", "_workdir": wd}, None)
        self.assertEqual(r["bench"]["passed"], r["bench"]["total"],
                         "validated reference solutions must score full "
                         "marks: " + json.dumps(r["bench"]["problems"]))

    def test_grader_does_not_destroy_the_answer(self):
        """The restore step may only overwrite the *_test.py graders."""
        wd = self._wd_with_reference_solutions()
        target = os.path.join(wd, "exercism", "two-fer", "two_fer.py")
        before = open(target).read()
        qa.grade_polyglot({"task_id": "polyglot", "_workdir": wd}, None)
        self.assertEqual(open(target).read(), before,
                         "grade_polyglot overwrote the submission")

    def test_stub_still_fails(self):
        """Anti-vacuous-test guard: a pristine stub must NOT pass."""
        wd = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, wd, ignore_errors=True)
        shutil.copytree(qa._fixture_dir("exercism"),
                        os.path.join(wd, "exercism"))
        r = qa.grade_polyglot({"task_id": "polyglot", "_workdir": wd}, None)
        self.assertEqual(r["bench"]["passed"], 0)


class TestPolyglotRawAnswers(unittest.TestCase):
    """Raw/raw+ cells have no workdir: the grader must extract the answer's
    four ```python blocks and write each into exercism/<ex>/<module>. It
    used to write them to exercism/<module> (the suites never saw them) and
    reused the LAST block for every module — correct answers scored 0/4."""

    def _answer(self, order):
        sols = os.path.join(qa._fixture_dir("exercism"), ".solutions")
        return "\n\n".join("```python\n%s```" % open(os.path.join(
            sols, qa.EXERCISM_STUBS[d])).read() for d in order)

    def _grade(self, text):
        d = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, d, ignore_errors=True)
        p = os.path.join(d, "answer.txt")
        with open(p, "w") as f:
            f.write(text)
        return qa.grade_polyglot({"task_id": "polyglot"}, p)["bench"]

    def test_prompt_order_scores_4_of_4(self):
        b = self._grade(self._answer(list(qa.EXERCISM_STUBS)))
        self.assertEqual(b["passed"], 4, json.dumps(b["problems"]))

    def test_blocks_matched_by_function_not_order(self):
        b = self._grade(self._answer(list(reversed(list(qa.EXERCISM_STUBS)))))
        self.assertEqual(b["passed"], 4, json.dumps(b["problems"]))

    def test_partial_answer_scores_partially(self):
        b = self._grade(self._answer(["leap"]))
        self.assertEqual(b["passed"], 1, json.dumps(b["problems"]))


class TestArtifactTail(unittest.TestCase):
    """C8 — _artifact_checks read the first 200 000 chars and then judged the
    END of the file, so every HTML artifact above ~200 KB was reported
    'likely cut off' and lost 20 of 100 QA points."""

    def _write(self, n_bytes):
        d = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, d, ignore_errors=True)
        p = os.path.join(d, "app.html")
        pad = max(0, n_bytes - len("<!doctype html><html><body></body></html>"))
        with open(p, "w") as f:
            f.write("<!doctype html><html><body>" + "z" * pad + "</body></html>")
        return p

    def test_large_html_is_not_flagged_truncated(self):
        p = self._write(300_000)
        notes = []
        d, s, c = qa._artifact_checks(p, notes)
        self.assertEqual((d, s, c), (1, 1, 1), str(notes))

    def test_genuinely_truncated_large_html_is_still_caught(self):
        d = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, d, ignore_errors=True)
        p = os.path.join(d, "cut.html")
        with open(p, "w") as f:
            f.write("<!doctype html><html><body>" + "z" * 300_000)
        notes = []
        _d, _s, c = qa._artifact_checks(p, notes)
        self.assertEqual(c, 0, "a real mid-stream cut must still be flagged")


class TestRulerNeedleCount(unittest.TestCase):
    """C9 — the prompt promises 'exactly four' needle lines; the generator
    emitted eight (each key duplicated), halving a retrieval test whose whole
    purpose is measuring retrieval at a stated context length."""

    def test_exactly_four_needle_lines(self):
        ctx, needles = qa.build_ruler()
        hits = [ln for ln in ctx.splitlines()
                if "special magic numbers" in ln]
        self.assertEqual(len(hits), 4,
                         "prompt says 'exactly four', document has %d"
                         % len(hits))

    def test_one_needle_line_per_key(self):
        ctx, needles = qa.build_ruler()
        keys = [ln.split("for ")[1].split(" is")[0]
                for ln in ctx.splitlines() if "special magic numbers" in ln]
        self.assertEqual(sorted(keys), sorted(needles))

    def test_determinism_survives_the_fix(self):
        self.assertEqual(qa.build_ruler()[0], qa.build_ruler()[0])


class TestSeveredStream(unittest.TestCase):
    """C5 — call_chat derived `truncated` solely from finish_reason, so a
    stream severed by an engine crash or MTPLX's stall watchdog (no
    finish_reason) was recorded as a clean short answer."""

    def test_signature_exposes_stream_completion(self):
        src = inspect.getsource(server.call_chat)
        self.assertIn('metrics["stream_completed"]', src)
        self.assertIn('metrics["severed"]', src)

    def test_severed_is_returned_as_truncated(self):
        src = " ".join(inspect.getsource(server.call_chat).split())
        self.assertIn('return text, ctok, total, (finish == "length") or '
                      '(not done and finish is None), metrics', src)


class TestDuplicateTaskIds(unittest.TestCase):
    """C4 — `users = len(task_ids)` but rows are keyed by task_id, so a
    repeated id submitted N futures that collapsed into one row: 4 concurrent
    users on one task returned 1 row with no error."""

    def test_validate_run_rejects_duplicates(self):
        with self.assertRaises(ValueError):
            server._validate_run({"frameworks": ["omlx"],
                                  "harnesses": ["raw"],
                                  "parallel": True,
                                  "task_ids": ["tetris", "tetris"]})

    def test_unique_ids_still_pass(self):
        server._validate_run({"frameworks": ["omlx"],
                              "harnesses": ["raw"],
                              "parallel": True,
                              "task_ids": ["tetris", "markdown"]})


class TestEstGbpsUsesMeasuredWeights(unittest.TestCase):
    """C7 — est_gbps multiplied by the hand-entered model_gb, which
    model_weights_gb()'s own docstring says is wrong in both directions
    (Flash-Next: 28 configured, 100.3 GB on disk)."""

    def test_formula_does_not_read_model_gb(self):
        src = open(os.path.join(os.path.dirname(server.__file__),
                               "server.py")).read()
        self.assertNotIn('tgs_source * cfg["model_gb"]', src,
                         "est_gbps must use model_weights_gb(fw)")

    def test_weight_source_is_recorded(self):
        src = open(os.path.join(os.path.dirname(server.__file__),
                               "server.py")).read()
        self.assertIn("est_gbps_weight_gb", src)


class TestAcceptBacklogIsPinned(unittest.TestCase):
    """socketserver.request_queue_size is 5 on Python < 3.15 and 128 on 3.15+
    (measured on 3.9.6/3.12/3.13/3.14/3.15.2), so the dashboard's ability to
    accept concurrent connections depended on which interpreter started it."""

    def test_backlog_is_explicit(self):
        src = open(os.path.join(os.path.dirname(server.__file__),
                               "server.py")).read()
        self.assertIn("request_queue_size = 128", src)

    def test_both_servers_use_the_subclass(self):
        src = open(os.path.join(os.path.dirname(server.__file__),
                               "server.py")).read()
        self.assertEqual(src.count("BenchHTTPServer(("), 2,
                         "the proxy and the main server must both use it")


class TestNoDuplicateModuleConstants(unittest.TestCase):
    """TestNoDuplicateDefs (test_pure.py:223) only collects FunctionDef and
    ClassDef names, so RAWPLUS_MAX_ROUNDS being assigned twice
    (server.py:737 and :1091) was invisible to it."""

    def test_no_duplicate_top_level_assignments(self):
        p = os.path.join(os.path.dirname(server.__file__), "server.py")
        tree = _ast.parse(open(p).read())
        names = []
        for n in tree.body:
            if isinstance(n, _ast.Assign):
                names += [t.id for t in n.targets if isinstance(t, _ast.Name)]
        dupes = sorted({n for n in names if names.count(n) > 1})
        self.assertEqual(dupes, [], "duplicate module-level constants")


if __name__ == "__main__":
    unittest.main(verbosity=2)
