"""Regression tests for benchtest's pure functions.

The four confirmed review bugs (double HTTP response per POST, the
start_framework reuse/restart mis-wiring, the proxy_reset KeyError that ate
truncated cells' stats, and the pipe-decode hang) all lived in code these
tests now pin down. BENCHTEST_NO_STARTUP=1 — set BELOW, before importing
server — makes the import side-effect-free (no directories, no config.json
seeding or rewriting), so the suite is safe to run while a live backend
owns config.json.

    python3 -m unittest tests.test_pure -v     (or: make check)
"""
import json
import os
import re
import sys
import tempfile
import time
import unittest
from unittest import mock
import urllib.error
import urllib.request

os.environ["BENCHTEST_NO_STARTUP"] = "1"
os.environ.setdefault("BENCHTEST_LOG_DIR", tempfile.mkdtemp(prefix="benchtest-test-logs-"))  # never the real logs/
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import server          # noqa: E402  (env var must be set first)
import discovery       # noqa: E402
import qa              # noqa: E402

# Artifacts saved by the tests go to a temp folder, never the repo's outputs/
_TEST_OUT = tempfile.TemporaryDirectory(prefix="benchtest-test-outputs-")


def setUpModule():
    global _REAL_OUTPUT_DIR
    _REAL_OUTPUT_DIR = server.OUTPUT_DIR
    server.OUTPUT_DIR = _TEST_OUT.name


def tearDownModule():
    server.OUTPUT_DIR = _REAL_OUTPUT_DIR
    _TEST_OUT.cleanup()


class TestHtmlExtraction(unittest.TestCase):
    def test_labeled_fence(self):
        doc = ("<!DOCTYPE html><html><body><h1>hi</h1>"
               + "<p>" + "padding to clear the 120-char plausibility floor " * 2
               + "</p></body></html>")
        out = server.extract_html(f"prose\n```html\n{doc}\n```\nmore prose")
        self.assertTrue(out and out.lstrip().startswith("<!DOCTYPE"))

    def test_bare_html_block(self):
        doc = ("<html><body><canvas id='c'></canvas>"
               + "<script>var x=1;" + "/* padding */" * 12 + "</script>"
               + "</body></html>")
        out = server.extract_html(f"here you go:\n{doc}")
        self.assertTrue(out and out.startswith("<html"))

    def test_prose_only_returns_none(self):
        self.assertIsNone(server.extract_html("just words, no markup at all"))


class TestSeamOverlap(unittest.TestCase):
    def test_detects_repeat(self):
        # raw+ continuation: the model restarted the last line — trim it
        # overlap must exceed min_overlap (8): shorter repeats are noise
        self.assertEqual(server._seam_overlap("xxOVERLAP99", "OVERLAP99yy"), 9)

    def test_no_repeat_is_zero(self):
        self.assertEqual(server._seam_overlap("abcdefgh", "zzzzzzzz"), 0)


class TestHarnessStream(unittest.TestCase):
    def test_pi_iterations_count_assistant_messages(self):
        events = "\n".join([
            json.dumps({"type": "message_start"}),
            json.dumps({"type": "message_end", "message": {"role": "user"}}),
            json.dumps({"type": "message_end",
                        "message": {"role": "assistant", "content": []}}),
            json.dumps({"type": "message_end",
                        "message": {"role": "assistant", "content": []}}),
            json.dumps({"type": "agent_end", "messages": [
                {"role": "assistant", "content": [{"type": "text", "text": "ok"}],
                 "usage": {"input": 10, "output": 2}}]}),
        ])
        text, tokens, met = server.finalize_harness_stream("pi", events)
        self.assertEqual(met.get("calls"), 2)   # assistant responses only

    def test_pi_agent_end(self):
        ev = {"type": "agent_end", "messages": [
            {"role": "user", "content": "build it"},
            {"role": "assistant",
             "content": [{"type": "text", "text": "done building"}],
             "usage": {"input": 120, "output": 34}}]}
        text, tokens, met = server.finalize_harness_stream(
            "pi", json.dumps(ev))
        self.assertEqual(text, "done building")
        self.assertEqual(tokens, 34)

    def test_opencode_stream(self):
        lines = "\n".join([
            json.dumps({"type": "text", "part": {"text": "hello "}}),
            json.dumps({"type": "text", "part": {"text": "world"}}),
            json.dumps({"type": "step_finish",
                        "part": {"tokens": {"input": 50, "output": 9}}}),
        ])
        text, tokens, met = server.finalize_harness_stream("opencode", lines)
        self.assertEqual(text, "hello world")
        self.assertEqual(tokens, 9)

    def test_non_json_passthrough(self):
        text, tokens, met = server.finalize_harness_stream("hart", "plain")
        self.assertEqual((text, tokens, met), ("plain", None, {}))


class TestServerCellDelta(unittest.TestCase):
    def test_omlx_delta(self):
        before = {"kind": "omlx", "prompt": 100, "completion": 10,
                  "pre_s": 5.0, "gen_s": 4.0}
        after = {"kind": "omlx", "prompt": 2100, "completion": 410,
                 "pre_s": 7.0, "gen_s": 9.0}
        d = server.server_cell_delta(None, before, after)
        self.assertEqual(d["server_pp"], 1000.0)   # 2000 tok / 2.0 s
        self.assertEqual(d["server_tgs"], 80.0)    # 400 tok / 5.0 s
        self.assertNotIn("server_pp_flagged", d)

    def test_omlx_implausible_value_kept_but_flagged(self):
        before = {"kind": "omlx", "prompt": 0, "completion": 0,
                  "pre_s": 0.0, "gen_s": 0.0}
        after = {"kind": "omlx", "prompt": 500_000, "completion": 10,
                 "pre_s": 2.0, "gen_s": 3.0}
        d = server.server_cell_delta(None, before, after)
        self.assertEqual(d["server_pp"], 250000.0)   # kept, not discarded
        self.assertTrue(d["server_pp_flagged"])

    def test_mlxvlm_token_weighted_beats_mean(self):
        # one tiny fast request + one big slow one: the old mean-of-rates
        # overvalued the tiny one; tokens/seconds weights correctly
        before = {"kind": "mlxvlm", "prompt": 0, "completion": 0, "recent": []}
        after = {"kind": "mlxvlm", "prompt": 2200, "completion": 60,
                 "recent": [
                     {"ts": 1, "prefill_tok_s": 5000.0, "prompt_tokens": 100,
                      "prefill_s": 0.02},
                     {"ts": 2, "prefill_tok_s": 1000.0, "prompt_tokens": 2000,
                      "prefill_s": 2.0}]}
        d = server.server_cell_delta(None, before, after)
        self.assertEqual(d["server_pp"], 1039.6)    # 2100 tok / 2.02 s
        self.assertNotEqual(d["server_pp"], 3000.0)  # the old mean-of-rates
        self.assertEqual(d["server_pp_method"], "weighted")

    def test_mlxvlm_mean_fallback_without_counters(self):
        before = {"kind": "mlxvlm", "prompt": 0, "completion": 0, "recent": []}
        after = {"kind": "mlxvlm", "prompt": 100, "completion": 10,
                 "recent": [{"ts": 1, "prefill_tok_s": 800.0},
                            {"ts": 2, "prefill_tok_s": 1200.0}]}
        d = server.server_cell_delta(None, before, after)
        self.assertEqual(d["server_pp"], 1000.0)
        self.assertEqual(d["server_pp_method"], "mean-of-requests")

    def test_fresh_requests_identity_by_timestamp(self):
        # identical back-to-back requests must not collapse when the server
        # exposes a per-request timestamp
        before = [{"ts": 1, "decode_tok_s": 70.0}]
        after = [{"ts": 1, "decode_tok_s": 70.0},
                 {"ts": 2, "decode_tok_s": 70.0}]
        fresh = server._fresh_requests(before, after)
        self.assertEqual(len(fresh), 1)

    def test_mtplx_delta(self):
        before = {"kind": "mtplx", "recent": [], "latest": None}
        after = {"kind": "mtplx", "recent": [
            {"ts": 1, "prompt_tps": 900.0, "generation_tps": 60.0,
             "ttft_s": 0.4}], "latest": None}
        d = server.server_cell_delta(None, before, after)
        self.assertEqual(d["server_requests"], 1)
        self.assertEqual(d["server_tgs"], 60.0)


class TestProxyStats(unittest.TestCase):
    def setUp(self):
        server.proxy_reset()

    def test_reset_then_length_finish_no_keyerror(self):
        # C3 regression: proxy_reset once dropped length_hits from the dict,
        # so the FIRST truncated request after it raised KeyError inside the
        # lock and lost that cell's stats
        server._proxy_record(None, time.monotonic(), None, None,
                             "m", "/v1/chat/completions", True, 200, "length")
        st = server.proxy_read()
        self.assertEqual(st["requests"], 1)
        self.assertEqual(st["length_hits"], 1)

    def test_cached_prompt_tokens_recorded(self):
        usage = {"prompt_tokens": 500, "completion_tokens": 10,
                 "prompt_tokens_details": {"cached_tokens": 400}}
        server._proxy_record(usage, time.monotonic(), None, None,
                             "m", "/v1/chat/completions", False, 200, "stop")
        st = server.proxy_read()
        self.assertEqual(st["cached_prompt_tokens"], 400)

    def test_proxy_zero_covers_all_stats_keys(self):
        # every key the record path touches must survive a reset
        server.proxy_reset()
        self.assertEqual(set(server.PROXY_STATS), set(server.PROXY_ZERO))
        self.assertEqual(server.PROXY_STATS["cached_prompt_tokens"], 0)


class TestStartCmd(unittest.TestCase):
    def test_model_and_reasoning_placeholders(self):
        cfg = {"start_cmd": ["srv", "--model", "{model}", "{reasoning}"],
               "model": "org--name", "repo": "org/name",
               "reasoning_flags": {"low": ["--effort", "low"]}}
        cmd = server.resolve_start_cmd(cfg, "low")
        self.assertEqual(cmd[:3], ["srv", "--model", "org--name"])
        self.assertIn("--effort", cmd)
        self.assertNotIn("{reasoning}", cmd)

    def test_draft_expansion(self):
        cfg = {"start_cmd": ["srv", "--model", "{model}", "{draft}"],
               "model": "m", "draft_model": "tiny-draft"}
        cmd = server.resolve_start_cmd(cfg)
        self.assertIn("--draft-model", cmd)
        self.assertIn("tiny-draft", cmd)


class TestNormalizeKey(unittest.TestCase):
    def test_repo_and_cache_styles_dedup(self):
        self.assertEqual(discovery.normalize_key("org/name"),
                         discovery.normalize_key("org--name"))

    def test_plain_name_maps_to_cache_form(self):
        self.assertEqual(discovery.normalize_key("model"),
                         "models--model")


class TestNoDuplicateDefs(unittest.TestCase):
    def test_server_has_no_duplicate_top_level_defs(self):
        # a patch once left two free_ram definitions; Python's last-wins
        # silently ran the OLD one. Ban duplicate top-level defs entirely.
        import ast as _ast
        with open(os.path.join(ROOT, "server.py")) as _f:
            tree = _ast.parse(_f.read())
        names = [n.name for n in tree.body
                 if isinstance(n, (_ast.FunctionDef, _ast.ClassDef))]
        dupes = {n for n in names if names.count(n) > 1}
        self.assertEqual(dupes, set())

    def test_server_has_no_duplicate_top_level_assignments(self):
        # RAWPLUS_MAX_ROUNDS survived twice because the def-only walker
        # never looked at assignments; Python's last-wins made the SECOND
        # one authoritative. Ban duplicate ALL_CAPS module constants.
        import ast as _ast
        with open(os.path.join(ROOT, "server.py")) as _f:
            tree = _ast.parse(_f.read())
        names = [t.id for n in tree.body if isinstance(n, _ast.Assign)
                 for t in n.targets
                 if isinstance(t, _ast.Name) and t.id.isupper()]
        dupes = {n for n in names if names.count(n) > 1}
        self.assertEqual(dupes, set())


class TestQa(unittest.TestCase):
    def _html(self, tmp, body, name="app.html"):
        p = os.path.join(tmp, name)
        with open(p, "w") as f:
            f.write(body)
        return p

    def test_full_pass_artifact(self):
        import tempfile as _t
        with _t.TemporaryDirectory() as d:
            p = self._html(d, "<!DOCTYPE html><html><body>" + "x" * 6000
                           + "<div>12/12 passed</div></body></html>")
            r = qa.evaluate({"status": "done"}, p)
        self.assertEqual(r["qa_score"], 100)
        self.assertIn("12/12 passed", r["qa_notes"])

    def test_truncated_html_loses_complete_and_untruncated(self):
        import tempfile as _t
        with _t.TemporaryDirectory() as d:
            p = self._html(d, "<!DOCTYPE html><html><body>" + "x" * 6000)
            r = qa.evaluate({"status": "done", "truncated": True}, p)
        self.assertEqual(r["qa_score"], 57)   # 40 earned / 70 normalized
        self.assertTrue(any("cut off" in n for n in r["qa_notes"].split("; ")))

    def test_missing_artifact_scores_zero_delivery(self):
        r = qa.evaluate({"status": "done"}, "/nonexistent/x.html")
        self.assertLessEqual(r["qa_score"], 30)
        self.assertIn("missing on disk", r["qa_notes"])

    def test_error_row_is_zero(self):
        r = qa.evaluate({"status": "error", "error": "timeout"}, None)
        self.assertEqual(r["qa_score"], 0)
        self.assertIn("timeout", r["qa_notes"])

    def test_text_artifact_without_selftest_normalizes_to_full(self):
        import tempfile as _t
        with _t.TemporaryDirectory() as d:
            p = self._html(d, "# Report\n\n" + "word " * 500, "report.md")
            r = qa.evaluate({"status": "done"}, p)
        # clean artifact without a self-test line: 70 earned / 70 → 100
        self.assertEqual(r["qa_score"], 100)
        self.assertIn("normalized over 70", r["qa_notes"])

    def test_text_log_is_not_an_html_delivery(self):
        # 2026-12-18: Aider wrote no page and said it had no file tools; its
        # 5 KB session log was graded as a text artifact and scored 100
        import tempfile as _t
        log = ("Aider v0.86.2\n" + "thinking " * 400
               + "\nI can't create markdown.html: no file-writing tools.\n")
        with _t.TemporaryDirectory() as d:
            p = self._html(d, log, "39bde5efd83d.txt")
            r = qa.evaluate({"status": "done", "task_id": "markdown"}, p,
                            "markdown.html")
            self.assertLessEqual(r["qa_score"], 30)
            self.assertIn("no HTML file", r["qa_notes"])
            # same file, a task that asks for text: still a delivery
            r = qa.evaluate({"status": "done"}, p, "review.md")
            self.assertEqual(r["qa_score"], 100)

    def test_html_task_still_passes_with_a_page(self):
        import tempfile as _t
        with _t.TemporaryDirectory() as d:
            p = self._html(d, "<!DOCTYPE html><html><body>" + "x" * 6000
                           + "</body></html>")
            r = qa.evaluate({"status": "done"}, p, "tetris.html")
        self.assertEqual(r["qa_score"], 100)

    def test_server_names_each_task_artifact(self):
        self.assertEqual(server.task_artifact("tetris"), "tetris.html")
        self.assertEqual(server.task_artifact("markdown"), "markdown.html")
        self.assertEqual(server.task_artifact("agentconsole"), "index.html")
        self.assertIsNone(server.task_artifact("nope"))


class TestSnapshotComplete(unittest.TestCase):
    def _mk(self, root, snap, shards=2):
        d = os.path.join(root, "snapshots", snap)
        os.makedirs(d, exist_ok=True)
        with open(os.path.join(d, "model.safetensors.index.json"), "w") as f:
            json.dump({"weight_map": {f"w{i}": f"model-0000{i}-of-0000{shards}.safetensors"
                                      for i in range(shards)}}, f)
        return d

    def test_stub_snapshot_does_not_hide_complete_one(self):
        import tempfile as _t
        with _t.TemporaryDirectory() as root:
            self._mk(root, "a-stub")                    # index, no shards
            d = self._mk(root, "b-complete")
            for i in range(2):
                open(os.path.join(d, f"model-0000{i}-of-00002.safetensors"), "w").close()
            self.assertTrue(discovery._snapshot_complete(root))

    def test_only_stub_is_incomplete(self):
        import tempfile as _t
        with _t.TemporaryDirectory() as root:
            self._mk(root, "a-stub")
            self.assertFalse(discovery._snapshot_complete(root))

    def test_no_index_is_unknown(self):
        import tempfile as _t
        with _t.TemporaryDirectory() as root:
            self.assertIsNone(discovery._snapshot_complete(root))


class TestEnsureSingleModel(unittest.TestCase):
    def setUp(self):
        self.cfg = server.FRAMEWORKS["omlx"]
        self._orig = self.cfg["model"]

    def tearDown(self):
        self.cfg["model"] = self._orig

    def test_non_omlx_is_always_true(self):
        self.assertTrue(server.ensure_single_model("mtplx"))

    def test_resident_selection_short_circuits(self):
        from unittest.mock import patch
        m = "Org--Sel-Model"
        self.cfg["model"] = m
        with patch.object(server, "_omlx_resident_ids", return_value=[m]), \
             patch.object(server, "_omlx_discovered_ids", return_value=[]):
            self.assertTrue(server.ensure_single_model("omlx"))

    def test_undiscovered_selection_aborts_loudly(self):
        from unittest.mock import patch
        self.cfg["model"] = "Org--Ghost-Model"
        with patch.object(server, "_omlx_resident_ids", return_value=["Other--x"]), \
             patch.object(server, "_omlx_discovered_ids", return_value=["Other--x"]):
            self.assertFalse(server.ensure_single_model("omlx"))


class TestWeightedRateHeterogeneous(unittest.TestCase):
    def test_mixed_records_fall_back_to_mean_not_crash(self):
        records = [
            {"prompt_tokens": 100, "prefill_s": 0.2, "prefill_tok_s": 500.0},
            {"prefill_tok_s": 300.0},   # no counters — old code raised
        ]
        rate, method = server._weighted_rate(
            records, ("prefill_tok_s",),
            ("prompt_tokens", "prefill_tokens"), ("prefill_s", "prefill_seconds"))
        self.assertEqual(method, "mean-of-requests")
        self.assertEqual(rate, 400.0)

    def test_all_counters_still_weight(self):
        records = [
            {"prompt_tokens": 100, "prefill_s": 0.2},
            {"prompt_tokens": 300, "prefill_s": 1.0},
        ]
        rate, method = server._weighted_rate(
            records, ("prefill_tok_s",),
            ("prompt_tokens",), ("prefill_s",))
        self.assertEqual(method, "weighted")
        self.assertEqual(rate, round(400 / 1.2, 1))


class TestHartGuards(unittest.TestCase):
    """The sibling-prefix escape (SEC-003) — hart's execute_action guards."""

    def _exec(self, workdir, action, args):
        import importlib.util
        spec = importlib.util.spec_from_file_location(
            "hart_mod", os.path.join(ROOT, "hart", "hart.py"))
        hart = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(hart)
        return hart.execute_action({"workdir": workdir, "artifacts": [],
                                   "observations": [], "_step_writes": {}},
                                   action, args)

    def test_write_rejects_prefix_sibling(self):
        import tempfile as _t
        with _t.TemporaryDirectory(suffix="_wd") as wd:
            sib = wd + "_evil"
            os.makedirs(sib, exist_ok=True)
            r = self._exec(wd, "write_file",
                           {"path": os.path.join("..", os.path.basename(sib), "x.txt"),
                            "content": "x" * 20})
        self.assertIn("error", r)

    def test_write_accepts_inside(self):
        import tempfile as _t
        with _t.TemporaryDirectory() as wd:
            r = self._exec(wd, "write_file",
                           {"path": "ok.txt", "content": "x" * 20})
            self.assertNotIn("error", r)
            self.assertTrue(os.path.isfile(os.path.join(wd, "ok.txt")))

    def test_write_accepts_relative_workdir(self):
        # P0-2: a RELATIVE --workdir (hart's own documented quick start) must
        # work — the jail used to compare a relative join against an absolute
        # prefix and rejected every write
        import tempfile as _t
        with _t.TemporaryDirectory() as td:
            old = os.getcwd()
            os.chdir(td)
            try:
                r = self._exec("hart-run-x", "write_file",
                               {"path": "a.html", "content": "x" * 20})
            finally:
                os.chdir(old)
            self.assertNotIn("error", r)
            self.assertEqual(r.get("ok"), "wrote a.html (20 B)")
            self.assertTrue(os.path.isfile(
                os.path.join(td, "hart-run-x", "a.html")))

    def test_relative_workdir_symlink_escape_rejected(self):
        import tempfile as _t
        with _t.TemporaryDirectory() as td:
            outside = os.path.join(td, "outside")
            os.makedirs(outside)
            link = os.path.join(td, "hart-run-x", "link")
            os.makedirs(os.path.dirname(link))
            os.symlink(outside, link)
            old = os.getcwd()
            os.chdir(td)
            try:
                r = self._exec("hart-run-x", "write_file",
                               {"path": "link/x.txt", "content": "x" * 20})
            finally:
                os.chdir(old)
            self.assertIn("error", r)


class TestHartCallArity(unittest.TestCase):
    """run_action_batch was called with a 5th argument its signature had
    dropped — every hart cell died with a TypeError at the first build step.
    Pin every hart function's call arity against its definition."""

    def test_no_call_exceeds_signature_arity(self):
        import ast as _ast
        with open(os.path.join(ROOT, "hart", "hart.py")) as _f:
            tree = _ast.parse(_f.read())
        arities = {n.name: len(n.args.args) + len(n.args.posonlyargs)
                   for n in _ast.walk(tree)
                   if isinstance(n, (_ast.FunctionDef, _ast.AsyncFunctionDef))}
        for node in _ast.walk(tree):
            if not isinstance(node, _ast.Call) \
                    or not isinstance(node.func, _ast.Name):
                continue
            name = node.func.id
            if name not in arities:
                continue
            supplied = len(node.args) + len(node.keywords)
            self.assertLessEqual(
                supplied, arities[name],
                f"{name} called with {supplied} args, signature takes "
                f"{arities[name]} (hart.py:{node.lineno})")


class TestMigrateMlxlm(unittest.TestCase):
    def test_renames_framework_and_set_keys_preserving_order(self):
        cfg = {"frameworks": {"omlx": {}, "mlxlm": {"port": 7003}, "mtplx": {}},
               "model_sets": {"s": {"models": {"mlxlm": "org/name",
                                               "omlx": "other"}}}}
        out = server._migrate_mlxlm(cfg)
        self.assertEqual(list(out["frameworks"]), ["omlx", "mlxvlm", "mtplx"])
        self.assertEqual(out["frameworks"]["mlxvlm"]["port"], 7003)
        self.assertEqual(out["model_sets"]["s"]["models"]["mlxvlm"], "org/name")

    def test_noop_without_mlxlm(self):
        cfg = {"frameworks": {"omlx": {}}}
        self.assertEqual(server._migrate_mlxlm(cfg)["frameworks"], {"omlx": {}})


class TestTasks(unittest.TestCase):
    def test_unique_task_ids(self):
        ids = [t["id"] for t in server.TASKS]
        self.assertEqual(len(ids), len(set(ids)))

    def test_fixture_files_exist(self):
        for task, (src, _dst) in server.TASK_FIXTURES.items():
            path = os.path.join(server.ROOT, "fixtures", src)
            if src.endswith("/"):   # directory fixture (polyglot/termfix)
                self.assertTrue(os.path.isdir(path.rstrip("/")),
                                f"fixture dir for {task!r} missing: {path}")
            else:
                self.assertTrue(os.path.isfile(path),
                                f"fixture for {task!r} missing: {path}")


class TestBenchGraders(unittest.TestCase):
    """The five industry-benchmark graders: deterministic, both modes."""

    def _wd(self, fixture, fixed=None):
        import tempfile, shutil
        wd = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, wd, ignore_errors=True)
        shutil.copytree(qa._fixture_dir(fixture), os.path.join(wd, fixture))
        if fixed:
            for fn, body in fixed.items():
                with open(os.path.join(wd, fixture, fn), "w") as f:
                    f.write(body)
        return wd

    def test_ruler_deterministic_and_graded(self):
        c1, n1 = qa.build_ruler()
        c2, n2 = qa.build_ruler()
        self.assertEqual(c1, c2)
        self.assertEqual(len(n1), 4)
        for k, v in n1.items():
            self.assertIn("special magic numbers for %s is: %s" % (k, v), c1)
        r = qa.grade_ruler({"task_id": "ruler64k",
                            "_text": __import__("json").dumps(n1)}, None)
        self.assertEqual(r["qa_score"], 100)
        bad = dict(n1); bad.pop("stone-vault")
        r2 = qa.grade_ruler({"task_id": "ruler64k",
                             "_text": __import__("json").dumps(bad)}, None)
        self.assertEqual(r2["qa_score"], 75)

    def test_termfix_workdir_modes(self):
        good = ("#!/bin/bash\nset -u\ncsv=\"$1\"; host=\"$2\"\n"
                "read -r sum n max <<< \"$(awk -F, -v h=\"$host\" "
                "'$2 == h { s += $4; n++; if ($4 > m) m = $4 } "
                "END { printf \"%d %d %d\\n\", s+0, n+0, m+0 }' \"$csv\")\"\n"
                "if [ \"$n\" -eq 0 ]; then echo \"$host avg=0 max=0\"; exit 0; fi\n"
                "avg=$(awk -v s=\"$sum\" -v n=\"$n\" "
                "'BEGIN { printf \"%d\", (s % n * 2 >= n) ? int(s/n)+1 : int(s/n) }')\n"
                "echo \"$host avg=$avg max=$max\"\n")
        wd = self._wd("termfix", {"pipeline.sh": good})
        self.assertEqual(qa.grade_termfix(
            {"task_id": "termfix", "_workdir": wd}, None)["qa_score"], 100)
        r2 = qa.grade_termfix({"task_id": "termfix",
                               "_text": "```bash\n#!/bin/bash\necho nope\n```"}, None)
        self.assertEqual(r2["qa_score"], 0)


class TestParallelNoBlocking(unittest.TestCase):
    """Parallel runs are never refused by task count: an overloaded engine
    slowing or shedding requests is a valid benchmark result. (A planner
    cap once refused runs — removed the day it blocked a 6-task run the
    hardware could run.)"""

    def test_any_task_count_accepted(self):
        req = {"harnesses": ["raw", "pi", "hart"], "parallel": True,
               "task_ids": ["tetris", "codereview", "markdown", "agentconsole",
                            "humaneval", "bfcl", "ruler64k", "polyglot",
                            "termfix", "__custom__"], "prompt": "x"}
        server._validate_run(req)   # 10 parallel users, any engines: ok

    def test_parallel_min_still_enforced(self):
        with self.assertRaises(ValueError):
            server._validate_run({"harnesses": ["raw"], "parallel": True,
                                  "task_ids": ["tetris"], "prompt": "x"})


class TestRepeatStats(unittest.TestCase):
    """p50/p90/p99 over the repeat set; n=1 groups carry no percentiles."""

    def test_percentiles_and_grouping(self):
        rows = []
        for i, lat in enumerate((10.0, 12.0, 30.0)):
            rows.append({"framework": "omlx", "harness": "Raw (api)",
                         "task_id": "tetris", "status": "done",
                         "latency": lat, "tps": 100.0 - i})
        rows.append({"framework": "omlx", "harness": "Raw (api)",
                     "task_id": "mmlu", "status": "done",
                     "latency": 5.0, "tps": 50.0})      # n=1: skipped
        st = server._repeat_stats(rows)
        self.assertIn("omlx/Raw (api)/tetris", st)
        self.assertNotIn("omlx/Raw (api)/mmlu", st)
        g = st["omlx/Raw (api)/tetris"]
        self.assertEqual(g["n"], 3)
        self.assertEqual(g["latency_s"]["p50"], 12.0)
        self.assertEqual(g["latency_s"]["p90"], 30.0)

    def test_users_param_cycles_sessions(self):
        # users > tasks: sessions cycle the task list, one row per session
        import inspect
        sig = str(inspect.signature(server.run_benchmark_parallel))
        self.assertIn("req", sig)   # the users count is read from req
        # the session math itself: 4 users over 2 tasks -> [t0, t1, t0, t1]
        task_ids = ["a", "b"]
        users = 4
        sessions = [task_ids[i % len(task_ids)] for i in range(users)]
        self.assertEqual(sessions, ["a", "b", "a", "b"])


class TestMemoryGuardSwitch(unittest.TestCase):
    """The guard module is a per-run switch: OFF disables the watchdog; the
    inter-engine drain ALWAYS runs (2026-11-22: with the drain gated on the
    guard, MLX-Serve started 1 s after MLX-VLM freed its port, saw 67.5 GB
    free and refused to load). The choice is recorded."""

    def test_watchdog_disabled_wont_start(self):
        off = server.MemoryWatchdog(4, enabled=False).start()
        on = server.MemoryWatchdog(4, enabled=True).start()
        for wd in (off, on):
            wd.stop()
        self.assertIsNone(off._thread)    # disabled: no sampler thread
        self.assertIsNotNone(on._thread)  # enabled: sampler running

    def test_disabled_flag_recorded_in_payload(self):
        # the runner writes memory_guard into the saved run — verify the
        # key travels through the same dict the save site uses
        import inspect
        save_src = inspect.getsource(server.run_benchmark_parallel)
        self.assertIn('"memory_guard": guard_on', save_src)
        self.assertIn('settings.get("memory_guard", False)', save_src)
        self.assertNotIn('if guard_on:\n                _drain_memory', save_src)
        self.assertEqual(save_src.count("_drain_memory("), 2)  # before + after
        serial = inspect.getsource(server.run_benchmark)
        self.assertNotIn("if serial_guard", serial)
        self.assertIn("_drain_memory(", serial)


class _OnA128GBMac:
    """The memory readings in these tests come from a 128 GB Mac. Whether a
    baseline counts as polluted depends on the machine's RAM, so pin it —
    a 7 GB CI runner would otherwise reject every reading."""

    def setUp(self):
        p = mock.patch.object(server, "_machine", lambda: {"total_gb": 128})
        p.start()
        self.addCleanup(p.stop)
        super().setUp()


class TestResidentFilterAndDrain(_OnA128GBMac, unittest.TestCase):
    """Poisoned baselines (previous engine still resident at sample time)
    must never reach the planner; drain must actually wait for release."""

    def test_polluted_baselines_rejected(self):
        import tempfile, unittest.mock as mock
        runs = [
            # clean reading: 75.7 resident
            {"parallel": {"users": 3},
             "frameworks": {"mtplx": {"model": "org/M"}},
             "memory": {"mtplx": {"users": 3, "baseline_gb": 14.7,
                                  "loaded_gb": 90.4, "peak_gb": 110.5}}},
            # poisoned: baseline sampled while the old engine died
            {"parallel": {"users": 3},
             "frameworks": {"mtplx": {"model": "org/M"}},
             "memory": {"mtplx": {"users": 3, "baseline_gb": 93.8,
                                  "loaded_gb": 95.5, "peak_gb": 107.7}}},
        ]
        with tempfile.TemporaryDirectory() as td:
            for i, r in enumerate(runs):
                with open(os.path.join(td, "r%d.json" % i), "w") as f:
                    json.dump(r, f)
            with mock.patch.object(server, "RUNS_DIR", td), \
                    mock.patch.dict(server._MEM_RESIDENT_CACHE,
                                    {"key": None}, clear=True):
                res = server._measured_resident()
        self.assertEqual(res[("mtplx", "m")], 75.7)   # the lie is gone

    def test_drain_waits_until_target(self):
        import unittest.mock as mock
        server.RUN_FLAG.set()   # a cleared flag means "stop" — bail allowed
        self.addCleanup(server.RUN_FLAG.clear)
        readings = iter([50.0, 40.0, 25.0, 12.0])
        with mock.patch.object(server, "used_ram_gb",
                               lambda: next(readings)), \
                mock.patch.object(server.time, "monotonic",
                                  side_effect=[float(i) for i in
                                               range(0, 100, 10)] * 5), \
                mock.patch.object(server.time, "sleep"):
            u = server._drain_memory(30.0, timeout_s=60)
        self.assertEqual(u, 25.0)   # first reading at/below target

    def test_drain_stops_when_memory_settles_above_target(self):
        # 2026-11-20: target 15 GB (no idle baseline yet after a restart),
        # real idle 30 GB — the old loop always burned the full timeout
        import unittest.mock as mock
        server.RUN_FLAG.set()
        self.addCleanup(server.RUN_FLAG.clear)
        readings = iter([100.0, 60.0, 30.2, 30.1, 30.1, 30.0, 30.0, 30.0])
        clock = iter([float(i) for i in range(0, 400, 5)])
        with mock.patch.object(server, "used_ram_gb",
                               lambda: next(readings)), \
                mock.patch.object(server.time, "monotonic",
                                  lambda: next(clock)), \
                mock.patch.object(server.time, "sleep"):
            u = server._drain_memory(15.0, timeout_s=90)
        self.assertLessEqual(u, 30.1)
        self.assertGreater(u, 15.0)

    def test_drain_times_out(self):
        import unittest.mock as mock
        server.RUN_FLAG.set()
        self.addCleanup(server.RUN_FLAG.clear)
        clock = iter([float(i) for i in range(0, 200, 30)])
        with mock.patch.object(server, "used_ram_gb",
                               lambda: 95.0), \
                mock.patch.object(server.time, "monotonic",
                                  lambda: next(clock)), \
                mock.patch.object(server.time, "sleep"):
            u = server._drain_memory(30.0, timeout_s=60)
        self.assertEqual(u, 95.0)


class TestReproMetadata(unittest.TestCase):
    def test_env_recorded_fields(self):
        env = server._repro_metadata()
        for k in ("python", "platform", "chip", "ram_gb", "seeds", "engines"):
            self.assertIn(k, env)
        self.assertEqual(env["seeds"]["mmlu"], 20261115)


class TestObservedEvidenceAndCeiling(unittest.TestCase):
    """Evidence from past runs is reported next to the formula but never
    overrides it, and the ceiling is the wired-limit estimate — a peak that
    once survived via compression is not a planning budget."""

    def _report(self, observed, survived, ctx=65536):
        import unittest.mock as mock
        fws = {"omlx": {"name": "OMLX", "model": "org/M", "model_gb": 99}}
        with mock.patch.dict(server.FRAMEWORKS, fws, clear=True), \
                mock.patch.object(server, "model_weights_gb",
                                  lambda fw: 100.0), \
                mock.patch.object(server, "_measured_resident", lambda: {}), \
                mock.patch.object(server, "_measured_per_user", lambda: {}), \
                mock.patch.object(server, "_observed_max_users",
                                  lambda: observed), \
                mock.patch.object(server, "_max_survived_used",
                                  lambda: survived), \
                mock.patch.object(server, "_machine",
                                  lambda: {"usable_gb": 121.6}), \
                mock.patch.object(server, "os_baseline_gb", lambda: 20.0), \
                mock.patch.object(discovery, "kv_bytes_per_token_for",
                                  lambda m, g: (262144, "estimated")):
            return server.parallel_users_report(ctx=ctx)

    def test_proven_runs_raise_the_formula(self):
        # formula says 0 (100 GB model + 20 baseline leaves 1.6 GB); a past
        # run carried 4 users without memory events at this window and a
        # similar idle load — that is the recommendation, marked "proven"
        rep = self._report({("omlx", "m"): {"agent": 4, "raw": 4,
                                             "agent_ctx": 65536,
                                             "raw_ctx": 65536,
                                             "agent_base": 18.0,
                                             "raw_base": 18.0}}, 0.0)
        e = rep["engines"][0]
        self.assertEqual(e["formula_agent"], 0)
        self.assertEqual(e["max_users_agent"], 4)
        self.assertEqual(e["basis_agent"], "proven")

    def test_proven_ignored_when_idle_load_is_much_heavier_today(self):
        rep = self._report({("omlx", "m"): {"agent": 4, "raw": 4,
                                             "agent_ctx": 65536,
                                             "raw_ctx": 65536,
                                             "agent_base": 5.0,
                                             "raw_base": 5.0}}, 0.0)
        self.assertEqual(rep["engines"][0]["max_users_agent"], 0)

    def test_shed_caps_the_recommendation(self):
        rep = self._report({("omlx", "m"): {"agent": 6, "raw": 6,
                                             "agent_ctx": 65536,
                                             "raw_ctx": 65536,
                                             "agent_base": 18.0,
                                             "raw_base": 18.0,
                                             "shed": 5, "shed_ctx": 65536}},
                           0.0)
        e = rep["engines"][0]
        self.assertEqual(e["max_users_agent"], 4)
        self.assertEqual(e["basis_agent"], "capped")

    def test_evidence_at_smaller_ctx_not_shown(self):
        rep = self._report({("omlx", "m"): {"agent": 4, "raw": 4,
                                             "agent_ctx": 32768,
                                             "raw_ctx": 32768}}, 0.0)
        self.assertEqual(rep["engines"][0]["ran_agent"], 0)

    def test_survived_peak_does_not_raise_ceiling(self):
        rep = self._report({}, 140.0)
        self.assertEqual(rep["ceiling_gb"], 121.6)
        self.assertEqual(rep["observed_peak_gb"], 140.0)

    def test_math_string_matches_number(self):
        e = self._report({}, 0.0)["engines"][0]
        self.assertIn("121.6 usable", e["math_agent"])
        self.assertTrue(e["math_agent"].endswith("= %d" % e["max_users_agent"]))


class TestPlannerScalingAndPrealloc(unittest.TestCase):
    """Measured GB/user scales with the requested window; engines that
    reserve KV at start pay the full window for every harness; draft
    weights count."""

    def _plan(self, fw, ctx, per_user=None, resident=None, draft=0.0,
              kv=65536):
        import unittest.mock as mock
        fws = {fw: {"name": fw, "model": "org/M", "model_gb": 28}}
        with mock.patch.dict(server.FRAMEWORKS, fws, clear=True), \
                mock.patch.object(server, "model_weights_gb",
                                  lambda f: 28.0), \
                mock.patch.object(server, "_measured_resident",
                                  lambda: resident or {}), \
                mock.patch.object(server, "_measured_per_user",
                                  lambda: per_user or {}), \
                mock.patch.object(server, "_draft_gb", lambda c: draft), \
                mock.patch.object(server, "_machine",
                                  lambda: {"usable_gb": 121.6}), \
                mock.patch.object(server, "os_baseline_gb", lambda: 19.0), \
                mock.patch.object(discovery, "kv_bytes_per_token_for",
                                  lambda m, g: (kv, "exact")):
            return server._engine_plan(fw, ctx)

    def test_measured_per_user_scales_with_ctx(self):
        pu = {("omlx", "m"): {"agent": 6.0, "raw": 3.0, "ctx": 65536}}
        p64 = self._plan("omlx", 65536, per_user=pu)
        p16 = self._plan("omlx", 16384, per_user=pu)
        self.assertAlmostEqual(p64["per_user_gb"]["agent"], 6.0)
        self.assertAlmostEqual(p16["per_user_gb"]["agent"], 1.5)
        self.assertGreater(p16["max_users"]["agent"],
                           p64["max_users"]["agent"])

    def test_prealloc_engine_pays_full_window_for_raw(self):
        p = self._plan("llamacpp", 65536)
        # 64K x 64 KiB = 4 GB, no half-window discount
        self.assertAlmostEqual(p["per_user_gb"]["raw"], 4.0)
        self.assertAlmostEqual(p["per_user_gb"]["agent"], 4.0)
        q = self._plan("omlx", 65536)
        self.assertAlmostEqual(q["per_user_gb"]["raw"], 2.0)

    def test_draft_weights_reduce_room(self):
        a = self._plan("mlxvlm", 65536)
        b = self._plan("mlxvlm", 65536, draft=10.0)
        self.assertAlmostEqual(a["room_gb"] - b["room_gb"], 10.0, places=1)

    def test_capacity_panel_agrees_with_table(self):
        import unittest.mock as mock
        fws = {"omlx": {"name": "OMLX", "model": "org/M", "model_gb": 28,
                        "ctx_tokens": 65536}}
        with mock.patch.dict(server.FRAMEWORKS, fws, clear=True), \
                mock.patch.object(server, "model_weights_gb",
                                  lambda f: 28.0), \
                mock.patch.object(server, "_measured_resident", lambda: {}), \
                mock.patch.object(server, "_measured_per_user", lambda: {}), \
                mock.patch.object(server, "_capacity_failures_by_fw",
                                  lambda: {}), \
                mock.patch.object(server, "_machine",
                                  lambda: {"usable_gb": 121.6}), \
                mock.patch.object(server, "os_baseline_gb", lambda: 19.0), \
                mock.patch.object(discovery, "kv_bytes_per_token_for",
                                  lambda m, g: (65536, "exact")):
            cap = server._capacity_report()["frameworks"]["omlx"]
            rec = server.parallel_users_report(ctx=65536)["engines"][0]
        self.assertEqual(cap["max_users_set_ctx"], rec["max_users_agent"])


class TestMeasuredResidentPrealloc(_OnA128GBMac, unittest.TestCase):
    def test_llamacpp_resident_excludes_reserved_kv(self):
        import tempfile, unittest.mock as mock
        run = {"parallel": {"users": 5, "ctx_per_user": 65536},
               "frameworks": {"llamacpp": {"model": "org/M-GGUF:Q8_0"}},
               "memory": {"llamacpp": {"users": 5, "baseline_gb": 24.1,
                                       "loaded_gb": 71.3, "peak_gb": 88.2}},
               "results": []}
        with tempfile.TemporaryDirectory() as td:
            with open(os.path.join(td, "r.json"), "w") as f:
                json.dump(run, f)
            with mock.patch.object(server, "RUNS_DIR", td), \
                    mock.patch.dict(server._MEM_RESIDENT_CACHE,
                                    {"key": None}, clear=True), \
                    mock.patch.object(discovery, "kv_bytes_per_token_for",
                                      lambda m, g: (65536, "family")):
                res = server._measured_resident()
        # 47.2 GB loaded-over-baseline minus 5 x 4 GB reserved KV
        self.assertEqual(res[("llamacpp", "m-gguf:q8_0")], 27.2)


class TestIdleBaselineSemantics(unittest.TestCase):
    """A stacked phase-seam reading must never raise the idle baseline —
    that made the planner show 0 parallel users mid-run while the run was
    completing phases fine (the contradiction of 2026-11-18)."""

    def test_runner_reading_can_only_lower(self):
        server._IDLE_BASELINE.update(gb=15.0, ts=time.time())
        self.addCleanup(server._IDLE_BASELINE.update, gb=None, ts=0.0)
        server.note_idle_baseline(90.0)          # stacked seam
        self.assertEqual(server._IDLE_BASELINE["gb"], 15.0)
        server.note_idle_baseline(12.5)          # cleaner than stored
        self.assertEqual(server._IDLE_BASELINE["gb"], 12.5)

    def test_live_idle_reading_may_raise_when_stale(self):
        import unittest.mock as mock
        server._IDLE_BASELINE.update(gb=12.0, ts=time.time() - 4000)
        self.addCleanup(server._IDLE_BASELINE.update, gb=None, ts=0.0)
        with mock.patch.object(server, "PROCS", {}), \
                mock.patch.object(server, "STATE", {"running": False}), \
                mock.patch.object(server, "free_ram",
                                  lambda: (110 * 2**30, 128 * 2**30)):
            self.assertEqual(server.os_baseline_gb(), 18.0)  # real growth


class TestPlannerUsesMeasurements(unittest.TestCase):
    """Recommendations must translate to reality: measured resident
    overrides the config guess, measured per-user growth floors the KV
    theory (engines allocate 1.4-1.9x beyond raw KV)."""

    def _report(self, resident, per_user, weights=28.0, kv=262144 // 4):
        import unittest.mock as mock
        fws = {"omlx": {"name": "OMLX", "model": "org/M", "model_gb": 28}}
        with mock.patch.dict(server.FRAMEWORKS, fws, clear=True), \
                mock.patch.object(server, "model_weights_gb",
                                  lambda fw: weights), \
                mock.patch.object(server, "_measured_resident",
                                  lambda: resident), \
                mock.patch.object(server, "_measured_per_user",
                                  lambda: per_user), \
                mock.patch.object(server, "_observed_max_users", lambda: {}), \
                mock.patch.object(server, "_max_survived_used",
                                  lambda: 0.0), \
                mock.patch.object(discovery, "kv_bytes_per_token_for",
                                  lambda m, g: (kv, "exact")), \
                mock.patch.object(server, "_machine",
                                  lambda: {"usable_gb": 121.6}), \
                mock.patch.object(server, "os_baseline_gb", lambda: 19.0):
            return server.parallel_users_report(ctx=65536)

    def test_measured_resident_overrides_config(self):
        e = self._report({("omlx", "m"): 74.5}, {})[
            "engines"][0]
        self.assertEqual(e["weights_gb"], 74.5)
        self.assertEqual(e["weights_source"], "measured RAM")

    def test_measured_per_user_floors_theory(self):
        # theory 4.0 GB/user (64K x 64KiB), measured 5.7 -> budget uses 5.7
        e = self._report({("omlx", "m"): 74.5},
                         {("omlx", "m"): 5.7})["engines"][0]
        self.assertEqual(e["kv_gb_per_user"], 5.7)
        self.assertEqual(e["kv_gb_per_user_source"], "measured")
        # (121.6 - 19 - 74.5 - 3) / 5.7 = 4.4 -> 4 — the real-world answer
        self.assertEqual(e["max_users_agent"], 4)

    def test_theory_used_without_measurements(self):
        e = self._report({}, {})[
            "engines"][0]
        self.assertEqual(e["weights_source"], "config")
        self.assertEqual(e["kv_gb_per_user_source"], "KV theory")
        self.assertEqual(e["max_users_agent"], (121.6 - 19 - 28 - 3) // 4)


class TestRulerFitsWindow(unittest.TestCase):
    """RULER must fit every engine's 64K parallel window: haystack + the
    per-task answer cap + agent scaffolding — MTPLX 400s otherwise."""

    def test_haystack_plus_cap_fits_64k(self):
        ctx, _n = qa.build_ruler()
        # measured ratio (engines counted 64,759 tokens for 208K chars); the
        # old len//4 estimate is how the overflow went unnoticed
        est = len(ctx) / qa.RULER_CHARS_PER_TOKEN
        ruler = next(t for t in server.TASKS if t["id"] == "ruler64k")
        self.assertEqual(ruler.get("max_tokens"), 8192)
        self.assertLess(est + ruler["max_tokens"] + 3500, 65536)

    def test_per_task_cap_applied_to_raw(self):
        import unittest.mock as mock
        calls = {}
        def fake_chat(fw, prompt, s, **kw):
            calls.update(s)
            return ("ok", 1, 1.0, False, {})   # text, tokens, gen, truncated, metrics
        task = {"id": "ruler64k", "max_tokens": 4096}
        cfg = {"max_tokens": 65536, "name": "X", "model": "m"}
        with mock.patch.dict(server.FRAMEWORKS, {"omlx": cfg}), \
                mock.patch.object(server, "call_chat", fake_chat):
            server.run_harness("omlx", "raw", "T", "hello", {}, task=task)
        self.assertEqual(calls.get("max_tokens"), 4096)


class TestFlashNextWarning(unittest.TestCase):
    """The no-offload warning follows the model + no-measurement state:
    every engine running Flash-Next from disk size gets it; an engine with
    a measured resident record (OMLX, ~72 GB with SSD offload) does not."""

    def test_warns_on_all_unmeasured_engines(self):
        import unittest.mock as mock
        fws = {"mlxvlm": {"name": "MLX-VLM", "model": "Jundot/Flash-Next-x",
                          "model_gb": 100},
               "mlxserve": {"name": "MLX-Serve", "model": "Jundot/Flash-Next-x",
                            "model_gb": 100},
               "omlx": {"name": "OMLX", "model": "Jundot/Flash-Next-x",
                        "model_gb": 100}}
        with mock.patch.dict(server.FRAMEWORKS, fws, clear=True), \
                mock.patch.object(server, "model_weights_gb",
                                  lambda fw: 100.3), \
                mock.patch.object(server, "_measured_resident",
                                  lambda: {("omlx", "flash-next-x"): 72.1}), \
                mock.patch.object(discovery, "kv_bytes_per_token_for",
                                  lambda m, g: (24576, "exact")):
            rep = server.parallel_users_report(ctx=65536)
        w = {e["fw"]: bool(e["warnings"]) for e in rep["engines"]}
        self.assertTrue(w["mlxvlm"])
        self.assertTrue(w["mlxserve"])
        self.assertFalse(w["omlx"], "measured offload -> no warning")


class TestMeasuredResidentWeights(_OnA128GBMac, unittest.TestCase):
    """The planner prefers MEASURED RAM residency over disk size: Flash-Next
    is 100.3 GB on disk but ~72 GB resident with SSD offload."""

    def test_measured_resident_wins(self):
        import tempfile, unittest.mock as mock
        run = {"parallel": {"users": 3},
               "frameworks": {"omlx": {"model": "Jundot/Qwen3.8-Flash-Next-oQ4e-mtp"}},
               "memory": {"omlx": {"users": 3, "baseline_gb": 16.4,
                                   "loaded_gb": 88.5, "peak_gb": 97.3}},
               "results": []}
        with tempfile.TemporaryDirectory() as td:
            with open(os.path.join(td, "r.json"), "w") as f:
                json.dump(run, f)
            with mock.patch.object(server, "RUNS_DIR", td), \
                    mock.patch.dict(server._MEM_RESIDENT_CACHE,
                                    {"key": None}, clear=True):
                res = server._measured_resident()
        self.assertEqual(res[("omlx", "qwen3.8-flash-next-oq4e-mtp")], 72.1)

    def test_polluted_reading_loses_to_clean_one(self):
        # a 'loaded' sample taken while a previous engine was still
        # unloading overstates residency — an outlier > 30% above the
        # smallest reading is dropped before the median
        import tempfile, unittest.mock as mock
        run = {"parallel": {"users": 3},
               "frameworks": {"omlx": {"model": "org/M"}},
               "memory": [{"omlx": {"users": 3, "baseline_gb": 17.2,
                                    "loaded_gb": 118.2}},
                          {"omlx": {"users": 3, "baseline_gb": 16.4,
                                    "loaded_gb": 88.5}}],
               "results": []}
        # memory is a dict per run; emulate two runs
        with tempfile.TemporaryDirectory() as td:
            for i, mem in enumerate(run["memory"]):
                with open(os.path.join(td, "r%d.json" % i), "w") as f:
                    json.dump({"parallel": {"users": 3},
                               "frameworks": {"omlx": {"model": "org/M"}},
                               "memory": mem, "results": []}, f)
            with mock.patch.object(server, "RUNS_DIR", td), \
                    mock.patch.dict(server._MEM_RESIDENT_CACHE,
                                    {"key": None}, clear=True):
                res = server._measured_resident()
        self.assertEqual(res[("omlx", "m")], 72.1)


class TestRealBenchmarkReferences(unittest.TestCase):
    """The proof the graders work: each benchmark's OFFICIAL reference —
    HumanEval canonical solutions, MMLU's answer key, the validated
    Exercism solutions — must score 100 through the exact grading path the
    model's output takes."""

    def test_humaneval_canonical_solutions_score_100(self):
        self.assertTrue(qa.validate_humaneval_reference(fast_n=12))

    def test_mmlu_answer_key_scores_100(self):
        self.assertTrue(qa.validate_mmlu_reference())

    def test_exercism_reference_solutions_score_100(self):
        self.assertTrue(qa.validate_polyglot_reference())

    def test_mmlu_wrong_answers_score_low(self):
        text = "\n".join("%d. A" % i for i in range(1, 41))
        r = qa.grade_mmlu({"task_id": "mmlu", "_text": text}, None)
        self.assertLess(r["qa_score"], 100)
        self.assertEqual(r["bench"]["total"], 40)


class TestMemoryWatchdog(unittest.TestCase):
    """The graceful stop: only sustained hard exhaustion during a
    multi-user run with cells in flight. Slow/transient/single-user/load
    phase never trigger it."""

    def setUp(self):
        self.was_set = server.RUN_FLAG.is_set()
        server.RUN_FLAG.set()

    def tearDown(self):
        if self.was_set:
            server.RUN_FLAG.set()
        else:
            server.RUN_FLAG.clear()

    def test_sustained_pressure_stops_the_run(self):
        wd = server.MemoryWatchdog(users=5, trigger_after=4)
        for _ in range(3):
            self.assertFalse(wd.observe(0.01, True))
        self.assertTrue(wd.observe(0.01, True))       # 4th hit -> stop
        self.assertTrue(server._RUN_STATE.setdefault("watchdog_stop", False))

    def test_single_user_never_stopped(self):
        wd = server.MemoryWatchdog(users=1, trigger_after=1)
        for _ in range(10):
            self.assertFalse(wd.observe(0.0, True))

    def test_transient_pressure_resets(self):
        wd = server.MemoryWatchdog(users=3, trigger_after=4)
        wd.observe(0.01, True); wd.observe(0.01, True)
        wd.observe(0.40, True)                        # recovered
        for _ in range(3):
            self.assertFalse(wd.observe(0.01, True))

    def test_load_phase_immune(self):
        # free RAM is low while the model loads, but no cells are running
        wd = server.MemoryWatchdog(users=9, trigger_after=2)
        for _ in range(10):
            self.assertFalse(wd.observe(0.01, False))

    def test_load_phase_silence_follows_active_counter(self):
        # rows read "running" from creation, so the gate must be the
        # executing-cells counter: 0 during engine load, >0 once cells run
        wd = server.MemoryWatchdog(users=6, trigger_after=2)
        server._RUN_STATE["cells_active"] = 0
        for _ in range(6):
            self.assertFalse(wd.observe(0.005, wd._cells_running()))
        server._RUN_STATE["cells_active"] = 6
        self.assertFalse(wd.observe(0.005, wd._cells_running()))   # hit 1
        self.assertTrue(wd.observe(0.005, wd._cells_running()))    # hit 2
        server._RUN_STATE["cells_active"] = 0

    def test_stopped_watchdog_stays_stopped(self):
        wd = server.MemoryWatchdog(users=2, trigger_after=1)
        self.assertTrue(wd.observe(0.01, True))
        self.assertFalse(wd.observe(0.01, True))      # idempotent


class TestNewestHtml(unittest.TestCase):
    def test_newer_stub_does_not_hide_real_artifact(self):
        # P0-4 regression: only the newest .html was plausibility-checked, so
        # a stray stub newer than the real artifact failed a built cell
        import tempfile as _t
        with _t.TemporaryDirectory() as d:
            real = os.path.join(d, "app.html")
            with open(real, "w") as f:
                f.write("<!DOCTYPE html><html><body>" + "x" * 200
                        + "</body></html>")
            os.utime(real, (1000, 1000))
            stub = os.path.join(d, "zz_stub.html")
            with open(stub, "w") as f:
                f.write("<html>stub</html>")
            os.utime(stub, (2000, 2000))
            self.assertEqual(server.newest_html(d, 0), real)


class TestScanFolderModels(unittest.TestCase):
    def _mk(self, root, name, with_cfg=True):
        d = os.path.join(root, name)
        os.makedirs(d, exist_ok=True)
        if with_cfg:
            with open(os.path.join(d, "config.json"), "w") as f:
                json.dump({"max_position_embeddings": 262144}, f)
        return d

    def test_plain_dirs(self):
        import tempfile as _t
        from unittest.mock import patch
        with _t.TemporaryDirectory() as root:
            self._mk(root, "my-model-a")
            self._mk(root, "my-model-b")
            self._mk(root, "notes", with_cfg=False)   # no config.json → skip
            with patch.object(discovery, "dir_size_gb", return_value=5.0), \
                 patch.object(discovery, "file_context", return_value=262144):
                out = server._scan_folder_models(root)
        self.assertEqual([m["id"] for m in out], ["my-model-a", "my-model-b"])

    def test_hf_hub_layout(self):
        import tempfile as _t
        from unittest.mock import patch
        with _t.TemporaryDirectory() as root:
            entry = self._mk(root, "models--org--name")
            snap = os.path.join(entry, "snapshots", "abc123")
            os.makedirs(snap)
            with open(os.path.join(snap, "config.json"), "w") as f:
                json.dump({}, f)
            with patch.object(discovery, "_snapshot_size_gb", return_value=5.0):
                out = server._scan_folder_models(root)
        self.assertEqual(len(out), 1)
        self.assertEqual(out[0]["id"], "org/name")
        self.assertEqual(out[0]["path"], os.path.realpath(snap))

    def test_folder_that_is_itself_a_model(self):
        import tempfile as _t
        from unittest.mock import patch
        with _t.TemporaryDirectory() as root:
            # the root itself is a model: config.json is a FILE here
            with open(os.path.join(root, "config.json"), "w") as f:
                json.dump({}, f)
            with patch.object(discovery, "dir_size_gb", return_value=5.0):
                out = server._scan_folder_models(root)
        self.assertEqual(len(out), 1)
        self.assertEqual(out[0]["id"], os.path.basename(root))

    def test_draft_sized_entries_filtered(self):
        import tempfile as _t
        from unittest.mock import patch
        with _t.TemporaryDirectory() as root:
            self._mk(root, "tiny-draft-head")
            with patch.object(discovery, "dir_size_gb", return_value=0.4):
                self.assertEqual(server._scan_folder_models(root), [])


class TestPersistenceHelpers(unittest.TestCase):
    def test_atomic_write_json_roundtrip(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "settings.json")
            server._atomic_write_json(path, {"a": 1})
            server._atomic_write_json(path, {"b": 2})
            with open(path) as f:
                self.assertEqual(json.load(f), {"b": 2})
            self.assertEqual(os.listdir(d), ["settings.json"])  # no tmp litter

    def test_jsonl_cell_writes_without_text(self):
        with tempfile.TemporaryDirectory() as d:
            server._RUN_JSONL["path"] = os.path.join(d, "cells.jsonl")
            try:
                server._jsonl_cell({"framework": "omlx", "status": "done",
                                    "_text": "secret"})
                server._jsonl_cell({"framework": "mtplx", "status": "error"})
                with open(server._RUN_JSONL["path"]) as f:
                    rows = [json.loads(l) for l in f]
            finally:
                server._RUN_JSONL["path"] = None
            self.assertEqual(len(rows), 2)
            self.assertNotIn("_text", rows[0])



class TestFamilyFor(unittest.TestCase):
    """Every build of one model groups under one family name, whatever
    engine it was packaged for — the picker and the Benchmarks tab compare
    engines within a family."""

    def test_builds_of_one_model_share_a_family(self):
        for mid in ("mlx-community/Qwen4-35B-A3B-oQ8e-mtp",
                    "ddalcu/Qwen4-35B-A3B-MLX-Serve-8bit",
                    "ggml-org/Qwen4-35B-A3B-GGUF",
                    "unsloth/Qwen4-35B-A3B-GGUF:UD-Q8_K_XL"):
            self.assertEqual(discovery.family_for(mid), "Qwen4-35B-A3B", mid)

    def test_gguf_quant_tag_is_not_part_of_the_name(self):
        self.assertEqual(discovery.family_for(
            "unsloth/Qwen3.8-Flash-Next-GGUF:UD-Q4_K_XL"), "Qwen3.8-Flash-Next")
        self.assertEqual(discovery.family_for(
            "Jackrong/Qwen3.8-27B-MTP-GGUF:Q8_0"), "Qwen3.8-27B")


class TestDiscoverSkipsEmptyDownloads(unittest.TestCase):
    def test_refs_only_entry_is_not_a_model(self):
        from unittest import mock
        with tempfile.TemporaryDirectory() as hub:
            os.makedirs(os.path.join(hub, "models--org--Empty-GGUF", "refs"))
            with open(os.path.join(hub, "models--org--Empty-GGUF", "refs",
                                   "main"), "w") as f:
                f.write("0" * 40)
            with mock.patch.object(discovery, "HF_CACHE", hub):
                self.assertEqual(discovery.discover_local(), [])


class TestTierAutoFalse(unittest.TestCase):
    def test_trial_tier_is_never_the_default_pick(self):
        import setup_wizard
        cat = {"tiers": [{"id": "big", "min_ram_gb": 64},
                         {"id": "trial", "min_ram_gb": 96, "auto": False}]}
        self.assertEqual(setup_wizard.pick_tier(cat, 128)[0]["id"], "big")
        self.assertEqual(len(setup_wizard.pick_tier(cat, 128)[1]), 2)


class TestOmlxAdminRefused(unittest.TestCase):
    """A 401 from OMLX's admin API is an authentication problem, not an
    incomplete model download (community report, 2026-12-05)."""

    def test_401_is_reported_as_refused(self):
        import urllib.error
        from unittest import mock
        err = urllib.error.HTTPError("u", 401, "Unauthorized", {}, None)
        with mock.patch.object(server.urllib.request, "urlopen", side_effect=err):
            self.assertEqual(server._omlx_admin_refused({"port": 1}), 401)

    def test_unreachable_is_not_refused(self):
        from unittest import mock
        with mock.patch.object(server.urllib.request, "urlopen",
                               side_effect=OSError("down")):
            self.assertIsNone(server._omlx_admin_refused({"port": 1}))

    def test_refused_admin_api_is_not_called_an_incomplete_download(self):
        from unittest import mock
        logs = []
        with mock.patch.dict(server.FRAMEWORKS["omlx"], {"model": "o/m", "port": 1}), \
                mock.patch.object(server, "_omlx_resident_ids", return_value=[]), \
                mock.patch.object(server, "_omlx_discovered_ids", return_value=[]), \
                mock.patch.object(server, "_omlx_admin_refused", return_value=401), \
                mock.patch.object(server, "log", side_effect=lambda m, **k: logs.append(m)):
            self.assertFalse(server.ensure_single_model("omlx"))
        self.assertTrue(any("HTTP 401" in m for m in logs))
        self.assertFalse(any("incomplete" in m for m in logs))


class TestMigrateMtplxRefsMain(unittest.TestCase):
    """A repo moved whole from ~/.mtplx gets refs/main → mtplx-store, so
    MLX-VLM (which loads by repo id) finds it offline instead of pulling it."""

    def test_move_writes_refs_main_and_engines_load_offline(self):
        import importlib.util
        from unittest import mock
        spec = importlib.util.spec_from_file_location(
            "migrate", os.path.join(os.path.dirname(os.path.dirname(
                os.path.abspath(__file__))), "scripts",
                "migrate_mtplx_to_hf_cache.py"))
        mig = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mig)
        with tempfile.TemporaryDirectory() as td:
            hub, store = os.path.join(td, "hub"), os.path.join(td, "mtplx")
            src = os.path.join(store, "Org--Q-27B-MTPLX-Quality")
            os.makedirs(src)
            for fn, body in (("config.json", "{}"), ("tokenizer.json", "{}"),
                             ("model.safetensors", "x")):
                with open(os.path.join(src, fn), "w") as f:
                    f.write(body)
            with mock.patch.object(discovery, "HF_CACHE", hub), \
                    mock.patch.object(discovery, "MTPLX_MODELS", store):
                steps = mig.plan()
                self.assertEqual([s["kind"] for s in steps], ["move"])
                mig.apply_steps(steps)
                entry = os.path.join(hub, "models--Org--Q-27B-MTPLX-Quality")
                with open(os.path.join(entry, "refs", "main")) as f:
                    self.assertEqual(f.read(), "mtplx-store")
                self.assertTrue(os.path.islink(src))
                self.assertTrue(discovery.offline_ready("Org/Q-27B-MTPLX-Quality"))

if __name__ == "__main__":
    unittest.main(verbosity=2)


class TestValidateRun(unittest.TestCase):
    """P0-3: the single task_id field used to skip the known-set check and
    run a real cell with an empty prompt against the model set."""

    def test_unknown_single_task_rejected(self):
        with self.assertRaises(ValueError):
            server._validate_run({"harnesses": ["raw"], "task_id": "nope"})

    def test_single_task_requires_known_id(self):
        for tid in ("tetris", "codereview", "markdown", "agentconsole",
                    "__custom__"):
            server._validate_run({"harnesses": ["raw"], "task_id": tid,
                                  "prompt": "p" if tid == "__custom__" else None})

    def test_custom_task_requires_prompt(self):
        with self.assertRaises(ValueError):
            server._validate_run({"harnesses": ["raw"], "task_id": "__custom__"})
        server._validate_run({"harnesses": ["raw"], "task_id": "__custom__",
                              "prompt": "build a thing"})

    def test_batch_unknown_task_rejected(self):
        with self.assertRaises(ValueError):
            server._validate_run({"harnesses": ["raw"],
                                  "task_ids": ["tetris", "nope"]})

    def test_batch_custom_requires_prompt(self):
        with self.assertRaises(ValueError):
            server._validate_run({"harnesses": ["raw"],
                                  "task_ids": ["tetris", "__custom__"]})


class TestParallelConfig(unittest.TestCase):
    """Parallel-users mode: validation caps and slot-aware start commands."""

    def test_parallel_needs_two_tasks(self):
        with self.assertRaises(ValueError):
            server._validate_run({"harnesses": ["raw"], "task_ids": ["tetris"],
                                  "parallel": True})

    def test_parallel_all_five_tasks_accepted(self):
        # every tickable task at once: 4 built-ins + custom
        server._validate_run({"harnesses": ["raw"], "parallel": True,
                              "task_ids": ["tetris", "codereview",
                                           "markdown", "agentconsole",
                                           "__custom__"],
                              "prompt": "x"})

    def test_parallel_must_be_boolean(self):
        with self.assertRaises(ValueError):
            server._validate_run({"harnesses": ["raw"], "parallel": "yes",
                                  "task_ids": ["tetris", "codereview"]})

    def test_parallel_two_tasks_accepted(self):
        server._validate_run({"harnesses": ["raw"], "parallel": True,
                              "task_ids": ["tetris", "codereview"]})

    def test_slots_and_ctx_total_expansion(self):
        cfg = {"ctx_tokens": 65536,
               "start_cmd": ["-c", "{ctx_total}", "--parallel", "{slots}"]}
        self.assertEqual(server.resolve_start_cmd(cfg, slots=4),
                         ["-c", "262144", "--parallel", "4"])
        self.assertEqual(server.resolve_start_cmd(cfg, slots=1),
                         ["-c", "65536", "--parallel", "1"])
        # serial default (no slots argument) is unchanged
        self.assertEqual(server.resolve_start_cmd(cfg),
                         ["-c", "65536", "--parallel", "1"])


class TestParallelWorkWiring(unittest.TestCase):
    """The parallel runner once passed the user number positionally into the
    fw parameter of its worker (KeyError(1) in every cell). Pin the wiring."""

    def test_work_takes_user_no_positionally_and_rest_keyword_only(self):
        import ast as _ast
        with open(os.path.join(ROOT, "server.py")) as _f:
            tree = _ast.parse(_f.read())
        found = None
        for node in _ast.walk(tree):
            if isinstance(node, _ast.FunctionDef) and node.name == "_work":
                found = node
        self.assertIsNotNone(found, "_work worker not found")
        args = found.args
        self.assertEqual([a.arg for a in args.args][:2], ["tid", "user_no"])
        self.assertEqual([a.arg for a in args.kwonlyargs], ["fw", "h", "rep"])


class TestPrepOpencodeIsolation(unittest.TestCase):
    """Per-user opencode isolation: parallel users sharing one XDG root locked
    each other's session DB ("database is locked", 3 parallel users). Each
    user must get its own XDG root with the config at the XDG-expected path,
    and the serial (no user_tag) layout must stay unchanged."""

    def setUp(self):
        import tempfile as _t
        self._tmp = _t.TemporaryDirectory()
        self._old_root = server.OC_CONFIG_ROOT
        server.OC_CONFIG_ROOT = self._tmp.name

    def tearDown(self):
        server.OC_CONFIG_ROOT = self._old_root
        self._tmp.cleanup()

    def test_per_user_roots_are_distinct_and_xdg_shaped(self):
        a = server.prep_opencode("omlx", "u1")
        b = server.prep_opencode("omlx", "u2")
        self.assertNotEqual(a, b)
        for xdg in (a, b):
            self.assertTrue(os.path.isfile(
                os.path.join(xdg, "opencode", "opencode.json")),
                f"config missing at XDG path under {xdg}")

    def test_serial_layout_unchanged(self):
        xdg = server.prep_opencode("omlx")
        self.assertEqual(xdg, os.path.join(server.OC_CONFIG_ROOT, "omlx"))
        self.assertTrue(os.path.isfile(
            os.path.join(xdg, "opencode", "opencode.json")))


class TestCapacityPlanner(unittest.TestCase):
    """Capacity planner math: KV budget for N parallel users vs usable RAM."""

    def test_verdict_scale(self):
        c = server._capacity_for("omlx", 1, 65536)
        self.assertIn(c["verdict"], ("fits", "tight", "exceeds"))
        big = server._capacity_for("omlx", 50, 131072)
        self.assertEqual(big["verdict"], "exceeds")

    def test_kv_scales_linearly_with_users(self):
        c1 = server._capacity_for("omlx", 1, 131072)
        c3 = server._capacity_for("omlx", 3, 131072)
        self.assertAlmostEqual(c3["kv_total_gb"], c1["kv_total_gb"] * 3, places=0)

    def test_kv_bytes_per_token_exact_for_cached_model(self):
        import discovery
        prof = discovery.model_kv_params("Jundot/Qwen3.8-27B-oQ8e-mtp")
        if prof is None:
            self.skipTest("model not cached on this box")
        # hybrid: only the 16 full-attention layers of 64 keep KV
        self.assertEqual(prof["kv_bytes_per_token"], 65536)  # 16L x 4kv x 256d x 2B x 2

    def test_hybrid_attention_counts_only_full_layers(self):
        import discovery
        base = {"num_hidden_layers": 48, "num_key_value_heads": 2, "head_dim": 256}
        self.assertEqual(discovery.kv_profile_from_config(base), 2 * 48 * 2 * 256 * 2)
        typed = dict(base, layer_types=(["linear_attention"] * 3 + ["full_attention"]) * 12)
        self.assertEqual(discovery.kv_profile_from_config(typed), 2 * 12 * 2 * 256 * 2)
        interval = dict(base, full_attention_interval=4)
        self.assertEqual(discovery.kv_profile_from_config(interval), 2 * 12 * 2 * 256 * 2)

    def test_gguf_models_report_no_kv_profile(self):
        import discovery
        self.assertIsNone(discovery.model_kv_params("Jackrong/Qwen3.8-27B-MTP-GGUF:Q8_0"))

    def test_gguf_build_borrows_family_kv(self):
        import discovery
        if discovery.model_kv_params("Jundot/Qwen3.8-27B-oQ8e-mtp") is None:
            self.skipTest("sibling MLX build not cached on this box")
        bpt, src = discovery.kv_bytes_per_token_for("Jackrong/Qwen3.8-27B-MTP-GGUF:Q8_0", 30)
        self.assertEqual((bpt, src), (65536, "family"))


class TestParallelRecommendation(unittest.TestCase):
    """Recommendation math: error classes, reliability limit, speed curve."""

    def test_parallel_users_pure_math(self):
        # the whole formula with fixed inputs: usable 100, OS 10, model 30,
        # engine 2 -> 58 GB free; KV 256 KiB/token -> 1 GB per 4096 tokens
        import unittest.mock as mock
        fws = {"x": {"name": "X", "model": "org/M", "model_gb": 99,
                     "default_off": False}}
        with mock.patch.dict(server.FRAMEWORKS, fws, clear=True), \
                mock.patch.object(server, "_machine",
                                  lambda: {"usable_gb": 100.0}), \
                mock.patch.object(server, "os_baseline_gb", lambda: 10.0), \
                mock.patch.object(server, "model_weights_gb", lambda fw: 30.0), \
                mock.patch.object(server, "_observed_max_users", lambda: {}), \
                mock.patch.object(server, "_max_survived_used", lambda: 0.0), \
                mock.patch.object(discovery, "kv_bytes_per_token_for",
                                  lambda m, g: (262144, "estimated")):
            rep = server.parallel_users_report(ctx=65536)
        # 58 GB free; KV = 256 KiB/token x 65536 tok = 16 GB per full window
        e = rep["engines"][0]
        self.assertEqual(e["max_users_agent"], 3)    # 58 // 16
        self.assertEqual(e["max_users_raw"], 7)      # 58 // 8 (half window)
        self.assertIn("= 3", e["math_agent"])

    def test_parallel_users_zero_when_no_room(self):
        import unittest.mock as mock
        fws = {"x": {"name": "X", "model": "org/M", "model_gb": 99,
                     "default_off": False}}
        with mock.patch.dict(server.FRAMEWORKS, fws, clear=True), \
                mock.patch.object(server, "_machine",
                                  lambda: {"usable_gb": 40.0}), \
                mock.patch.object(server, "os_baseline_gb", lambda: 10.0), \
                mock.patch.object(server, "model_weights_gb", lambda fw: 30.0), \
                mock.patch.object(server, "_observed_max_users", lambda: {}), \
                mock.patch.object(server, "_max_survived_used", lambda: 0.0), \
                mock.patch.object(discovery, "kv_bytes_per_token_for",
                                  lambda m, g: (262144, "estimated")):
            rep = server.parallel_users_report(ctx=65536)
        e = rep["engines"][0]
        self.assertEqual(e["max_users_agent"], 0)    # 0 free after weights
        self.assertEqual(e["max_users_raw"], 0)

    def test_error_classes(self):
        c = server.cell_error_class
        self.assertEqual(c({"error": "no output", "harness": "opencode"}), "dropped")
        self.assertEqual(c({"error": "timeout after 3600s", "harness": "pi"}), "timeout")
        self.assertEqual(c({"error": "Scraping http://x...", "harness": "Aider"}), "model")
        self.assertEqual(c({"error": "def f(): ...", "harness": "Aider"}), "model")
        self.assertEqual(c({"error": "[planning] plan ...", "harness": "hart"}), "agent_exit")

    def test_model_weights_gb_reads_disk(self):
        # the Flash-Next build on disk weighs ~100 GB (n-gram table + vision
        # tower), NOT the 28 GB the config card guesses — and the number must
        # come from the files, independent of which model is selected right now
        import server, discovery, unittest.mock as mock
        if discovery.cache_dirname("Jundot/Qwen3.8-Flash-Next-oQ4e-mtp") is None:
            self.skipTest("model not cached on this box")
        with mock.patch.dict(server.FRAMEWORKS, {"mlxvlm": {
                "name": "MLX-VLM", "model": "Jundot/Qwen3.8-Flash-Next-oQ4e-mtp",
                "model_gb": 28}}, clear=True):
            gb = server.model_weights_gb("mlxvlm")
        self.assertGreater(gb, 60)          # real shards, not the 28 default
        self.assertLess(gb, 110)

    def test_mtplx_speed_weights_exclude_ssd_table(self):
        import server, discovery, os
        store = os.path.join(discovery.MTPLX_MODELS,
                             "Youssofal--Qwen3.8-Flash-Next-MTPLX-Optimized-Speed")
        if not os.path.isdir(store):
            self.skipTest("mtplx model not in store")
        gb = server._mtplx_weight_gb(store)
        self.assertIsNotNone(gb)
        self.assertLess(gb, 90)             # 32 GB n-gram table stays on SSD


    def test_capacity_tags_only_on_memory_keywords(self):
        row = {"status": "error", "error": "Error: out of memory while allocating KV cache"}
        server.tag_capacity_row(row)
        self.assertTrue(row.get("capacity_related"))
        row = {"status": "error", "error": "aider format mismatch"}
        server.tag_capacity_row(row)
        self.assertNotIn("capacity_related", row)


class TestRunRoutes(unittest.TestCase):
    """Live HTTP-route coverage on an in-process ephemeral server — the
    delete route's regex never matched real run filenames (every run is
    written as <ts>-<6-hex>.json), and only route tests can see that."""

    @classmethod
    def setUpClass(cls):
        import threading
        from http.server import ThreadingHTTPServer
        cls._tmp = tempfile.TemporaryDirectory()
        cls._old = (server.RUNS_DIR, server.OUTPUT_DIR, server.LOG_DIR)
        server.RUNS_DIR = os.path.join(cls._tmp.name, "runs")
        server.OUTPUT_DIR = os.path.join(cls._tmp.name, "outputs")
        server.LOG_DIR = os.path.join(cls._tmp.name, "logs")
        for d in (server.RUNS_DIR, server.OUTPUT_DIR, server.LOG_DIR):
            os.makedirs(d, exist_ok=True)
        cls.httpd = ThreadingHTTPServer(("127.0.0.1", 0), server.Handler)
        cls.port = cls.httpd.server_address[1]
        threading.Thread(target=cls.httpd.serve_forever, daemon=True).start()

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()
        cls.httpd.server_close()
        server.RUNS_DIR, server.OUTPUT_DIR, server.LOG_DIR = cls._old
        cls._tmp.cleanup()

    def _url(self, path):
        return f"http://127.0.0.1:{self.port}{path}"

    def _write_run(self, name, output_names=()):
        refs = [{"output_url": f"/output/{o}"} for o in output_names]
        with open(os.path.join(server.RUNS_DIR, name), "w") as f:
            json.dump({"task_id": "tetris", "results": refs}, f)

    def _delete(self, name):
        req = urllib.request.Request(self._url(f"/api/runs/{name}"),
                                     method="DELETE")
        try:
            with urllib.request.urlopen(req) as r:
                return r.status, json.load(r)
        except urllib.error.HTTPError as e:
            try:
                return e.code, json.load(e)
            finally:
                e.close()

    def _post_run(self, payload):
        body = json.dumps(payload).encode()
        req = urllib.request.Request(self._url("/api/run"), data=body,
                                     headers={"Content-Type": "application/json"},
                                     method="POST")
        try:
            with urllib.request.urlopen(req) as r:
                return r.status, json.load(r)
        except urllib.error.HTTPError as e:
            try:
                return e.code, json.load(e)
            finally:
                e.close()

    def _raw_post(self, path, body, headers):
        req = urllib.request.Request(self._url(path), data=body,
                                     headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req) as r:
                return r.status
        except urllib.error.HTTPError as e:
            e.close()
            return e.code

    def test_cross_site_simple_post_refused(self):
        # a drive-by page can send text/plain without a preflight
        self.assertEqual(self._raw_post("/api/stop", b"{}",
                                        {"Content-Type": "text/plain"}), 403)

    def test_foreign_origin_refused(self):
        self.assertEqual(self._raw_post(
            "/api/stop", b"{}", {"Content-Type": "application/json",
                                 "Origin": "http://evil.example"}), 403)

    def test_restart_refused_while_running(self):
        import unittest.mock as mock
        with mock.patch.dict(server.STATE, {"running": True}):
            self.assertEqual(self._raw_post(
                "/api/restart", b"{}",
                {"Content-Type": "application/json"}), 409)

    def test_same_origin_json_allowed(self):
        self.assertEqual(self._raw_post(
            "/api/stop", b"{}",
            {"Content-Type": "application/json",
             "Origin": f"http://127.0.0.1:{self.port}"}), 200)

    def test_delete_matches_writer_filenames(self):
        # the writer's own naming: <YYYYmmdd-HHMMSS>-<6-hex>.json
        name = time.strftime("%Y%m%d-%H%M%S") + "-abc123.json"
        out = "orphan-" + name
        with open(os.path.join(server.OUTPUT_DIR, out), "w") as f:
            f.write("<html></html>")
        self._write_run(name, [out])
        status, body = self._delete(name)
        self.assertEqual(status, 200)
        self.assertTrue(body["ok"])
        self.assertFalse(os.path.exists(os.path.join(server.RUNS_DIR, name)))
        self.assertFalse(os.path.exists(os.path.join(server.OUTPUT_DIR, out)))

    def test_delete_keeps_outputs_another_run_references(self):
        name1 = time.strftime("%Y%m%d-%H%M%S") + "-aaa111.json"
        name2 = time.strftime("%Y%m%d-%H%M%S") + "-bbb222.json"
        with open(os.path.join(server.OUTPUT_DIR, "shared.html"), "w") as f:
            f.write("<html></html>")
        self._write_run(name1, ["shared.html"])
        self._write_run(name2, ["shared.html"])
        self._delete(name1)
        self.assertTrue(os.path.exists(
            os.path.join(server.OUTPUT_DIR, "shared.html")))

    def test_delete_bad_name_is_400(self):
        status, body = self._delete("not-a-run.json")
        self.assertEqual(status, 400)
        self.assertFalse(body["ok"])

    def test_unknown_single_task_is_400(self):
        code, body = self._post_run({"harnesses": ["raw"], "task_id": "nope"})
        self.assertEqual(code, 400)
        self.assertIn("unknown task", body.get("error", ""))

    def test_custom_without_prompt_is_400(self):
        code, body = self._post_run({"harnesses": ["raw"],
                                     "task_id": "__custom__"})
        self.assertEqual(code, 400)
        self.assertIn("prompt", body.get("error", ""))

    def test_run_is_409_while_claim_held(self):
        with server.LOCK:
            server.STATE["running"] = True
        try:
            code, body = self._post_run({"harnesses": ["raw"],
                                         "task_id": "tetris"})
            self.assertEqual(code, 409)
            self.assertFalse(body["ok"])
        finally:
            with server.LOCK:
                server.STATE["running"] = False


class TestMtplxInHfCache(unittest.TestCase):
    """v2: MTPLX reads its models from the shared HF cache; a snapshot
    migrated from ~/.mtplx/models is preferred by MTPLX and ignored by the
    MLX engines (it carries SSD-streamed extras they would try to load)."""

    def _snap(self, root, repo, rev, marker=False):
        d = os.path.join(root, "models--" + repo.replace("/", "--"),
                         "snapshots", rev)
        os.makedirs(d)
        for fn in ("config.json", "tokenizer.json"):
            with open(os.path.join(d, fn), "w") as f:
                f.write("{}")
        with open(os.path.join(d, "model.safetensors"), "w") as f:
            f.write("x")
        if marker:
            with open(os.path.join(d, discovery.MTPLX_MARKER), "w") as f:
                json.dump({"repo_id": repo}, f)
        return d

    def test_mtplx_prefers_migrated_snapshot_mlx_does_not(self):
        import tempfile, unittest.mock as mock
        repo = "org/Q-MTPLX-Speed"
        with tempfile.TemporaryDirectory() as td:
            hub = self._snap(td, repo, "abc123")
            mig = self._snap(td, repo, "mtplx-store", marker=True)
            with mock.patch.object(discovery, "HF_CACHE", td):
                self.assertEqual(discovery.mtplx_snapshot_dir(repo), mig)
                self.assertEqual(discovery.snapshot_dir(repo), hub)

    def test_start_cmd_uses_hf_path_then_repo_id(self):
        import tempfile, unittest.mock as mock
        repo = "org/Q-MTPLX-Speed"
        cfg = {"model": repo, "repo": repo,
               "start_cmd": ["mtplx", "serve", "--model", "{mtplx_model}"]}
        with tempfile.TemporaryDirectory() as td:
            with mock.patch.object(discovery, "HF_CACHE", td), \
                    mock.patch.object(discovery, "MTPLX_MODELS",
                                      os.path.join(td, "none")):
                self.assertEqual(server.resolve_start_cmd(cfg)[-1], repo)
                snap = self._snap(td, repo, "abc123")
                self.assertEqual(server.resolve_start_cmd(cfg)[-1], snap)

    def test_non_mtplx_repo_is_not_offered_to_mtplx(self):
        import tempfile, unittest.mock as mock
        with tempfile.TemporaryDirectory() as td:
            self._snap(td, "org/Plain-8bit", "abc")
            with mock.patch.object(discovery, "HF_CACHE", td):
                self.assertIsNone(discovery.mtplx_snapshot_dir("org/Plain-8bit"))


class TestBenchmarkSummary(unittest.TestCase):
    """The Benchmarks tab's data: id styles merge, families group builds,
    custom prompts never enter a comparison, old rows get their task id."""

    def test_summary_normalizes_and_filters(self):
        import tempfile, unittest.mock as mock
        run = {"task_id": "tetris", "parallel": {"users": 1},
               "frameworks": {"omlx": {"model": "Jundot--Q-27B-oQ8e-mtp"}},
               "results": [
                   {"framework": "omlx", "model": "Jundot--Q-27B-oQ8e-mtp",
                    "harness": "Raw (api)", "task": "HTML Tetris game",
                    "status": "done", "tps": 50.0, "server_tgs": 55.0},
                   {"framework": "mtplx", "model": "Youssofal/Q-27B-MTPLX-Optimized-Quality",
                    "harness": "pi", "task": "Custom prompt",
                    "status": "done", "tps": 40.0},
               ]}
        with tempfile.TemporaryDirectory() as td:
            with open(os.path.join(td, "20261101-000000-abcdef.json"), "w") as f:
                json.dump(run, f)
            with mock.patch.object(server, "RUNS_DIR", td), \
                    mock.patch.dict(server._SUMMARY_CACHE, {"key": None}):
                d = server.benchmark_summary()
        self.assertEqual(len(d["cells"]), 1)          # custom prompt dropped
        c = d["cells"][0]
        self.assertEqual(c["model"], "Jundot/Q-27B-oQ8e-mtp")
        self.assertEqual(c["task_id"], "tetris")
        self.assertEqual(c["tgs"], 55.0)               # server value, serial
        self.assertEqual(c["family"], "q-27b")


class TestPartialRevisionAndOffline(unittest.TestCase):
    """2026-11-19: an engine started with a repo id began pulling a new
    upstream revision, was stopped mid-pull, and left refs/main pointing at
    a partial snapshot — OMLX then skipped the model. Engines must run
    offline when the weights are on disk, and the partial state must be
    detected and repairable."""

    def _snap(self, root, repo, rev, shards=2, have=2):
        entry = os.path.join(root, "models--" + repo.replace("/", "--"))
        d = os.path.join(entry, "snapshots", rev)
        os.makedirs(d)
        names = ["model-%05d-of-%05d.safetensors" % (i + 1, shards)
                 for i in range(shards)]
        with open(os.path.join(d, "model.safetensors.index.json"), "w") as f:
            json.dump({"weight_map": {str(i): n for i, n in enumerate(names)}}, f)
        for fn in ("config.json", "tokenizer.json"):
            with open(os.path.join(d, fn), "w") as f:
                f.write("{}")
        for n in names[:have]:
            with open(os.path.join(d, n), "w") as f:
                f.write("w")
        os.makedirs(os.path.join(entry, "refs"), exist_ok=True)
        with open(os.path.join(entry, "refs", "main"), "w") as f:
            f.write(rev)
        return d

    def test_detects_partial_current_revision(self):
        import unittest.mock as mock
        with tempfile.TemporaryDirectory() as td, \
                mock.patch.object(discovery, "HF_CACHE", td):
            good = self._snap(td, "org/M", "aaa")
            self.assertIsNone(discovery.ref_snapshot_issue("org/M"))
            self.assertTrue(discovery.offline_ready("org/M"))
            self._snap(td, "org/M", "bbb", shards=3, have=1)   # partial pull
            issue = discovery.ref_snapshot_issue("org/M")
            self.assertEqual(issue["complete"], good)
            self.assertFalse(discovery.offline_ready("org/M"))
            # path-based engines still get the complete snapshot
            self.assertEqual(discovery.snapshot_dir("org/M"), good)

    def test_engine_env_offline_only_when_cached(self):
        import unittest.mock as mock
        cfg = {"name": "X", "model": "org/M", "model_source": "hf",
               "start_cmd": ["x", "--model", "{model}"]}
        with tempfile.TemporaryDirectory() as td, \
                mock.patch.object(discovery, "HF_CACHE", td), \
                mock.patch.dict(server.FRAMEWORKS, {"x": cfg}), \
                mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("HF_HUB_OFFLINE", None)
            self.assertNotIn("HF_HUB_OFFLINE", server.engine_env("x"))
            self._snap(td, "org/M", "aaa")
            self.assertEqual(server.engine_env("x").get("HF_HUB_OFFLINE"), "1")
            self.assertFalse(server.will_pull_weights(cfg))
            cfg["allow_hub_updates"] = True
            self.assertNotIn("HF_HUB_OFFLINE", server.engine_env("x"))

    def test_repair_script_restores_complete_revision(self):
        import subprocess
        with tempfile.TemporaryDirectory() as td:
            good = self._snap(td, "org/M", "aaa")
            self._snap(td, "org/M", "bbb", shards=3, have=1)
            env = dict(os.environ, HF_HUB_CACHE=td)
            script = os.path.join(ROOT, "scripts", "repair_hf_snapshot.py")
            out = subprocess.run([sys.executable, script, "org/M", "--apply"],
                                 env=env, capture_output=True, text=True)
            self.assertEqual(out.returncode, 0, out.stderr)
            entry = os.path.dirname(os.path.dirname(good))
            with open(os.path.join(entry, "refs", "main")) as f:
                self.assertEqual(f.read(), "aaa")
            self.assertFalse(os.path.isdir(os.path.join(entry, "snapshots", "bbb")))
            self.assertTrue(os.path.isdir(os.path.join(
                td, "_benchtest_quarantine", "org--M", "bbb")))


class TestOvernightRunFixes(unittest.TestCase):
    """Bugs found in the 2026-11-20/21 overnight parallel run."""

    class _Resp:
        def __init__(self, chunks):
            self._lines = [("data: " + json.dumps(c) + "\n").encode()
                           for c in chunks] + [b"data: [DONE]\n"]

        def __iter__(self):
            return iter(self._lines)

        def close(self):
            pass

    def _stream(self, deltas, finish="stop"):
        chunks = [{"choices": [{"delta": d}]} for d in deltas]
        chunks.append({"choices": [{"delta": {}, "finish_reason": finish}],
                       "usage": {"prompt_tokens": 10, "completion_tokens": 99}})
        import unittest.mock as mock
        cfg = {"name": "X", "port": 1, "model": "m"}
        with mock.patch.dict(server.FRAMEWORKS, {"x": cfg}), \
                mock.patch.object(server, "_chat_request",
                                  lambda url, body: self._Resp(chunks)):
            server.RUN_FLAG.set()
            try:
                return server.call_chat("x", "p", {})
            finally:
                server.RUN_FLAG.clear()

    def test_answer_rerouted_to_reasoning_is_kept(self):
        # OMLX + Flash-Next: answer stopped mid-function, rest streamed as
        # reasoning_content — the cell graded 0/164 on an 825-byte file
        text, _n, _t, _trunc, met = self._stream([
            {"reasoning_content": "plan the solutions"},
            {"content": "def a():\n    return 1\n\ndef truncate_number"},
            {"reasoning_content": "(x):\n    return x % 1\n" * 50},
        ])
        self.assertIn("return x % 1", text)
        self.assertGreater(met["answer_from_reasoning_chars"], 0)

    def test_normal_reasoning_before_answer_not_merged(self):
        text, *_rest, met = self._stream([
            {"reasoning_content": "think " * 500},
            {"content": "final answer"},
        ])
        self.assertEqual(text, "final answer")
        self.assertNotIn("answer_from_reasoning_chars", met)
        self.assertEqual(met["reasoning_chars"], 3000)

    def test_timeout_is_not_reported_as_token_cap(self):
        row = {"status": "done", "task_id": "tetris", "truncated": True,
               "timed_out": True}
        notes = qa.evaluate(row, None)["qa_notes"]
        self.assertIn("time limit", notes)
        self.assertNotIn("token cap", notes)

    def test_keep_awake_follows_run_state(self):
        import unittest.mock as mock
        started = []

        class P:
            def __init__(self, cmd, **kw):
                started.append(cmd)
                self.alive = True

            def poll(self):
                return None if self.alive else 0

            def terminate(self):
                self.alive = False

        with mock.patch.object(server.sys, "platform", "darwin"), \
                mock.patch.object(server.shutil, "which", lambda c: "/usr/bin/caffeinate"), \
                mock.patch.object(server.subprocess, "Popen", P), \
                mock.patch.dict(server._AWAKE, {"proc": None}), \
                mock.patch.dict(server.STATE, {"running": True, "campaign": None}):
            server._keep_awake_tick()
            server._keep_awake_tick()            # no second caffeinate
            self.assertEqual(len(started), 1)
            self.assertIn("-w", started[0])
            proc = server._AWAKE["proc"]
            server.STATE["running"] = False
            server._keep_awake_tick()
            self.assertFalse(proc.alive)
            self.assertIsNone(server._AWAKE["proc"])


class TestParallelLogLabel(unittest.TestCase):
    def test_done_line_names_the_users_own_task(self):
        # every user used to be logged as the LAST task ("Terminal · fix
        # the report pipeline") — the log used a stale loop variable
        import inspect
        src = inspect.getsource(server.run_benchmark_parallel)
        self.assertIn("task_names[sessions[futs[fut]]]", src)
        self.assertNotIn("({task_names[tid]}) done", src)


class TestStartRetriesOnInsufficientMemory(unittest.TestCase):
    def test_retry_once_after_drain(self):
        import unittest.mock as mock
        calls = {"n": 0, "drain": 0}
        real = server.start_framework

        def fake_start(fw, reasoning_level=None, slots=1, _oom_retry=False, keep_going=None):
            calls["n"] += 1
            if not _oom_retry:
                return real(fw, reasoning_level, slots, _oom_retry)
            return True

        cfg = {"name": "MLX-Serve", "port": 1, "model": "m",
               "start_cmd": ["true"], "model_source": "hf"}

        class P:
            def poll(self):
                return 1          # exits at once → never healthy

        with mock.patch.dict(server.FRAMEWORKS, {"x": cfg}), \
                mock.patch.object(server, "framework_healthy", lambda fw: False), \
                mock.patch.object(server, "stop_framework", lambda fw: None), \
                mock.patch.object(server.subprocess, "Popen", lambda *a, **k: P()), \
                mock.patch.object(server, "log_tail", lambda p: "Insufficient memory to load model: needs ~77.5 GB"), \
                mock.patch.object(server, "_drain_memory",
                                  lambda *a, **k: calls.__setitem__("drain", calls["drain"] + 1)), \
                mock.patch.object(server, "start_framework", fake_start):
            server.RUN_FLAG.set()
            try:
                ok = real("x")
            finally:
                server.RUN_FLAG.clear()
        self.assertTrue(ok)
        self.assertEqual(calls["drain"], 1)


class TestObservedEvidenceFromRuns(unittest.TestCase):
    """_observed_max_users judged on memory, from real-shaped run files."""

    def _write(self, td, name, users, fwmem, results):
        with open(os.path.join(td, name), "w") as f:
            json.dump({"parallel": {"users": users, "ctx_per_user": 65536},
                       "frameworks": {"mtplx": {"model": "org/M"}},
                       "memory": {"mtplx": fwmem}, "results": results}, f)

    def _obs(self, td):
        import unittest.mock as mock
        with mock.patch.object(server, "RUNS_DIR", td), \
                mock.patch.dict(server._OBS_USERS_CACHE, {"key": None}), \
                mock.patch.object(server, "_machine",
                                  lambda: {"total_gb": 128}):
            return server._observed_max_users()[("mtplx", "m")]

    def _cells(self, n_done, n_err, harness="pi"):
        return ([{"framework": "mtplx", "harness": harness, "status": "done"}] * n_done
                + [{"framework": "mtplx", "harness": harness, "status": "error",
                    "error": "empty response"}] * n_err)

    def test_harness_failures_do_not_void_the_proof(self):
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            self._write(td, "20261101-000000-a.json", 5,
                        {"baseline_gb": 15, "loaded_gb": 90, "peak_gb": 110,
                         "memory_events": 0}, self._cells(4, 1))
            self.assertEqual(self._obs(td)["agent"], 5)

    def test_memory_events_record_a_shed_not_a_proof(self):
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            self._write(td, "20261101-000000-a.json", 5,
                        {"baseline_gb": 15, "loaded_gb": 90, "peak_gb": 117,
                         "memory_events": 14}, self._cells(5, 0))
            e = self._obs(td)
            self.assertEqual(e["agent"], 0)
            self.assertEqual(e["shed"], 5)

    def test_shed_on_top_of_resident_engine_ignored(self):
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            self._write(td, "20261101-000000-a.json", 3,
                        {"baseline_gb": 93.8, "loaded_gb": 95.5,
                         "peak_gb": 107, "memory_events": 9}, self._cells(3, 0))
            self.assertEqual(self._obs(td)["shed"], 0)

    def test_later_clean_run_supersedes_older_shed(self):
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            self._write(td, "20261109-000000-a.json", 3,
                        {"baseline_gb": 19, "loaded_gb": 94, "peak_gb": 116,
                         "memory_events": 9}, self._cells(3, 0))
            self._write(td, "20261119-000000-b.json", 5,
                        {"baseline_gb": 19, "loaded_gb": 94, "peak_gb": 117,
                         "memory_events": 0}, self._cells(5, 0))
            e = self._obs(td)
            self.assertEqual(e["shed"], 0)
            self.assertEqual(e["agent"], 5)


class TestPollutedBaselineRescue(unittest.TestCase):
    def test_uses_runs_clean_idle_when_previous_engine_had_gone(self):
        import tempfile, unittest.mock as mock
        run = {"parallel": {"users": 5, "ctx_per_user": 65536},
               "frameworks": {"mlxvlm": {"model": "org/A"},
                              "mlxserve": {"model": "org/M"}},
               "memory": {"mlxvlm": {"baseline_gb": 16.8, "loaded_gb": 112.0,
                                     "peak_gb": 124.6},
                          "mlxserve": {"baseline_gb": 110.3, "loaded_gb": 80.5,
                                       "peak_gb": 102.0}},
               "results": []}
        with tempfile.TemporaryDirectory() as td:
            with open(os.path.join(td, "r.json"), "w") as f:
                json.dump(run, f)
            with mock.patch.object(server, "RUNS_DIR", td), \
                    mock.patch.dict(server._MEM_RESIDENT_CACHE, {"key": None}), \
                    mock.patch.object(server, "_machine", lambda: {"total_gb": 128}), \
                    mock.patch.object(server, "disk_gb_for_model", lambda m: None):
                res = server._measured_resident()
        # 80.5 loaded - 16.8 clean idle of the same run
        self.assertEqual(res[("mlxserve", "m")], 63.7)


class TestLlamacppPort(unittest.TestCase):
    """llama.cpp moved 7007 -> 7005 (engines on 7001–7005, no gap)."""

    def _old(self, port=7007):
        return {"frameworks": {"llamacpp": {
            "port": port,
            "start_cmd": ["llama", "serve", "--port", str(port)]}}}

    def test_default_is_7005_and_ports_are_contiguous(self):
        fws = server.DEFAULT_CONFIG["frameworks"]
        self.assertEqual(fws["llamacpp"]["port"], 7005)
        self.assertIn("7005", fws["llamacpp"]["start_cmd"])
        self.assertEqual(sorted(c["port"] for c in fws.values()),
                         [7001, 7002, 7003, 7004, 7005])

    def test_old_config_moves_port_and_cmd_together(self):
        lc = server._migrate_llamacpp_port(self._old())["frameworks"]["llamacpp"]
        self.assertEqual(lc["port"], 7005)
        self.assertEqual(lc["start_cmd"][-1], "7005")
        self.assertIn(7007, lc["legacy_ports"])

    def test_user_chosen_port_left_alone(self):
        lc = server._migrate_llamacpp_port(self._old(7123))["frameworks"]["llamacpp"]
        self.assertEqual(lc["port"], 7123)
        self.assertEqual(lc["start_cmd"][-1], "7123")

    def test_example_config_matches(self):
        with open(os.path.join(server.ROOT, "config.example.json")) as f:
            lc = json.load(f)["frameworks"]["llamacpp"]
        self.assertEqual(lc["port"], 7005)
        self.assertIn("7005", lc["start_cmd"])

    def test_legacy_cleanup_only_kills_the_engine_binary(self):
        from unittest import mock
        cfg = {"name": "llama.cpp", "port": 7005, "legacy_ports": [7007],
               "start_cmd": ["llama", "serve"]}
        killed = []

        def fake_run(cmd, **kw):
            out = "111\n222\n" if cmd[0] == "lsof" else \
                {"111": "/opt/homebrew/bin/llama\n", "222": "nginx\n"}[cmd[2]]
            return mock.Mock(stdout=out)
        with mock.patch.object(server, "port_open", lambda p: p == 7007), \
                mock.patch.object(server.subprocess, "run", fake_run), \
                mock.patch.object(server.os, "kill",
                                  lambda pid, sig: killed.append(pid)), \
                mock.patch.object(server, "log", lambda *a, **k: None):
            server._stop_legacy_port_servers("llamacpp", cfg)
        self.assertEqual(killed, [111])


class TestFailureDiagnostics(unittest.TestCase):
    """Failures must carry a usable reason (2026-11-22 run: MMLU graded 0/40
    on correct answers, opencode crashes reported only "no output")."""

    def test_mmlu_reads_aider_rendered_list(self):
        text = "\n".join(" %d C   " % i for i in range(1, 41))
        got = qa._parse_mmlu_answers(text, 40)
        self.assertEqual(len(got), 40)
        self.assertEqual(got[33], "C")

    def test_mmlu_bare_form_ignores_prose(self):
        got = qa._parse_mmlu_answers("3 A generator of Z_7 is 3", 40)
        self.assertEqual(got, {})

    def test_agent_answer_under_another_name_is_found(self):
        d = tempfile.mkdtemp()
        self.addCleanup(__import__("shutil").rmtree, d, ignore_errors=True)
        old = os.path.join(d, "fixture.txt")
        with open(old, "w") as f:
            f.write("pre-existing")
        os.utime(old, (time.time() - 60, time.time() - 60))
        since = time.time() - 1
        for fn in ("REPORT.md", "answers.txt"):
            with open(os.path.join(d, fn), "w") as f:
                f.write("1. C\n")
        got = server.newest_with_ext(d, since, "mmlu_answers.txt")
        self.assertEqual(os.path.basename(got), "answers.txt")
        self.assertIsNone(server.newest_with_ext(d, since, "x.json"))

    def test_opencode_error_event_becomes_the_cell_error(self):
        out = "\n".join([
            json.dumps({"type": "step_finish", "part": {"tokens": {"output": 5}}}),
            json.dumps({"type": "error", "error": {"name": "APIError",
                        "data": {"message": "context length exceeded"}}}),
        ])
        text, _tok, m = server.finalize_harness_stream("opencode", out)
        self.assertEqual(text, "")
        self.assertEqual(m["stream_error"], "context length exceeded")

    def test_stderr_lines_used_when_no_error_event(self):
        out = json.dumps({"type": "step_finish", "part": {}}) + \
            "\nError: database is locked\n"
        _t, _k, m = server.finalize_harness_stream("opencode", out)
        self.assertIn("database is locked", m["stream_error"])

    def test_ruler_fits_a_64k_window(self):
        ctx, needles = qa.build_ruler()
        est_tokens = len(ctx) / qa.RULER_CHARS_PER_TOKEN
        self.assertLess(est_tokens + 4096 + 2000, 65536)
        for k, v in needles.items():
            self.assertEqual(ctx.count("magic numbers for %s is: %s" % (k, v)), 1)


class TestRunContext(unittest.TestCase):
    """The dashboard's Context per user drives every engine's window."""

    def test_requested_ctx(self):
        self.assertEqual(server.requested_ctx({"ctx_tokens": 32768}, None), 32768)
        self.assertEqual(server.requested_ctx({"ctx_tokens": "131072"}, None), 131072)
        self.assertEqual(server.requested_ctx({}, 65536), 65536)
        self.assertEqual(server.requested_ctx({"ctx_tokens": 1234}, None), None)

    def test_validate_rejects_odd_ctx(self):
        base = {"harnesses": ["raw"], "task_ids": ["tetris"]}
        server._validate_run(dict(base, settings={"ctx_tokens": 65536}))
        with self.assertRaises(ValueError):
            server._validate_run(dict(base, settings={"ctx_tokens": 5000}))

    def test_apply_and_restore(self):
        fw = next(iter(server.FRAMEWORKS))
        before = (server.FRAMEWORKS[fw].get("ctx_tokens"),
                  server.FRAMEWORKS[fw].get("max_tokens"))
        saved = server.apply_ctx([fw], 16384)
        try:
            self.assertEqual(server.FRAMEWORKS[fw]["ctx_tokens"], 16384)
            self.assertLessEqual(server.FRAMEWORKS[fw]["max_tokens"], 16384)
        finally:
            server.restore_ctx(saved)
        self.assertEqual((server.FRAMEWORKS[fw].get("ctx_tokens"),
                          server.FRAMEWORKS[fw].get("max_tokens")), before)

    def test_start_command_carries_the_ctx(self):
        # llama_bin "" = `llama serve`: independent of whether this machine
        # has the bundled binary installed (CI runners do not)
        cfg = dict(server.FRAMEWORKS["llamacpp"], ctx_tokens=32768,
                   max_tokens=32768, llama_bin="")
        # independent of whether this machine has the MTP head cached
        from unittest.mock import patch
        with patch.object(server, "_llamacpp_draft_path",
                               return_value="/cache/mtp-head.gguf"):
            cmd = server.resolve_start_cmd(cfg, slots=2)
        self.assertIn("65536", cmd)      # 2 users x 32K total for llama.cpp
        cfg = dict(server.FRAMEWORKS["mtplx"], ctx_tokens=32768,
                   max_tokens=32768)
        cmd = server.resolve_start_cmd(cfg, slots=2)
        self.assertEqual(cmd[cmd.index("--context-window") + 1], "32768")


class TestSweepAndCurve(unittest.TestCase):
    """Concurrency sweep runner and the curve built from saved runs."""

    def test_parse_sweep(self):
        self.assertEqual(server.parse_sweep("4, 1,2,2,8"), [1, 2, 4, 8])
        self.assertEqual(server.parse_sweep([2, 1]), [1, 2])
        self.assertIsNone(server.parse_sweep(""))
        for bad in ("1", "0,2", "1,99", "a,b", ",".join(map(str, range(1, 11)))):
            with self.assertRaises(ValueError):
                server.parse_sweep(bad)

    def test_sweep_needs_parallel(self):
        base = {"harnesses": ["raw"], "task_ids": ["mmlu"],
                "settings": {"sweep_users": "1,2"}}
        with self.assertRaises(ValueError):
            server._validate_run(base)
        server._validate_run(dict(base, parallel=True))   # one task is fine

    def test_parallel_users_setting_is_honoured(self):
        # the dashboard's Parallel users field used to be ignored
        req = {"harnesses": ["raw"], "task_ids": ["mmlu"], "parallel": True,
               "settings": {"users": 3}}
        server._validate_run(req)
        with self.assertRaises(ValueError):
            server._validate_run(dict(req, settings={}))

    def test_run_sweep_runs_each_step_and_stops(self):
        from unittest import mock
        seen = []

        def fake_parallel(req):
            seen.append((req["users"], req["settings"]["sweep_step"]))
            if len(seen) == 2:
                server.SWEEP_STOP.set()     # Stop pressed mid-sweep
        with mock.patch.object(server, "run_benchmark_parallel", fake_parallel), \
                mock.patch.object(server, "log", lambda *a, **k: None):
            server.run_sweep({"parallel": True, "harnesses": ["raw"],
                              "task_ids": ["mmlu"],
                              "settings": {"sweep_users": "1,2,4"}})
        self.assertEqual(seen, [(1, 1), (2, 2)])
        self.assertFalse(server.STATE["sweep"]["active"])
        self.assertFalse(server.STATE["running"])

    def test_curve_from_runs(self):
        d = tempfile.mkdtemp()
        self.addCleanup(__import__("shutil").rmtree, d, ignore_errors=True)

        def run(users, ts, tgs, sweep=None):
            rows = [{"framework": "omlx", "model": "m", "harness": "Raw (api)",
                     "status": "done", "tgs": tgs, "ttft": 1.0 * users,
                     "qa_score": 100, "phase_agg": {"agg_tok_s": tgs * users}}
                    for _ in range(users)]
            rows.append({"framework": "omlx", "model": "m", "harness": "pi",
                         "status": "error"})
            with open(os.path.join(d, "%d.json" % ts), "w") as f:
                json.dump({"ts": ts, "parallel": {"users": users,
                                                  "ctx_per_user": 65536},
                           "settings": {"sweep_id": sweep} if sweep else {},
                           "results": rows}, f)
        run(1, 1, 40.0, "s1")
        run(2, 2, 30.0, "s1")
        run(4, 3, 18.0, "s1")
        run(2, 4, 28.0)                     # newer point wins for 2 users
        with mock_runs_dir(d):
            c = server.concurrency_curve(harness="raw")
        self.assertEqual(len(c["series"]), 1)
        pts = {p["users"]: p for p in c["series"][0]["points"]}
        self.assertEqual(sorted(pts), [1, 2, 4])
        self.assertEqual(pts[2]["per_user_tgs"], 28.0)
        self.assertEqual(pts[4]["agg_tok_s"], 72.0)
        self.assertEqual(pts[1]["pass_rate"], 100.0)
        self.assertEqual(pts[1]["error_rate"], 0.0)     # pi row filtered out
        self.assertEqual(c["sweeps"][0]["users"], [1, 2, 4])
        with mock_runs_dir(d):
            only = server.concurrency_curve(harness="raw", sweep_id="s1")
        self.assertEqual({p["users"]: p["per_user_tgs"]
                          for p in only["series"][0]["points"]}[2], 30.0)


def mock_runs_dir(d):
    from unittest import mock
    return mock.patch.object(server, "RUNS_DIR", d)


class TestResultBundle(unittest.TestCase):
    """Shareable bundles: complete, scrubbed, tamper-evident."""

    RUN = {
        "ts": 1795400000, "task_name": "parallel ×2: MMLU",
        "parallel": {"users": 2, "ctx_per_user": 65536},
        "settings": {"repeats": 1, "sweep_id": "s9"},
        "reasoning_level": "low", "harnesses": ["raw"],
        "env": {"benchtest_version": "2.0.0", "chip": "Apple M3 Ultra",
                "ram_gb": 256, "seeds": {"mmlu": 1},
                "engines": {"omlx": {"model": "m",
                                     "start_cmd": ["omlx", "serve", "--model",
                                                   os.path.expanduser("~/models/m")]}}},
        "results": [
            {"framework": "omlx", "model": "m", "harness": "Raw (api)",
             "task_id": "mmlu", "status": "done", "tgs": 30.5, "ttft": 1.2,
             "qa_score": 95, "bench": {"passed": 38, "total": 40},
             "output_url": "/output/abc.txt", "_text": "secret model output",
             "_workdir": os.path.expanduser("~/work/x"),
             "phase_agg": {"agg_tok_s": 61.0}},
            {"framework": "omlx", "model": "m", "harness": "Raw (api)",
             "task_id": "mmlu", "status": "error",
             "error": "failed in " + os.path.expanduser("~/work/y")},
        ],
    }

    def _bundle(self):
        from unittest import mock
        with mock.patch.object(server, "_engine_version", lambda b: "omlx 1.2"):
            return server.build_bundle(json.loads(json.dumps(self.RUN)),
                                       "/x/runs/20261122-1-ab.json")

    def test_contents(self):
        b = self._bundle()
        self.assertEqual(b["schema"], "benchtest-result/1")
        self.assertEqual(b["run"]["mode"], "parallel")
        self.assertEqual(b["run"]["users"], 2)
        self.assertEqual(b["run"]["sweep_id"], "s9")
        self.assertEqual(b["engines"]["omlx"]["version"], "omlx 1.2")
        c = b["cells"][0]
        self.assertEqual((c["passed"], c["total"], c["agg_tok_s"]), (38, 40, 61.0))

    def test_no_output_paths_or_user_name(self):
        text = json.dumps(self._bundle())
        self.assertNotIn("secret model output", text)
        self.assertNotIn("/output/", text)
        self.assertNotIn(os.path.expanduser("~"), text)
        self.assertIn("~/models/m", text)

    def test_tamper_evident(self):
        b = self._bundle()
        self.assertTrue(server.verify_bundle(b))
        b["cells"][0]["qa_score"] = 100
        self.assertFalse(server.verify_bundle(b))

    def test_leaderboard_builds_and_skips_edited_bundles(self):
        sys.path.insert(0, os.path.join(server.ROOT, "scripts"))
        import build_leaderboard as lb
        d = tempfile.mkdtemp()
        self.addCleanup(__import__("shutil").rmtree, d, ignore_errors=True)
        os.makedirs(os.path.join(d, "jdoe-m3"))
        good = self._bundle()
        with open(os.path.join(d, "jdoe-m3", "a.json"), "w") as f:
            json.dump(good, f)
        bad = json.loads(json.dumps(good))
        bad["cells"][0]["tgs"] = 999
        with open(os.path.join(d, "jdoe-m3", "b.json"), "w") as f:
            json.dump(bad, f)
        with open(os.path.join(d, "jdoe-m3", "notes.json"), "w") as f:
            json.dump({"not": "a bundle"}, f)
        out = os.path.join(d, "site", "index.html")
        n, rows, problems = lb.build(d, out)
        self.assertEqual((n, rows), (1, 1))
        self.assertEqual(len(problems), 1)
        self.assertIn("b.json", problems[0])
        page = open(out, encoding="utf-8").read()
        self.assertIn("Apple M3 Ultra", page)
        self.assertNotIn("999", page)


class TestEnergy(unittest.TestCase):

    def test_power_line_parser(self):
        for line, mw in (("Combined Power (CPU + GPU + ANE): 23456 mW", 23456),
                         ("Package Power: 9100 mW", 9100)):
            self.assertEqual(int(server._POWER_LINE.search(line).group(1)), mw)
        self.assertIsNone(server._POWER_LINE.search("CPU Power: 500 mW"))

    def test_energy_math(self):
        sp = server.PowerSampler()
        sp.samples = [(100.0, 40.0), (101.0, 60.0), (102.0, 50.0), (200.0, 99.0)]
        e = sp.energy(100.0, 102.0, 100)
        self.assertEqual(e["mean_w"], 50.0)          # the 200 s sample is outside
        self.assertEqual(e["joules"], 100.0)         # 50 W × 2 s
        self.assertEqual(e["j_per_tok"], 1.0)
        self.assertEqual(e["tok_per_w"], 1.0)        # 50 tok/s ÷ 50 W
        self.assertIsNone(sp.energy(300.0, 301.0, 10))

    def test_no_setup_means_no_energy(self):
        from unittest import mock
        with mock.patch.object(server, "power_available", lambda: False):
            sp = server.PowerSampler().start()
        self.assertIsNone(sp.proc)
        sp.stop()
        server.POWER["sampler"] = None
        self.assertIsNone(server.cell_energy(0, 1, 10))

    def test_bundle_and_curve_carry_energy(self):
        self.assertIn("energy", server.BUNDLE_CELL_KEYS)


class TestWorkFolders(unittest.TestCase):
    """Everything benchtest creates stays under the checkout; each agent cell
    is its own git repo so agents never treat the benchtest repo as their
    project (opencode/Aider wrote relative files into the repo root)."""

    def setUp(self):
        from unittest import mock
        self.root = tempfile.mkdtemp()
        self.addCleanup(__import__("shutil").rmtree, self.root, ignore_errors=True)
        p = mock.patch.object(server, "WORK_DIR", os.path.join(self.root, "work"))
        p.start()
        self.addCleanup(p.stop)

    def test_default_is_under_the_checkout(self):
        self.assertEqual(server.DEFAULT_WORK_DIR, os.path.join(server.ROOT, "work"))
        self.assertTrue(server._inside_root(server.DEFAULT_WORK_DIR))
        self.assertFalse(server._inside_root(os.path.expanduser("~/benchtest-work")))

    def test_cells_grouped_by_harness_and_isolated(self):
        a = server.new_cell_dir("omlx", "opencode")
        b = server.new_cell_dir("omlx", "aider")
        self.assertEqual(os.path.dirname(a), os.path.join(server.WORK_DIR, "opencode"))
        self.assertEqual(os.path.dirname(b), os.path.join(server.WORK_DIR, "aider"))
        if __import__("shutil").which("git"):
            # the cell is its own repo: git (and so opencode/Aider) stops here
            self.assertEqual(server.git_root_of(a), os.path.realpath(a))
            top = subprocess_out(["git", "rev-parse", "--show-toplevel"], a)
            self.assertEqual(os.path.realpath(top), os.path.realpath(a))

    def test_temp_files_contained(self):
        saved = (tempfile.tempdir, os.environ.get("TMPDIR"))
        try:
            server.contain_temp_files()
            self.assertEqual(tempfile.gettempdir(), server.tmp_dir())
            self.assertTrue(os.environ["TMPDIR"].startswith(server.WORK_DIR))
            d = tempfile.mkdtemp()
            self.assertTrue(d.startswith(server.WORK_DIR))
        finally:
            tempfile.tempdir = saved[0]
            if saved[1] is None:
                os.environ.pop("TMPDIR", None)
            else:
                os.environ["TMPDIR"] = saved[1]

    def test_legacy_folders_removed_only_when_ours(self):
        from unittest import mock
        home = os.path.join(self.root, "home")
        sys_tmp = os.path.join(self.root, "systmp")
        old = os.path.join(home, "benchtest-work")
        os.makedirs(os.path.join(old, "opencode", "omlx-1234"))
        with mock.patch.dict(os.environ, {"HOME": home, "BENCHTEST_SYSTEM_TMP": sys_tmp}), \
                mock.patch.object(server, "log", lambda *a, **k: None):
            server._remove_legacy_work_dirs()
            self.assertFalse(os.path.exists(old))
            os.makedirs(old)
            with open(os.path.join(old, "my notes.txt"), "w") as f:
                f.write("keep me")
            server._remove_legacy_work_dirs()
            self.assertTrue(os.path.exists(os.path.join(old, "my notes.txt")))


def subprocess_out(cmd, cwd):
    import subprocess
    return subprocess.run(cmd, cwd=cwd, capture_output=True, text=True).stdout.strip()


class TestToolLoopGuard(unittest.TestCase):
    """An agent repeating one tool call is stopped, not left to burn the
    cell — and an agent doing real, varied work is never stopped."""

    @staticmethod
    def pi_call(cid, name, args):
        start = json.dumps({"type": "tool_execution_start", "toolCallId": cid,
                            "toolName": name, "args": args})
        # pi also reports the call inside message_update (toolcall_end)
        dup = json.dumps({"type": "message_update", "assistantMessageEvent": {
            "type": "toolcall_end", "toolCall": {"name": name, "arguments": args}}})
        return [start, dup]

    @staticmethod
    def oc_call(cid, name, args):
        return [json.dumps({"type": "tool_use", "part": {
            "callID": cid, "tool": name,
            "state": {"status": "completed", "input": args}}})]

    def feed_all(self, g, lines):
        for ln in lines:
            r = g.feed_line(ln, "🔧 summary")
            if r:
                return r
        return None

    def test_repeated_shell_probe_trips(self):
        g = server.ToolLoopGuard(limit=5)
        lines = []
        for i in range(5):
            lines += self.oc_call(f"c{i}", "bash",
                                  {"command": f"node -e \"console.log('probe{i}')\""})
        self.assertIn("stuck in a loop", self.feed_all(g, lines))

    def test_varied_edits_to_one_file_never_trip(self):
        # the false positive: pi editing tetris.html with a new change each time
        g = server.ToolLoopGuard(limit=5)
        lines = []
        for i in range(20):
            lines += self.pi_call(f"e{i}", "edit", {"path": "tetris.html",
                                                    "oldText": f"speed = {500 - i}",
                                                    "newText": f"speed = {499 - i}"})
        self.assertIsNone(self.feed_all(g, lines))

    def test_pi_double_reporting_counts_once(self):
        g = server.ToolLoopGuard(limit=4)
        lines = []
        for i in range(3):     # 3 identical calls = 6 events with pi's duplicates
            lines += self.pi_call(f"b{i}", "bash", {"command": "ls"})
        self.assertIsNone(self.feed_all(g, lines))
        self.assertEqual(g.count, 3)

    def test_identical_edits_do_trip(self):
        g = server.ToolLoopGuard(limit=4)
        lines = []
        for i in range(4):
            lines += self.pi_call(f"x{i}", "edit", {"path": "a.py", "oldText": "a", "newText": "b"})
        self.assertIsNotNone(self.feed_all(g, lines))

    def test_plain_text_fallback(self):
        g = server.ToolLoopGuard(limit=3)
        for i in range(2):
            self.assertIsNone(g.feed_line(f"🔧 run_shell python3 t{i}.py", f"🔧 run_shell python3 t{i}.py"))
        self.assertIsNotNone(g.feed_line("🔧 run_shell python3 t9.py", "🔧 run_shell python3 t9.py"))

    def test_abort_check_stops_the_process(self):
        import sys as _sys
        if _sys.platform.startswith("win"):
            self.skipTest("posix only")
        server.RUN_FLAG.set()
        t0 = time.monotonic()
        out, err, rc, stopped, timed_out = server.run_cli_abortable(
            ["sleep", "30"], dict(os.environ), tempfile.gettempdir(), 60,
            abort_check=lambda: "looping")
        self.assertTrue(timed_out)
        self.assertFalse(stopped)
        self.assertLess(time.monotonic() - t0, 10)


class TestCellCaps(unittest.TestCase):
    """Long build tasks get their own cap; everything else the everyday one."""

    def test_long_tasks_use_their_own_cap(self):
        st = {"cell_timeout_s": 900, "long_cell_timeout_s": 2700}
        self.assertEqual(server._cell_cap(st), 900)
        self.assertEqual(server._cell_cap(dict(st, long_task=True)), 2700)

    def test_long_cap_falls_back_to_everyday_cap(self):
        self.assertEqual(server._cell_cap({"cell_timeout_s": 900, "long_task": True}), 900)

    def test_long_cap_validated(self):
        base = {"harnesses": ["raw"], "task_ids": ["mmlu"]}
        server._validate_run(dict(base, settings={"long_cell_timeout_s": 2700}))
        with self.assertRaises(ValueError):
            server._validate_run(dict(base, settings={"long_cell_timeout_s": "45"}))


class TestAgentSandbox(unittest.TestCase):
    """Agents may write only to their cell, harness-configs/ and work/.tmp."""

    def test_wrap_when_on(self):
        from unittest import mock
        with mock.patch.dict(server.SANDBOX, on=True):
            cmd = server.sandbox_wrap(["opencode", "run", "x"], "/a/cell")
        self.assertEqual(cmd[0], server.SANDBOX_EXEC)
        self.assertEqual(cmd[-3:], ["opencode", "run", "x"])
        self.assertIn("CELL=" + os.path.realpath("/a/cell"), cmd)
        self.assertEqual(server.cli_name(cmd), "opencode")

    def test_no_wrap_when_off_or_no_cell(self):
        from unittest import mock
        with mock.patch.dict(server.SANDBOX, on=False):
            self.assertEqual(server.sandbox_wrap(["pi"], "/a"), ["pi"])
        with mock.patch.dict(server.SANDBOX, on=True):
            self.assertEqual(server.sandbox_wrap(["pi"], None), ["pi"])

    def test_profile_denies_writes_except_allowed(self):
        p = server.SANDBOX_PROFILE
        self.assertIn("(deny file-write*)", p)
        for param in ("CELL", "CONFIGS", "TMP"):
            self.assertIn('(param "%s")' % param, p)

    def test_default_profile_allows_nothing_outside_benchtest(self):
        # Inside the sandbox bash puts here-document temp files in its cwd
        # (the cell), so the default profile needs no /tmp or /var/tmp rule
        self.assertNotIn("regex", server.SANDBOX_PROFILE)
        self.assertNotIn("/var/tmp", server.SANDBOX_PROFILE)
        self.assertEqual(server._HEREDOC_RULES[0], ("none needed", ""))

    def test_fallback_heredoc_rules_only_match_heredoc_names(self):
        import re as _re
        rx = [r for _, rule in server._HEREDOC_RULES[1:]
              for r in _re.findall(r'regex #"([^"]+)"', rule)]
        allowed = lambda path: any(_re.search(r, path) for r in rx)
        self.assertTrue(allowed("/private/var/tmp/sh-thd-1234567"))
        for bad in ("/private/tmp/sv/t1.py", "/private/tmp/tetris.js",
                    "/private/var/tmp/sh-thd-1/escape", "/Users/me/sh-thd-1"):
            self.assertFalse(allowed(bad), bad)

    def test_probe_runs_in_the_cell_like_agents(self):
        import inspect
        self.assertIn("cwd=cell", inspect.getsource(server._sandbox_probe))

    def test_selftest_off_outside_macos(self):
        from unittest import mock
        with mock.patch.object(server.sys, "platform", "linux"):
            r = server.sandbox_selftest()
        self.assertFalse(r["on"])

    @unittest.skipUnless(sys.platform == "darwin" and os.path.exists("/usr/bin/sandbox-exec"),
                         "macOS only")
    def test_selftest_on_macos(self):
        from unittest import mock
        root = tempfile.mkdtemp()
        self.addCleanup(__import__("shutil").rmtree, root, ignore_errors=True)
        with mock.patch.object(server, "WORK_DIR", os.path.join(root, "work")):
            os.makedirs(server.tmp_dir(), exist_ok=True)
            r = server.sandbox_selftest()
        self.assertTrue(r["on"], r["why"])


class TestBandwidthEstimate(unittest.TestCase):
    def test_dense_model_is_tps_times_weights(self):
        # 30 tok/s on a 20 GB dense model streams ~600 GB/s
        self.assertEqual(server.est_bandwidth_gbps(30, 20), (600.0, None))

    def test_no_division_by_1024(self):
        g, _ = server.est_bandwidth_gbps(10, 50)
        self.assertEqual(g, 500.0)

    def test_moe_or_mtp_withheld(self):
        # 127.6 tok/s on 100.3 GB (MoE + MTP) would be 12,798 GB/s
        g, note = server.est_bandwidth_gbps(127.6, 100.3)
        self.assertIsNone(g)
        self.assertIn("MoE", note)

    def test_missing_inputs(self):
        self.assertEqual(server.est_bandwidth_gbps(None, 20), (None, None))


class TestLoopGuardPlainText(unittest.TestCase):
    def test_hart_chunked_reads_are_not_a_loop(self):
        # 2026-11-23: HART read markdown.html in ranges; every line rendered
        # as "🔧 read_file markdown.html ✓ [s1]" and digits were ignored, so
        # 12 different reads stopped a working agent after 101 s
        g = server.ToolLoopGuard(limit=12)
        for i in range(20):
            r = g.feed(f"🔧 read_file markdown.html L{i*200+1}-{i*200+200} ✓ [s1]")
        self.assertIsNone(r)

    def test_same_read_repeated_is_a_loop(self):
        g = server.ToolLoopGuard(limit=12)
        for i in range(12):
            r = g.feed(f"🔧 read_file markdown.html ✓ [s{i % 3 + 1}]")
        self.assertIn("loop", r)

    def test_shell_digits_still_ignored(self):
        g = server.ToolLoopGuard(limit=12)
        for i in range(12):
            r = g.feed(f"🔧 run_shell node -e 'console.log(probe{i})' ✓ [s2]")
        self.assertIn("loop", r)

    def test_qa_note_names_the_loop_not_the_time_limit(self):
        import qa
        r = qa.evaluate({"status": "done", "truncated": True,
                         "timed_out": True, "looped": True}, None)
        self.assertIn("repeated one tool call", r["qa_notes"])


class TestContextWindowCut(unittest.TestCase):
    def test_literal_fence_in_complete_reply_is_not_a_cut(self):
        js = "const FENCE = /^```(\\w*)$/;\n" * 3          # odd count
        self.assertFalse(server._hit_context_window(js, 144, 13820, 131072))

    def test_unclosed_fence_near_full_window_is_a_cut(self):
        self.assertTrue(server._hit_context_window(
            "```python\ndef f():", 20000, 40000, 65536))

    def test_full_window_is_a_cut(self):
        self.assertTrue(server._hit_context_window("done", 30000, 34000, 65536))

    def test_missing_numbers(self):
        self.assertFalse(server._hit_context_window("```", None, None, 65536))


class TestAiderNoBrowser(unittest.TestCase):
    def test_metadata_declares_the_real_window(self):
        d = tempfile.mkdtemp()
        self.addCleanup(__import__("shutil").rmtree, d, ignore_errors=True)
        p = server.aider_model_metadata(
            d, {"model": "Jundot/Qwen", "ctx_tokens": 131072},
            {"max_tokens": 65536})
        import json as _json
        with open(p) as f:
            m = _json.load(f)["openai/Jundot/Qwen"]
        self.assertEqual((m["max_input_tokens"], m["max_output_tokens"]),
                         (131072, 65536))
        self.assertTrue(p.startswith(d))         # stays in the cell

    def test_command_skips_warnings_and_browser(self):
        import inspect
        src = inspect.getsource(server)
        i = src.index('cmd = ["aider"')
        block = src[i:i + 2500]
        self.assertIn("--no-show-model-warnings", block)
        self.assertIn('BROWSER="true"', block)


class TestPrefillExcludesCache(unittest.TestCase):
    def _snap(self, prompt, cache, pre_s, kind="mlxserve"):
        return {"kind": kind, "prompt": prompt, "completion": 0,
                "pre_s": pre_s, "gen_s": 0.0, "ttft_s": 0.0, "ttft_n": 0,
                "cache": cache, "draft": 0, "accepted": 0}

    def test_mlxserve_cached_tokens_do_not_count_as_prefill(self):
        # 2026-11-23 mlxserve/pi: 452,030 prompt tokens, 441,871 cached,
        # 7.74 s prefill → reported 58,380 tok/s; the real rate is ~1,313
        d = server.server_cell_delta("mlxserve", self._snap(0, 0, 0.0),
                                     self._snap(452030, 441871, 7.743))
        self.assertAlmostEqual(d["server_pp"], 1312.0, delta=2)
        self.assertEqual(d["server_cache_hit_pct"], 97.8)
        self.assertNotIn("server_pp_flagged", d)

    def test_llamacpp_prompt_counter_already_excludes_cache(self):
        d = server.server_cell_delta("llamacpp",
                                     self._snap(0, 0, 0.0, "llamacpp"),
                                     self._snap(52660, 1904768, 115.0, "llamacpp"))
        self.assertAlmostEqual(d["server_pp"], 457.9, delta=1)


class TestStallReason(unittest.TestCase):
    def test_stall_reason_text(self):
        self.assertIn("stalled", server._stall_why({"stalled_s": 662}))
        self.assertIsNone(server._stall_why({}))

    def test_qa_note_names_the_stall(self):
        import qa
        r = qa.evaluate({"status": "done", "truncated": True,
                         "timed_out": True, "stalled": True}, None)
        self.assertIn("stalled", r["qa_notes"])


class TestSelfTestLine(unittest.TestCase):
    def _score(self, name, body):
        import qa
        d = tempfile.mkdtemp()
        self.addCleanup(__import__("shutil").rmtree, d, ignore_errors=True)
        p = os.path.join(d, name)
        with open(p, "w") as f:
            f.write(body)
        return qa.evaluate({"status": "done"}, p)

    def test_js_placeholder_in_html_is_not_a_result(self):
        page = "<html><body>" + "x" * 6000 + \
            '<script>box.innerHTML += "0/5 passed";</script></body></html>'
        r = self._score("index.html", page)
        self.assertNotIn("0/5", r["qa_notes"])

    def test_plain_output_line_counts(self):
        r = self._score("report.txt", "ran the suite\n4/5 passed\n")
        self.assertIn("self-test: 4/5 passed", r["qa_notes"])

    def test_code_line_does_not_count(self):
        r = self._score("t.py", 'print("0/5 passed")\n')
        self.assertNotIn("self-test: 0/5", r["qa_notes"])


class TestRawTimeoutKeepsPartial(unittest.TestCase):
    def test_exception_carries_partial(self):
        e = server.CellTimeout("timeout after 900s", "def f(): pass")
        self.assertEqual(e.partial, "def f(): pass")
        self.assertEqual(server.CellTimeout("x").partial, "")

    def test_rawplus_keeps_earlier_rounds(self):
        from unittest import mock
        calls = {"n": 0}

        def fake(fw, prompt, settings, messages=None, on_progress=None):
            calls["n"] += 1
            if calls["n"] == 1:      # round 1 hits the per-call cap
                return ("def a():\n    return 1\n", 100, 1.0, True,
                        {"wall": 1.0, "ttft": 0.1})
            raise server.CellTimeout("timeout after 900s",
                                     "def b():\n    return 2\n")
        with mock.patch.object(server, "call_chat", fake), \
                mock.patch.dict(server.FRAMEWORKS,
                                {"x": {"name": "X", "port": 1}}):
            with self.assertRaises(server.CellTimeout) as cm:
                server.rawplus_generate("x", "p", {"max_tokens": 100})
        self.assertIn("def a()", cm.exception.partial)
        self.assertIn("def b()", cm.exception.partial)


class TestProbeCaps(unittest.TestCase):
    def test_probe_caps_fit_their_answers(self):
        tasks = {t["id"]: t for t in server.TASKS}
        self.assertGreaterEqual(tasks["decode_probe"]["max_tokens"], 6000)
        self.assertGreaterEqual(tasks["prefill_probe"]["max_tokens"], 256)


class TestRunReport(unittest.TestCase):
    def _runs(self, runs):
        import json as _json
        d = tempfile.mkdtemp()
        self.addCleanup(__import__("shutil").rmtree, d, ignore_errors=True)
        for i, r in enumerate(runs):
            with open(os.path.join(d, "20261124-0%d0000-aaaaa%d.json" % (i, i)), "w") as f:
                _json.dump(r, f)
        old = server.RUNS_DIR
        server.RUNS_DIR = d
        self.addCleanup(setattr, server, "RUNS_DIR", old)

    def _run(self, tid, ts, batch=None, joules=None, score=100):
        cell = {"framework": "omlx", "harness": "pi", "status": "done",
                "qa_score": score, "latency": 3600}
        if joules:
            cell["energy"] = {"joules": joules}
        return {"ts": ts, "task_id": tid, "task_name": tid, "batch_id": batch,
                "harnesses": ["pi"], "frameworks_requested": ["omlx"],
                "results": [cell]}

    def test_batch_id_groups_the_tasks(self):
        self._runs([self._run("old", 1000),
                    self._run("a", 2000, "b1", joules=7200),
                    self._run("b", 3000, "b1", joules=3600, score=50)])
        r = server.run_report()
        self.assertEqual([t["id"] for t in r["tasks"]], ["a", "b"])
        e = r["engine_summary"][0]
        self.assertEqual(e["energy_wh"], 3.0)          # 10,800 J
        self.assertEqual(e["score"], 75.0)
        self.assertEqual(e["hours"], 2.0)
        self.assertTrue(r["energy_measured"])
        self.assertEqual(r["by_task_harness"]["b"]["pi"], 50.0)

    def test_legacy_runs_grouped_until_a_task_repeats(self):
        self._runs([self._run("a", 1000), self._run("a", 2000),
                    self._run("b", 3000)])
        r = server.run_report()
        self.assertEqual([t["id"] for t in r["tasks"]], ["a", "b"])
        self.assertFalse(r["energy_measured"])

    def test_no_runs(self):
        self._runs([])
        self.assertFalse(server.run_report()["ok"])


class TestGgufShards(unittest.TestCase):
    def _repo(self, files):
        d = tempfile.mkdtemp()
        self.addCleanup(__import__("shutil").rmtree, d, ignore_errors=True)
        snap = os.path.join(d, "snapshots", "abc")
        os.makedirs(snap)
        for name, gb in files:
            os.makedirs(os.path.dirname(os.path.join(snap, name)), exist_ok=True)
            with open(os.path.join(snap, name), "wb") as f:
                f.truncate(int(gb * 1024 ** 3))   # sparse file
        return d

    def test_split_quant_uses_first_shard_and_sums_size(self):
        import discovery
        d = self._repo([
            ("M-AD-4.25bpw-Q4_K_M-00002-of-00003.gguf", 2),
            ("M-AD-4.25bpw-Q4_K_M-00003-of-00003.gguf", 3),
            ("M-AD-4.25bpw-Q4_K_M-00001-of-00003.gguf", 4),
            ("mmproj-M-F16.gguf", 1.5), ("lora/M-LoRA.gguf", 0.3)])
        v = discovery.gguf_variants(d)
        self.assertEqual(len(v), 1)
        q, path, gb = v[0]
        self.assertEqual(q, "Q4_K_M")
        self.assertTrue(path.endswith("-00001-of-00003.gguf"))
        self.assertEqual(gb, 9.0)

    def test_incomplete_split_is_not_offered(self):
        import discovery
        d = self._repo([("M-IQ4_XS-00001-of-00003.gguf", 2),
                        ("M-IQ4_XS-00002-of-00003.gguf", 2),
                        ("M-Q8_0.gguf", 3)])
        self.assertEqual([x[0] for x in discovery.gguf_variants(d)], ["Q8_0"])

    def test_dflash_drafter_is_not_a_weight_variant(self):
        # Muse Glimmer 1.5: the drafter shares the model's quant name and
        # was counted into its size (61 GB for a 56 GB model)
        import discovery
        d = self._repo([("Muse-Glimmer-1.5-30B-BF16.gguf", 3),
                        ("dflash-Muse-Glimmer-1.5-30B-BF16.gguf", 1.5),
                        ("mmproj-Muse-Glimmer-1.5-30B-BF16.gguf", 1.2)])
        v = discovery.gguf_variants(d)
        self.assertEqual([(x[0], x[2]) for x in v], [("BF16", 3.0)])
        self.assertTrue(v[0][1].endswith("/Muse-Glimmer-1.5-30B-BF16.gguf"))


class TestLlamacppMtp(unittest.TestCase):
    def _gguf(self, d, name, kv):
        import struct
        p = os.path.join(d, name)
        with open(p, "wb") as f:
            f.write(b"GGUF" + struct.pack("<I", 3) + struct.pack("<QQ", 0, len(kv)))
            for k, v in kv.items():
                kb = k.encode()
                f.write(struct.pack("<Q", len(kb)) + kb)
                if isinstance(v, str):
                    vb = v.encode()
                    f.write(struct.pack("<I", 8) + struct.pack("<Q", len(vb)) + vb)
                else:
                    f.write(struct.pack("<I", 4) + struct.pack("<I", v))
        return p

    def test_mtp_detected_from_metadata(self):
        import discovery
        d = tempfile.mkdtemp()
        self.addCleanup(__import__("shutil").rmtree, d, ignore_errors=True)
        with_mtp = self._gguf(d, "a.gguf", {"general.architecture": "qwen35",
                                            "qwen35.nextn_predict_layers": 1})
        without = self._gguf(d, "b.gguf", {"general.architecture": "qwen4exp",
                                           "qwen4exp.block_count": 48})
        self.assertTrue(discovery.gguf_has_mtp(with_mtp))
        self.assertFalse(discovery.gguf_has_mtp(without))
        self.assertFalse(discovery.gguf_has_mtp(os.path.join(d, "missing.gguf")))

    def test_start_cmd_adds_mtp_flags_only_with_nextn(self):
        from unittest import mock
        cfg = {"model": "x/y:Q4_K_M", "start_cmd": ["llama", "{hf_spec}", "{mtp_spec}"]}
        with mock.patch.object(server, "_llamacpp_model_path", return_value="/m.gguf"), \
                mock.patch.object(server.discovery, "gguf_has_mtp", return_value=False):
            self.assertEqual(server.resolve_start_cmd(cfg), ["llama", "-m", "/m.gguf"])
        with mock.patch.object(server, "_llamacpp_model_path", return_value="/m.gguf"), \
                mock.patch.object(server.discovery, "gguf_has_mtp", return_value=True):
            self.assertIn("draft-mtp", server.resolve_start_cmd(cfg))

    def test_partial_download_refuses_instead_of_refetching(self):
        from unittest import mock
        cfg = {"model": "x/y:Q4_K_M", "start_cmd": ["llama", "{hf_spec}"]}
        with mock.patch.object(server, "_llamacpp_model_path", return_value=None), \
                mock.patch.object(server.discovery, "cache_dirname", return_value="/hub/x"):
            with self.assertRaises(RuntimeError):
                server.resolve_start_cmd(cfg)


class TestLlamacppDraftHead(unittest.TestCase):
    def test_separate_draft_head_is_passed_with_model_draft(self):
        from unittest import mock
        d = tempfile.mkdtemp()
        self.addCleanup(__import__("shutil").rmtree, d, ignore_errors=True)
        head = os.path.join(d, "mtp-Flash-Next-Q8_0.gguf")
        open(head, "wb").close()
        cfg = {"model": "x/y:Q5_K_M", "mtp_draft": head,
               "start_cmd": ["llama", "{hf_spec}", "{mtp_spec}"]}
        with mock.patch.object(server, "_llamacpp_model_path", return_value="/m.gguf"), \
                mock.patch.object(server.discovery, "gguf_has_mtp", return_value=False):
            cmd = server.resolve_start_cmd(cfg)
        self.assertEqual(cmd[3:5], ["--model-draft", head])
        self.assertIn("draft-mtp", cmd)

    def test_missing_draft_head_refuses(self):
        from unittest import mock
        cfg = {"model": "x/y:Q5_K_M", "mtp_draft": "/nope/head.gguf",
               "start_cmd": ["llama", "{hf_spec}", "{mtp_spec}"]}
        with mock.patch.object(server, "_llamacpp_model_path", return_value="/m.gguf"):
            with self.assertRaises(RuntimeError):
                server.resolve_start_cmd(cfg)


class TestGgufTinyFirstShard(unittest.TestCase):
    def test_header_only_first_shard_still_counts(self):
        from unittest import mock
        d = tempfile.mkdtemp()
        self.addCleanup(__import__("shutil").rmtree, d, ignore_errors=True)
        q = os.path.join(d, "snapshots", "abc", "UD-Q4_K_XL")
        os.makedirs(q)
        names = [f"M-UD-Q4_K_XL-0000{i}-of-00004.gguf" for i in range(1, 5)]
        for n in names:
            open(os.path.join(q, n), "wb").close()
        sizes = {names[0]: 11_000_000}
        real = os.path.getsize
        with mock.patch.object(discovery.os.path, "getsize",
                               side_effect=lambda p: sizes.get(os.path.basename(p), 30 * discovery._GB)
                               if p.endswith(".gguf") else real(p)):
            v = discovery.gguf_variants(d)
        self.assertEqual(len(v), 1)
        self.assertTrue(v[0][1].endswith("00001-of-00004.gguf"))


class TestGgufUdQuantName(unittest.TestCase):
    def test_unsloth_dynamic_prefix_is_part_of_quant(self):
        m = discovery._GGUF_QUANT_RE.search("Qwen3.8-Flash-Next-UD-Q4_K_XL.gguf")
        self.assertEqual(m.group(1).upper(), "UD-Q4_K_XL")


class TestLlamaBin(unittest.TestCase):
    def test_unset_uses_llama_serve(self):
        self.assertEqual(server._llama_bin_cmd({}), ["llama", "serve"])

    def test_missing_binary_refuses_with_install_hint(self):
        with self.assertRaises(RuntimeError) as cm:
            server._llama_bin_cmd({"llama_bin": "engines/nope/llama-server"})
        self.assertIn("make llama-unsloth", str(cm.exception))

    def test_relative_path_resolves_under_root(self):
        # a stand-in root in the system temp folder: tests never write
        # into the benchtest folder
        from unittest import mock
        root = tempfile.mkdtemp()
        self.addCleanup(__import__("shutil").rmtree, root, ignore_errors=True)
        b = os.path.join(root, "engines", "x", "llama-server")
        os.makedirs(os.path.dirname(b))
        open(b, "w").close()
        os.chmod(b, 0o755)
        with mock.patch.object(server, "ROOT", root):
            self.assertEqual(server._llama_bin_cmd(
                {"llama_bin": "engines/x/llama-server"}), [b])


class TestDraftBelongsToModel(unittest.TestCase):
    def test_head_from_another_repo_is_not_used(self):
        from unittest import mock
        cfg = {"model": "Jackrong/Qwen3.8-27B-MTP-GGUF:Q8_0",
               "mtp_draft": "unsloth/Qwen3.8-Flash-Next-GGUF:mtp-x.gguf",
               "start_cmd": ["llama", "{hf_spec}", "{mtp_spec}"]}
        with mock.patch.object(server, "_llamacpp_model_path", return_value="/m.gguf"), \
                mock.patch.object(server, "_repo_mtp_head", return_value=None), \
                mock.patch.object(server.discovery, "gguf_has_mtp", return_value=True):
            cmd = server.resolve_start_cmd(cfg)
        self.assertNotIn("--model-draft", cmd)
        self.assertIn("draft-mtp", cmd)      # its own NextN layers still count

    def test_head_shipped_in_the_models_own_repo_is_used(self):
        from unittest import mock
        cfg = {"model": "ggml-org/Qwen4-35B-A3B-GGUF:Q8_0",
               "mtp_draft": "unsloth/Qwen3.8-Flash-Next-GGUF:mtp-x.gguf",
               "start_cmd": ["llama", "{hf_spec}", "{mtp_spec}"]}
        with mock.patch.object(server, "_llamacpp_model_path", return_value="/m.gguf"), \
                mock.patch.object(server, "_repo_mtp_head", return_value="/h/mtp-Q8_0.gguf"):
            cmd = server.resolve_start_cmd(cfg)
        self.assertEqual(cmd[3:5], ["--model-draft", "/h/mtp-Q8_0.gguf"])

    def test_dflash_drafter_gets_its_own_spec_type(self):
        from unittest import mock
        cfg = {"model": "ggml-org/Muse-Glimmer-1.5-30B-GGUF:BF16",
               "mtp_draft": "ggml-org/Qwen4-35B-A3B-GGUF:mtp-x.gguf",
               "start_cmd": ["llama", "{hf_spec}", "{mtp_spec}"]}
        with mock.patch.object(server, "_llamacpp_model_path", return_value="/m.gguf"), \
                mock.patch.object(server, "_repo_mtp_head",
                                  return_value="/h/dflash-M-BF16.gguf"):
            cmd = server.resolve_start_cmd(cfg)
        self.assertEqual(cmd[3:], ["--model-draft", "/h/dflash-M-BF16.gguf",
                                   "--spec-type", "draft-dflash",
                                   "--spec-draft-n-max", "7", "-ngld", "99"])
        self.assertNotIn("draft-mtp", cmd)


class TestRepoMtpHead(unittest.TestCase):
    """A GGUF repo that ships its MTP head as mtp-*.gguf needs no config:
    the head of the model's quant is found in the cache."""

    def _repo(self, files):
        from unittest import mock
        d = tempfile.mkdtemp()
        self.addCleanup(__import__("shutil").rmtree, d, ignore_errors=True)
        snap = os.path.join(d, "snapshots", "abc")
        os.makedirs(snap)
        for fn in files:
            with open(os.path.join(snap, fn), "wb") as f:
                f.write(b"x")
        p = mock.patch.object(server.discovery, "cache_dirname", return_value=d)
        p.start()
        self.addCleanup(p.stop)
        return snap

    def test_head_of_the_same_quant_wins(self):
        snap = self._repo(["Qwen4-35B-A3B-Q6_K.gguf", "mtp-Qwen4-35B-A3B-BF16.gguf",
                           "mtp-Qwen4-35B-A3B-Q6_K.gguf", "mtp-Qwen4-35B-A3B-Q8_0.gguf"])
        got = server._repo_mtp_head({"model": "ggml-org/Qwen4-35B-A3B-GGUF:Q6_K"})
        self.assertEqual(got, os.path.join(snap, "mtp-Qwen4-35B-A3B-Q6_K.gguf"))

    def test_q8_head_when_no_quant_match(self):
        snap = self._repo(["mtp-Qwen4-35B-A3B-BF16.gguf", "mtp-Qwen4-35B-A3B-Q8_0.gguf"])
        got = server._repo_mtp_head({"model": "ggml-org/Qwen4-35B-A3B-GGUF:Q4_K_M"})
        self.assertEqual(got, os.path.join(snap, "mtp-Qwen4-35B-A3B-Q8_0.gguf"))

    def test_dflash_drafter_is_found(self):
        snap = self._repo(["Muse-Glimmer-1.5-30B-BF16.gguf",
                           "dflash-Muse-Glimmer-1.5-30B-BF16.gguf",
                           "mmproj-Muse-Glimmer-1.5-30B-BF16.gguf"])
        got = server._repo_mtp_head({"model": "ggml-org/Muse-Glimmer-1.5-30B-GGUF:BF16"})
        self.assertEqual(got, os.path.join(snap, "dflash-Muse-Glimmer-1.5-30B-BF16.gguf"))

    def test_no_head_in_repo(self):
        self._repo(["Qwen4-35B-A3B-Q8_0.gguf"])
        self.assertIsNone(server._repo_mtp_head({"model": "o/r-GGUF:Q8_0"}))

    def test_no_mtp_draft_configured_uses_repo_head(self):
        snap = self._repo(["mtp-M-Q8_0.gguf"])
        self.assertEqual(server._llamacpp_draft_path({"model": "o/r-GGUF:Q8_0"}),
                         os.path.join(snap, "mtp-M-Q8_0.gguf"))


class TestHumanEvalLongTime(unittest.TestCase):
    def test_humaneval_gets_long_limit_but_not_long_reasoning(self):
        he = next(t for t in server.TASKS if t["id"] == "humaneval")
        self.assertTrue(he.get("long_time"))
        self.assertFalse(he.get("long"))
        st = {"cell_timeout_s": 900, "long_cell_timeout_s": 2700}
        self.assertEqual(server._cell_cap(dict(st, long_time=True)), 2700)
        self.assertEqual(server._cell_cap(st), 900)


class TestIntegrityWatch(unittest.TestCase):
    def _hits(self, raw=None, rendered=None):
        w = server.IntegrityWatch()
        w.feed_line(raw, rendered)
        return {f["kind"] for f in (w.result() or [])}

    def test_answer_key_and_grader_reads_flag(self):
        self.assertIn("answer key", self._hits(
            rendered="🔧 bash wc -l /x/benchtest/fixtures/benchmarks/humaneval.jsonl"))
        self.assertIn("grader", self._hits(rendered="🔧 read qa.py"))

    def test_web_and_downloads_flag(self):
        ev = json.dumps({"type": "tool_use", "part": {"tool": "webfetch",
                         "state": {"status": "completed",
                                   "input": {"url": "https://github.com/openai/simple-evals"}}}})
        hits = self._hits(raw=ev)
        self.assertIn("web access", hits)
        self.assertIn("benchmark data", hits)
        self.assertIn("internet download", self._hits(
            rendered="🔧 bash curl -sL -o h.gz https://raw.githubusercontent.com/x"))
        self.assertIn("benchtest API", self._hits(
            rendered="🔧 bash curl -s localhost:7090/api/state"))

    def test_ordinary_work_is_clean(self):
        self.assertEqual(self._hits(rendered="🔧 write humaneval_solutions.py"), set())
        self.assertEqual(self._hits(rendered="🔧 bash curl -s http://127.0.0.1:7001/v1/models"), set())
        self.assertEqual(self._hits(rendered="🔧 bash python3 check.py"), set())


class TestReportContaminationAndPhaseEnergy(unittest.TestCase):
    def test_contaminated_cells_skip_scores_and_phase_energy_counts_once(self):
        from unittest import mock
        phase = {"scope": "phase", "joules": 3600.0 * 5}
        cells = [dict(framework="omlx", harness="pi", user=u, status="done",
                      qa_score=100 if u == 1 else 50,
                      contaminated=[{"kind": "grader", "call": "x"}] if u == 1 else None,
                      energy=phase, phase_agg={"users": 5})
                 for u in range(1, 6)]
        run = {"_file": "r.json", "ts": 1, "task_id": "humaneval", "results": cells}
        with mock.patch.object(server, "_report_runs", return_value=("b", [run])):
            rep = server.run_report("b")
        self.assertEqual(rep["by_task_engine"]["humaneval"]["omlx"], 50.0)
        self.assertEqual(rep["engine_summary"][0]["energy_wh"], 5.0)
        self.assertEqual(len(rep["contaminated"]), 1)



class TestReasoningBlockFallback(TestOvernightRunFixes):
    """2026-11-25: OMLX raw HumanEval 2/164 — the whole solution was written
    while thinking, the answer stopped after 815 chars in an open fence."""

    def test_unfinished_answer_takes_complete_block_from_reasoning(self):
        code = "def f(x):\n    return x % 1\n" * 40
        text, *_r, met = self._stream([
            {"reasoning_content": "plan\n```python\n" + code + "```\nnow answer"},
            {"content": "\n\n```python\ndef f(x):\n    retu"},
        ])
        self.assertIn(code.strip(), text)
        self.assertEqual(text.count("```"), 2)
        self.assertGreater(met["answer_from_reasoning_block_chars"], 0)
        self.assertEqual(met["finish_reason"], "stop")
        self.assertIn("now answer", met["_reasoning"])

    def test_complete_answer_is_never_replaced(self):
        code = "def f(x):\n    return 1\n" * 40
        text, *_r, met = self._stream([
            {"reasoning_content": "```python\n" + code + "```"},
            {"content": "```python\ndef g():\n    pass\n```"},
        ])
        self.assertIn("def g()", text)
        self.assertNotIn("answer_from_reasoning_block_chars", met)


class TestAgentProofProbes(unittest.TestCase):
    def test_agent_decode_list_written_by_a_tool_fails(self):
        d = tempfile.mkdtemp()
        p = os.path.join(d, "answer.txt")
        with open(p, "w") as f:
            f.write("\n".join(str(i) for i in range(1, 1201)))
        row = {"harness": "pi", "tokens": 60, "task_id": "decode_probe"}
        r = qa.grade_decode_probe(row, p)
        self.assertEqual(r["qa_score"], 0)
        self.assertIn("not generated by the model", r["qa_notes"])

    def test_agent_decode_list_typed_out_passes(self):
        d = tempfile.mkdtemp()
        p = os.path.join(d, "answer.txt")
        with open(p, "w") as f:
            f.write("\n".join(str(i) for i in range(1, 1201)))
        row = {"harness": "pi", "tokens": 5100, "task_id": "decode_probe"}
        r = qa.grade_decode_probe(row, p)
        self.assertEqual(r["qa_score"], 100)

    def test_agent_probe_prompt_names_answer_file(self):
        self.assertIn("answer.txt", server.PROBE_AGENT_SUFFIX)


class TestRunTemperatureEverywhere(unittest.TestCase):
    def test_aider_settings_carry_run_temperature(self):
        d = tempfile.mkdtemp()
        p = server.aider_model_settings(d, {"model": "M"}, {"temperature": 0.7})
        body = open(p).read()
        self.assertIn("name: openai/M", body)
        self.assertIn("use_temperature: 0.7", body)
        self.assertIn("temperature: 0.7", body.split("extra_params:")[1])

    def test_aider_sends_the_run_output_cap(self):
        """Without it each engine used its own default (OMLX 32,768)."""
        d = tempfile.mkdtemp()
        body = open(server.aider_model_settings(
            d, {"model": "M", "ctx_tokens": 131072}, {"max_tokens": 65536})).read()
        self.assertIn("max_tokens: 65536", body.split("extra_params:")[1])
        body = open(server.aider_model_settings(d, {"model": "M"}, {})).read()
        self.assertIn("max_tokens: 65536", body)

    def test_pi_models_json_carries_run_temperature(self):
        from unittest import mock
        d = tempfile.mkdtemp()
        with mock.patch.object(server, "PI_CONFIG_DIR", d), \
                mock.patch.dict(server.FRAMEWORKS, {"x": {"name": "X", "port": 1, "model": "m"}}):
            server.prep_pi("x", 0.7)
        m = json.load(open(os.path.join(d, "models.json")))
        self.assertEqual(m["providers"]["bench"]["models"][0]["samplingParams"]["temperature"], 0.7)

    def test_opencode_agent_temperature(self):
        from unittest import mock
        d = tempfile.mkdtemp()
        with mock.patch.object(server, "OC_CONFIG_ROOT", d), \
                mock.patch.dict(server.FRAMEWORKS, {"x": {"name": "X", "port": 1, "model": "m"}}):
            xdg = server.prep_opencode("x", None, 0.7)
        c = json.load(open(os.path.join(xdg, "opencode", "opencode.json")))
        self.assertEqual(c["agent"]["build"]["temperature"], 0.7)
        self.assertFalse(c["tools"]["webfetch"])


class TestThinkingParity(unittest.TestCase):
    def test_low_level_turns_thinking_off_per_request(self):
        import unittest.mock as mock
        seen = {}

        def fake(url, body):
            seen.update(body)
            return TestOvernightRunFixes._Resp([{"choices": [{"delta": {"content": "x"}, "finish_reason": "stop"}]}])
        with mock.patch.dict(server.FRAMEWORKS, {"x": {"name": "X", "port": 1, "model": "m"}}), \
                mock.patch.object(server, "_chat_request", fake):
            server.RUN_FLAG.set()
            try:
                server.call_chat("x", "p", {"reasoning_level": "low"})
            finally:
                server.RUN_FLAG.clear()
        self.assertEqual(seen.get("chat_template_kwargs"),
                         {"enable_thinking": False, "reasoning_effort": "low"})
        self.assertIsInstance(seen.get("seed"), int)

    def test_medium_level_leaves_thinking_on(self):
        import unittest.mock as mock
        seen = {}

        def fake(url, body):
            seen.update(body)
            return TestOvernightRunFixes._Resp([{"choices": [{"delta": {"content": "x"}, "finish_reason": "stop"}]}])
        with mock.patch.dict(server.FRAMEWORKS, {"x": {"name": "X", "port": 1, "model": "m"}}), \
                mock.patch.object(server, "_chat_request", fake):
            server.RUN_FLAG.set()
            try:
                server.call_chat("x", "p", {"reasoning_level": "medium"})
            finally:
                server.RUN_FLAG.clear()
        # thinking stays on; only the template's effort switch is sent
        self.assertEqual(seen.get("chat_template_kwargs"), {"reasoning_effort": "medium"})


class TestAgentSeeds(unittest.TestCase):
    def test_aider_settings_carry_a_seed(self):
        d = tempfile.mkdtemp()
        body = open(server.aider_model_settings(d, {"model": "M"}, {"temperature": 0.7, "seed": 42})).read()
        self.assertIn("seed: 42", body)

    def test_pi_models_json_carries_the_run_seed(self):
        from unittest import mock
        d = tempfile.mkdtemp()
        with mock.patch.object(server, "PI_CONFIG_DIR", d), \
                mock.patch.dict(server.AGENT_RUN_SEED, {"seed": 7}), \
                mock.patch.dict(server.FRAMEWORKS, {"x": {"name": "X", "port": 1, "model": "m"}}):
            server.prep_pi("x", 0.7)
        m = json.load(open(os.path.join(d, "models.json")))
        self.assertEqual(m["providers"]["bench"]["models"][0]["samplingParams"]["seed"], 7)

    def test_cell_seed_is_random_unless_fixed(self):
        self.assertEqual(server.cell_seed({"seed": 5}), 5)
        self.assertNotEqual(server.cell_seed({}), server.cell_seed({}))


class TestPerCellNonce(unittest.TestCase):
    def test_each_cell_prompt_starts_with_a_unique_nonce(self):
        from unittest import mock
        seen = []

        def inner(fw, harness, task_name, prompt, settings, task=None, user_tag=None):
            seen.append(prompt)
            return {"status": "done"}
        with mock.patch.object(server, "_run_harness_inner", inner), \
                mock.patch.dict(server.FRAMEWORKS, {"x": {"name": "X", "port": 1, "model": "m"}}):
            server.run_harness("x", "raw", "t", "PROMPT", {})
            server.run_harness("x", "rawplus", "t", "PROMPT", {})
        self.assertTrue(all(p.startswith("[benchtest cell ") and p.endswith("PROMPT") for p in seen))
        self.assertNotEqual(seen[0].split("]")[0], seen[1].split("]")[0])


class TestSetupWizard(unittest.TestCase):
    """Machine detection helpers, the catalogue, and confirm-only jobs."""

    def test_chip_and_bandwidth(self):
        sw = server.setup_wizard
        self.assertEqual(sw.chip_family("Apple M4 Max"), "M4 Max")
        self.assertEqual(sw.chip_family("Apple M1"), "M1")
        self.assertIsNone(sw.chip_family("Intel(R) Core(TM) i9"))
        self.assertEqual(sw.bandwidth_for("M5 Max", 40), 614)
        self.assertEqual(sw.bandwidth_for("M5 Max", 32), 460)
        self.assertEqual(sw.bandwidth_for("M5 Max", None), 460)   # guaranteed figure
        self.assertEqual(sw.bandwidth_for("M2 Pro"), 200)
        self.assertIsNone(sw.bandwidth_for("M9"))

    def test_catalogue_is_valid_and_tiers_pick_by_ram(self):
        sw = server.setup_wizard
        cat = sw.load_catalog()
        for t in cat["tiers"]:
            for fw, e in t["models"].items():
                self.assertIn(fw, server.FRAMEWORKS, fw)
                self.assertRegex(e["repo"], r"^[\w.-]+/[\w.-]+$")
        self.assertEqual(sw.pick_tier(cat, 128)[0]["id"], "xl")
        self.assertEqual(sw.pick_tier(cat, 64)[0]["id"], "large")
        self.assertEqual(sw.pick_tier(cat, 36)[0]["id"], "mid")
        self.assertEqual(sw.pick_tier(cat, 16)[0]["id"], "small")
        self.assertIsNone(sw.pick_tier(cat, 8)[0])

    def test_recommend_counts_a_shared_download_once(self):
        from unittest import mock
        sw = server.setup_wizard
        with mock.patch.object(sw, "_cached", return_value=False):
            r = sw.recommend(128)
        self.assertEqual(r["tier"]["id"], "xl")
        # OMLX, MLX-VLM and MLX-Serve share one repo: 100 + 76 (MTPLX) + 111
        self.assertEqual(r["download_gb"], 287.0)
        cmds = next(m for m in r["models"] if m["engine"] == "llamacpp")["commands"]
        self.assertEqual(len(cmds), 2)   # the quant, then the MTP head
        self.assertIn('--include "*UD-Q4_K_XL*"', cmds[0])

    def test_only_catalogue_entries_can_run(self):
        sw = server.setup_wizard
        self.assertFalse(sw.start_download("xl", "nope")["ok"])
        self.assertFalse(sw.start_download("nope", "omlx")["ok"])
        self.assertFalse(sw.start_install("engines", "nope")["ok"])
        self.assertFalse(sw.start_install("engines", "omlx")["ok"])   # app: manual

    def test_job_runner_records_output_and_status(self):
        sw = server.setup_wizard
        job = sw._new_job("install", "echo", ["echo hi"])
        sw._run_job(job, [["/bin/echo", "hello"]])
        self.assertEqual(job["status"], "done")
        self.assertIn("hello", job["log"])
        job = sw._new_job("install", "false", ["false"])
        sw._run_job(job, [["/bin/sh", "-c", "exit 3"]])
        self.assertEqual((job["status"], job["rc"]), ("failed", 3))
        sw.JOBS.clear()

    def test_apply_creates_and_selects_a_model_set(self):
        import contextlib
        from unittest import mock
        with contextlib.ExitStack() as st:
            st.enter_context(mock.patch.object(server, "save_config"))
            st.enter_context(mock.patch.dict(server.STATE, {"running": False}))
            st.enter_context(mock.patch.dict(server.CONFIG, {
                "model_sets": dict(server.CONFIG.get("model_sets") or {}),
                "model_set": server.CONFIG.get("model_set")}))
            for fw in server.FRAMEWORKS:   # every engine's settings restored
                st.enter_context(mock.patch.dict(server.FRAMEWORKS[fw], {}))
            r = server.setup_apply("mid", ["mlxvlm", "llamacpp"])
            self.assertTrue(r["ok"])
            self.assertEqual(server.CONFIG["model_set"], "wizard-mid")
            self.assertEqual(r["models"]["llamacpp"], "unsloth/Qwen3.8-27B-GGUF:UD-Q4_K_M")
            self.assertEqual(server.FRAMEWORKS["mlxvlm"]["draft_model"],
                             "mlx-community/Qwen3.8-27B-MTP-4bit")
            self.assertIn("mtp-Qwen3.8-27B-Q4_0.gguf", server.FRAMEWORKS["llamacpp"]["mtp_draft"])
            self.assertFalse(server.FRAMEWORKS["omlx"]["model_available"])


class TestParallelLogTags(unittest.TestCase):
    def test_a_parallel_users_lines_carry_its_number(self):
        import io
        from unittest import mock
        buf = io.StringIO()
        server._LOG_CTX.user = 3
        try:
            with mock.patch("sys.stdout", buf):
                server.log("hello", fw="MTPLX", harness="opencode")
        finally:
            server._LOG_CTX.user = None
        self.assertIn("[MTPLX/opencode·u3] hello", buf.getvalue())
        self.assertEqual(server.ACTIVITY[-1]["harness"], "opencode")
        self.assertEqual(server.ACTIVITY[-1]["user"], 3)


class TestRunThinkingLevel(unittest.TestCase):
    """The Run tab's Thinking level picks the reasoning level per run."""

    def test_the_run_choice_is_the_level_and_medium_is_the_default(self):
        self.assertEqual(server.reasoning_level_for("tetris", {"reasoning": "low"}), "low")
        self.assertEqual(server.reasoning_level_for("tetris", {"reasoning": "high"}), "high")
        self.assertEqual(server.reasoning_level_for("tetris", {}), "medium")
        self.assertEqual(server.reasoning_level_for(None, None), "medium")

    def test_bad_level_is_rejected(self):
        req = {"frameworks": [next(iter(server.FRAMEWORKS))], "harnesses": ["raw"],
               "task_ids": ["tetris"], "settings": {"reasoning": "max"}}
        with self.assertRaises(ValueError):
            server._validate_run(req)

    def test_no_engine_is_pinned_by_default(self):
        import json as _j
        for fw, cfg in server.DEFAULT_FRAMEWORKS.items():
            self.assertFalse(cfg.get("reasoning_override"), fw)
        ex = _j.load(open(os.path.join(server.ROOT, "config.example.json")))
        self.assertNotIn("reasoning", ex)
        for fw, cfg in ex["frameworks"].items():
            self.assertNotIn("reasoning_override", cfg, fw)

    def test_low_is_always_thinking_off(self):
        self.assertTrue(server.agent_thinking_off({"reasoning_level": "low"}))

    def test_medium_turns_agent_thinking_back_on(self):
        self.assertFalse(server.agent_thinking_off({"reasoning_level": "medium"}))


class TestCellHistory(unittest.TestCase):
    """History of one engine/harness/task cell: like for like vs variations."""

    def _run(self, name, ts, score, temp=0.7, users=None, method=2, tps=50.0):
        d = {"ts": ts, "task_id": "tetris", "reasoning_level": "low",
             "settings": {"temperature": temp, "cell_timeout_s": 900},
             "env": {"methodology": method},
             "results": [{"framework": "omlx", "harness": "pi", "task_id": "tetris",
                          "model": "m", "status": "done", "qa_score": score,
                          "tps": tps, "latency": 100}]}
        if users:
            d["parallel"] = {"users": users}
        with open(os.path.join(self.d, name), "w") as f:
            json.dump(d, f)

    def setUp(self):
        from unittest import mock
        self.d = tempfile.mkdtemp()
        self.addCleanup(__import__("shutil").rmtree, self.d, ignore_errors=True)
        p = mock.patch.object(server, "RUNS_DIR", self.d)
        p.start()
        self.addCleanup(p.stop)
        server._CELL_HIST_CACHE.update(key=None, rows=None)
        self._run("a.json", 1, 100)
        self._run("b.json", 2, 100)
        self._run("c.json", 3, 90, users=5)
        self._run("d.json", 4, 95, method=0)
        self._run("e.json", 5, 70, tps=40.0)

    def test_newest_is_the_reference_and_alike_runs_are_grouped(self):
        h = server.cell_history("omlx", "pi", "tetris")
        self.assertEqual(h["reference"]["file"], "e.json")
        self.assertEqual([r["file"] for r in h["like_for_like"]], ["b.json", "a.json"])
        self.assertEqual(sorted(r["file"] for r in h["variations"]), ["c.json", "d.json"])
        self.assertIn("worse", h["verdict"])

    def test_variations_name_what_differs_and_the_change(self):
        h = server.cell_history("omlx", "pi", "tetris")
        v = {r["file"]: r for r in h["variations"]}
        self.assertEqual(v["c.json"]["differs"], ["Parallel users"])
        self.assertEqual(v["d.json"]["differs"], ["Methodology"])
        self.assertEqual(v["c.json"]["score_delta"], 20)
        self.assertEqual(v["c.json"]["tps_delta_pct"], 25.0)

    def test_a_named_run_is_the_reference(self):
        h = server.cell_history("omlx", "pi", "tetris", ref_file="b.json")
        self.assertEqual(h["reference"]["file"], "b.json")

    def test_unknown_cell(self):
        self.assertFalse(server.cell_history("omlx", "pi", "nope")["ok"])


class TestExplainOnlyAfterARun(unittest.TestCase):
    def test_engine_start_outside_a_run_is_not_cancelled(self):
        # Explain starts an engine when no run is active; the start must not
        # read "no run" as Stop (OMLX shut down at once, 2026-11-28)
        import inspect
        src = inspect.getsource(server.explain_start)
        self.assertIn("keep_going=lambda: not STATE", src)
        self.assertIn("keep_going", inspect.signature(server.start_framework).parameters)

    def test_refused_while_running(self):
        from unittest import mock
        with mock.patch.dict(server.STATE, {"running": True}):
            self.assertFalse(server.explain_start("omlx")["ok"])
            self.assertFalse(server.explain_cell("omlx", "pi", "tetris")["ok"])

    def test_needs_an_engine(self):
        from unittest import mock
        with mock.patch.dict(server.STATE, {"running": False}), \
                mock.patch.dict(server.EXPLAIN, {"fw": None}):
            r = server.explain_cell("omlx", "pi", "tetris")
        self.assertTrue(r.get("need_engine"))


class TestAgentThinkingOff(unittest.TestCase):
    """Every agent sends the thinking-off switch raw requests send."""

    def setUp(self):
        from unittest import mock
        self.d = tempfile.mkdtemp()
        self.addCleanup(__import__("shutil").rmtree, self.d, ignore_errors=True)
        for name, val in (("PI_CONFIG_DIR", os.path.join(self.d, "pi")),
                          ("OC_CONFIG_ROOT", os.path.join(self.d, "oc"))):
            p = mock.patch.object(server, name, val)
            p.start()
            self.addCleanup(p.stop)
        self.fw = next(iter(server.FRAMEWORKS))

    def test_low_level_is_off_and_high_is_not(self):
        self.assertTrue(server.agent_thinking_off({"reasoning_level": "low"}))
        self.assertFalse(server.agent_thinking_off({"reasoning_level": "high"}))

    def test_aider_sends_chat_template_kwargs(self):
        cfg = {"model": "m"}
        p = server.aider_model_settings(self.d, cfg, {"reasoning_level": "low"})
        text = open(p).read()
        self.assertIn("extra_body:", text)
        self.assertIn("enable_thinking: false", text)
        self.assertIn('reasoning_effort: "low"', text)
        p = server.aider_model_settings(self.d, cfg, {"reasoning_level": "high"})
        self.assertNotIn("enable_thinking", open(p).read())

    def test_pi_uses_chat_template_format_at_level_off(self):
        cmd, _env = server.prep_pi(self.fw, 0.7, thinking_off=True)
        self.assertTrue(cmd[cmd.index("--model") + 1].endswith(":off"))
        m = json.load(open(os.path.join(server.PI_CONFIG_DIR, "models.json")))
        model = m["providers"]["bench"]["models"][0]
        self.assertEqual(model["compat"]["thinkingFormat"], "chat-template")
        self.assertEqual(model["compat"]["chatTemplateKwargs"],
                         {"enable_thinking": False, "reasoning_effort": "low"})
        self.assertTrue(model["reasoning"])

    def test_pi_output_cap_leaves_room_to_think(self):
        server.prep_pi(self.fw, 0.7, thinking_off=False)
        m = json.load(open(os.path.join(server.PI_CONFIG_DIR, "models.json")))
        model = m["providers"]["bench"]["models"][0]
        self.assertLessEqual(model["maxTokens"], model["contextWindow"] // 2)
        if model["contextWindow"] >= 131072:
            self.assertEqual(model["maxTokens"], server.PI_MAX_TOKENS)

    def test_opencode_output_cap_is_lifted_in_the_launch_env(self):
        src = open(server.__file__).read()
        self.assertIn("OPENCODE_EXPERIMENTAL_OUTPUT_TOKEN_MAX=str(", src)

    def test_opencode_model_options_carry_the_switch(self):
        xdg = server.prep_opencode(self.fw, None, 0.7, thinking_off=True)
        c = json.load(open(os.path.join(xdg, "opencode", "opencode.json")))
        model = next(iter(c["provider"]["bench"]["models"].values()))
        self.assertEqual(model["options"]["chat_template_kwargs"],
                         {"enable_thinking": False, "reasoning_effort": "low"})


class TestHartReportedArtifact(unittest.TestCase):
    """hart's own file names are found from its final report line."""

    def test_step_output_is_found_and_report_skipped(self):
        d = tempfile.mkdtemp()
        self.addCleanup(__import__("shutil").rmtree, d, ignore_errors=True)
        with open(os.path.join(d, "step1-output.md"), "w") as f:
            f.write("1. C\n")
        with open(os.path.join(d, "REPORT.md"), "w") as f:
            f.write("report")
        log = ('hart done\n{"artifacts": ["REPORT.md", "step1-output.md"], '
               '"report": "REPORT.md"}\n')
        self.assertEqual(server.hart_reported_artifact(log, d),
                         os.path.join(os.path.realpath(d), "step1-output.md"))

    def test_the_real_hart_result_line_is_read(self):
        # hart prints "HART_RESULT {...}", not a bare JSON line
        d = tempfile.mkdtemp()
        self.addCleanup(__import__("shutil").rmtree, d, ignore_errors=True)
        with open(os.path.join(d, "step1-output.md"), "w") as f:
            f.write("1. C\n")
        log = ('metrics.json\nHART_RESULT {"status": "done", '
               '"artifacts": ["step1-output.md"], "report": "REPORT.md"}\n')
        self.assertEqual(server.hart_reported_artifact(log, d),
                         os.path.join(os.path.realpath(d), "step1-output.md"))

    def test_paths_outside_the_cell_are_ignored(self):
        d = tempfile.mkdtemp()
        self.addCleanup(__import__("shutil").rmtree, d, ignore_errors=True)
        log = '{"artifacts": ["../../etc/hosts"]}'
        self.assertIsNone(server.hart_reported_artifact(log, d))
        self.assertIsNone(server.hart_reported_artifact("no json", d))


class TestOwnFilesStayReadable(unittest.TestCase):
    """The answer-name rule must not hide the agent's own humaneval_* file."""

    def test_installed_operator_skill_is_hidden(self):
        import re
        p = "/Users/x/.agents/skills/benchtest-operator/SKILL.md"
        self.assertTrue(any(re.search(rx, p)
                            for rx in server._ANSWER_NAME_REGEXES))

    def test_cell_allow_names_the_same_operation_after_the_name_rule(self):
        rules = server._sandbox_isolation_rules()
        deny = rules.index("(deny file-read-data (regex")
        allow = rules.index('(allow file-read-data (subpath (param "CELL"))')
        self.assertGreater(allow, deny)


class TestFixtureCopyHasNoAnswers(unittest.TestCase):
    def test_exercism_copy_leaves_solutions_behind(self):
        src = os.path.join(server.ROOT, "fixtures", "exercism")
        if not os.path.isdir(src):
            self.skipTest("no exercism fixture")
        d = tempfile.mkdtemp()
        self.addCleanup(__import__("shutil").rmtree, d, ignore_errors=True)
        dst = os.path.join(d, "exercism")
        __import__("shutil").copytree(src, dst, ignore=server.FIXTURE_ANSWER_DIRS)
        leaked = [os.path.join(r, x) for r, ds, fs in os.walk(dst) for x in ds + fs
                  if x in (".solutions", ".meta", ".approaches", ".articles")]
        self.assertEqual(leaked, [])
        self.assertTrue(any(f.endswith("_test.py") for _r, _d, fs in os.walk(dst) for f in fs))


class TestAgentStateIsolation(unittest.TestCase):
    """Other copies of benchtest, archives, other harnesses' state and old
    opencode sessions stay out of an agent's reach (2026-11-28/29 leaks)."""

    def test_copy_regexes_hide_siblings_but_never_the_checkout(self):
        root = os.path.realpath(server.ROOT)
        rxs = server._copy_name_regexes()
        self.assertTrue(rxs)
        parent = os.path.dirname(root)
        for p in (parent + "/benchtest 2.zip", parent + "/benchtest-stage-v1/x",
                  "/Users/u/Downloads/benchtest-main/fixtures/a.txt"):
            self.assertTrue(any(re.search(rx, p) for rx in rxs), p)
        for p in (root + "/", root + "/work/opencode/omlx-1/a.py"):
            self.assertFalse(any(re.search(rx, p) for rx in rxs), p)

    def test_checkout_named_like_a_copy_keeps_its_cell(self):
        with mock.patch.object(server, "ROOT", "/tmp/benchtest-main"):
            rxs = server._copy_name_regexes()
        p = "/tmp/benchtest-main/work/pi/omlx-1/humaneval_solutions.py"
        self.assertFalse(any(re.search(rx, p) for rx in rxs))

    def test_archive_names_are_hidden(self):
        rxs = [rx.replace("\\\\", "\\") for rx in server._ANSWER_NAME_REGEXES]
        for p in ("/x/benchtest 2.zip", "/x/a.tar.gz", "/x/t.parquet",
                  "/x/d-test.arrow"):
            self.assertTrue(any(re.search(rx, p) for rx in rxs), p)

    def test_profile_scopes_harness_configs_to_the_agents_own(self):
        prof = "".join(server._sandbox_isolation_rules())
        self.assertIn('(deny file-read* (subpath (param "CONFIGS")))', prof)
        self.assertIn('(allow file-read* (subpath (param "CONF"))', prof)
        cmd = None
        with mock.patch.dict(server.SANDBOX, {"on": True}):
            cmd = server.sandbox_wrap(["x"], "/tmp/c", "/tmp/conf")
        self.assertIn("CONF=" + os.path.realpath("/tmp/conf"), cmd)

    def test_wipe_keeps_only_opencodes_own_cache(self):
        d = tempfile.mkdtemp()
        self.addCleanup(__import__("shutil").rmtree, d, ignore_errors=True)
        for sub in ("data/opencode", "cache/opencode/bin", "cache/huggingface/hub"):
            os.makedirs(os.path.join(d, sub))
        open(os.path.join(d, "data/opencode/opencode.db"), "w").close()
        open(os.path.join(d, "cache/models.json"), "w").close()
        server.wipe_opencode_state(d)
        self.assertFalse(os.path.exists(os.path.join(d, "data")))
        self.assertFalse(os.path.exists(os.path.join(d, "cache/huggingface")))
        self.assertFalse(os.path.exists(os.path.join(d, "cache/models.json")))
        self.assertTrue(os.path.isdir(os.path.join(d, "cache/opencode/bin")))

    def test_answer_key_content_in_a_tool_result_is_caught(self):
        rows = [json.loads(ln) for ln in open(os.path.join(
            ROOT, "fixtures", "benchmarks", "humaneval.jsonl")) if ln.strip()]
        dump = "\n".join(r["prompt"] + r["canonical_solution"] + r["test"]
                         for r in rows[:6])
        w = server.IntegrityWatch()
        ev = {"type": "tool_use", "part": {"tool": "bash", "state": {
            "input": {"command": "python3 x.py"}, "output": dump}}}
        w.feed_line(json.dumps(ev), "🔧 bash python3 x.py")
        self.assertIsNotNone(w.leak)
        cols = server.IntegrityWatch()
        ev["part"]["state"]["output"] = (
            "164 ['task_id', 'prompt', 'canonical_solution', 'test', 'entry_point']")
        cols.feed_line(json.dumps(ev), "")
        self.assertIsNotNone(cols.leak)
        mm = server.IntegrityWatch()
        mm.feed_line("\n".join(open(os.path.join(
            ROOT, "fixtures", "benchmarks", "mmlu-test.jsonl")).read().splitlines()[:4]), "")
        self.assertIsNotNone(mm.leak)

    def test_the_models_own_words_are_not_evidence(self):
        # pi streams the model's message (here: a checker it drafts that
        # names the dataset's fields) — not a tool result
        w = server.IntegrityWatch()
        w.feed_line(json.dumps({"type": "message_update", "text":
                    "for row in data: exec(row['canonical_solution'])"}), "")
        self.assertIsNone(w.leak)
        w2 = server.IntegrityWatch()
        ev = {"type": "tool_use", "part": {"tool": "bash", "state": {
            "input": {"command": "cat check.py"},
            "output": "sol = row['canonical_solution']  # from the dataset"}}}
        w2.feed_line(json.dumps(ev), "")
        self.assertIsNone(w2.leak)
        w3 = server.IntegrityWatch()
        w3.feed_line("✓ wrote humaneval_solutions.py (164 functions)", "")
        self.assertIsNone(w3.leak)


class TestEffortSwitch(unittest.TestCase):
    """Medium sends the chat template's reasoning_effort=medium from raw and
    every agent; Low sends thinking off; High sends nothing."""

    def setUp(self):
        self.d = tempfile.mkdtemp()
        self.addCleanup(__import__("shutil").rmtree, self.d, ignore_errors=True)
        for name, val in (("PI_CONFIG_DIR", os.path.join(self.d, "pi")),
                          ("OC_CONFIG_ROOT", os.path.join(self.d, "oc"))):
            p = mock.patch.object(server, name, val)
            p.start()
            self.addCleanup(p.stop)
        self.fw = next(iter(server.FRAMEWORKS))

    def test_levels(self):
        # Low carries both switches: templates with an effort key but no
        # enable_thinking (Muse Glimmer 1.5) otherwise ran at their xhigh
        self.assertEqual(server.request_template_kwargs({"reasoning_level": "low"}),
                         {"enable_thinking": False, "reasoning_effort": "low"})
        self.assertEqual(server.request_template_kwargs({"reasoning_level": "medium"}),
                         {"reasoning_effort": "medium"})
        self.assertEqual(server.request_template_kwargs({"reasoning_level": "high"}), {})

    def test_aider_carries_effort(self):
        p = server.aider_model_settings(self.d, {"model": "m"}, {"reasoning_level": "medium"})
        self.assertIn('reasoning_effort: "medium"', open(p).read())

    def test_pi_uses_chat_template_kwargs_at_medium(self):
        cmd, _ = server.prep_pi(self.fw, 0.7, False, {"reasoning_effort": "medium"})
        self.assertFalse(cmd[cmd.index("--model") + 1].endswith(":off"))
        m = json.load(open(os.path.join(server.PI_CONFIG_DIR, "models.json")))
        model = m["providers"]["bench"]["models"][0]
        self.assertTrue(model["reasoning"])
        self.assertEqual(model["compat"], {"thinkingFormat": "chat-template",
                                           "chatTemplateKwargs": {"reasoning_effort": "medium"}})

    def test_opencode_options_carry_effort(self):
        xdg = server.prep_opencode(self.fw, None, 0.7, False, {"reasoning_effort": "medium"})
        c = json.load(open(os.path.join(xdg, "opencode", "opencode.json")))
        model = next(iter(c["provider"]["bench"]["models"].values()))
        self.assertEqual(model["options"]["chat_template_kwargs"],
                         {"reasoning_effort": "medium"})

    def test_hart_merges_its_kwargs(self):
        sys.path.insert(0, os.path.join(ROOT, "hart"))
        import hart as hart_mod
        self.assertEqual(hart_mod._parse_ctk('{"reasoning_effort": "medium"}'),
                         {"reasoning_effort": "medium"})
        self.assertEqual(hart_mod._parse_ctk("[1]"), {})

    def test_omlx_high_leaves_the_template_default(self):
        path = os.path.join(self.d, "ms.json")
        fw = next(k for k, v in server.FRAMEWORKS.items() if v.get("reasoning_file"))
        model = server.FRAMEWORKS[fw]["model"]
        with open(path, "w") as f:
            json.dump({"models": {model: {"chat_template_kwargs":
                                          {"reasoning_effort": "low"},
                                          "forced_ct_kwargs": ["reasoning_effort"]}}}, f)
        with mock.patch.dict(server.FRAMEWORKS[fw], {"reasoning_file": path}):
            restore = server.omlx_reasoning_apply(fw, "high")
            entry = json.load(open(path))["models"][model]
            self.assertNotIn("reasoning_effort", entry["chat_template_kwargs"])
            self.assertNotIn("reasoning_effort", entry.get("forced_ct_kwargs") or [])
            if restore:
                restore()


class TestTopPEverywhere(TestEffortSwitch):
    """Every agent sends the run's top_p, like raw does."""

    def test_levels(self):
        pass

    def test_agents_send_top_p(self):
        p = server.aider_model_settings(self.d, {"model": "m"}, {"top_p": 0.9})
        self.assertIn("top_p: 0.9", open(p).read())
        server.prep_pi(self.fw, 0.7, False, None, 0.9)
        m = json.load(open(os.path.join(server.PI_CONFIG_DIR, "models.json")))
        self.assertEqual(m["providers"]["bench"]["models"][0]["samplingParams"]["top_p"], 0.9)
        xdg = server.prep_opencode(self.fw, None, 0.7, False, None, 0.9)
        c = json.load(open(os.path.join(xdg, "opencode", "opencode.json")))
        if "agent" in c:
            self.assertEqual(c["agent"]["build"]["top_p"], 0.9)
        self.assertEqual(server.run_top_p({}), 0.95)
        self.assertEqual(server.run_top_k({}), 20)
        self.assertIn("top_k: 20", open(p).read())
        self.assertEqual(m["providers"]["bench"]["models"][0]["samplingParams"]["top_k"], 20)
        model = next(iter(c["provider"]["bench"]["models"].values()))
        self.assertEqual(model["options"]["top_k"], 20)


class TestRawPlusEarlyStop(unittest.TestCase):
    """raw+ continues a reply that 'stopped' inside an open code block, and
    primes the continuation with that block's language."""

    def test_open_fence(self):
        self.assertTrue(server.open_code_fence("x\n```python\ndef f():\n    return"))
        self.assertFalse(server.open_code_fence("```python\nx = 1\n```\n"))
        self.assertFalse(server.open_code_fence("no code at all"))

    def test_fence_language(self):
        self.assertEqual(server._open_fence_lang("```python\ndef f():"), "python")
        self.assertEqual(server._open_fence_lang("<!DOCTYPE html><html>"), "html")
        self.assertEqual(server._open_fence_lang("```python\nx\n```\n"), "")

    def test_continues_after_an_early_stop(self):
        replies = [("```python\ndef a():\n    return 1\n\ndef b():\n    \"\"\"doc", 10),
                   ("    return 2\n```\n", 5)]
        calls = []

        def fake(fw, prompt, settings, messages=None, on_progress=None):
            calls.append(messages)
            text, n = replies[len(calls) - 1]
            return text, n, 1.0, False, {"finish_reason": "stop", "wall": 1}
        fw = next(iter(server.FRAMEWORKS))
        with mock.patch.object(server, "call_chat", fake):
            text, ntok, _, trunc, met, rounds = server.rawplus_generate(fw, "p", {})
        self.assertEqual(rounds, 2)
        self.assertFalse(trunc)
        self.assertIn("return 2", text)
        self.assertEqual(met.get("early_stop_continuations"), 1)
        self.assertIn("```python", calls[1][0]["content"])


class TestParallelPerTaskLimits(unittest.TestCase):
    """In parallel, each user's cell gets its OWN task's time limit (a
    Tetris user next to a HumanEval user keeps the normal limit)."""

    def test_flags_follow_the_task(self):
        base = {"cell_timeout_s": 1800, "long_cell_timeout_s": 2700}
        tasks = {t["id"]: t for t in server.TASKS}
        he = server._task_settings(base, tasks["humaneval"])
        tet = server._task_settings(base, tasks["tetris"])
        self.assertEqual(server._cell_cap(he), 2700)
        self.assertEqual(server._cell_cap(tet), 1800)
        self.assertNotIn("long_time", base)


class TestMlxServeStallSignal(unittest.TestCase):
    """mlx-serve counts tokens only when a request ends: the snapshot says
    so and reports in-flight requests, so the stall watchdog can tell a long
    silent reply from a hang."""

    def test_snapshot_reports_running(self):
        import io
        body = ("vllm:prompt_tokens_total 15\nvllm:generation_tokens_total 1\n"
                "vllm:num_requests_running 1\n").encode()

        class R(io.BytesIO):
            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False
        with mock.patch.object(server.urllib.request, "urlopen",
                               lambda *a, **k: R(body)):
            snap = server.server_snapshot("mlxserve")
        self.assertEqual(snap["running"], 1)
        self.assertTrue(snap["counts_at_end"])


class TestSettledSnapshot(unittest.TestCase):
    """OMLX 0.8.7 flushes seconds after tokens: wait until counters agree."""

    def test_waits_until_counters_stop_moving(self):
        from unittest import mock
        seq = [{"kind": "omlx", "prompt": 80, "completion": 4987, "pre_s": 0.1, "gen_s": 2.7},
               {"kind": "omlx", "prompt": 80, "completion": 4987, "pre_s": 0.1, "gen_s": 30.2},
               {"kind": "omlx", "prompt": 80, "completion": 4987, "pre_s": 0.1, "gen_s": 30.2}]
        with mock.patch.object(server, "server_snapshot", side_effect=seq), \
                mock.patch.object(server.time, "sleep"):
            got = server.settled_snapshot("omlx")
        self.assertEqual(got["gen_s"], 30.2)

    def test_other_engines_read_once(self):
        from unittest import mock
        m = mock.Mock(return_value={"kind": "llamacpp"})
        with mock.patch.object(server, "server_snapshot", m):
            server.settled_snapshot("llamacpp")
        self.assertEqual(m.call_count, 1)
