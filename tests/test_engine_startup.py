#!/usr/bin/env python3
"""Engine startup + accounting tests.

A framework that fails its health gate used to vanish without a trace: zero
rows, no entry in the run JSON, and it still counted inside `frameworks_run`,
`engines_started` and the closing "5/5 engines" line.

Reproduced from a real run: 5 engines x 6 harnesses x 5 tasks produced 90 rows
instead of 150. MLX-VLM was re-resolving its repo id against the Hub (upstream
had published a new revision), the 300 s health gate killed it at 32% of a
31-file download, and MLX-Serve — whose start command embeds the
*lexicographically newest* local snapshot path — then died in 2 s on
`tokenizer FileNotFound`, because that newest snapshot was the half-downloaded
one.

Engines here are real child processes on their own ports: stop_framework
SIGKILLs whatever listens on the framework port, so a shared in-process mock
gets killed by the very teardown under test.

Run:  python3 -m unittest tests.test_engine_startup
"""
import json
import os
import shutil
import socket
import sys
import tempfile
import time
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

os.environ.setdefault("BENCHTEST_LOG_DIR", tempfile.mkdtemp(prefix="benchtest-test-logs-"))  # never the real logs/
import discovery                                           # noqa: E402
import server                                              # noqa: E402

# A minimal OpenAI-compatible engine: /v1/models answers (that IS the health
# check), /v1/chat/completions streams a short SSE body, everything else
# returns JSON so adopt_served_meta / log_device_info don't thrash.
MOCK_ENGINE_SRC = r'''
import json, sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

MODEL = "mock/model-1"


class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _json(self, payload):
        body = json.dumps(payload).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        try:
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def do_GET(self):
        if self.path.endswith("/models"):
            return self._json({"object": "list",
                               "data": [{"id": MODEL, "object": "model"}]})
        return self._json({"device": "mock", "memory": 0})

    def do_POST(self):
        n = int(self.headers.get("Content-Length") or 0)
        self.rfile.read(n)
        if self.path.endswith("/completions"):
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            for i in range(8):
                try:
                    self.wfile.write(b"data: " + json.dumps(
                        {"choices": [{"delta": {"content": "tok%d " % i}}]}
                    ).encode() + b"\n\n")
                    self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError):
                    return
            self.wfile.write(b"data: [DONE]\n\n")
            return
        return self._json({"ok": True})


ThreadingHTTPServer(("127.0.0.1", int(sys.argv[1])), H).serve_forever()
'''


def free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


def make_snapshot(base, name, *, complete, shards=3):
    """A cached HF snapshot: complete = config + index + every shard it names.
    A partial one is what a killed download leaves behind."""
    d = os.path.join(base, "snapshots", name)
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, "config.json"), "w") as f:
        json.dump({"architectures": ["LlamaForCausalLM"]}, f)
    names = [f"model-{i:05d}-of-{shards:05d}.safetensors"
             for i in range(1, shards + 1)]
    with open(os.path.join(d, "model.safetensors.index.json"), "w") as f:
        json.dump({"weight_map": {f"layer.{i}.w": n
                                 for i, n in enumerate(names)}}, f)
    for n in (names if complete else names[:1]):
        with open(os.path.join(d, n), "wb") as f:
            f.write(b"\x00" * 64)
    if complete:
        for extra in ("tokenizer.json", "tokenizer_config.json", "vocab.json"):
            with open(os.path.join(d, extra), "w") as f:
                f.write("{}")
    return d


class TestSnapshotSelection(unittest.TestCase):
    """discovery.snapshot_dir()'s old rule was `sorted(...)[-1]`. Snapshot
    names are content hashes, so a partial download created today sorts AFTER
    the complete one from last month and silently wins."""

    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="benchtest-hfcache-")
        self.saved = discovery.HF_CACHE
        discovery.HF_CACHE = self.tmp
        self.entry = os.path.join(self.tmp, "models--org--mymodel")
        os.makedirs(self.entry, exist_ok=True)

    def tearDown(self):
        discovery.HF_CACHE = self.saved
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_partial_newest_snapshot_does_not_win(self):
        old = make_snapshot(self.entry, "aaaa1111", complete=True)
        make_snapshot(self.entry, "zzzz9999", complete=False)   # sorts last
        self.assertEqual(discovery.snapshot_dir("org/mymodel"), old)

    def test_all_partial_falls_back_to_newest(self):
        make_snapshot(self.entry, "aaaa1111", complete=False)
        newest = make_snapshot(self.entry, "zzzz9999", complete=False)
        # nothing servable: hand back the newest so the caller's own check
        # reports the real problem instead of pointing at a stale revision
        self.assertEqual(discovery.snapshot_dir("org/mymodel"), newest)

    def test_incomplete_snapshots_names_the_partial(self):
        make_snapshot(self.entry, "aaaa1111", complete=True)
        bad = make_snapshot(self.entry, "zzzz9999", complete=False)
        out = discovery.incomplete_snapshots("org/mymodel")
        self.assertEqual([p for p, _n in out], [bad])
        self.assertEqual(out[0][1], 3)      # config.json + index + 1 shard

    def test_complete_snapshot_is_not_listed_as_incomplete(self):
        make_snapshot(self.entry, "aaaa1111", complete=True)
        self.assertEqual(discovery.incomplete_snapshots("org/mymodel"), [])

    def test_snapshot_without_a_tokenizer_is_not_servable(self):
        # the exact real-world condition: config, index and shards all there,
        # tokenizer still mid-download — every engine dies on FileNotFound
        d = make_snapshot(self.entry, "aaaa1111", complete=True)
        for n in ("tokenizer.json", "tokenizer_config.json", "vocab.json"):
            os.unlink(os.path.join(d, n))
        self.assertFalse(discovery.snapshot_complete(d))

    def test_index_naming_more_shards_than_present_is_incomplete(self):
        # 21 shards promised, 6 delivered is the partial case, not a
        # "single-file model"
        d = make_snapshot(self.entry, "aaaa1111", complete=True)
        os.unlink(os.path.join(d, "model-00002-of-00003.safetensors"))
        self.assertFalse(discovery.snapshot_complete(d))

    def test_no_cache_entry_returns_none(self):
        self.assertIsNone(discovery.snapshot_dir("org/notcached"))
        self.assertEqual(discovery.incomplete_snapshots("org/notcached"), [])


class TestWillPullWeights(unittest.TestCase):
    """The 300 s load allowance is wrong for a start that has to fetch its
    weights over the network; only llama.cpp knew about it."""

    def _cache(self, *, complete):
        tmp = tempfile.mkdtemp(prefix="benchtest-hfcache2-")
        entry = os.path.join(tmp, "models--org--mymodel")
        os.makedirs(entry)
        make_snapshot(entry, "aaaa1111", complete=complete)
        return tmp

    def test_repo_id_start_cmd_pulls(self):
        # MLX-VLM's shape: --model {model} reaches the CLI as a repo id, so
        # the CLI resolves `main` against the Hub and re-downloads
        self.assertTrue(server.will_pull_weights({
            "model_source": "hf", "model": "org/mymodel",
            "start_cmd": ["python3", "-m", "mlx_vlm.server",
                          "--model", "{model}", "--port", "7003"]}))

    def test_local_path_start_cmd_does_not_pull(self):
        tmp = self._cache(complete=True)
        saved = discovery.HF_CACHE
        try:
            discovery.HF_CACHE = tmp
            self.assertFalse(server.will_pull_weights({
                "model_source": "hf", "model": "org/mymodel",
                "start_cmd": ["mlx-serve", "--model", "{model_path}",
                              "--serve", "--port", "7004"]}))
        finally:
            discovery.HF_CACHE = saved
            shutil.rmtree(tmp, ignore_errors=True)

    def test_local_path_into_a_partial_snapshot_pulls(self):
        tmp = self._cache(complete=False)
        saved = discovery.HF_CACHE
        try:
            discovery.HF_CACHE = tmp
            self.assertTrue(server.will_pull_weights({
                "model_source": "hf", "model": "org/mymodel",
                "start_cmd": ["mlx-serve", "--model", "{model_path}",
                              "--serve", "--port", "7004"]}))
        finally:
            discovery.HF_CACHE = saved
            shutil.rmtree(tmp, ignore_errors=True)

    def test_cache_style_id_is_local_not_a_pull(self):
        # OMLX serves "org--name" out of its own store; a repo id has a slash,
        # a store entry does not. Misclassifying it logs a bogus "pulling
        # weights, waiting up to 60 min" for an engine healthy in 2 seconds.
        self.assertFalse(server.will_pull_weights({
            "model_source": "hf", "model": "org--mymodel",
            "start_cmd": ["omlx", "serve", "--model", "{model}",
                          "--port", "7001"]}))

    def test_local_only_frameworks_are_not_flagged(self):
        self.assertFalse(server.will_pull_weights({
            "model_source": "local", "model": "org/mymodel",
            "start_cmd": ["omlx", "serve", "--model", "{model}"]}))


class TestLogDigest(unittest.TestCase):
    def _tmplog(self, text):
        fd, path = tempfile.mkstemp(suffix=".log")
        os.close(fd)
        with open(path, "w") as f:
            f.write(text)
        return path

    def test_log_tail_surfaces_the_engine_error(self):
        path = self._tmplog(
            "[args] serve: 127.0.0.1:7004\n"
            "Loading tokenizer...\n"
            "failed to load tokenizer from /x/snap: FileNotFound "
            "(incomplete download? `mlx-serve pull` the model again)\n"
            "error: FileNotFound\n")
        try:
            tail = server.log_tail(path)
            self.assertIn("FileNotFound", tail)
            self.assertIn("error: FileNotFound", tail)
            self.assertNotIn("serve: 127.0.0.1:7004", tail)
        finally:
            os.unlink(path)

    def test_log_tail_on_a_missing_file_is_empty_not_fatal(self):
        self.assertEqual(server.log_tail("/nonexistent/nope.log"), "")

    def test_download_progress_is_reported(self):
        path = self._tmplog(
            "Fetching 31 files:   0%|          | 0/31 [00:00<?]\n"
            "Fetching 31 files:  32%|##2        | 10/31 [03:42<09:30]\n")
        try:
            self.assertIn("32%", server.log_download_progress(path))
        finally:
            os.unlink(path)

    def test_no_download_line_returns_empty(self):
        path = self._tmplog("INFO: Started server process [1]\n")
        try:
            self.assertEqual(server.log_download_progress(path), "")
        finally:
            os.unlink(path)


class TestFailedEngineIsAccountedFor(unittest.TestCase):
    """The run path did a bare `continue` on a failed start. These assert the
    engine now leaves rows, a name, a reason and an honest count."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp(prefix="benchtest-startup-")
        cls.mock = os.path.join(cls.tmp, "mock_engine.py")
        with open(cls.mock, "w") as f:
            f.write(MOCK_ENGINE_SRC)
        cls.saved = (dict(server.FRAMEWORKS), server.WORK_DIR,
                     server.OUTPUT_DIR, server.RUNS_DIR, server.LOG_DIR,
                     server.ENGINE_LOGS)
        for d in ("work", "outputs", "runs", "logs"):
            os.makedirs(os.path.join(cls.tmp, d), exist_ok=True)
        server.WORK_DIR = os.path.join(cls.tmp, "work")
        server.OUTPUT_DIR = os.path.join(cls.tmp, "outputs")
        server.RUNS_DIR = os.path.join(cls.tmp, "runs")
        server.LOG_DIR = os.path.join(cls.tmp, "logs")

        base = dict(server.FRAMEWORKS["mlxserve"])
        # alive: a real child that owns its port and answers /v1/models
        server.FRAMEWORKS["okfw"] = dict(
            base, name="OK Engine", port=free_port(), model="mock/model-1",
            model_source="local", ctx_tokens=131072, model_gb=28,
            start_cmd=[sys.executable, cls.mock, "{port}"])
        # dead: exits at once, and its log carries the real reason
        server.FRAMEWORKS["deadfw"] = dict(
            base, name="Dead Engine", port=free_port(), model="org/mymodel",
            model_source="local", ctx_tokens=131072, model_gb=28,
            start_cmd=[sys.executable, "-c",
                       "print('failed to load tokenizer from /x/snap: "
                       "FileNotFound (incomplete download?)'); "
                       "print('error: FileNotFound'); raise SystemExit(1)"])
        # "{port}" is substituted by resolve_start_cmd for some engines; to
        # stay independent of that, bake the numbers in
        server.FRAMEWORKS["okfw"]["start_cmd"] = [
            sys.executable, cls.mock, str(server.FRAMEWORKS["okfw"]["port"])]
        server.FRAMEWORKS["mlxserve"] = dict(base)

    @classmethod
    def tearDownClass(cls):
        for fw in ("okfw", "deadfw"):
            try:
                server.stop_framework(fw)
            except Exception:
                pass
        (server.FRAMEWORKS, server.WORK_DIR, server.OUTPUT_DIR,
         server.RUNS_DIR, server.LOG_DIR, server.ENGINE_LOGS) = cls.saved
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def _newest_run(self):
        files = [f for f in os.listdir(server.RUNS_DIR)
                 if f.endswith(".json")]
        self.assertTrue(files, "no run JSON was written")
        newest = max(files, key=lambda f: os.path.getmtime(
            os.path.join(server.RUNS_DIR, f)))
        with open(os.path.join(server.RUNS_DIR, newest)) as f:
            return json.load(f)

    def _wait_dead(self):
        # the dead engine's child exits immediately; give the loop one poll
        time.sleep(0.2)

    def test_serial_run_records_error_rows_for_a_dead_engine(self):
        self._wait_dead()
        server.run_benchmark({"frameworks": ["okfw", "deadfw"],
                             "harnesses": ["raw"], "task_id": "markdown",
                             "settings": {"repeats": 1,
                                          "cell_timeout_s": 120}})
        rows = self._newest_run()["results"]
        self.assertTrue([r for r in rows if r["framework"] == "okfw"],
                        "the healthy engine must still produce rows")
        dead = [r for r in rows if r["framework"] == "deadfw"]
        self.assertTrue(dead, "a failed engine produced NO rows at all")
        for r in dead:
            self.assertEqual(r["status"], "error")
            self.assertTrue(r.get("engine_start_failed"))
            self.assertIn("FileNotFound", r["error"])

    def test_run_json_stops_claiming_a_dead_engine_ran(self):
        self._wait_dead()
        server.run_benchmark({"frameworks": ["okfw", "deadfw"],
                             "harnesses": ["raw"], "task_id": "markdown",
                             "settings": {"repeats": 1,
                                          "cell_timeout_s": 120}})
        d = self._newest_run()
        self.assertEqual(d["frameworks_requested"], ["okfw", "deadfw"])
        self.assertEqual(d["frameworks_run"], ["okfw"],
                         "a framework whose start failed must not be listed "
                         "as run")
        self.assertNotIn("deadfw", [f for f in d["frameworks_run"]])
        self.assertIn("deadfw", d["frameworks_failed"])
        self.assertIn("FileNotFound", d["frameworks_failed"]["deadfw"])

    def test_parallel_run_records_error_rows_per_user(self):
        self._wait_dead()
        server.run_benchmark_parallel({
            "frameworks": ["okfw", "deadfw"], "harnesses": ["raw"],
            "task_ids": ["markdown", "tetris"], "parallel": True, "users": 3,
            "settings": {"repeats": 1, "cell_timeout_s": 120}})
        d = self._newest_run()
        dead = [r for r in d["results"] if r["framework"] == "deadfw"]
        self.assertEqual(len(dead), 3, "one error row per parallel user")
        self.assertEqual({r["status"] for r in dead}, {"error"})
        self.assertEqual({r["user"] for r in dead}, {1, 2, 3})
        self.assertEqual(d["frameworks_run"], ["okfw"])
        self.assertEqual(d["engines_started"], ["okfw"])

    def test_completion_line_counts_only_engines_that_ran(self):
        self._wait_dead()
        msgs = []
        saved_log = server.log

        def spy(msg, **kw):
            msgs.append(msg)
            saved_log(msg, **kw)

        server.log = spy
        try:
            server.run_benchmark_parallel({
                "frameworks": ["okfw", "deadfw"], "harnesses": ["raw"],
                "task_ids": ["markdown", "tetris"], "parallel": True,
                "users": 2,
                "settings": {"repeats": 1, "cell_timeout_s": 120}})
        finally:
            server.log = saved_log
        closing = [m for m in msgs if "engines" in m and "ran" in m]
        self.assertTrue(closing, "no engine-count summary was logged")
        self.assertIn("1/2", closing[-1])
        self.assertIn("Dead Engine", closing[-1])
        self.assertIn("FileNotFound", closing[-1])

    def test_healthy_engine_is_not_flagged_as_failed(self):
        server.run_benchmark({"frameworks": ["okfw"], "harnesses": ["raw"],
                             "task_id": "markdown",
                             "settings": {"repeats": 1,
                                          "cell_timeout_s": 120}})
        d = self._newest_run()
        self.assertEqual(d["frameworks_run"], ["okfw"])
        self.assertEqual(d.get("frameworks_failed"), {})
        self.assertEqual({r["status"] for r in d["results"]}, {"done"})


if __name__ == "__main__":
    unittest.main(verbosity=2)
