# Code Review — `review-sample.py`

**Counts by severity:** 1 critical · 4 major · 1 minor

---

## 1. SQL injection in user lookup — **critical**

**Function:** `get_user(conn, user_id)`

**Description:** `user_id` is interpolated directly into the SQL string with an f-string, and the docstring states it "comes straight from the request path". An attacker can supply `1 OR 1=1`, a `UNION SELECT`, or (on SQLite) stacked/staged payloads to read arbitrary rows or bypass the `id` filter entirely. This bites on every unauthenticated or crafted request to the HTTP layer; it is a data-exfiltration bug, not a theoretical one.

**Fix:** Use a parameterized query and let the driver handle quoting and type coercion: `cur = conn.execute("SELECT id, name, email FROM users WHERE id = ?", (user_id,))`. Optionally validate/cast `user_id` to `int` at the handler boundary so malformed input is rejected before it reaches the DB, but the parameter binding is the actual fix.

---

## 2. Mutable default argument leaks state across calls — **major**

**Function:** `add_tag(item, tag, tags=[])`

**Description:** The default `tags=[]` is created once at function definition and reused by every call that omits the argument. `tags.append(tag)` mutates that single shared list, so tags from earlier requests accumulate into later ones: the first call returns `["a"]`, the second returns `["a", "b"]`, etc. Worse, `item["tags"] = tags` makes several different items alias the *same* list object, so mutating one item's tags silently changes another's. This bites immediately under concurrent request handlers and produces cross-user data bleed.

**Fix:** Use `tags=None` as the sentinel and create a fresh list per call: `if tags is None: tags = []`. If the intent is to attach tags to an existing item, read the item's own list instead of a parameter (`tags = item.setdefault("tags", [])`), and store a copy (`item["tags"] = list(tags)`) to avoid aliasing.

---

## 3. Off-by-one skips the last row — **major**

**Function:** `find_price(rows, sku)`

**Description:** `range(len(rows) - 1)` iterates indices `0 .. len(rows)-2`, so the final row is never examined. Any SKU whose matching row happens to be last in `rows` is under-billed by that row's price. The bug is silent and data-dependent: it disappears when the caller's sort order changes or when a single-row list is passed (where `range(0)` means the function always returns `0`), which makes it very likely to slip past casual testing.

**Fix:** Iterate the sequence directly — `for row in rows: if row["sku"] == sku: total += row["price"]` — or use `sum(r["price"] for r in rows if r["sku"] == sku)`. Avoiding index arithmetic removes the class of bug entirely; if indices are truly needed, use `range(len(rows))`.

---

## 4. Bare `except` swallows everything — **major**

**Function:** `load_config(path)`

**Description:** `except:` with no exception type catches *all* exceptions, including `KeyboardInterrupt`, `SystemExit`, and genuine programming errors like `MemoryError` or bugs introduced later in the `try` block. Every one of these is converted into a silent `return None`, so a missing file, a permissions error, a decode error, and an unrelated crash are all indistinguishable to the caller — and Ctrl-C during startup will not stop the process. This bites as mysterious "config is None" behavior with no traceback to diagnose.

**Fix:** Catch the specific, expected exceptions and let the rest propagate: `except (FileNotFoundError, PermissionError, OSError, UnicodeDecodeError): return None` — or better, log the exception (`logger.exception(...)`) before returning so the cause is recorded. Even better, don't return `None` for a config loader: raise, or return a documented default, so the caller can distinguish "absent" from "broken".

---

## 5. File handle leaked in `load_config` — **minor**

**Function:** `load_config(path)`

**Description:** `f = open(path)` is never closed. On CPython the reference is dropped when the function returns and CPython's refcounting closes it promptly, so this looks harmless — but it leaks a file descriptor until garbage collection on other implementations (PyPy, IronPython), and when an exception is raised between `open` and `read` the `except` path returns while the object is still alive, holding the descriptor. Called in a loop or under a low `ulimit -n`, this surfaces as `ResourceWarning` spam or `OSError: [Errno 24] Too many open files`.

**Fix:** Use a context manager: `with open(path, encoding="utf-8") as f: return f.read()`. The `with` block guarantees closure on both the success and exception paths, and adding an explicit `encoding` also removes the platform-dependent default-decoding ambiguity.

---

## 6. Report file opened but never closed / flushed — **major**

**Function:** `save_report(rows, path)`

**Description:** `open(path, "w")` is assigned to `out` and never closed. Buffered write data is only guaranteed to reach disk on close/flush, so if the process crashes, is killed, or the GC timing is unlucky, the report is left truncated or empty (zero bytes, since the default buffer is large). The handle also leaks a file descriptor per call, and there is no error handling at all — a read-only directory or a missing `name` key in any row leaves a half-written file behind. This bites as intermittently empty/corrupt reports that are hard to reproduce.

**Fix:** Wrap in `with open(path, "w", encoding="utf-8") as out:` so the file is flushed and closed deterministically, and build the joined string *before* opening the file so a `KeyError` from a bad row fails without truncating the previous report. For atomicity, write to a temp file in the same directory and `os.replace()` it onto `path`.

---

## What is done well

- **Docstrings on every public function** state intent and, usefully, note the execution context (thread-pool handlers, request-path input) — which is exactly the information a reviewer needs to spot the concurrency and injection bugs.
- **Consistent, small single-responsibility functions** with plain dict/row inputs make the module easy to unit test in isolation; nothing here requires a live server to exercise.
- **DB path and shared state are centralized at module top** (`DB_PATH`, `_audit_log`, `_hits`), so configuration and state are visible in one place rather than scattered through the call sites.
