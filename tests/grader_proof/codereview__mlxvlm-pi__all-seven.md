# Code Review — `review-sample.py`

Module: "User service module for the shop backend" (called from HTTP request handlers in a thread pool).

## Counts by severity

| Severity | Count |
|----------|-------|
| critical | 2 |
| major    | 4 |
| minor    | 1 |
| **total**| **7** |

---

## Findings

### 1. `get_user` — SQL injection via f-string interpolation
**Severity: critical**

The query is built with an f-string: `f"SELECT id, name, email FROM users WHERE id = {user_id}"`, and the docstring states `user_id` "comes straight from the request path". Any caller that forgets validation passes attacker-controlled text directly into SQL. Because the statement is not parameterized and is executed as-is, a value like `1 OR 1=1` returns arbitrary rows, and a value containing a stacked statement (e.g. `1; DROP TABLE users;--`, or `UNION SELECT password_hash, 1, 2 FROM admins`) lets an unauthenticated request read or destroy data the app never intended to expose. It also breaks on legitimate non-numeric input (a quoted or malformed id raises `sqlite3.OperationalError` straight out of the handler) and defeats SQLite statement-plan caching.

**Fix:** Use a bound parameter and keep the rest of the query static: `cur = conn.execute("SELECT id, name, email FROM users WHERE id = ?", (user_id,))`, optionally coercing first with `user_id = int(user_id)` (letting a `ValueError` map to a 400 at the HTTP layer) so non-integer paths never reach the database at all.

---

### 2. `add_tag` — mutable default argument shared across all calls
**Severity: critical**

`def add_tag(item, tag, tags=[])` evaluates the default list once at function definition, so every call that omits `tags` appends to the *same* module-level list. Reproduced locally: `add_tag(i1, "x")` then `add_tag(i2, "y")` leaves `i1["tags"] == ["x", "y"]` — items silently acquire other items' tags, and the list grows for the lifetime of the process. It bites as soon as two requests both hit the default path, which in a long-running server is immediately and permanently: cross-record data corruption plus unbounded memory growth. Worse, `item["tags"] = tags` stores a reference to that shared list, so all affected items alias one another and later tags added for one item mutate every other item.

**Fix:** Use `tags=None` as the sentinel and create a fresh list per call: `def add_tag(item, tag, tags=None): tags = list(tags) if tags is not None else []; tags.append(tag); item["tags"] = tags; return tags` — copying the caller's list also removes the aliasing hazard when a list *is* passed in.

---

### 3. `find_price` — off-by-one drops the last row
**Severity: major**

`for i in range(len(rows) - 1)` iterates indices `0 .. len(rows)-2`, so the final row is never examined and its price is silently excluded from the total. Verified: two matching rows priced 10 and 20 return 10 instead of 30. This bites on every single call — there is no input where the last row is consulted — and it is the worst kind of billing bug because it under-charges quietly and scales with data rather than failing loudly. (The `len(rows) - 1` form is harmless-but-useless for an empty list, since `range(-1)` is empty.)

**Fix:** Iterate the rows directly instead of by index: `for row in rows: if row["sku"] == sku: total += row["price"]` (or `sum(r["price"] for r in rows if r["sku"] == sku)`), which cannot skip an element and is clearer about intent.

---

### 4. `save_report` — file handle leaked and output may not be flushed
**Severity: major**

`out = open(path, "w")` is never closed, and the function returns without flushing. The handle stays open until the GC happens to collect it (immediately under CPython, but not under PyPy/IronPython or if an exception traceback pins the frame), and on CPython the buffered write is only flushed at finalization. In a thread-pool request handler this bites as intermittent `ResourceError: [Errno 24] Too many open files` as reports accumulate, a partially-written or empty report file if the process exits before finalization, and on Windows an unlocked file that blocks any subsequent read or delete. A missing parent directory or a permission error also propagates as an unhandled `OSError` into the handler.

**Fix:** Wrap the write in a context manager so the close/flush is guaranteed and errors leave the file consistent: `with open(path, "w", encoding="utf-8") as out: out.write("\n".join(r["name"] for r in rows))` — and append a trailing `"\n"` so a "name-per-line" report actually ends its last line.

---

### 5. `load_config` — bare `except:` plus leaked file handle
**Severity: major**

Two problems in six lines. First, `f = open(path)` is never closed, so every successful read leaks a descriptor until GC — under sustained config reloads this drifts toward file-descriptor exhaustion. Second, the bare `except:` swallows everything, including `KeyboardInterrupt`/`SystemExit`/`MemoryError` (which should never be caught) and genuine coding errors such as a typo'd variable or a downstream `AttributeError`, collapsing them into the same `return None` as "file not found". That makes a corrupt-but-present config file, a permissions problem and a bug in the caller all indistinguishable to the HTTP layer, and the caller typically then runs on defaults with no log line anywhere.

**Fix:** Use `with open(path, encoding="utf-8") as f: return f.read()`, catch the narrow, expected exception set (`except (OSError, UnicodeDecodeError) as exc:`), and log `path` plus `type(exc).__name__` before returning `None` — or better, let the caller decide by re-raising a domain-specific `ConfigError` so "missing" and "unreadable" stop being conflated.

---

### 6. `record_hit` — unsynchronized read-modify-write on shared state
**Severity: major**

`_hits["count"] = _hits["count"] + 1` is a read, an add and a store — three bytecodes, not one atomic action — and the docstring explicitly says handlers run in a thread pool. Two threads can read the same value and both store `n+1`, so concurrent hits are lost and the counter under-reports; two callers can also be returned the *same* "count", breaking anything downstream that treats it as a unique sequence number. The module docstring's threading note rules out "single-threaded, so it's fine": correctness here depends on an invariant the code does not enforce. Note this is not purely a GIL argument — even with the GIL the field is mutated in place without `itertools.count`-style atomicity, and it breaks outright under free-threaded builds or any future move to multiprocessing.

**Fix:** Keep the increment under a lock and return the value computed inside the critical section: `_lock = threading.Lock()`, then `with _lock: _hits["count"] += 1; return _hits["count"]`. For a pure counter, a `threading.local`-free `itertools.count()` or per-shard counters summed at read time avoid the lock contention entirely.

---

### 7. `_audit_log` — declared but never used (and unsafe if adopted)
**Severity: minor**

`_audit_log = []` is initialized at module scope and never read, written, or exposed anywhere in the module. The intent was clearly to record audit events, so the audit trail is silently empty — a compliance/security gap that no test will catch because nothing references the name. It is also the same shape of hazard as finding 2: a single unguarded module-level list mutated from a thread pool would lose or interleave entries the moment someone starts using it.

**Fix:** Either delete the dead name, or wire it up properly behind an accessor that owns the synchronization: a `_audit_lock = threading.Lock()` plus `def audit(event): with _audit_lock: _audit_log.append(event)` (and a snapshot-copy reader), so the audit log is append-safe from request threads and is actually populated.

---

## What is done well

- **Accurate, intent-stating docstrings** — each function states what it does, and the notes about request-path input (`get_user`) and thread-pool callers (`record_hit`) are exactly the context a reviewer needs; those two notes are what make findings 1 and 6 provable rather than speculative.
- **Deliberate, focused imports and constants** — `sqlite3` is used (if only in the surrounding design) and `DB_PATH` is centralized rather than scattered as a literal through call sites, and no function reaches for an unused dependency.
- **Simple, readable control flow** — `find_price` and `save_report` are short, flat and side-effect-free apart from their stated purpose, so the off-by-one and the missing close are the *only* things standing between these functions and correct code; the defects are one-line fixes with no restructuring required.
