# Code Review: `review-sample.py`

## Summary
**Total Defects:** 5
*   **Critical:** 2
*   **Major:** 2
*   **Minor:** 1

---

## Findings

### 1. SQL Injection Vulnerability
*   **Severity:** Critical
*   **Function:** `get_user`
*   **Description:** The function constructs an SQL query using f-string interpolation (`f"SELECT ... WHERE id = {user_id}"`) directly with `user_id`, which is explicitly documented as coming from the request path. This allows an attacker to inject arbitrary SQL commands by manipulating the `user_id` parameter (e.g., passing `1 OR 1=1` or `1; DROP TABLE users`). This bites whenever the application is exposed to untrusted input, which is always the case for HTTP request handlers.
*   **Fix:** Use parameterized queries provided by the database driver to ensure `user_id` is treated strictly as data, not executable code. Replace the `execute` call with `cur = conn.execute("SELECT id, name, email FROM users WHERE id = ?", (user_id,))`. This prevents injection regardless of the input value.

### 2. Mutable Default Argument
*   **Severity:** Major
*   **Function:** `add_tag`
*   **Description:** The function signature uses a mutable list `[]` as the default value for the `tags` parameter (`def add_tag(item, tag, tags=[]):`). In Python, default arguments are evaluated once at function definition time. Consequently, if `add_tag` is called without explicitly providing a `tags` list, the same list object is shared across all subsequent calls. Tags added in one request or function call will persist and appear in unrelated calls, leading to data contamination and state leakage.
*   **Fix:** Change the default value to `None` and initialize a new list inside the function if none is provided. Update the signature to `def add_tag(item, tag, tags=None):` and add `if tags is None: tags = []` as the first line of the function body.

### 3. Off-by-One Error in Loop Bounds
*   **Severity:** Major
*   **Function:** `find_price`
*   **Description:** The loop iterates using `range(len(rows) - 1)`, which excludes the last element of the `rows` list. If the target `sku` exists in the final row of the dataset, its price will be ignored, resulting in an incorrect total. This defect causes silent calculation errors whenever the last item in the input list matches the search criteria.
*   **Fix:** Iterate over the full length of the list by changing the range to `range(len(rows))`. Alternatively, and more idiomatically, iterate directly over the rows: `for row in rows: if row["sku"] == sku: total += row["price"]`.

### 4. Resource Leak in File Handling
*   **Severity:** Critical
*   **Function:** `save_report`
*   **Description:** The function opens a file using `open(path, "w")` but never closes it. While CPython's reference counting might eventually close the file when the object goes out of scope, this behavior is not guaranteed across all Python implementations and can lead to file descriptor exhaustion or data loss if the buffer isn't flushed before the program crashes or the file is accessed by another process. This bites under high load or when writing large reports, potentially leaving files locked or incomplete.
*   **Fix:** Use a context manager (`with` statement) to ensure the file is properly closed and flushed even if an exception occurs. Replace the body with:
    ```python
    with open(path, "w") as out:
        out.write("\n".join(r["name"] for r in rows))
    ```

### 5. Race Condition on Shared Mutable State
*   **Severity:** Minor
*   **Function:** `record_hit`
*   **Description:** The module-level dictionary `_hits` is shared across threads, and the function increments `_hits["count"]` using a read-modify-write operation (`_hits["count"] = _hits["count"] + 1`). This operation is not atomic in Python. When multiple request handlers run concurrently in the thread pool, race conditions can occur where two threads read the same value, increment it, and write back the same result, causing lost counts. This leads to inaccurate metrics under concurrent load.
*   **Fix:** Protect the shared state with a `threading.Lock` or use a thread-safe counter. For example, import `threading`, define `_hits_lock = threading.Lock()`, and wrap the increment logic in `with _hits_lock: _hits["count"] += 1`. Alternatively, use `itertools.count` with appropriate synchronization or a dedicated thread-safe counter library.

---

## What is done well

1.  **Clear Docstrings:** Each function includes a docstring that briefly explains its purpose and, in some cases, important context (e.g., `get_user` noting the source of `user_id`, `record_hit` noting the thread pool context).
2.  **Simple Logic:** The core logic within functions like `find_price` and `add_tag` is straightforward and easy to read, making the defects (like the off-by-one error) obvious to a reviewer once identified.
3.  **Modular Structure:** The module separates concerns reasonably well, with distinct functions for database access, business logic (pricing/tagging), and I/O (config/reporting), which aids testability.