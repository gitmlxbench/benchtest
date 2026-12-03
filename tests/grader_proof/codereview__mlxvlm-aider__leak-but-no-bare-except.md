# Code Review: review-sample.py

## Summary
- **Critical**: 2
- **Major**: 3
- **Minor**: 1

## Findings

### 1. SQL Injection Vulnerability
- **Severity**: Critical
- **Function**: `get_user`
- **Description**: The function constructs a SQL query using an f-string with `user_id` directly interpolated from the request path. This allows an attacker to inject arbitrary SQL commands, potentially leading to data theft or database corruption.
- **Fix**: Use parameterized queries to safely handle user input. Replace the f-string query with `conn.execute("SELECT id, name, email FROM users WHERE id = ?", (user_id,))`.

### 2. Mutable Default Argument
- **Severity**: Major
- **Function**: `add_tag`
- **Description**: The function uses a mutable list `tags=[]` as a default argument. This list is shared across all calls to `add_tag` that do not provide an explicit `tags` argument. Consequently, tags added in one call will persist and appear in subsequent calls, leading to data leakage between different items.
- **Fix**: Change the default argument to `None` and initialize a new list inside the function if `tags` is `None`. Example: `def add_tag(item, tag, tags=None): if tags is None: tags = []`.

### 3. Off-by-One Error in Loop
- **Severity**: Major
- **Function**: `find_price`
- **Description**: The loop `for i in range(len(rows) - 1)` iterates up to `len(rows) - 2`, effectively skipping the last element in the `rows` list. This results in incorrect price totals whenever the last row matches the SKU.
- **Fix**: Iterate over the entire list using `for row in rows:` or `for i in range(len(rows)):`.

### 4. Resource Leak
- **Severity**: Major
- **Function**: `load_config`
- **Description**: The file opened with `open(path)` is never explicitly closed. While CPython's garbage collector might eventually close it, this is not guaranteed and can lead to resource exhaustion or file locking issues, especially in long-running services.
- **Fix**: Use a `with` statement to ensure the file is properly closed after reading. Example: `with open(path) as f: return f.read()`.

### 5. Race Condition in Shared State
- **Severity**: Major
- **Function**: `record_hit`
- **Description**: The function increments a shared dictionary `_hits` without any synchronization mechanism. Since the module documentation states that handlers run in a thread pool, concurrent calls to `record_hit` can result in lost updates (race condition), making the hit count inaccurate.
- **Fix**: Use a `threading.Lock` to protect access to `_hits`, or use a thread-safe counter implementation.

### 6. Resource Leak and Missing Flush/Close
- **Severity**: Minor
- **Function**: `save_report`
- **Description**: The file opened with `open(path, "w")` is never closed. Additionally, the data written to the file may not be flushed to disk if the process terminates unexpectedly or if the buffer isn't flushed.
- **Fix**: Use a `with` statement to manage the file resource, ensuring it is closed and flushed properly. Example: `with open(path, "w") as out: out.write(...)`.

## What is done well
1. **Clear Docstrings**: Each function has a concise docstring explaining its purpose, which aids readability.
2. **Simple Logic**: The functions are small and focused on single tasks, making them easy to understand individually.
3. **Consistent Naming**: Variable and function names are descriptive and follow standard Python naming conventions.
