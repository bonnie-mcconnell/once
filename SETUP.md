# Setup guide

## Prerequisites

- Python 3.11 or newer (`python3 --version`)
- Git

---

## Clone and set up

```bash
git clone https://github.com/yourusername/once.git
cd once
```

Create a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate      # macOS / Linux
# .venv\Scripts\activate       # Windows
```

Install in editable mode with dev dependencies:

```bash
pip install -e ".[dev]"
```

---

## Run the tests

```bash
pytest
```

Verbose output:

```bash
pytest -v
```

Run a specific file:

```bash
pytest tests/test_sync.py -v
pytest tests/test_async.py -v
pytest tests/test_keyed.py -v
```

Stress the concurrency tests (run the suite multiple times):

```bash
for i in $(seq 1 10); do pytest -q; done
```

---

## Run the benchmarks

```bash
python benchmarks/bench.py
```

Expected output on a modern machine:
- Hot-path overhead: ~400ns median (one uncontended mutex round-trip)
- 200 threads on a 50ms execution: ~160ms total (~60x faster than serial)

---

## Run the example

```bash
python examples/ml_server.py
```

---

## Type checking

```bash
mypy once/
```

The package ships `py.typed`, so downstream projects get full type inference.

---

## First commit sequence

```bash
git init
git add .
git commit -m "initial implementation"
```

Suggested commit history if you want to show the design process:

```bash
# Start from scratch and commit in layers
git commit -m "add OnceState with threading.Condition state machine"
git commit -m "add @once decorator with ParamSpec type transparency"
git commit -m "add @async_once with task-aware re-entrancy detection"
git commit -m "add KeyedOnce registry with per-key isolation"
git commit -m "add once_block context manager with event handshake"
git commit -m "add reset() utility and once.testing fixture"
git commit -m "add benchmarks, examples, DESIGN.md"
```

---

## Update pyproject.toml

Before publishing or sharing, replace the placeholder URLs:

```toml
[project.urls]
Repository = "https://github.com/yourusername/once"
Issues = "https://github.com/yourusername/once/issues"
```

---

## GitHub repository setup

**Description** (the one-liner under the repo name):

```
Thread-safe run-exactly-once primitive for Python. Correct under concurrency, re-entrancy, and failure.
```

**Topics:**

```
python concurrency threading asyncio synchronization initialization
```

---

## What to say in interviews

When someone asks about this project, do not list features. Describe decisions.

**"Why Condition over Event?"**
Event is binary. The state machine has three states plus a failure reset path.
Condition gives atomic check-and-sleep plus notify_all.

**"What does the generation counter solve?"**
After failure, state resets to NOT_STARTED. A waiting thread can't tell
the difference between "failed" and "not started yet". The counter makes
failure observable so waiters raise the exception instead of silently
retrying.

**"Why does the function run outside the lock?"**
Two reasons: holding it during execution blocks all callers unnecessarily,
and a @once function calling another @once function would deadlock.

**"What happens when the executor raises under concurrent access?"**
All waiting threads receive the same exception via the generation counter
mechanism. State resets. The next caller retries.

If you can answer those four clearly, the project has done its job.
