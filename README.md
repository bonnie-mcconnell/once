# once

A minimal, thread-safe primitive for guaranteeing a function executes exactly
once - across threads, under concurrent access, with defined failure behavior.

```python
from once import once

@once
def load_model():
    return torch.load("model.pt")  # 4GB, takes 30 seconds

# 50 concurrent requests arrive at startup.
# The model loads once. All requests wait. All get it.
model = load_model()
```

---

## The problem

The naive pattern breaks under concurrency:

```python
if not _initialized:
    _initialized = True  # another thread passes this check before we set it
    _setup()             # runs twice
```

The "fixed" version with a lock has its own problems:

```python
with _lock:
    if not _initialized:
        _initialized = True
        _setup()         # holds the lock for the full duration of _setup()
                         # re-entrant calls deadlock
                         # failure semantics are undefined
```

`once` is the reusable abstraction that gets all of this right.

---

## Installation

```bash
pip install once
```

Requires Python 3.11+. No dependencies outside the standard library.

---

## API

### `@once` - sync decorator

```python
from once import once

@once
def init_db():
    engine = create_engine(DATABASE_URL)
    engine.connect().close()  # verify connectivity
    return engine

engine = init_db()  # safe from any thread, any number of times
```

### `@async_once` - async decorator

```python
from once import async_once

@async_once
async def load_model():
    return await asyncio.to_thread(torch.load, "model.pt")

async def handle_request(request):
    model = await load_model()  # 50 concurrent callers - loads once
    return model.predict(request.data)
```

### `@keyed_once(key)` - per-key guard

```python
from once import keyed_once

@keyed_once("payments_db")
def get_payments_db():
    return connect(PAYMENTS_URL)

@keyed_once("analytics_db")
def get_analytics_db():
    return connect(ANALYTICS_URL)

# Keys are independent. Both connections can initialize in parallel.
```

For dynamic keys, use the registry directly:

```python
from once import KeyedOnce

_loaders = KeyedOnce()

def get_model(name: str):
    return _loaders.call(name, _load_model, (name,), {})
```

The async equivalents work identically: `async_keyed_once(key)` as a decorator
and `AsyncKeyedOnce` as a registry class.

`async_once_block(key)` is the async counterpart to `once_block`:

```python
from once import async_once_block

async with async_once_block("model_warmup") as ob:
    if ob.did_execute:
        await warmup_model()
```

### `once_block(key)` - context manager

For inline initialization that does not fit neatly into a function.

Python's `with` statement always runs the block body - there is no way to
skip it from `__enter__`. `once_block` provides coordination: concurrent
callers block at the `with` statement until the first caller's block finishes.
Use `ob.did_execute` to guard work that should only run once:

```python
from once import once_block

with once_block("db_setup") as ob:
    if ob.did_execute:
        pool = create_pool(DATABASE_URL)
        pool.ping()
        _cache["pool"] = pool

# All threads arrive here after setup completes.
pool = _cache["pool"]
```

### `reset(fn)` - for testing

```python
from once import reset

def test_retry_after_failure():
    with pytest.raises(ConnectionError):
        connect()       # first attempt fails

    reset(connect)      # clear state

    result = connect()  # retries
    assert result is not None
```

---

## Guarantees

**At most one execution.** The function body runs exactly once on the first
call. All subsequent calls return the cached result immediately.

**Thread-safe coordination.** Concurrent callers block until execution
completes, then all receive the same result. No busy-waiting.

**Failures reset state.** If the function raises, state resets and the next
caller retries. This matters for transient failures: network timeouts,
services not yet ready, files temporarily unavailable.

**Failures propagate to all waiters.** Threads blocked during a failed
execution all receive the exception. No silent retries, no lost errors.

**Re-entrant calls do not deadlock.** If the function directly or indirectly
calls itself, the re-entrant call returns `None` immediately. This is a safety
valve - restructure code that relies on it.

---

## Failure behavior in detail

```python
_attempts = 0

@once
def connect():
    global _attempts
    _attempts += 1
    if _attempts < 3:
        raise ConnectionError("not ready")
    return create_pool()

for _ in range(2):
    try:
        connect()
    except ConnectionError:
        time.sleep(1)

pool = connect()   # third attempt succeeds
pool = connect()   # returns cached pool immediately
```

The `global` here is just for the example counter. In real code the
guarded function would check an external condition (service health,
file existence, etc.) rather than tracking its own call count.

Under concurrent access: if 10 threads are all waiting when the executor
raises, all 10 receive the exception. The next call retries.

---

## What this is not

`once` is not a cache. It has no concept of expiry, eviction, or
argument-based dispatch. For memoization, use `functools.lru_cache`.

`once` does not provide cross-process guarantees. For distributed
once-semantics, you need a distributed lock (Redis, a database unique
constraint, ZooKeeper).

`once` is not a retry library. It allows failures to retry; it does not
schedule or limit them. Add backoff at the call site if you need it.

---

## Internals

Built on `threading.Condition` with an explicit state machine and a generation
counter for correct failure propagation. The async variant uses
`asyncio.Condition` and `asyncio.current_task()` for task-aware re-entrancy
detection.

The guarded function always runs outside the coordination lock:
- Slow initialization does not block other threads from coordinating.
- Composing `@once` functions does not deadlock.

See [DESIGN.md](DESIGN.md) for the reasoning behind every non-obvious decision.

---

## Running the tests

```bash
pip install pytest pytest-asyncio
pytest
```

```bash
python benchmarks/bench.py
```

Hot-path overhead is around 450ns on a modern machine (one uncontended mutex
round-trip). Under contention: 200 threads converging on a 50ms execution
complete in roughly 160ms total - about 60x faster than serial.
