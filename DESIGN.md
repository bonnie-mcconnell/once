# Design notes

This document explains the non-obvious decisions in `once`. It is not a
tutorial. It is the reasoning a reviewer should expect from someone who built
a synchronization primitive and understood what they were doing.

---

## The problem

Ensuring code runs exactly once is simple to say and hard to do correctly
under concurrent access. The naive pattern:

```python
if not _initialized:
    _initialized = True
    _do_init()
```

has a TOCTOU race: two threads can both observe `_initialized = False` before
either sets it to `True`. The result is double initialization - duplicate DB
connections, double-loaded models, corrupted global state.

The "fixed" version with a lock:

```python
with _lock:
    if not _initialized:
        _initialized = True
        _do_init()
```

is better but still broken in three ways:

1. `_do_init()` runs inside the lock. If it is slow, all threads block for the
   full duration rather than just during the coordination handshake.

2. No defined behavior when `_do_init()` raises. Does `_initialized` stay
   `True`? Then the system is permanently broken until restart. Does it reset?
   Then you need more code, and that code will be subtly wrong somewhere.

3. Re-entrant calls deadlock. If `_do_init()` directly or indirectly calls
   code that tries to acquire the same lock, the thread hangs forever.

`once` is the reusable abstraction that gets all three right.

---

## Why `threading.Condition`, not `threading.Event` or a plain `Lock`

A plain `Lock` prevents double execution but cannot coordinate waiting threads.
The only alternative is spin-polling, which wastes CPU and is still subtly
wrong on weakly-ordered hardware without explicit memory barriers.

`threading.Event` is closer: it lets threads wait and be signaled. But it has
a fundamental mismatch with our state machine. An `Event` is binary. Our
execution has three states (NOT_STARTED, RUNNING, DONE) plus a failure path
that resets state. Encoding this cleanly with an `Event` requires either
multiple events or external locks - at which point you have reinvented
`Condition` badly.

`threading.Condition` gives us exactly what we need:

- `wait()` atomically releases the lock and sleeps the thread. There is no
  window where a notification can be missed between "check state" and "sleep."
- `notify_all()` wakes every waiting thread simultaneously, so no thread is
  left sleeping after the executor finishes.
- The underlying lock protects all state reads and writes, giving memory
  visibility guarantees that matter on multi-core hardware.

The `while <condition>: cond.wait()` pattern is the textbook correct usage.
The while loop is required - not just idiomatic - for two reasons: POSIX
allows spurious wakeups (which Python's implementation can produce), and
multiple threads can wake simultaneously after a failure, where only one
should proceed to execute next.

---

## The generation counter

This is the subtlest part of the implementation and the detail that separates
a correct failure model from a hand-wavy one.

When a waiting thread wakes up, it needs to distinguish two situations:

- Execution succeeded: return the cached result.
- Execution failed: raise the exception, let the next caller retry.

After a failure, we reset `_state` back to NOT_STARTED. A waiting thread that
wakes up after a failure sees `_state == NOT_STARTED` - the same state it
would see if it arrived fresh before any execution had started. It cannot tell
the difference.

Without the generation counter, waiting threads would silently proceed to
attempt execution themselves, turning failure into a quiet retry. That is
wrong: the failure happened on their watch, and they should observe it.

The fix: each waiting thread captures `_generation` before calling `wait()`.
The executor increments `_generation` on failure. When a thread wakes:

```python
if self._generation != gen:
    raise self._exception
```

A changed generation means "the run you were watching failed." The thread
raises the stored exception. The next caller (arriving fresh) sees a clean
NOT_STARTED with a matching generation and proceeds to execute.

This gives deterministic failure propagation: every thread present during a
failed execution observes that failure. No silent retries, no lost exceptions.

---

## Executing outside the lock

The guarded function runs outside the `Condition` lock. This is not an
optimization - it is required for correctness:

**Performance**: Holding the lock during execution blocks all other callers
for the full duration of the function, not just during the coordination
handshake. For a function that takes 500ms, that is 500ms of unnecessary
serialization.

**Deadlock prevention**: If the guarded function calls another `@once`
function, and we are holding the outer lock, the inner function cannot acquire
its own lock. That is a deadlock. Running outside the lock makes `@once`
composable - you can freely call `@once`-guarded functions from inside other
`@once`-guarded functions.

**Standard practice**: The Python docs for `threading.Condition` show exactly
this pattern: acquire, check/update state, release, do work, re-acquire to
signal. Deviating from it requires a specific reason.

---

## Re-entrancy handling

Re-entrancy: the guarded function, directly or through a call chain, calls
itself before the first execution completes.

With a standard `Lock`, this deadlocks - the thread tries to acquire a lock
it already holds. With `threading.RLock`, the second acquisition succeeds but
the function executes twice, defeating the purpose.

We track the thread identity of the current executor:

```python
if self._owner_id == threading.get_ident():
    return None
```

If the calling thread is already the executor, we return `None` immediately.
No block, no second execution, no deadlock.

Returning `None` rather than raising is deliberate. Re-entrancy in
initialization code is almost always accidental - some deeply nested call
happens to trigger the same initialization. Raising would crash code paths
that were previously working. `None` is a visible enough signal that something
is wrong (the caller gets an unexpected `None`) without being a hard crash.
Restructure code that actually needs the result from a re-entrant call.

---

## Async re-entrancy: why `current_task()` not `get_ident()`

In async code, all coroutines on a standard event loop run on the same thread.
`threading.get_ident()` returns the same value for every coroutine and cannot
distinguish "this coroutine calling itself" from "a different coroutine
waiting."

`asyncio.current_task()` returns the `Task` object wrapping the executing
coroutine. Tasks are distinct objects, so identity comparison gives us the
re-entrancy signal we need:

```python
if self._owner_task is asyncio.current_task():
    return None
```

A coroutine awaiting itself would suspend indefinitely - nothing else is
running to complete it. The task identity check catches this before suspension.

---

## Failure semantics: retry vs. permanent poison

Two defensible positions on what to do when a guarded function raises:

**Permanent failure**: mark done-with-error. All future callers get the
exception immediately. Clear and predictable, but catastrophic for transient
failures. The system is broken until restart.

**Retry on next call**: reset state. Future callers attempt execution again.
Supports transient failures but allows repeated expensive failures if the
underlying problem persists.

We choose retry. The primary use cases - database connections, model loading,
config fetching - are exactly the operations that fail transiently. Poisoning
them permanently on the first transient failure would make the library
actively harmful in the environments where it is most useful.

The cost of retry is bounded: only one retry executes at a time. Concurrent
callers still coordinate - they do not all rush to retry simultaneously. The
thundering herd problem does not apply here.

---

## Keyed registry: lock granularity

`KeyedOnce` maps keys to `OnceState` instances. The dict is protected by a
single `threading.Lock`. Individual key executions use their own `Condition`
independently.

Registry access (dict lookup and possible creation) holds the global lock for
microseconds. Key execution uses only the key's own `Condition`. Two different
keys never contend on the same lock.

Per-bucket locking (like `ConcurrentHashMap` in Java) was considered and
rejected. Registry access is not on the hot path - it happens at most once
per key - and the global lock hold time is negligible.

Weak references were considered and rejected. An `OnceState` must live at
least as long as callers might want the result. There is no natural owner to
hold a strong reference, so weak refs would be collected prematurely.
Explicit `reset()` and `clear()` are the right interface.

---

## `once_block` and the Python `with` constraint

`once_block` provides block-level coordination via a context manager. The
binding constraint: Python's `with` statement always executes the block body
after `__enter__` returns. There is no mechanism to skip the body from
`__enter__`.

`once_block` accepts this constraint and surfaces it honestly. All callers
enter the block body. `ob.did_execute` distinguishes the executor from waiters:

```python
with once_block("setup") as ob:
    if ob.did_execute:
        expensive_init()
# all threads join here
```

The hot path (already DONE) is a single lock acquire and state check - no
thread spawned, no `Event` objects allocated. The `run_event` and `done_event`
are created lazily in `__enter__` only when the first call actually needs them.

The first call spawns a coordinator thread that calls `OnceState.call()` with a
sentinel function. A `run_event`/`done_event` pair connects the coordinator to
the main thread, making the block body's duration visible to `OnceState` as a
single atomic operation.

Per-key `OnceState` instances live in a module-level dict, not per construction.
A new instance per `once_block()` construction would reset to NOT_STARTED on
every call.

Keys are global to the process for the lifetime of the interpreter. Two call
sites that use the same key string will share an `OnceState`, meaning only one
of them will ever execute. This is a footgun if the same key is reused across
unrelated modules. Use call-site-specific strings - a module path plus a
descriptor works well: `"myapp.startup.db_setup"`.

---

## What this does not do

**No cross-process guarantees.** `once` is a single-process primitive. For
distributed once-semantics, use a distributed lock: Redis, ZooKeeper, a
database row with a unique constraint.

**No async-to-sync bridging.** `@once` and `@async_once` are separate
decorators. Bridging the two worlds correctly is complex and context-dependent.

**No timeout on waiting.** Waiting callers block indefinitely. Adding a timeout
would complicate the API and semantics considerably (what does a timed-out
waiter return? does it retry? does it count as the executor?). Add timeouts
at the call site if you need them.

**No observable in-progress state.** Callers can check `.done` but not
`.running`. There is no useful action a caller can take on observing
in-progress state that they could not achieve by calling the function and
letting coordination handle it.
