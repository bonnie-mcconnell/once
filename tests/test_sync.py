"""
Tests for the sync once primitive.

Covers: basic correctness, thread safety, failure semantics, exception
propagation, re-entrancy, and high-contention stress.
"""

import random
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Callable

import pytest

from once import once, once_block, reset
from once.core import OnceState


# ---------------------------------------------------------------------------
# Basic correctness
# ---------------------------------------------------------------------------


def test_executes_on_first_call():
    calls = 0

    @once
    def f():
        nonlocal calls
        calls += 1
        return 42

    assert f() == 42
    assert calls == 1


def test_does_not_execute_again():
    calls = 0

    @once
    def f():
        nonlocal calls
        calls += 1
        return 99

    f()
    f()
    f()

    assert calls == 1


def test_returns_same_result_every_time():
    @once
    def f():
        return object()  # unique object each call if not guarded

    r1 = f()
    r2 = f()
    r3 = f()

    assert r1 is r2 is r3


def test_return_none_is_valid():
    calls = 0

    @once
    def f():
        nonlocal calls
        calls += 1
        # Returning None is legitimate - not confused with "not executed"

    result = f()
    f()

    assert result is None
    assert calls == 1


def test_preserves_function_metadata():
    @once
    def my_function():
        """This is the docstring."""

    assert my_function.__name__ == "my_function"
    assert my_function.__doc__ == "This is the docstring."


def test_each_decorated_function_has_independent_state():
    calls_a = 0
    calls_b = 0

    @once
    def a():
        nonlocal calls_a
        calls_a += 1
        return "a"

    @once
    def b():
        nonlocal calls_b
        calls_b += 1
        return "b"

    a()
    a()
    b()

    assert calls_a == 1
    assert calls_b == 1


# ---------------------------------------------------------------------------
# State introspection
# ---------------------------------------------------------------------------


def test_done_false_before_execution():
    @once
    def f():
        return 1

    assert f._once_state.done is False


def test_done_true_after_execution():
    @once
    def f():
        return 1

    f()
    assert f._once_state.done is True


def test_result_available_after_execution():
    @once
    def f():
        return "hello"

    f()
    assert f._once_state.result == "hello"


# ---------------------------------------------------------------------------
# Thread safety
# ---------------------------------------------------------------------------


def _run_concurrent(fn: Callable, n: int = 20) -> list:
    """Run fn concurrently across n threads, return all return values."""
    results = []
    lock = threading.Lock()

    def worker():
        val = fn()
        with lock:
            results.append(val)

    threads = [threading.Thread(target=worker) for _ in range(n)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    return results


def test_concurrent_calls_execute_once():
    calls = 0
    counter_lock = threading.Lock()

    @once
    def f():
        nonlocal calls
        with counter_lock:
            calls += 1
        time.sleep(0.02)  # hold long enough for others to arrive
        return 42

    results = _run_concurrent(f, n=20)

    assert calls == 1
    assert all(r == 42 for r in results)


def test_all_threads_receive_same_result():
    # Use an object identity check to confirm they're all getting the
    # exact same cached object, not copies.
    sentinel = object()

    @once
    def f():
        return sentinel

    results = _run_concurrent(f, n=30)

    assert all(r is sentinel for r in results)


def test_high_contention_100_threads():
    calls = 0
    counter_lock = threading.Lock()

    @once
    def f():
        nonlocal calls
        with counter_lock:
            calls += 1
        return 1

    results = _run_concurrent(f, n=100)

    assert calls == 1
    assert len(results) == 100


def test_threads_block_until_completion():
    """
    Verify that threads arriving during execution wait for the result,
    rather than receiving None or skipping.
    """
    ready = threading.Event()
    started = threading.Event()

    @once
    def f():
        started.set()
        ready.wait()   # hold until test signals
        return 99

    results = []
    arrived = threading.Event()

    def late_caller():
        arrived.set()
        results.append(f())

    t_main = threading.Thread(target=f)
    t_main.start()
    started.wait()  # f is now running and holding the lock

    t_late = threading.Thread(target=late_caller)
    t_late.start()
    arrived.wait()
    time.sleep(0.01)  # give late caller time to block

    ready.set()  # release f

    t_main.join()
    t_late.join()

    assert results == [99]


# ---------------------------------------------------------------------------
# Failure semantics
# ---------------------------------------------------------------------------


def test_exception_propagates_to_caller():
    @once
    def f():
        raise ValueError("something went wrong")

    with pytest.raises(ValueError, match="something went wrong"):
        f()


def test_failure_resets_state():
    calls = 0

    @once
    def f():
        nonlocal calls
        calls += 1
        if calls == 1:
            raise RuntimeError("first attempt fails")
        return "ok"

    with pytest.raises(RuntimeError):
        f()

    assert f() == "ok"
    assert calls == 2


def test_not_done_after_failure():
    @once
    def f():
        raise ValueError

    with pytest.raises(ValueError):
        f()

    assert f._once_state.done is False


def test_concurrent_failure_propagates_to_all_waiters():
    """
    Threads waiting during a failed execution should all receive the
    exception - not silently retry.
    """
    calls = 0
    gate = threading.Barrier(5)  # sync all threads before first call

    @once
    def f():
        nonlocal calls
        calls += 1
        time.sleep(0.05)  # ensure others are waiting
        raise ValueError("coordinated failure")

    exceptions = []
    exc_lock = threading.Lock()

    def worker():
        gate.wait()
        try:
            f()
        except ValueError as e:
            with exc_lock:
                exceptions.append(e)

    threads = [threading.Thread(target=worker) for _ in range(5)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    # Exactly one execution, but all 5 callers receive the exception.
    assert calls == 1
    assert len(exceptions) == 5
    assert all(str(e) == "coordinated failure" for e in exceptions)


def test_retry_succeeds_after_transient_failure():
    """
    Simulates a transient resource failure (network, file not ready, etc).
    The common real-world case for why failures must not poison state.
    """
    attempts = 0

    @once
    def connect():
        nonlocal attempts
        attempts += 1
        if attempts < 3:
            raise ConnectionError("service not ready")
        return "connected"

    for _ in range(2):
        with pytest.raises(ConnectionError):
            connect()

    assert connect() == "connected"
    assert attempts == 3


# ---------------------------------------------------------------------------
# Re-entrancy
# ---------------------------------------------------------------------------


def test_reentrant_call_does_not_deadlock():
    calls = 0

    @once
    def f():
        nonlocal calls
        calls += 1
        f()  # re-entrant - would deadlock if not handled
        return 42

    result = f()
    assert result == 42
    assert calls == 1


def test_reentrant_call_returns_none():
    inner_result = []

    @once
    def f():
        inner_result.append(f())  # capture what the re-entrant call returns
        return 42

    f()
    assert inner_result == [None]


def test_indirect_reentrancy_does_not_deadlock():
    """A -> B -> A pattern, where A is guarded."""
    calls = 0

    @once
    def a():
        nonlocal calls
        calls += 1
        b()
        return "done"

    def b():
        a()  # indirect re-entry into a

    assert a() == "done"
    assert calls == 1


# ---------------------------------------------------------------------------
# Edge cases
# ---------------------------------------------------------------------------


def test_exception_type_preserved():
    class CustomError(Exception):
        pass

    @once
    def f():
        raise CustomError("detail")

    with pytest.raises(CustomError, match="detail"):
        f()


def test_base_exception_propagates():
    """BaseException subclasses (KeyboardInterrupt etc) must propagate."""
    @once
    def f():
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        f()

    # State should reset - KeyboardInterrupt is not a successful completion.
    assert f._once_state.done is False


def test_once_state_directly():
    """Test OnceState without the decorator, for isolation."""
    state = OnceState()
    calls = 0

    def fn():
        nonlocal calls
        calls += 1
        return "raw"

    assert state.call(fn, (), {}) == "raw"
    assert state.call(fn, (), {}) == "raw"
    assert calls == 1


def test_large_return_value():
    """No issues with large objects as return values."""
    @once
    def f():
        return list(range(100_000))

    r1 = f()
    r2 = f()

    assert r1 is r2
    assert len(r1) == 100_000


def test_concurrent_stress_with_random_sleep():
    """
    Randomized timing stress test. Threads arrive at different times,
    some before execution starts, some during, some after.
    """
    calls = 0
    counter_lock = threading.Lock()

    @once
    def f():
        nonlocal calls
        with counter_lock:
            calls += 1
        time.sleep(0.05)
        return "done"

    errors = []

    def worker():
        time.sleep(random.uniform(0, 0.08))
        try:
            result = f()
            assert result == "done"
        except Exception as e:
            errors.append(e)

    with ThreadPoolExecutor(max_workers=50) as pool:
        futures = [pool.submit(worker) for _ in range(50)]
        for fut in as_completed(futures):
            fut.result()

    assert calls == 1
    assert not errors


# ---------------------------------------------------------------------------
# reset() utility
# ---------------------------------------------------------------------------


def test_reset_allows_reexecution():

    calls = 0

    @once
    def f():
        nonlocal calls
        calls += 1
        return calls

    assert f() == 1
    reset(f)
    assert f() == 2
    assert calls == 2


def test_reset_clears_cached_result():

    sentinel_a = object()
    sentinel_b = object()
    call_count = 0
    sentinels = [sentinel_a, sentinel_b]

    @once
    def f():
        nonlocal call_count
        result = sentinels[call_count]
        call_count += 1
        return result

    assert f() is sentinel_a
    reset(f)
    assert f() is sentinel_b


def test_reset_on_non_once_function_raises():

    def plain():
        pass

    with pytest.raises(TypeError, match="_once_state"):
        reset(plain)


def test_state_reset_method_directly():

    state = OnceState()
    calls = 0

    def fn():
        nonlocal calls
        calls += 1
        return calls

    assert state.call(fn, (), {}) == 1
    state.reset()
    assert state.done is False
    assert state.call(fn, (), {}) == 2
    assert calls == 2


def test_reset_preserves_generation_monotonicity():
    """
    Generation must not reset to 0 on reset() - it must stay monotonically
    increasing to protect any threads that survived across the reset boundary.
    """

    calls = 0

    @once
    def f():
        nonlocal calls
        calls += 1
        return calls

    f()
    gen_before = f._once_state._generation
    reset(f)
    gen_after = f._once_state._generation

    # Generation is preserved (not reset to 0).
    assert gen_after == gen_before
    assert not f._once_state.done  # reset means not done


# ---------------------------------------------------------------------------
# once_block context manager
#
# The `with` body always runs for every caller - Python provides no way to
# skip it from __enter__. Use ob.did_execute to distinguish the executor
# (first caller) from waiters (subsequent callers, or concurrent latecomers
# that blocked until the executor finished).
# ---------------------------------------------------------------------------


def test_once_block_executor_runs_once():
    key = f"once_block_{uuid.uuid4()}"
    calls = 0

    for _ in range(3):
        with once_block(key) as ob:
            if ob.did_execute:
                calls += 1

    assert calls == 1


def test_once_block_did_execute_flags():
    key = f"once_block_flags_{uuid.uuid4()}"
    flags = []

    for _ in range(3):
        with once_block(key) as ob:
            flags.append(ob.did_execute)

    assert flags == [True, False, False]


def test_once_block_waiters_blocked_until_done():
    """Waiters must not proceed past __enter__ until the executor's block finishes."""
    key = f"once_block_wait_{uuid.uuid4()}"
    timeline: list = []
    lock = threading.Lock()
    barrier = threading.Barrier(5)

    def worker():
        barrier.wait()
        with once_block(key) as ob:
            if ob.did_execute:
                time.sleep(0.05)
                with lock:
                    timeline.append(("executor_done", time.monotonic()))
            else:
                with lock:
                    timeline.append(("waiter", time.monotonic()))

    threads = [threading.Thread(target=worker) for _ in range(5)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    executor_done_at = next(ts for label, ts in timeline if label == "executor_done")
    waiter_times = [ts for label, ts in timeline if label == "waiter"]
    assert len(waiter_times) == 4
    # Allow 10ms slack for scheduling jitter
    assert all(ts >= executor_done_at - 0.01 for ts in waiter_times)


def test_once_block_concurrent():
    key = f"once_block_conc_{uuid.uuid4()}"
    executor_count = 0
    count_lock = threading.Lock()
    barrier = threading.Barrier(10)

    def worker():
        nonlocal executor_count
        barrier.wait()
        with once_block(key) as ob:
            if ob.did_execute:
                with count_lock:
                    executor_count += 1
                time.sleep(0.02)

    threads = [threading.Thread(target=worker) for _ in range(10)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert executor_count == 1


def test_once_block_failure_resets():
    key = f"once_block_fail_{uuid.uuid4()}"
    attempts = 0

    try:
        with once_block(key) as ob:
            if ob.did_execute:
                attempts += 1
                raise ValueError("first attempt fails")
    except ValueError:
        pass

    with once_block(key) as ob:
        if ob.did_execute:
            attempts += 1

    assert attempts == 2
