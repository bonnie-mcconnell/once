"""
Tests for the async once primitive.

Mirrors the sync suite but operates on asyncio primitives. Covers
concurrent gather(), failure propagation across awaiters, and async
re-entrancy detection via task identity.
"""

import asyncio
import uuid

import pytest

from once import async_once, async_once_block, reset

pytestmark = pytest.mark.asyncio


# ---------------------------------------------------------------------------
# Basic correctness
# ---------------------------------------------------------------------------


async def test_executes_on_first_await():
    calls = 0

    @async_once
    async def f():
        nonlocal calls
        calls += 1
        return 42

    assert await f() == 42
    assert calls == 1


async def test_does_not_execute_again():
    calls = 0

    @async_once
    async def f():
        nonlocal calls
        calls += 1
        return 99

    await f()
    await f()
    await f()

    assert calls == 1


async def test_all_awaiters_receive_same_result():
    sentinel = object()

    @async_once
    async def f():
        await asyncio.sleep(0.01)
        return sentinel

    results = await asyncio.gather(*[f() for _ in range(20)])

    assert all(r is sentinel for r in results)


async def test_preserves_function_metadata():
    @async_once
    async def my_coroutine():
        """Docstring."""

    assert my_coroutine.__name__ == "my_coroutine"
    assert my_coroutine.__doc__ == "Docstring."


async def test_done_false_before_execution():
    @async_once
    async def f():
        return 1

    assert f._once_state.done is False


async def test_done_true_after_execution():
    @async_once
    async def f():
        return 1

    await f()
    assert f._once_state.done is True


# ---------------------------------------------------------------------------
# Concurrent gather() behavior
# ---------------------------------------------------------------------------


async def test_concurrent_gather_executes_once():
    calls = 0

    @async_once
    async def f():
        nonlocal calls
        calls += 1
        await asyncio.sleep(0.05)
        return "result"

    results = await asyncio.gather(*[f() for _ in range(50)])

    assert calls == 1
    assert all(r == "result" for r in results)


async def test_independent_functions_do_not_interfere():
    calls_a = 0
    calls_b = 0

    @async_once
    async def a():
        nonlocal calls_a
        calls_a += 1
        return "a"

    @async_once
    async def b():
        nonlocal calls_b
        calls_b += 1
        return "b"

    await asyncio.gather(a(), a(), b(), b(), a())

    assert calls_a == 1
    assert calls_b == 1


# ---------------------------------------------------------------------------
# Failure semantics
# ---------------------------------------------------------------------------


async def test_exception_propagates_to_awaiter():
    @async_once
    async def f():
        raise ValueError("async failure")

    with pytest.raises(ValueError, match="async failure"):
        await f()


async def test_failure_resets_state():
    calls = 0

    @async_once
    async def f():
        nonlocal calls
        calls += 1
        if calls == 1:
            raise RuntimeError("transient")
        return "ok"

    with pytest.raises(RuntimeError):
        await f()

    assert await f() == "ok"
    assert calls == 2


async def test_concurrent_failure_propagates_to_all_awaiters():
    calls = 0
    errors = []

    @async_once
    async def f():
        nonlocal calls
        calls += 1
        await asyncio.sleep(0.05)
        raise ValueError("coordinated async failure")

    async def worker():
        try:
            await f()
        except ValueError as e:
            errors.append(e)

    await asyncio.gather(*[worker() for _ in range(10)])

    assert calls == 1
    assert len(errors) == 10
    assert all("coordinated async failure" in str(e) for e in errors)


async def test_not_done_after_failure():
    @async_once
    async def f():
        raise RuntimeError

    with pytest.raises(RuntimeError):
        await f()

    assert f._once_state.done is False


# ---------------------------------------------------------------------------
# Re-entrancy
# ---------------------------------------------------------------------------


async def test_reentrant_await_does_not_hang():
    calls = 0

    @async_once
    async def f():
        nonlocal calls
        calls += 1
        await f()
        return 42

    result = await f()
    assert result == 42
    assert calls == 1


async def test_reentrant_await_returns_none():
    inner_results = []

    @async_once
    async def f():
        inner_results.append(await f())
        return 42

    await f()
    assert inner_results == [None]


# ---------------------------------------------------------------------------
# Real-world pattern: model loading
# ---------------------------------------------------------------------------


async def test_simulated_model_load():
    load_count = 0

    @async_once
    async def load_model():
        nonlocal load_count
        load_count += 1
        await asyncio.sleep(0.05)
        return {"weights": "loaded", "version": "1.0"}

    async def handle_request():
        model = await load_model()
        return model["version"]

    versions = await asyncio.gather(*[handle_request() for _ in range(50)])

    assert load_count == 1
    assert all(v == "1.0" for v in versions)


async def test_base_exception_propagates():
    @async_once
    async def f():
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        await f()

    assert f._once_state.done is False


# ---------------------------------------------------------------------------
# reset()
# ---------------------------------------------------------------------------


async def test_async_reset_allows_reexecution():
    calls = 0

    @async_once
    async def f():
        nonlocal calls
        calls += 1
        return calls

    assert await f() == 1
    reset(f)
    assert await f() == 2
    assert calls == 2


async def test_async_reset_clears_cached_result():
    @async_once
    async def f():
        return object()

    r1 = await f()
    reset(f)
    r2 = await f()

    assert r1 is not r2


# ---------------------------------------------------------------------------
# async_once_block
# ---------------------------------------------------------------------------


async def test_async_once_block_executor_runs_once():
    key = f"async_block_{uuid.uuid4()}"
    calls = 0

    for _ in range(3):
        async with async_once_block(key) as ob:
            if ob.did_execute:
                calls += 1

    assert calls == 1


async def test_async_once_block_did_execute_flags():
    key = f"async_block_flags_{uuid.uuid4()}"
    flags = []

    for _ in range(3):
        async with async_once_block(key) as ob:
            flags.append(ob.did_execute)

    assert flags == [True, False, False]


async def test_async_once_block_concurrent():
    key = f"async_block_conc_{uuid.uuid4()}"
    executor_count = 0

    async def worker():
        nonlocal executor_count
        async with async_once_block(key) as ob:
            if ob.did_execute:
                executor_count += 1
                await asyncio.sleep(0.02)

    await asyncio.gather(*[worker() for _ in range(10)])
    assert executor_count == 1


async def test_async_once_block_failure_resets():
    key = f"async_block_fail_{uuid.uuid4()}"
    attempts = 0

    try:
        async with async_once_block(key) as ob:
            if ob.did_execute:
                attempts += 1
                raise RuntimeError("async block fail")
    except RuntimeError:
        pass

    async with async_once_block(key) as ob:
        if ob.did_execute:
            attempts += 1

    assert attempts == 2
