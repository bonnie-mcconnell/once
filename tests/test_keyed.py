"""
Tests for KeyedOnce and AsyncKeyedOnce.

Verifies per-key isolation, concurrent access, reset/clear, and that
different keys do not block each other.
"""

import asyncio
import threading
import time
import uuid

import pytest

from once import keyed_once, async_keyed_once, KeyedOnce
from once.keyed import AsyncKeyedOnce


# ---------------------------------------------------------------------------
# Sync
# ---------------------------------------------------------------------------


def test_same_key_executes_once():
    registry = KeyedOnce()
    calls = 0

    def fn():
        nonlocal calls
        calls += 1
        return "ok"

    registry.call("k", fn, (), {})
    registry.call("k", fn, (), {})

    assert calls == 1


def test_different_keys_execute_independently():
    registry = KeyedOnce()
    calls = {"a": 0, "b": 0, "c": 0}

    def make_fn(key):
        def fn():
            calls[key] += 1
            return key
        return fn

    for key in ("a", "b", "c"):
        registry.call(key, make_fn(key), (), {})
        registry.call(key, make_fn(key), (), {})

    assert all(v == 1 for v in calls.values())


def test_done_reflects_per_key_state():
    registry = KeyedOnce()

    registry.call("x", lambda: 1, (), {})

    assert registry.done("x") is True
    assert registry.done("y") is False


def test_reset_allows_reexecution():
    registry = KeyedOnce()
    calls = 0

    def fn():
        nonlocal calls
        calls += 1
        return calls

    registry.call("k", fn, (), {})
    registry.reset("k")
    registry.call("k", fn, (), {})

    assert calls == 2


def test_clear_removes_all_keys():
    registry = KeyedOnce()

    for k in ("a", "b", "c"):
        registry.call(k, lambda: 1, (), {})

    registry.clear()

    assert registry.done("a") is False
    assert registry.done("b") is False
    assert registry.done("c") is False


def test_keyed_once_decorator():
    calls = 0
    key = f"test_keyed_decorator_{uuid.uuid4()}"

    @keyed_once(key)
    def get_resource():
        nonlocal calls
        calls += 1
        return "resource"

    get_resource()
    get_resource()

    assert calls == 1


def test_concurrent_same_key():
    registry = KeyedOnce()
    calls = 0
    lock = threading.Lock()

    def fn():
        nonlocal calls
        with lock:
            calls += 1
        time.sleep(0.02)
        return "done"

    threads = [
        threading.Thread(target=lambda: registry.call("shared", fn, (), {}))
        for _ in range(20)
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert calls == 1


def test_concurrent_different_keys_do_not_block_each_other():
    registry = KeyedOnce()
    results = {}
    lock = threading.Lock()

    def fn(key):
        time.sleep(0.05)
        with lock:
            results[key] = True

    threads = [
        threading.Thread(target=lambda k=k: registry.call(k, fn, (k,), {}))
        for k in ("a", "b", "c", "d", "e")
    ]

    t0 = time.monotonic()
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    elapsed = time.monotonic() - t0

    # Serial execution would take ~0.25s. Parallel should be ~0.05-0.10s.
    assert elapsed < 0.15, f"keys appear to be blocking each other: {elapsed:.2f}s"
    assert len(results) == 5


# ---------------------------------------------------------------------------
# Async
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_async_keyed_same_key_executes_once():
    registry = AsyncKeyedOnce()
    calls = 0

    async def fn():
        nonlocal calls
        calls += 1
        await asyncio.sleep(0.01)
        return "ok"

    await asyncio.gather(*[registry.call("k", fn, (), {}) for _ in range(10)])

    assert calls == 1


@pytest.mark.asyncio
async def test_async_keyed_different_keys_independent():
    registry = AsyncKeyedOnce()
    calls = {"a": 0, "b": 0}

    async def fn(key):
        calls[key] += 1
        return key

    await asyncio.gather(
        registry.call("a", fn, ("a",), {}),
        registry.call("b", fn, ("b",), {}),
        registry.call("a", fn, ("a",), {}),
    )

    assert calls["a"] == 1
    assert calls["b"] == 1


# ---------------------------------------------------------------------------
# async_keyed_once decorator
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_async_keyed_once_decorator_executes_once():
    calls = 0
    key = f"test_async_keyed_{uuid.uuid4()}"

    @async_keyed_once(key)
    async def get_resource():
        nonlocal calls
        calls += 1
        await asyncio.sleep(0.01)
        return "resource"

    results = await asyncio.gather(*[get_resource() for _ in range(10)])

    assert calls == 1
    assert all(r == "resource" for r in results)


@pytest.mark.asyncio
async def test_async_keyed_once_decorator_keys_are_independent():
    suffix = uuid.uuid4()
    calls = {"x": 0, "y": 0}

    @async_keyed_once(f"test_keyed_x_{suffix}")
    async def get_x():
        calls["x"] += 1
        return "x"

    @async_keyed_once(f"test_keyed_y_{suffix}")
    async def get_y():
        calls["y"] += 1
        return "y"

    await asyncio.gather(get_x(), get_x(), get_y(), get_y(), get_x())

    assert calls["x"] == 1
    assert calls["y"] == 1
