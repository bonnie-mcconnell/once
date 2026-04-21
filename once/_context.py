"""
Block-level once guard via context manager.

The fundamental constraint: Python's `with` statement always executes the
block body after __enter__ returns. There is no way to skip it from __enter__.

once_block therefore provides coordination semantics, not skip semantics:
  - All callers enter the block body.
  - ob.did_execute distinguishes the executor (first caller) from waiters.
  - Waiters block at __enter__ until the executor's block finishes.

The intended pattern::

    with once_block("setup") as ob:
        if ob.did_execute:
            pool = create_pool()
            _cache["pool"] = pool
    # All threads arrive here together after setup is done.

Threading model:

__enter__ checks the per-key OnceState directly. If already DONE, it returns
immediately with is_executor=False - no thread spawned, no blocking.

If NOT_DONE, a coordinator thread is started that calls OnceState.call() with
a _run_block sentinel. The run_event/done_event pair connects coordinator to
main thread:

    Main thread (executor):         Coordinator thread:
    -----------------------         ------------------
    starts coordinator    --------> OnceState.call(_run_block)
    waits on run_event    <-------- run_event.set()  [inside _run_block]
    is_executor = True
    returns to caller
    [block body runs]
    __exit__ called
    done_event.set()      --------> done_event.wait() returns
                                    _run_block returns
                                    OnceState transitions to DONE

    Main thread (waiter):           Coordinator thread:
    ---------------------           ------------------
    starts coordinator    --------> OnceState.call() - blocks until executor done
    poll loop: t.is_alive()=False   coordinator exits (no run_event.set)
    is_executor = False
    returns to caller
    [block body runs with did_execute=False]

Per-key OnceState instances are stored in a module-level dict. A new instance
per construction would reset to NOT_STARTED on every call.
"""

from __future__ import annotations

import asyncio
import threading
from types import TracebackType
from typing import Any, Hashable

from .core import OnceState
from .async_core import AsyncOnceState


_sync_states: dict[Hashable, OnceState] = {}
_async_states: dict[Hashable, AsyncOnceState] = {}
_registry_lock = threading.Lock()


def _get_sync_state(key: Hashable) -> OnceState:
    with _registry_lock:
        if key not in _sync_states:
            _sync_states[key] = OnceState()
        return _sync_states[key]


def _get_async_state(key: Hashable) -> AsyncOnceState:
    with _registry_lock:
        if key not in _async_states:
            _async_states[key] = AsyncOnceState()
        return _async_states[key]


class once_block:
    """
    Context manager for coordinated once-only initialization.

    Usage::

        with once_block("db_setup") as ob:
            if ob.did_execute:
                pool = create_pool(DATABASE_URL)
                _cache["pool"] = pool
        # All threads join here after setup completes.
        pool = _cache["pool"]

    Failure resets state: if the executor's block raises, the next caller
    becomes executor and retries.

    Keys are global to the process. Use a unique, descriptive string per
    call site to avoid accidental collisions across modules.
    """

    __slots__ = (
        "_key",
        "_is_executor",
        "_run_event",
        "_done_event",
        "_exc_holder",
        "_thread_exc",
        "_coordinator",
    )

    def __init__(self, key: Hashable) -> None:
        self._key = key
        self._is_executor = False
        self._run_event: threading.Event | None = None
        self._done_event: threading.Event | None = None
        self._exc_holder: list[BaseException] = []
        self._thread_exc: list[BaseException] = []
        self._coordinator: threading.Thread | None = None

    def __enter__(self) -> once_block:
        state = _get_sync_state(self._key)

        # Hot path: already done. No thread, no blocking.
        if state.done:
            self._is_executor = False
            return self

        run_event = threading.Event()
        done_event = threading.Event()
        self._run_event = run_event
        self._done_event = done_event
        exc_holder = self._exc_holder
        thread_exc = self._thread_exc

        def _run_block() -> None:
            run_event.set()
            done_event.wait()
            if exc_holder:
                raise exc_holder[0]

        def _coordinator() -> None:
            try:
                state.call(_run_block, (), {})
            except BaseException as exc:
                thread_exc.append(exc)

        t = threading.Thread(target=_coordinator, daemon=True)
        self._coordinator = t
        t.start()

        # Poll until run_event is set (we are executor) or coordinator exits
        # without setting it (we are a waiter - OnceState returned cached).
        while not run_event.is_set() and t.is_alive():
            run_event.wait(timeout=0.005)

        if run_event.is_set():
            self._is_executor = True
        else:
            t.join()
            if thread_exc:
                raise thread_exc[0]
            self._is_executor = False

        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> bool:
        if not self._is_executor:
            return False

        if exc_val is not None:
            self._exc_holder.append(exc_val)

        self._done_event.set()

        if self._coordinator is not None:
            self._coordinator.join()

        if self._thread_exc and exc_val is None:
            raise self._thread_exc[0]

        return False

    @property
    def did_execute(self) -> bool:
        """True if this caller is the executor (first caller through)."""
        return self._is_executor


class async_once_block:
    """
    Async context manager for coordinated once-only initialization.

    Same semantics as once_block. Uses asyncio.Event for cooperative waiting
    so callers yield to the event loop rather than blocking a thread.

    Usage::

        async with async_once_block("model_warmup") as ob:
            if ob.did_execute:
                await warmup_model()
    """

    __slots__ = (
        "_key",
        "_is_executor",
        "_run_event",
        "_done_event",
        "_exc_holder",
        "_task_exc",
        "_coordinator_task",
    )

    def __init__(self, key: Hashable) -> None:
        self._key = key
        self._is_executor = False
        self._run_event: asyncio.Event | None = None
        self._done_event: asyncio.Event | None = None
        self._exc_holder: list[BaseException] = []
        self._task_exc: list[BaseException] = []
        self._coordinator_task: asyncio.Task[None] | None = None

    async def __aenter__(self) -> async_once_block:
        state = _get_async_state(self._key)

        # Hot path: already done. No task, no suspension.
        if state.done:
            self._is_executor = False
            return self

        run_event = asyncio.Event()
        done_event = asyncio.Event()
        self._run_event = run_event
        self._done_event = done_event
        exc_holder = self._exc_holder
        task_exc = self._task_exc

        async def _run_block() -> None:
            run_event.set()
            await done_event.wait()
            if exc_holder:
                raise exc_holder[0]

        async def _coordinator() -> None:
            try:
                await state.call(_run_block, (), {})
            except BaseException as exc:
                task_exc.append(exc)

        self._coordinator_task = asyncio.ensure_future(_coordinator())

        for _ in range(3):
            if run_event.is_set() or self._coordinator_task.done():
                break
            await asyncio.sleep(0)

        if run_event.is_set():
            self._is_executor = True
        else:
            await self._coordinator_task
            if task_exc:
                raise task_exc[0]
            self._is_executor = False

        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> bool:
        if not self._is_executor:
            return False

        if exc_val is not None:
            self._exc_holder.append(exc_val)

        self._done_event.set()

        if self._coordinator_task is not None:
            await self._coordinator_task

        if self._task_exc and exc_val is None:
            raise self._task_exc[0]

        return False

    @property
    def did_execute(self) -> bool:
        return self._is_executor
