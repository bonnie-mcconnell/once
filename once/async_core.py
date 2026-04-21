"""
Async once primitive.

Mirrors core.py but operates on asyncio primitives. Two differences from
the sync version:

1. Re-entrancy detection uses asyncio.current_task() rather than
   threading.get_ident(). Coroutines on the same event loop share a thread,
   so thread identity cannot distinguish "this coroutine calling itself" from
   "a different coroutine waiting."

2. asyncio.Condition must be acquired with `async with` and .wait() must be
   awaited. Mixing sync and async locking here would be incorrect.

Semantics are identical to the sync version:
  - At most one execution
  - All awaiters receive the same result or exception
  - Failures reset state; next caller retries
  - Re-entrant calls return None
"""

from __future__ import annotations

import asyncio
from functools import wraps
from typing import Any, Callable, Coroutine, ParamSpec, TypeVar

from .core import _NOT_STARTED, _RUNNING, _DONE

P = ParamSpec("P")
R = TypeVar("R")


class AsyncOnceState:
    """
    Async counterpart to OnceState.

    Uses asyncio.Condition so awaiters yield to the event loop while waiting,
    never blocking a thread.

    The Condition is created lazily because asyncio.Condition() must be called
    inside a running event loop. Decorating at module import time (before any
    loop exists) would otherwise raise.
    """

    __slots__ = (
        "_cond",
        "_state",
        "_result",
        "_exception",
        "_owner_task",
        "_generation",
    )

    def __init__(self) -> None:
        self._cond: asyncio.Condition | None = None
        self._state: int = _NOT_STARTED
        self._result: Any = None
        self._exception: BaseException | None = None
        self._owner_task: asyncio.Task | None = None  # type: ignore[type-arg]
        self._generation: int = 0

    def _get_cond(self) -> asyncio.Condition:
        # GIL makes this creation safe - asyncio is single-threaded by default
        # so two coroutines cannot race here.
        if self._cond is None:
            self._cond = asyncio.Condition()
        return self._cond

    async def call(
        self,
        fn: Callable[..., Coroutine[Any, Any, Any]],
        args: tuple,
        kwargs: dict,
    ) -> Any:
        cond = self._get_cond()
        task = asyncio.current_task()

        async with cond:
            if self._state == _DONE:
                return self._result

            gen = self._generation

            if self._state == _RUNNING:
                if self._owner_task is task:
                    # Re-entrant: same task is already executing. A task
                    # awaiting itself would suspend indefinitely since nothing
                    # else can complete it.
                    return None

                while self._state == _RUNNING and self._generation == gen:
                    await cond.wait()

                if self._generation != gen:
                    raise self._exception  # type: ignore[misc]

                if self._state == _DONE:
                    return self._result

            self._state = _RUNNING
            self._owner_task = task

        # Execute outside the lock. Holding an asyncio.Condition during a
        # long await would block every other coroutine from acquiring it.
        try:
            result = await fn(*args, **kwargs)
        except BaseException as exc:
            async with cond:
                self._exception = exc
                self._generation += 1
                self._state = _NOT_STARTED
                self._owner_task = None
                cond.notify_all()
            raise

        async with cond:
            self._result = result
            self._state = _DONE
            self._owner_task = None
            cond.notify_all()

        return result

    def reset(self) -> None:
        """
        Reset to NOT_STARTED. Safe to call from sync code.

        Same semantics and caveats as OnceState.reset(). Generation is
        preserved for the same reason.
        """
        self._state = _NOT_STARTED
        self._result = None
        self._exception = None
        self._owner_task = None

    @property
    def done(self) -> bool:
        return self._state == _DONE

    @property
    def result(self) -> Any:
        return self._result if self._state == _DONE else None


def async_once(fn: Callable[P, Coroutine[Any, Any, R]]) -> Callable[P, Coroutine[Any, Any, R]]:
    """
    Guarantee that a coroutine executes at most once across all awaiters.

    Designed for expensive async initialization: loading ML models, opening
    database connections, fetching remote config. Safe under asyncio.gather().

    Usage::

        @async_once
        async def load_model():
            return await asyncio.to_thread(torch.load, "model.pt")

        # 50 concurrent requests - model loads exactly once
        results = await asyncio.gather(*[load_model() for _ in range(50)])

    Re-entrant calls return None. Failures reset state; next awaiter retries.
    """
    state = AsyncOnceState()

    @wraps(fn)
    async def wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
        return await state.call(fn, args, kwargs)  # type: ignore[return-value]

    wrapper._once_state = state  # type: ignore[attr-defined]

    return wrapper  # type: ignore[return-value]
