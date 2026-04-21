"""
once - a minimal, thread-safe run-exactly-once primitive for Python.

    @once               sync decorator
    @async_once         async decorator
    @keyed_once(key)    sync, per-key
    @async_keyed_once   async, per-key
    once_block(key)     sync context manager
    async_once_block    async context manager
    reset(fn)           reset a decorated function (for testing)

Test utilities are in once.testing::

    from once.testing import reset_once  # pytest fixture
"""

from __future__ import annotations

from typing import Any, Callable

from .core import once
from .async_core import async_once
from .keyed import keyed_once, async_keyed_once, KeyedOnce, AsyncKeyedOnce
from ._context import once_block, async_once_block


def reset(fn: Callable[..., Any]) -> None:
    """
    Reset a @once or @async_once function to its initial state.

    The next call will execute the function again. Intended for tests and
    for long-lived processes that reinitialize after a known lifecycle event.
    Not safe to call while the function is currently executing.

    Usage::

        def test_retry(reset_once):
            reset_once(init)
            init()  # executes again
    """
    state = getattr(fn, "_once_state", None)
    if state is None:
        raise TypeError(
            f"{fn!r} does not have a _once_state attribute. "
            "Only functions decorated with @once or @async_once can be reset."
        )
    state.reset()


__all__ = [
    "once",
    "async_once",
    "keyed_once",
    "async_keyed_once",
    "KeyedOnce",
    "AsyncKeyedOnce",
    "once_block",
    "async_once_block",
    "reset",
]

__version__ = "0.1.0"
