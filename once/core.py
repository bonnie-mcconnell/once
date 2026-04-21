"""
Core synchronous once primitive.

State machine:
    NOT_STARTED -> RUNNING -> DONE
                       |
                  (on failure, generation++)
                       |
                  NOT_STARTED

The generation counter is what makes failure propagation correct. Threads
waiting during an execution capture the generation before sleeping. When
they wake, a changed generation means the execution they were waiting on
failed - they raise the stored exception rather than silently retrying.
"""

from __future__ import annotations

import threading
from functools import wraps
from typing import Any, Callable, ParamSpec, TypeVar

P = ParamSpec("P")
R = TypeVar("R")

# Shared with async_core. Not part of the public API.
_NOT_STARTED = 0
_RUNNING = 1
_DONE = 2


class OnceState:
    """
    Execution state for a single once-guarded function.

    One instance lives per decorated function, created at decoration time.
    All state transitions happen inside a Condition, which provides both
    mutual exclusion and the ability to wait for state changes.

    Why Condition over Event or plain Lock:
      Event is binary; our state machine has three states plus a failure path
      that resets state. A bare Lock can protect state but cannot let threads
      sleep and wake on a notification. Condition gives us both.
    """

    __slots__ = (
        "_cond",
        "_state",
        "_result",
        "_exception",
        "_owner_id",
        "_generation",
    )

    def __init__(self) -> None:
        self._cond = threading.Condition(threading.Lock())
        self._state: int = _NOT_STARTED
        self._result: Any = None
        self._exception: BaseException | None = None
        self._owner_id: int | None = None  # thread ident of the current executor
        self._generation: int = 0          # incremented on each failure

    def call(self, fn: Callable[..., Any], args: tuple, kwargs: dict) -> Any:
        """
        Execute fn(*args, **kwargs) at most once.

        Concurrent callers block until execution completes. On success all
        callers return the same result. On failure all waiting callers receive
        the exception, state resets, and the next caller retries.
        """
        ident = threading.get_ident()

        with self._cond:
            if self._state == _DONE:
                return self._result

            # Capture generation before waiting. A changed generation on wakeup
            # means the execution we were watching failed.
            gen = self._generation

            if self._state == _RUNNING:
                if self._owner_id == ident:
                    # Re-entrant call from the executing thread. Waiting would
                    # deadlock. Return None - re-entrancy here is almost always
                    # accidental; restructure code that depends on the result.
                    return None

                # Another thread is executing. The while loop handles both
                # spurious wakeups and the case where multiple threads wake
                # simultaneously after a failure.
                while self._state == _RUNNING and self._generation == gen:
                    self._cond.wait()

                if self._generation != gen:
                    # The run we were waiting on failed. Propagate the exception
                    # so callers observe the failure rather than silently retrying.
                    raise self._exception  # type: ignore[misc]

                if self._state == _DONE:
                    return self._result

                # State was reset by a failure. Fall through to claim execution.

            self._state = _RUNNING
            self._owner_id = ident

        # Execute outside the lock for two reasons:
        #   1. Holding the lock during execution blocks all callers for the
        #      full duration of fn, not just during coordination.
        #   2. If fn calls another @once function we would deadlock.
        try:
            result = fn(*args, **kwargs)
        except BaseException as exc:
            with self._cond:
                self._exception = exc
                self._generation += 1  # signals waiting threads that we failed
                self._state = _NOT_STARTED
                self._owner_id = None
                self._cond.notify_all()
            raise

        with self._cond:
            self._result = result
            self._state = _DONE
            self._owner_id = None
            self._cond.notify_all()

        return result

    def reset(self) -> None:
        """
        Reset to NOT_STARTED, allowing the next call to re-execute.

        Intended for testing and for long-lived processes that reinitialize
        after a known lifecycle event. Not safe to call while execution is
        in progress.

        Generation is preserved (not reset to zero). This keeps the counter
        monotonically increasing so any threads that outlive a reset still
        see a generation mismatch and behave safely.
        """
        with self._cond:
            self._state = _NOT_STARTED
            self._result = None
            self._exception = None
            self._owner_id = None

    @property
    def done(self) -> bool:
        """True if the guarded function has completed successfully."""
        with self._cond:
            return self._state == _DONE

    @property
    def result(self) -> Any:
        """The cached result, or None if not yet complete. Non-blocking."""
        with self._cond:
            return self._result if self._state == _DONE else None


def once(fn: Callable[P, R]) -> Callable[P, R]:
    """
    Guarantee that fn executes at most once, across any number of threads.

    All callers share the same result after the first successful execution.
    Concurrent callers block until execution completes. Failures reset state
    so the next caller retries - useful for transient errors.

    Usage::

        @once
        def init_db():
            return create_engine(DATABASE_URL)

        engine = init_db()  # safe from any thread, any number of times

    Re-entrant calls (fn triggering itself) return None without deadlocking.
    This is a safety valve, not a designed feature.
    """
    state = OnceState()

    @wraps(fn)
    def wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
        return state.call(fn, args, kwargs)  # type: ignore[return-value]

    wrapper._once_state = state  # type: ignore[attr-defined]

    return wrapper  # type: ignore[return-value]
