"""
Keyed once registry.

Provides per-key execution guards: each unique key gets its own OnceState,
so different keys execute independently while the same key is guarded as a
singleton.

Primary use cases:
  - Per-resource initialization (one DB connection per URL)
  - Per-model lazy loading (one load per model name)
  - Per-instrument setup in quant pipelines

Lock granularity:

The registry dict is protected by a single lightweight Lock. Individual key
executions use their own Condition independently, so two different keys never
contend on the same lock. Registry access holds the global lock for
microseconds - just a hash lookup and a possible allocation.

Per-bucket locking (like ConcurrentHashMap) was considered and rejected.
Registry access is not on the hot path (it happens once per key), and the
global lock hold time is negligible.

Weak references were considered and rejected. An OnceState must live as long
as callers might want the result. There is no natural owner to hold a strong
reference, so weak refs would be collected prematurely. Explicit reset()/clear()
is the right interface.
"""

from __future__ import annotations

import threading
from functools import wraps
from typing import Any, Callable, Hashable

from .core import OnceState
from .async_core import AsyncOnceState


class KeyedOnce:
    """
    A registry of once-guards, one per key.

    Typically used as a module-level singleton::

        _loader = KeyedOnce()

        def get_model(name: str):
            return _loader.call(name, _load_model, (name,), {})
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._states: dict[Hashable, OnceState] = {}

    def _get_state(self, key: Hashable) -> OnceState:
        with self._lock:
            if key not in self._states:
                self._states[key] = OnceState()
            return self._states[key]

    def call(
        self,
        key: Hashable,
        fn: Callable[..., Any],
        args: tuple,
        kwargs: dict,
    ) -> Any:
        """Execute fn exactly once for this key."""
        return self._get_state(key).call(fn, args, kwargs)

    def done(self, key: Hashable) -> bool:
        """True if this key has completed successfully."""
        with self._lock:
            state = self._states.get(key)
            return state.done if state is not None else False

    def reset(self, key: Hashable) -> None:
        """
        Remove a key's state so the next call re-executes.

        Intended for testing and for processes that need to reinitialize after
        a known event. Not safe to call while execution is in progress for
        this key.
        """
        with self._lock:
            self._states.pop(key, None)

    def clear(self) -> None:
        """Remove all keys. Same caveats as reset()."""
        with self._lock:
            self._states.clear()


class AsyncKeyedOnce:
    """Async counterpart to KeyedOnce."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._states: dict[Hashable, AsyncOnceState] = {}

    def _get_state(self, key: Hashable) -> AsyncOnceState:
        with self._lock:
            if key not in self._states:
                self._states[key] = AsyncOnceState()
            return self._states[key]

    async def call(
        self,
        key: Hashable,
        fn: Callable[..., Any],
        args: tuple,
        kwargs: dict,
    ) -> Any:
        return await self._get_state(key).call(fn, args, kwargs)

    def done(self, key: Hashable) -> bool:
        with self._lock:
            state = self._states.get(key)
            return state.done if state is not None else False

    def reset(self, key: Hashable) -> None:
        with self._lock:
            self._states.pop(key, None)

    def clear(self) -> None:
        with self._lock:
            self._states.clear()


_default_registry = KeyedOnce()
_default_async_registry = AsyncKeyedOnce()


def keyed_once(key: Hashable) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
    """
    Decorator factory: guard a function once per key.

    Usage::

        @keyed_once("payments_db")
        def get_payments_db():
            return connect(PAYMENTS_URL)

        @keyed_once("analytics_db")
        def get_analytics_db():
            return connect(ANALYTICS_URL)
    """
    def decorator(fn: Callable[..., Any]) -> Callable[..., Any]:
        @wraps(fn)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            return _default_registry.call(key, fn, args, kwargs)
        return wrapper
    return decorator


def async_keyed_once(key: Hashable) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
    """Async counterpart to keyed_once."""
    def decorator(fn: Callable[..., Any]) -> Callable[..., Any]:
        @wraps(fn)
        async def wrapper(*args: Any, **kwargs: Any) -> Any:
            return await _default_async_registry.call(key, fn, args, kwargs)
        return wrapper
    return decorator
