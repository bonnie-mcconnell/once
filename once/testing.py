"""
Test utilities for code that uses once.

Import the fixture in your conftest.py::

    from once.testing import reset_once

That makes it available to every test in the suite. To reset a specific
function after every test::

    @pytest.fixture(autouse=True)
    def _reset_init(reset_once):
        reset_once(init)

For one-off resets within a test, use reset() directly::

    from once import reset

    def test_retry():
        with pytest.raises(ConnectionError):
            connect()
        reset(connect)
        assert connect() is not None
"""

from __future__ import annotations

from typing import Any, Callable

from . import reset as _reset


try:
    import pytest as _pytest

    @_pytest.fixture
    def reset_once():
        """
        Pytest fixture that resets @once-decorated functions after each test.

        Register functions for cleanup by calling the fixture with the function.
        Cleanup runs after the test completes, even on failure, so tests stay
        independent of each other regardless of execution order.

        Usage::

            @once
            def init():
                return connect()

            def test_something(reset_once):
                reset_once(init)   # will be reset after this test
                result = init()
                assert result is not None

            def test_mid_test_reset(reset_once):
                reset_once(init)
                init()
                reset(init)        # manual mid-test reset
                init()             # executes again
        """
        registered: list[Callable[..., Any]] = []

        def _register(fn: Callable[..., Any]) -> Callable[..., Any]:
            registered.append(fn)
            return fn

        yield _register

        for fn in reversed(registered):
            try:
                _reset(fn)
            except Exception:
                pass  # never mask a test failure with cleanup noise

except ImportError:
    # pytest not installed. The stub raises clearly if someone calls it outside
    # a test session, rather than failing mysteriously at fixture resolution.
    def reset_once(*args: Any, **kwargs: Any) -> Any:  # type: ignore[misc]
        raise ImportError(
            "pytest is required to use the reset_once fixture. "
            "Install it with: pip install pytest"
        )


__all__ = ["reset_once"]
