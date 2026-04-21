"""
Pytest configuration for once.

Provides the reset_once fixture for resetting @once-decorated functions
between tests. Import it from once.testing in your own conftest.py::

    from once.testing import reset_once
"""

from once.testing import reset_once  # noqa: F401 - re-exported as a fixture
