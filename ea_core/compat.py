"""Compatibility layer: enables Numba @njit on Colab/Desktop, pure NumPy on Web (Pyodide)."""
import os

USE_JIT = os.environ.get("EA_DISABLE_JIT", "0") != "1"

try:
    from numba import njit as _numba_njit
except ImportError:
    _numba_njit = None


def jit_optional(*args, **kwargs):
    """Drop-in replacement for @njit that gracefully degrades to pure Python/NumPy when Numba is unavailable."""
    if len(args) == 1 and callable(args[0]) and not kwargs:
        fn = args[0]
        return _numba_njit(fn) if (USE_JIT and _numba_njit is not None) else fn

    def decorator(fn):
        return _numba_njit(*args, **kwargs)(fn) if (USE_JIT and _numba_njit is not None) else fn

    return decorator
