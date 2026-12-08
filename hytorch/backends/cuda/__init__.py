"""Optional CUDA C backend; importing this package requires neither CuPy nor CUDA."""
from .runtime import backend, current_config, dispatch_stats

__all__ = ["backend", "current_config", "dispatch_stats"]


def native_profile(strict=True):
    """Audit first-order GPU FP32 math and optionally require native coverage.

    Returns a context manager yielding (operator, backend, reason) call counters.
    In strict mode unsupported Functions, dtypes, hooks and create_graph raise.
    """
    from .full_native import profile
    return profile(strict=strict)

__all__.append("native_profile")
