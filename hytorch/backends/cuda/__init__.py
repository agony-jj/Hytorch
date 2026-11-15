"""Optional CUDA C backend; importing this package requires neither CuPy nor CUDA."""
from .runtime import backend, current_config, dispatch_stats

__all__ = ["backend", "current_config", "dispatch_stats"]


def native_profile(strict=True):
    """Experimental full FP32 first-order math; current mixed defaults stay intact.

    Returns a context manager yielding (operator, backend, reason) call counters.
    In strict mode unsupported Functions, dtypes, hooks and create_graph raise.
    """
    from .full_native import profile
    return profile(strict=strict)

__all__.append("native_profile")
