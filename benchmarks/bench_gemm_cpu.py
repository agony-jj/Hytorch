import os
import sys
import time
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from hytorch.backends.cpu.gemm import cpu_gemm, c_backend_available


def _time_ms(fn, repeats=30):
    start = time.perf_counter()
    for _ in range(repeats):
        fn()
    end = time.perf_counter()
    return (end - start) * 1000.0 / repeats


def _bench_case(name, a, b, repeats=20):
    print("== {} shape A{} B{} ==".format(name, a.shape, b.shape))

    if not c_backend_available():
        print("c kernels: unavailable\n")
        return

    # Warmup C kernels
    for _ in range(3):
        _ = cpu_gemm(a, b, kernel="naive_c")
        _ = cpu_gemm(a, b, kernel="4x4_c")
        _ = cpu_gemm(a, b, kernel="blocked_packed_c")

    naive_ms = _time_ms(lambda: cpu_gemm(a, b, kernel="naive_c"), repeats=repeats)
    base_ms = _time_ms(lambda: cpu_gemm(a, b, kernel="4x4_c"), repeats=repeats)
    blk_ms = _time_ms(lambda: cpu_gemm(a, b, kernel="blocked_packed_c"), repeats=repeats)

    print("naive_c: {:.3f} ms".format(naive_ms))
    print("4x4_c: {:.3f} ms".format(base_ms))
    print("blocked_packed_c: {:.3f} ms (vs 4x4_c {:.3f}x)".format(blk_ms, base_ms / blk_ms if blk_ms > 0 else float("inf")))
    print("")


def _repeats_for_size(s):
    if s <= 120:
        return 60
    if s <= 240:
        return 20
    if s <= 480:
        return 8
    if s <= 720:
        return 4
    return 2


def main():
    rng = np.random.default_rng(42)
    sizes = [40, 80, 120, 240, 360, 480, 720, 1000]
    for s in sizes:
        a = rng.standard_normal((s, s), dtype=np.float32)
        b = rng.standard_normal((s, s), dtype=np.float32)
        _bench_case("square_{}x{}".format(s, s), a, b, repeats=_repeats_for_size(s))


if __name__ == "__main__":
    main()
