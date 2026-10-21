import time
import os
import sys
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from hytorch.functions_conv import (
    conv2d_cpu_tensordot_array,
    conv2d_cpu_im2col_gemm_array,
)


def _time_ms(fn, repeats=30):
    start = time.perf_counter()
    for _ in range(repeats):
        fn()
    end = time.perf_counter()
    return (end - start) * 1000.0 / repeats


def benchmark_case(name, x, w, b, stride=1, pad=0, repeats=30):
    prev_kernel = os.environ.get("HYTORCH_CPU_GEMM_KERNEL")

    def _set_kernel(v):
        if v is None:
            if "HYTORCH_CPU_GEMM_KERNEL" in os.environ:
                del os.environ["HYTORCH_CPU_GEMM_KERNEL"]
        else:
            os.environ["HYTORCH_CPU_GEMM_KERNEL"] = v

    # Warmup
    for _ in range(5):
        _set_kernel("naive_c")
        conv2d_cpu_tensordot_array(x, w, b, stride=stride, pad=pad)
        conv2d_cpu_im2col_gemm_array(x, w, b, stride=stride, pad=pad)

    try:
        old_ms = _time_ms(
            lambda: conv2d_cpu_tensordot_array(x, w, b, stride=stride, pad=pad),
            repeats=repeats,
        )

        _set_kernel("naive_c")
        new_naive_ms = _time_ms(
            lambda: conv2d_cpu_im2col_gemm_array(x, w, b, stride=stride, pad=pad),
            repeats=repeats,
        )

        _set_kernel("4x4_c")
        new_4x4_ms = _time_ms(
            lambda: conv2d_cpu_im2col_gemm_array(x, w, b, stride=stride, pad=pad),
            repeats=repeats,
        )

        _set_kernel("blocked_packed_c")
        new_blocked_ms = _time_ms(
            lambda: conv2d_cpu_im2col_gemm_array(x, w, b, stride=stride, pad=pad),
            repeats=repeats,
        )
    finally:
        _set_kernel(prev_kernel)

    print(
        "{}: old={:.3f} ms, naive_c={:.3f} ms, c4x4={:.3f} ms, blocked_packed={:.3f} ms".format(
            name, old_ms, new_naive_ms, new_4x4_ms, new_blocked_ms
        )
    )


def _repeats_for_size(s):
    if s <= 120:
        return 10
    if s <= 240:
        return 4
    if s <= 480:
        return 2
    if s <= 720:
        return 1
    return 2


def main():
    rng = np.random.default_rng(0)
    sizes = [40, 80, 120, 240, 360, 480, 720, 1000]
    # Increase convolution GEMM-K so kernel differences are easier to observe:
    # K = IC * KH * KW = 8 * 3 * 3 = 72 (vs previous K=9).
    n = 1
    ic = 8
    oc = 16
    kh = 3
    kw = 3
    for s in sizes:
        # Square input feature map: H=W=s
        x = rng.standard_normal((n, ic, s, s), dtype=np.float32)
        w = rng.standard_normal((oc, ic, kh, kw), dtype=np.float32)
        b = rng.standard_normal((oc,), dtype=np.float32)
        benchmark_case(
            "square_{}x{}_k{}".format(s, s, ic * kh * kw),
            x,
            w,
            b,
            stride=1,
            pad=1,
            repeats=_repeats_for_size(s),
        )


if __name__ == "__main__":
    main()
