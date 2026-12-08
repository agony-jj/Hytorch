# Native FP32 dispatch and auditing

Supported FP32 GPU operators use handwritten kernels by default. The profile records
which built-in Functions and SGD operations execute and can require native coverage.
CuPy owns arrays, allocations, views and streams.

```python
from hytorch.backends.cuda import native_profile
from hytorch import using_config

# Initialize/load model weights and transfer them to the device first.
with using_config("compact_function", True), native_profile(strict=True) as calls:
    prediction = model(x)
    loss = mean_square_error(prediction, target)
    model.cleargrads()
    loss.backward()
    optimizer.update()  # SGD, including backend="legacy", follows this profile.
print(calls)  # (operator, backend, fallback_reason) -> calls
```

Verified configurations include DonkeyNet and ResNet-50 steering regression and
MLP classification on one GPU with first-order backward, zero dropout and SGD. Shared/register GEMM and
the 128-output-CTA dispatch are unchanged. Transposed/noncontiguous operands are
packed by Native CUDA before the existing contiguous GEMM. Shapes/strides use
signed 64-bit metadata; the generic primitive rank limit is 8. Existing GEMM and
convolution INT_MAX/grid limits remain in force.

The profile supports broadcast arithmetic on FP32 arrays, native reductions,
MSE normalized by the first axis, native convolution gradients, pooling gather
backward, activation derivatives and sequential per-tensor SGD. MSE broadcasting
gradients are reduced to each input shape. Scalar MSE preserves the legacy `len`
TypeError; empty MSE forward is NaN. Empty sums/GEMMs produce zero appropriately.

`strict=False` records fallback reasons and retains CPU/FP64/higher-order paths.
`create_graph=True` uses the existing differentiable backend for the whole backward;
strict mode rejects it. Python scalar expressions that create non-FP32 tensor
operands keep their dtype. Batched GEMM, NC/NCHW BatchNorm, average pooling and
integer-label softmax cross entropy have native implementations. Indexing/scatter gradients,
nonzero dropout, other optimizers and custom Functions/hooks are not declared
Native. FreezeParam is supported; other SGD hooks/subclasses retain their original
behavior in nonstrict mode and are rejected in strict mode.

The strict guard covers HyTorch's audited Function dispatch and optimizer entry
points. It is not a global CUDA interceptor: arbitrary user-written CuPy operations,
custom Layer code or data initialization outside these entry points remain the
caller's responsibility. Nsight launch-correlation checks verify the complete
DonkeyNet/TinyNet training kernels independently of the Python counters.

SGD snapshots aliased gradient buffers before each sequential parameter update.
It uses separate PTX `mul.rn.ftz.f32` and `sub.rn.ftz.f32`, matching CuPy's two
roundings and subnormal behavior in the measured cases. It does not enable global
fast-math or change GEMM arithmetic. Parameter buffers must have nonoverlapping
writable elements. Explicit FP64 learning rates and unsupported metadata fall back
or raise rather than silently change precision.

This is an educational/auditable experimental backend, not the recommended speed
configuration. The A100 report records slower full training and unresolved historic
long-K GEMM strict-tolerance failures. See
`runs/a100_20261108/full_native_cuda_backend/REPORT.md` for measured limits.
