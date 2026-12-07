"""Capture a fixed-shape SGD step on the caller's CUDA stream."""
import cupy as cp

from .runtime import capturing_step


class CapturedStep:
    def __init__(self, step, x, target):
        self.inputs = cp.empty_like(x), cp.empty_like(target)
        # Graph nodes retain device addresses for autograd temporaries.
        self.pool = cp.cuda.MemoryPool()
        stream = cp.cuda.get_current_stream()
        with cp.cuda.using_allocator(self.pool.malloc):
            stream.begin_capture(cp.cuda.runtime.streamCaptureModeRelaxed)
            token = capturing_step.set(True)
            try:
                self.outputs = step(*self.inputs)
            finally:
                capturing_step.reset(token)
                self.graph = stream.end_capture()

    def __call__(self, x, target):
        cp.copyto(self.inputs[0], x)
        cp.copyto(self.inputs[1], target)
        self.graph.launch(cp.cuda.get_current_stream())
        return self.outputs
