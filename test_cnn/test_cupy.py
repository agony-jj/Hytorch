import os
import cupy as cp
import sys

print(cp.cuda.runtime.getDeviceCount())  # 如果输出 1 或更多 → CUDA 已正常工作，警告可以忽略；
x = cp.arange(6).reshape(2, 3)
print(x)
y = x.sum(axis=1)
print(y)

print('CUDA_PATH=', os.environ.get('CUDA_PATH'))
print('nvcc path:', cp.cuda.get_nvcc_path())
