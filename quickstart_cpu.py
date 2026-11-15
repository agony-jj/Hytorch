"""Run a small real CPU forward/backward/SGD check; no external data needed."""
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[key]='8'
import numpy as np
import hytorch as hy
import hytorch.functions as F
from benchmarks.bench_cuda_training import TinyNet, initialize, parameters
from hytorch.optimizers import SGD

model=TinyNet()
initialize(model,(3,16,16),42)
opt=SGD(.001).setup(model)
rng=np.random.default_rng(42)
x=rng.uniform(-1,1,(2,3,16,16)).astype(np.float32)
t=x.mean(axis=(1,2,3)).reshape(-1,1).astype(np.float32)
for step in range(3):
    loss=F.mean_square_error(model(hy.Variable(x,requires_grad=False)),t)
    model.cleargrads();loss.backward();opt.update()
    assert np.isfinite(loss.data).all()
    for name,p in parameters(model).items():
        assert isinstance(p.data,np.ndarray) and p.data.dtype==np.float32
        assert p.grad is not None and p.grad.dtype==np.float32
        assert np.isfinite(p.data).all() and np.isfinite(p.grad.data).all()
    print(f'step={step+1} loss={float(loss.data):.9g}')
print('PASS: HyTorch CPU forward -> MSE -> backward -> SGD')
