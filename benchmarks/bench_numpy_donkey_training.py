"""CPU-only DonkeyNet benchmark; production files and training math are unchanged.

The repository's CPU Conv2d defaults to a custom C GEMM. This script scopes that
existing contraction entry to NumPy matmul (including its original bias add),
so the measured workload is genuinely NumPy/BLAS rather than custom C or GPU.
"""
import os

os.environ['CUDA_VISIBLE_DEVICES'] = ''
for _name in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS',
              'BLIS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_name] = '8'

import argparse
import contextlib
import csv
import ctypes
import gc
import hashlib
import importlib.abc
import io
import json
from pathlib import Path
import platform
import resource
import statistics
import subprocess
import sys
import time


class CPUOnlyImports(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in ('cupy', 'torch'):
            raise ImportError('CPU NumPy benchmark deliberately excludes ' + fullname)


sys.meta_path.insert(0, CPUOnlyImports())
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import psutil
import hytorch as hy
import hytorch.functions as F
import hytorch.functions_conv as FC
from hytorch.optimizers import SGD
from hytorch.profiling import TrainingMonitor
from hytorch.monitor_loop import monitored_epochs
from benchmarks.bench_cuda_training import initialize, parameters, SyntheticDataset, state_hash
from donkeycar_hy.model import DonkeyNet


def numpy_gemm(a, b, bias=None, kernel=None):
    result = np.matmul(a, b)
    return result if bias is None else result + bias


@contextlib.contextmanager
def numpy_contractions():
    original = FC.cpu_gemm
    FC.cpu_gemm = numpy_gemm
    try:
        yield
    finally:
        FC.cpu_gemm = original


def write_csv(path, rows):
    with path.open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def dump(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False))


def sources():
    paths = sorted((ROOT / 'hytorch').rglob('*.py'))
    paths += [ROOT / 'donkeycar_hy/model.py', ROOT / 'benchmarks/bench_cuda_training.py', Path(__file__)]
    return {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}


def blas_info():
    rows = []
    for path in Path(np.__file__).resolve().parent.parent.glob('numpy.libs/*openblas*'):
        lib = ctypes.CDLL(str(path))
        threads = lib.scipy_openblas_get_num_threads64_
        threads.restype = ctypes.c_int
        config = lib.scipy_openblas_get_config64_
        config.restype = ctypes.c_char_p
        rows.append(dict(path=str(path), num_threads=threads(), config=config().decode()))
    assert rows and all(row['num_threads'] == 8 for row in rows), rows
    return rows


def cpu_state():
    proc = psutil.Process()
    return dict(rss_bytes=proc.memory_info().rss, process_threads=proc.num_threads(),
                process_cpu_s=sum(proc.cpu_times()[:2]),
                process_peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
                load_average=os.getloadavg(), available_memory_bytes=psutil.virtual_memory().available)


def reset(model, initial, dtype=np.float32):
    for name, param in parameters(model).items():
        param.data = initial[name].astype(dtype, copy=True)
    model.cleargrads()


def inspect_parameters(model, dtype=np.float32):
    for name, param in parameters(model).items():
        for kind, value in [('parameter', param.data), ('gradient', param.grad.data if param.grad else None)]:
            assert isinstance(value, np.ndarray), (name, kind, type(value))
            assert value.dtype == dtype, (name, kind, value.dtype)
            assert np.isfinite(value).all(), (name, kind, 'nonfinite')


def smoke(model, initial, dataset):
    reset(model, initial)
    opt = SGD(.001).setup(model)
    audit = {}
    original = hy.core.Function.__call__

    def checked(function, *args):
        result = original(function, *args)
        for value in result if isinstance(result, tuple) else (result,):
            data = value.data
            assert isinstance(data, np.ndarray) and data.dtype == np.float32
            assert np.isfinite(data).all()
            key = type(function).__name__
            audit[key] = audit.get(key, 0) + 1
        return result

    rows = []
    hy.core.Function.__call__ = checked
    start = time.perf_counter()
    try:
        for step, (x, t) in enumerate(hy.DataLoader(dataset, 4, shuffle=False)):
            prediction = model(hy.Variable(x, requires_grad=False))
            loss = F.mean_square_error(prediction, t)
            model.cleargrads()
            loss.backward()
            inspect_parameters(model)
            expected = {name: p.data - .001 * p.grad.data for name, p in parameters(model).items()}
            opt.update()
            for name, p in parameters(model).items():
                np.testing.assert_array_equal(p.data, expected[name])
            rows.append(dict(step=step, loss=float(loss.data)))
            if step == 9:
                break
    finally:
        hy.core.Function.__call__ = original
    return dict(steps=len(rows), wall_s=time.perf_counter()-start,
                note='Diagnostic: includes dtype/finiteness/SGD assertions; not a formal timing',
                function_calls=audit), rows


def gradient_gate(model, initial, dataset):
    """FP64 central differences on one high-signal coordinate per parameter tensor.

    Also compare the actual FP32 full-network gradients to FP64 autograd using
    the pre-existing training comparison tolerances (atol=2e-5, rtol=2e-4).
    """
    results = {}
    for dtype in (np.float32, np.float64):
        reset(model, initial, dtype)
        x, t = dataset.x[:4].astype(dtype), dataset.t[:4].astype(dtype)
        loss = F.mean_square_error(model(hy.Variable(x, requires_grad=False)), t)
        loss.backward()
        inspect_parameters(model, dtype)
        results[dtype] = {name: p.grad.data.copy() for name, p in parameters(model).items()}
    rows = []
    for name, p in parameters(model).items():
        g64 = results[np.float64][name]
        g32 = results[np.float32][name]
        np.testing.assert_allclose(g32, g64, atol=2e-5, rtol=2e-4)
        index = np.unravel_index(np.abs(g64).argmax(), g64.shape)
        old = p.data[index].copy()
        eps = 1e-6
        vals = []
        with hy.no_grad():
            for sign in (1, -1):
                p.data[index] = old + sign * eps
                vals.append(float(F.mean_square_error(model(x), t).data))
        p.data[index] = old
        numerical = (vals[0] - vals[1]) / (2 * eps)
        analytic = float(g64[index])
        np.testing.assert_allclose(analytic, numerical, atol=1e-8, rtol=1e-4)
        rows.append(dict(parameter=name, index=str(index), analytical_fp64=analytic,
                         finite_difference_fp64=numerical, finite_difference_abs_error=abs(analytic-numerical),
                         fp32_vs_fp64_max_abs=float(np.max(np.abs(g32-g64))), passed=True))
    reset(model, initial)
    return rows


def run(model, initial, dataset, label):
    reset(model, initial)
    opt = SGD(.001).setup(model)
    gc.collect()
    before = cpu_state()
    with TrainingMonitor(enabled=False, nvtx=False) as monitor:
        start = time.perf_counter()
        losses, epochs = monitored_epochs(
            dataset, 4, 3, monitor=monitor, transfer=lambda a: a,
            predict=lambda a: model(hy.Variable(a, requires_grad=False)),
            loss_fn=F.mean_square_error,
            backward=lambda loss: (model.cleargrads(), loss.backward()),
            update=opt.update, retain_loss=lambda loss: loss.data)
        wall = time.perf_counter() - start
    after = cpu_state()
    inspect_parameters(model)
    ls = np.array([float(x[2]) for x in losses])
    assert len(ls) == 192 and np.isfinite(ls).all()
    state = {name: p.data.copy() for name, p in parameters(model).items()}
    grads = {name: p.grad.data.copy() for name, p in parameters(model).items()}
    row = dict(run=label, steps=len(ls), samples=768, wall_s=wall,
               samples_per_s=768/wall, final_loss=float(ls[-1]),
               weight_sha256=state_hash(state), gradient_sha256=state_hash(grads),
               loss_sha256=hashlib.sha256(ls.tobytes()).hexdigest(),
               rss_before_bytes=before['rss_bytes'], rss_after_bytes=after['rss_bytes'],
               process_peak_rss_bytes=after['process_peak_rss_bytes'],
               process_cpu_s=after['process_cpu_s']-before['process_cpu_s'],
               process_threads=after['process_threads'])
    return row, ls, epochs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=False)
    frozen = sources()
    dump(out/'source_manifest_before.json', frozen)
    environment = dict(python=sys.version, numpy=np.__version__, platform=platform.platform(),
                       blas=blas_info(), environment={k:v for k,v in os.environ.items()
                       if k in ('CUDA_VISIBLE_DEVICES','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS',
                                'BLIS_NUM_THREADS','VECLIB_MAXIMUM_THREADS','NUMEXPR_NUM_THREADS')},
                       cpu_affinity=psutil.Process().cpu_affinity(), nice=psutil.Process().nice(),
                       cpu_state=cpu_state(), timestamp_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
                       git_head=json.loads((ROOT/'SOURCE_INFO.json').read_text())['git_head'],
                       lscpu=subprocess.check_output(['lscpu'],text=True))
    dump(out/'environment.json', environment)
    config_text = io.StringIO()
    with contextlib.redirect_stdout(config_text):
        np.show_config()
    (out/'numpy_config.txt').write_text(config_text.getvalue())
    rows = []
    with numpy_contractions(), hy.using_config('compact_function', True), hy.using_config('backward_schedule', 'list'):
        model = DonkeyNet(dropout_rate=0)
        initial = initialize(model, (3,66,200), 42)
        dataset = SyntheticDataset(256, (3,66,200), 42)
        dump(out/'config.json', dict(model='DonkeyNet', samples=256, batch=4, epochs=3, steps=192,
             seed=42, dtype='float32', lr=.001, dropout=0, compact_function=True,
             input_requires_grad=False, shuffle=False, num_workers=0,
             initial_weight_sha256=state_hash(initial),
             data_sha256=hashlib.sha256(dataset.x.tobytes()+dataset.t.tobytes()).hexdigest(),
             cpu_gemm='script-local NumPy matmul adapter; no production source edits',
             timing='perf_counter; full monitored_epochs with monitor disabled, includes CPU batching; excludes initialization, dataset creation, weight reset and checks'))
        status, smoke_rows = smoke(model, initial, dataset)
        dump(out/'smoke.json', status)
        write_csv(out/'smoke_losses.csv', smoke_rows)
        print('SMOKE ' + json.dumps(status), flush=True)
        checks = gradient_gate(model, initial, dataset)
        write_csv(out/'gradient_checks.csv', checks)
        print('GRADIENT_GATE passed: FP32/FP64 gradients and 16 central-difference checks', flush=True)
        reference = None
        for label in ('warmup', 'repeat_1', 'repeat_2', 'repeat_3'):
            row, ls, epochs = run(model, initial, dataset, label)
            signature = (row['weight_sha256'], row['gradient_sha256'], row['loss_sha256'])
            if reference is None:
                reference = signature
            assert signature == reference, 'identical reset runs must reproduce'
            rows.append(row)
            write_csv(out/'timings.csv', rows)
            write_csv(out/(label+'_losses.csv'), [dict(step=i,epoch=i//64+1,loss=v) for i,v in enumerate(ls)])
            write_csv(out/(label+'_epochs.csv'), epochs)
            print('RUN ' + json.dumps(row), flush=True)
    formal = rows[1:]
    mean = statistics.mean(r['wall_s'] for r in formal)
    refs = dict(B0=.740632, N1=1.317394, PyTorch_GPU=.464571)
    summary = dict(formal_runs=3, mean_wall_s=mean,
                   sample_std_wall_s=statistics.stdev(r['wall_s'] for r in formal),
                   samples_per_s=768/mean, final_loss=formal[0]['final_loss'],
                   historical_reference_s=refs,
                   cpu_to_reference_time_ratio={k:mean/v for k,v in refs.items()},
                   gpu_used=False, torch_imported='torch' in sys.modules, cupy_imported='cupy' in sys.modules,
                   blas_after=blas_info(), cpu_state_after=cpu_state(),
                   all_runs_bitwise_reproducible=True,
                   source_unchanged=(sources()==frozen))
    assert summary['source_unchanged'] and not summary['torch_imported'] and not summary['cupy_imported']
    dump(out/'summary.json', summary)
    dump(out/'source_manifest_after.json', sources())
    print('SUMMARY ' + json.dumps(summary), flush=True)


if __name__ == '__main__':
    main()
