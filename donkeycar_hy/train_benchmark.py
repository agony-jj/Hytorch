"""
DonkeyCar × HyTorch — 训练 + AsyncDataLoader 性能对比
======================================================

用法
----
# 完整流程（benchmark → 自动选最优 workers → 训练）
python train_benchmark.py --data /Users/MR/Downloads/data

# 只跑 benchmark，不训练
python train_benchmark.py --data /Users/MR/Downloads/data --bench-only

# 自定义参数
python train_benchmark.py --data /Users/MR/Downloads/data \\
    --epochs 30 --batch 64 --lr 1e-3 --workers 0,2,4

输出日志
--------
logs/
├── config.json             训练超参配置
├── benchmark.csv           sync vs async 性能对比数据
├── train_YYYYMMDD_w4.csv   每 epoch 训练记录
└── donkeynet_best.npz      最优权重
"""

import argparse
import csv
import json
import os
import sys
import time
from datetime import datetime

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import numpy as np

import hytorch
import hytorch.functions  as F
import hytorch.optimizers as optim
import hytorch.cuda       as cuda
from hytorch.dataloaders  import DataLoader
from hytorch.core         import Config

from tub_dataset import DonkeyDataset
from model       import build_model


# ═══════════════════════════════════════════════════════════════
# 工具函数
# ═══════════════════════════════════════════════════════════════

def now_str():
    return datetime.now().strftime('%Y%m%d_%H%M%S')


def print_sep(char='═', width=60):
    print(char * width)


# ═══════════════════════════════════════════════════════════════
# DataLoader Benchmark
# ═══════════════════════════════════════════════════════════════

def _epoch_data_only(loader):
    """只拉数据，不做任何计算，测纯 DataLoader 吞吐。"""
    t0 = time.perf_counter()
    n  = 0
    for x, t in loader:
        n += x.shape[0]
    return time.perf_counter() - t0, n


def benchmark(dataset, batch_size: int,
              workers_list=(0, 2, 4),
              log_dir: str = 'logs') -> int:
    """
    对比 sync vs async DataLoader 吞吐量。
    返回吞吐量最高的 num_workers。
    """
    os.makedirs(log_dir, exist_ok=True)

    print_sep()
    print("  [DataLoader Benchmark]  AsyncDataLoader vs Sync")
    print_sep()
    print(f"  数据集  : {len(dataset)} 张图像  (3×66×200, float32)")
    print(f"  Batch   : {batch_size}")
    print()

    # 预热（排除冷启动 I/O）
    print("  预热（1 epoch sync）...", end='', flush=True)
    _epoch_data_only(DataLoader(dataset, batch_size, shuffle=False, num_workers=0))
    print(" 完成")
    print()

    # 表头
    print(f"  {'模式':<24} {'耗时':>8} {'吞吐量':>12} {'加速比':>8}")
    print("  " + "─" * 56)

    results   = {}
    base_time = None

    for nw in workers_list:
        loader  = DataLoader(dataset, batch_size, shuffle=True, num_workers=nw)
        elapsed, n = _epoch_data_only(loader)
        sps     = n / elapsed
        speedup = (base_time / elapsed) if base_time is not None else 1.0
        if base_time is None:
            base_time = elapsed

        tag = f"sync  (workers={nw})" if nw == 0 else f"async (workers={nw})"
        print(f"  {tag:<24} {elapsed:>6.2f} s  {sps:>8.0f} smp/s  {speedup:>6.2f}x")
        results[nw] = {'elapsed': elapsed, 'sps': sps, 'speedup': speedup}

    # 选最优
    best_nw  = min(results, key=lambda k: results[k]['elapsed'])
    best_sps = results[best_nw]['sps']
    print()
    print(f"  → 最优配置: num_workers={best_nw}  ({best_sps:.0f} smp/s)")
    print_sep()
    print()

    # 写 CSV
    bench_path = os.path.join(log_dir, 'benchmark.csv')
    with open(bench_path, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['num_workers', 'elapsed_s', 'smp_per_sec', 'speedup'])
        for nw, r in results.items():
            w.writerow([nw,
                        f"{r['elapsed']:.4f}",
                        f"{r['sps']:.1f}",
                        f"{r['speedup']:.4f}"])
    print(f"  Benchmark 结果 → {bench_path}")
    print()

    return best_nw


# ═══════════════════════════════════════════════════════════════
# 训练
# ═══════════════════════════════════════════════════════════════

def train(dataset, num_workers: int,
          batch_size: int   = 64,
          max_epoch: int    = 20,
          lr: float         = 1e-3,
          val_ratio: float  = 0.1,
          use_gpu: bool     = True,
          log_dir: str      = 'logs',
          dropout: float    = 0.1):

    # ── GPU ───────────────────────────────────────────────────
    gpu_ok = use_gpu and cuda.gpu_enable
    if use_gpu and not cuda.gpu_enable:
        print("[警告] CuPy 不可用，使用 CPU 训练。")

    print_sep()
    print("  [Training Config]")
    print(f"  GPU          : {gpu_ok}")
    print(f"  num_workers  : {num_workers}  (AsyncDataLoader)")
    print(f"  batch_size   : {batch_size}")
    print(f"  lr           : {lr}")
    print(f"  max_epoch    : {max_epoch}")
    print(f"  dropout      : {dropout}")
    print_sep()

    # ── 划分数据集 ─────────────────────────────────────────────
    train_set, val_set = dataset.split(val_ratio=val_ratio, seed=42)
    print(f"  训练集: {len(train_set)} 样本   验证集: {len(val_set)} 样本")
    print()

    # ── DataLoader ─────────────────────────────────────────────
    train_loader = DataLoader(train_set, batch_size=batch_size,
                              shuffle=True,  num_workers=num_workers)
    val_loader   = DataLoader(val_set,   batch_size=batch_size,
                              shuffle=False, num_workers=0)
    if gpu_ok:
        train_loader.to_gpu()
        val_loader.to_gpu()

    # ── 模型 & 优化器 ──────────────────────────────────────────
    model     = build_model(dropout_rate=dropout)
    optimizer = optim.AdamW(lr=lr, weight_decay=1e-4).setup(model)
    if gpu_ok:
        model.to_gpu()

    # ── 日志文件 ───────────────────────────────────────────────
    os.makedirs(log_dir, exist_ok=True)
    csv_path = os.path.join(log_dir, f'train_{now_str()}_w{num_workers}.csv')
    csv_file = open(csv_path, 'w', newline='')
    writer   = csv.writer(csv_file)
    writer.writerow(['epoch', 'train_loss', 'val_loss',
                     'epoch_time_s', 'train_smp_per_sec'])
    csv_file.flush()

    # 保存超参
    with open(os.path.join(log_dir, 'config.json'), 'w') as f:
        json.dump({
            'gpu': gpu_ok, 'num_workers': num_workers,
            'batch_size': batch_size, 'lr': lr,
            'max_epoch': max_epoch, 'dropout': dropout,
            'n_train': len(train_set), 'n_val': len(val_set),
        }, f, indent=2)

    print(f"  {'Epoch':>5}  {'train_loss':>12}  {'val_loss':>10}"
          f"  {'time':>7}  {'smp/s':>7}")
    print("  " + "─" * 52)

    best_val  = float('inf')
    best_path = os.path.join(log_dir, 'donkeynet_best.npz')

    for epoch in range(1, max_epoch + 1):
        t0 = time.perf_counter()

        # ─ 训练 ─
        Config.train = True
        sum_loss, n_train = 0.0, 0
        for x, t in train_loader:
            y    = model(x)
            loss = F.mean_square_error(y, t)
            model.cleargrads()
            loss.backward()
            optimizer.update()
            sum_loss += float(loss.data) * x.shape[0]
            n_train  += x.shape[0]
        train_loss = sum_loss / n_train

        # ─ 验证 ─
        Config.train = False
        sum_val, n_val = 0.0, 0
        with hytorch.no_grad():
            for x, t in val_loader:
                y       = model(x)
                loss    = F.mean_square_error(y, t)
                sum_val += float(loss.data) * x.shape[0]
                n_val   += x.shape[0]
        val_loss = sum_val / n_val

        elapsed = time.perf_counter() - t0
        sps     = n_train / elapsed

        # ─ 打印 ─
        best_mark = ' ◀ best' if val_loss < best_val else ''
        print(f"  {epoch:>5}  {train_loss:>12.6f}  {val_loss:>10.6f}"
              f"  {elapsed:>6.1f}s  {sps:>6.0f}{best_mark}")

        # ─ CSV ─
        writer.writerow([epoch, f'{train_loss:.6f}', f'{val_loss:.6f}',
                         f'{elapsed:.2f}', f'{sps:.1f}'])
        csv_file.flush()

        # ─ 保存最优 ─
        if val_loss < best_val:
            best_val = val_loss
            model.save_weights(best_path)

    csv_file.close()
    print()
    print_sep()
    print(f"  训练完成！best val_loss = {best_val:.6f}")
    print(f"  权重  → {best_path}")
    print(f"  日志  → {csv_path}")
    print_sep()

    return model


# ═══════════════════════════════════════════════════════════════
# 入口
# ═══════════════════════════════════════════════════════════════

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--data',       required=True,
                   help='数据目录（含 {n}_{angle}.jpg）')
    p.add_argument('--epochs',     type=int,   default=20)
    p.add_argument('--batch',      type=int,   default=64)
    p.add_argument('--lr',         type=float, default=1e-3)
    p.add_argument('--val-ratio',  type=float, default=0.1)
    p.add_argument('--dropout',    type=float, default=0.1)
    p.add_argument('--workers',    type=str,   default='0,2,4',
                   help='要测试的 num_workers，逗号分隔')
    p.add_argument('--log-dir',    default='logs')
    p.add_argument('--no-gpu',     action='store_true')
    p.add_argument('--bench-only', action='store_true',
                   help='只跑 benchmark，不训练')
    p.add_argument('--augment',    action='store_true')
    return p.parse_args()


def main():
    args         = parse_args()
    workers_list = [int(w) for w in args.workers.split(',')]

    # 加载数据集
    dataset = DonkeyDataset(args.data, augment=args.augment)

    # Benchmark
    best_nw = benchmark(dataset, args.batch,
                        workers_list=workers_list,
                        log_dir=args.log_dir)

    if args.bench_only:
        return

    # 训练
    train(dataset,
          num_workers = best_nw,
          batch_size  = args.batch,
          max_epoch   = args.epochs,
          lr          = args.lr,
          val_ratio   = args.val_ratio,
          use_gpu     = not args.no_gpu,
          log_dir     = args.log_dir,
          dropout     = args.dropout)


if __name__ == '__main__':
    main()
