import argparse
import gzip
import math
from pathlib import Path
import sys
import time

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import hytorch
import hytorch.functions as F
import hytorch.layers as L
from hytorch import DataLoader, optimizers
from hytorch.models import Model
from hytorch.recorder import MetricRecorder
from hytorch.utils import get_file


MNIST_URL = "https://ossci-datasets.s3.amazonaws.com/mnist/"
MNIST_FILES = {
    "train_images": "train-images-idx3-ubyte.gz",
    "train_labels": "train-labels-idx1-ubyte.gz",
    "test_images": "t10k-images-idx3-ubyte.gz",
    "test_labels": "t10k-labels-idx1-ubyte.gz",
}


def download_mnist_files(data_dir):
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    return {
        key: Path(get_file(MNIST_URL + filename, cache_dir=str(data_dir)))
        for key, filename in MNIST_FILES.items()
    }


def load_idx_images(path):
    with gzip.open(path, "rb") as f:
        magic, count, rows, cols = np.frombuffer(f.read(16), dtype=">u4", count=4)
        if int(magic) != 2051:
            raise ValueError(f"unexpected image IDX magic: {int(magic)}")
        data = np.frombuffer(f.read(), dtype=np.uint8)
    return data.reshape(int(count), 1, int(rows), int(cols)).astype(np.float32) / 255.0


def load_idx_labels(path):
    with gzip.open(path, "rb") as f:
        magic, count = np.frombuffer(f.read(8), dtype=">u4", count=2)
        if int(magic) != 2049:
            raise ValueError(f"unexpected label IDX magic: {int(magic)}")
        labels = np.frombuffer(f.read(), dtype=np.uint8)
    return labels[: int(count)].astype(np.int64)


class MNISTImageDataset:
    def __init__(self, images, labels, limit=None):
        if limit is not None:
            images = images[:limit]
            labels = labels[:limit]
        self.data = images
        self.label = labels

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        return self.data[index], self.label[index]


class TinyMNISTCNN(Model):
    def __init__(self):
        super().__init__()
        self.conv1 = L.Conv2d(8, kernel_size=3, stride=1, pad=1, in_channels=1)
        self.fc1 = L.Linear(32, in_size=8 * 14 * 14)
        self.fc2 = L.Linear(10, in_size=32)

    def forward(self, x):
        x = F.relu(self.conv1(x))
        x = F.pooling(x, kernel_size=2, stride=2)
        x = F.reshape(x, (x.shape[0], -1))
        x = F.relu(self.fc1(x))
        return self.fc2(x)


def load_mnist_datasets(data_dir, train_limit, test_limit):
    paths = download_mnist_files(data_dir)
    train = MNISTImageDataset(
        load_idx_images(paths["train_images"]),
        load_idx_labels(paths["train_labels"]),
        limit=train_limit,
    )
    test = MNISTImageDataset(
        load_idx_images(paths["test_images"]),
        load_idx_labels(paths["test_labels"]),
        limit=test_limit,
    )
    return train, test


def evaluate(model, loader):
    total_loss = 0.0
    total_acc = 0.0
    total = 0
    with hytorch.no_grad(), hytorch.test_mode():
        for x, t in loader:
            y = model(x)
            loss = F.softmax_cross_entropy_simple(y, t)
            acc = F.accuracy(y, t)
            n = len(t)
            total_loss += float(loss.data) * n
            total_acc += float(acc.data) * n
            total += n
    return total_loss / total, total_acc / total


def _as_numpy(value):
    return np.asarray(hytorch.cuda.as_numpy(value), dtype=np.float64)


def _histogram(values, bins=12):
    if values.size == 0:
        return {"bins": [], "counts": []}
    counts, edges = np.histogram(values, bins=bins)
    return {
        "bins": [round(float(v), 6) for v in edges.tolist()],
        "counts": [int(v) for v in counts.tolist()],
    }


def create_summary_writer(log_dir):
    if not log_dir:
        return None
    try:
        from torch.utils.tensorboard import SummaryWriter
    except ModuleNotFoundError as e:
        raise RuntimeError(
            "TensorBoard support requires the tensorboard package. "
            "Install it with: python -m pip install tensorboard"
        ) from e
    return SummaryWriter(log_dir=str(log_dir))


def write_tensorboard_epoch(
    writer,
    epoch,
    loss,
    accuracy,
    val_loss,
    val_accuracy,
    diagnostics,
    weight_values=None,
    grad_values=None,
):
    if writer is None:
        return
    writer.add_scalar("Loss/train", loss, epoch)
    writer.add_scalar("Loss/val", val_loss, epoch)
    writer.add_scalar("Accuracy/train", accuracy, epoch)
    writer.add_scalar("Accuracy/val", val_accuracy, epoch)
    writer.add_scalar("Diagnostics/global_grad_norm", diagnostics.get("global_grad_norm", 0.0), epoch)
    writer.add_scalar("Diagnostics/weight_std", diagnostics.get("weight_std", 0.0), epoch)
    writer.add_scalar("Diagnostics/grad_std", diagnostics.get("grad_std", 0.0), epoch)
    if weight_values is not None and weight_values.size:
        writer.add_histogram("Weights/all", weight_values.astype(np.float32), epoch)
    if grad_values is not None and grad_values.size:
        writer.add_histogram("Gradients/all", grad_values.astype(np.float32), epoch)
    writer.flush()


def _parameter_vectors(model):
    weights = []
    grads = []
    heatmap = []
    for param in model.params():
        if param.data is not None:
            data = _as_numpy(param.data)
            weights.append(data.reshape(-1))
            if not heatmap and data.ndim >= 2:
                matrix = data.reshape(data.shape[0], -1)[:8, :8]
                heatmap = [[round(float(v), 4) for v in row] for row in matrix]
        if param.grad is not None:
            grads.append(_as_numpy(param.grad.data).reshape(-1))
    return (
        np.concatenate(weights) if weights else np.array([], dtype=np.float64),
        np.concatenate(grads) if grads else np.array([], dtype=np.float64),
        heatmap,
    )


def _diagnostics(model):
    weight_values, grad_values, heatmap = _parameter_vectors(model)
    grad_norm = math.sqrt(float(np.sum(grad_values ** 2))) if grad_values.size else 0.0
    return {
        "global_grad_norm": round(grad_norm, 6),
        "weight_std": round(float(weight_values.std()), 6) if weight_values.size else 0.0,
        "grad_std": round(float(grad_values.std()), 6) if grad_values.size else 0.0,
        "weight_histogram": _histogram(weight_values),
        "gradient_histogram": _histogram(grad_values),
        "weight_heatmap": heatmap,
    }


def train(args):
    np.random.seed(args.seed)
    train_set, test_set = load_mnist_datasets(args.data_dir, args.train_limit, args.test_limit)
    train_loader = DataLoader(train_set, args.batch_size, shuffle=True)
    test_loader = DataLoader(test_set, args.batch_size, shuffle=False)

    model = TinyMNISTCNN()
    optimizer = optimizers.Adam(args.lr).setup(model)
    run_dir = Path(args.runs_dir) / args.run_id
    tb_log_dir = Path(args.tensorboard_logdir) / args.run_id if args.tensorboard_logdir else None
    writer = create_summary_writer(tb_log_dir)
    recorder = MetricRecorder(run_dir=run_dir, config={
        "model": "tiny_mnist_cnn",
        "dataset": "MNIST",
        "task": "handwritten digit classification",
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "train_limit": len(train_set),
        "test_limit": len(test_set),
        "optimizer": "Adam",
        "lr": args.lr,
        "tensorboard_logdir": str(tb_log_dir) if tb_log_dir else None,
    }, overwrite=True)
    try:
        recorder.log("event", event="train_begin")

        for epoch in range(1, args.epochs + 1):
            started = time.time()
            total_loss = 0.0
            total_acc = 0.0
            total = 0
            hytorch.Config.train = True
            for x, t in train_loader:
                y = model(x)
                loss = F.softmax_cross_entropy_simple(y, t)
                acc = F.accuracy(y, t)
                model.cleargrads()
                loss.backward()
                optimizer.update()

                n = len(t)
                total_loss += float(loss.data) * n
                total_acc += float(acc.data) * n
                total += n

            train_loss = total_loss / total
            train_acc = total_acc / total
            val_loss, val_acc = evaluate(model, test_loader)
            elapsed = time.time() - started
            diagnostics = _diagnostics(model)
            weight_values, grad_values, _ = _parameter_vectors(model)
            recorder.log_epoch(
                epoch,
                phase="epoch",
                loss=round(train_loss, 6),
                accuracy=round(train_acc, 6),
                val_loss=round(val_loss, 6),
                val_accuracy=round(val_acc, 6),
                epoch_time=round(elapsed, 4),
                samples_per_sec=round(total / elapsed, 2) if elapsed > 0 else 0.0,
                **diagnostics,
            )
            write_tensorboard_epoch(
                writer,
                epoch,
                train_loss,
                train_acc,
                val_loss,
                val_acc,
                diagnostics,
                weight_values=weight_values,
                grad_values=grad_values,
            )
            print(
                f"epoch={epoch} loss={train_loss:.4f} acc={train_acc:.4f} "
                f"val_loss={val_loss:.4f} val_acc={val_acc:.4f} time={elapsed:.2f}s",
                flush=True,
            )
            if args.epoch_delay > 0 and epoch < args.epochs:
                time.sleep(args.epoch_delay)

        recorder.save_summary(
            final_loss=round(train_loss, 6),
            final_accuracy=round(train_acc, 6),
            final_val_loss=round(val_loss, 6),
            final_val_accuracy=round(val_acc, 6),
            note="MNIST CNN dashboard demo run",
        )
    finally:
        if writer is not None:
            writer.close()
    print(f"run_dir={run_dir}", flush=True)
    if tb_log_dir:
        print(f"tensorboard_logdir={tb_log_dir}", flush=True)
    print("refresh Dashboard: http://127.0.0.1:8010/train", flush=True)


def main():
    parser = argparse.ArgumentParser(description="Run a lightweight MNIST CNN experiment for the training dashboard.")
    parser.add_argument("--runs-dir", default="runs/phase4_dashboard_demo")
    parser.add_argument("--run-id", default="mnist-cnn-demo")
    parser.add_argument("--data-dir", default="data/mnist")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--train-limit", type=int, default=1024)
    parser.add_argument("--test-limit", type=int, default=256)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--tensorboard-logdir", default="runs/tensorboard")
    parser.add_argument(
        "--epoch-delay",
        type=float,
        default=0.0,
        help="Sleep seconds after each epoch so Dashboard polling can show live changes.",
    )
    args = parser.parse_args()
    train(args)


if __name__ == "__main__":
    main()
