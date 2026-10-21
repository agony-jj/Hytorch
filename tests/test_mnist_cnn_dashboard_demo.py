import gzip
import subprocess
import struct
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]

from examples.mnist_cnn_dashboard_demo import (
    MNISTImageDataset,
    load_idx_images,
    load_idx_labels,
    write_tensorboard_epoch,
)


class FakeSummaryWriter:
    def __init__(self):
        self.scalars = []
        self.flushed = False

    def add_scalar(self, tag, value, step):
        self.scalars.append((tag, value, step))

    def flush(self):
        self.flushed = True


class MNISTCNNDashboardDemoTest(unittest.TestCase):
    def test_load_idx_images_and_labels_for_cnn_shape(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            image_path = root / "train-images-idx3-ubyte.gz"
            label_path = root / "train-labels-idx1-ubyte.gz"

            image_bytes = np.arange(2 * 28 * 28, dtype=np.uint8).tobytes()
            with gzip.open(image_path, "wb") as f:
                f.write(struct.pack(">IIII", 2051, 2, 28, 28))
                f.write(image_bytes)

            with gzip.open(label_path, "wb") as f:
                f.write(struct.pack(">II", 2049, 2))
                f.write(bytes([3, 8]))

            images = load_idx_images(image_path)
            labels = load_idx_labels(label_path)
            dataset = MNISTImageDataset(images, labels, limit=1)

            self.assertEqual(images.shape, (2, 1, 28, 28))
            self.assertEqual(images.dtype, np.float32)
            self.assertAlmostEqual(float(images[0, 0, 0, 1]), 1 / 255.0)
            self.assertEqual(labels.tolist(), [3, 8])
            x, t = dataset[0]
            self.assertEqual(x.shape, (1, 28, 28))
            self.assertEqual(int(t), 3)
            self.assertEqual(len(dataset), 1)

    def test_help_exposes_epoch_delay_for_live_dashboard_demo(self):
        result = subprocess.run(
            [sys.executable, "examples/mnist_cnn_dashboard_demo.py", "--help"],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            check=False,
        )

        self.assertEqual(result.returncode, 0)
        self.assertIn("--epoch-delay", result.stdout)

    def test_write_tensorboard_epoch_logs_standard_training_scalars(self):
        writer = FakeSummaryWriter()

        write_tensorboard_epoch(
            writer,
            epoch=3,
            loss=1.2,
            accuracy=0.7,
            val_loss=1.1,
            val_accuracy=0.72,
            diagnostics={"global_grad_norm": 0.5, "weight_std": 0.2, "grad_std": 0.03},
        )

        self.assertIn(("Loss/train", 1.2, 3), writer.scalars)
        self.assertIn(("Loss/val", 1.1, 3), writer.scalars)
        self.assertIn(("Accuracy/train", 0.7, 3), writer.scalars)
        self.assertIn(("Accuracy/val", 0.72, 3), writer.scalars)
        self.assertIn(("Diagnostics/global_grad_norm", 0.5, 3), writer.scalars)
        self.assertTrue(writer.flushed)


if __name__ == "__main__":
    unittest.main()
