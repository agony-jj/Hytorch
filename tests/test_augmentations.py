import numpy as np
from PIL import Image

import hytorch.functions as F
from hytorch.augmentations import CutMix, MixUp, one_hot
from hytorch.transforms import ColorJitter


def test_one_hot_converts_integer_labels():
    labels = np.array([2, 0, 1], dtype=np.int64)

    encoded = one_hot(labels, num_classes=3)

    assert encoded.dtype == np.float32
    np.testing.assert_array_equal(
        encoded,
        np.array(
            [
                [0.0, 0.0, 1.0],
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
            ],
            dtype=np.float32,
        ),
    )


def test_mixup_returns_mixed_batch_soft_labels_and_info():
    rng = np.random.default_rng(7)
    x = np.arange(4 * 2, dtype=np.float32).reshape(4, 2)
    t = np.array([0, 1, 2, 1], dtype=np.int64)
    augment = MixUp(alpha=0.4, num_classes=3, rng=rng)

    mixed_x, mixed_t, info = augment(x, t)

    assert mixed_x.shape == x.shape
    assert mixed_t.shape == (4, 3)
    assert 0.0 <= info["lambda"] <= 1.0
    assert info["method"] == "mixup"
    np.testing.assert_allclose(mixed_t.sum(axis=1), np.ones(4), atol=1e-6)
    assert not np.array_equal(mixed_x, x)


def test_cutmix_replaces_patch_and_adjusts_lambda_to_patch_area():
    x = np.zeros((2, 1, 4, 4), dtype=np.float32)
    x[1] = 2.0
    t = np.array([0, 1], dtype=np.int64)
    augment = CutMix(alpha=1.0, num_classes=2, rng=np.random.default_rng(3))

    mixed_x, mixed_t, info = augment(x, t)

    assert mixed_x.shape == x.shape
    assert mixed_t.shape == (2, 2)
    assert info["method"] == "cutmix"
    assert 0.0 <= info["lambda"] <= 1.0
    assert "bbox" in info
    assert np.any(mixed_x[0] == 2.0) or np.any(mixed_x[1] == 0.0)
    np.testing.assert_allclose(mixed_t.sum(axis=1), np.ones(2), atol=1e-6)


def test_soft_label_cross_entropy_matches_numpy_formula():
    logits = np.array([[2.0, 0.5, -1.0], [0.2, 1.0, 0.0]], dtype=np.float32)
    targets = np.array([[0.7, 0.3, 0.0], [0.0, 0.25, 0.75]], dtype=np.float32)

    loss = F.softmax_cross_entropy_soft_label(logits, targets)

    shifted = logits - logits.max(axis=1, keepdims=True)
    log_probs = shifted - np.log(np.exp(shifted).sum(axis=1, keepdims=True))
    expected = -np.sum(targets * log_probs) / logits.shape[0]
    np.testing.assert_allclose(loss.data, expected, rtol=1e-6, atol=1e-6)


def test_color_jitter_changes_pil_color_values_with_fixed_rng():
    img = Image.fromarray(
        np.full((4, 4, 3), [80, 120, 160], dtype=np.uint8),
        mode="RGB",
    )
    jitter = ColorJitter(brightness=(1.4, 1.4), contrast=0.0, saturation=0.0, rng=np.random.default_rng(0))

    out = jitter(img)

    assert isinstance(out, Image.Image)
    assert not np.array_equal(np.asarray(out), np.asarray(img))

