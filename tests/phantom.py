"""Synthetic test volume: an ellipsoid split into three "subfields", with UNet-like probability maps."""
import numpy as np
from scipy.ndimage import gaussian_filter


def make_phantom(shape=(24, 32, 28), seed=0, blur=1.5, noise=2.0, n_classes=4):
    """Returns (image, prob, gt): intensities (X, Y, Z), probabilities (C, X, Y, Z) and true labels.

    The probabilities are the blurred true labels plus spatially correlated noise, passed through a softmax.
    They have soft boundaries and small wrong blobs, like the output of an imperfect network.
    """
    rng = np.random.default_rng(seed)
    x, y, z = np.meshgrid(*[np.linspace(-1, 1, s) for s in shape], indexing="ij")
    r = np.sqrt((x / 0.55) ** 2 + (y / 0.75) ** 2 + (z / 0.6) ** 2)
    gt = np.zeros(shape, dtype=np.uint8)
    gt[(r < 1) & (z >= 0)] = 1
    gt[(r < 1) & (z < 0)] = 2
    gt[r < 0.45] = 3
    image = np.array([0.2, 0.6, 0.5, 0.8])[gt] + rng.normal(0, 0.05, shape)
    logits = np.stack([6.0 * gaussian_filter((gt == k).astype(float), blur)
                       + noise * gaussian_filter(rng.normal(size=shape), 1.0) for k in range(n_classes)])
    prob = np.exp(logits - logits.max(axis=0))
    prob /= prob.sum(axis=0)
    return image.astype(np.float32), prob.astype(np.float32), gt


def random_problem(shape=(2, 2, 3), n_classes=3, seed=0, concentration=0.5):
    """Tiny random problem for exhaustive checks: (image, prob, labels)."""
    rng = np.random.default_rng(seed)
    image = rng.random(shape)
    prob = rng.dirichlet([concentration] * n_classes, size=shape)       # (X, Y, Z, C)
    prob = np.moveaxis(prob, -1, 0).astype(np.float32)
    labels = rng.integers(0, n_classes, size=shape)
    return image, prob, labels
