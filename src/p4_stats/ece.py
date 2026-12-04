import numpy as np

from p4_stats.metrics import compute_ece as _compute_ece


def compute_ece(probs, labels, n_bins=10):
    """Compute equal-width ECE using the legacy probability-first signature."""
    probabilities = np.asarray(probs, dtype=float)
    targets = np.asarray(labels)
    if probabilities.ndim != 1 or probabilities.shape != targets.shape:
        raise ValueError("Probabilities and labels must be aligned one-dimensional arrays")
    if (
        isinstance(n_bins, (bool, np.bool_))
        or not isinstance(n_bins, (int, np.integer))
        or n_bins < 1
    ):
        raise ValueError("n_bins must be a positive integer")
    if not np.all((probabilities >= 0) & (probabilities <= 1)):
        raise ValueError("Probabilities must be finite and within [0, 1]")
    if not np.all(np.isin(targets, [0, 1])):
        raise ValueError("Labels must be binary")
    return _compute_ece(targets, probabilities, n_bins=n_bins)
