from typing import Tuple

import numpy as np

from p4_stats.ci import bootstrap_ci


def compute_bootstrap_ci(metric_func, y_true, y_pred, n_bootstraps: int = 1000) -> Tuple[float, float]:
    """Return a 95% percentile interval by resampling aligned observation pairs."""
    labels = np.asarray(y_true)
    predictions = np.asarray(y_pred)
    if (
        labels.ndim == 0
        or predictions.ndim == 0
        or len(labels) == 0
        or len(labels) != len(predictions)
    ):
        raise ValueError("Labels and predictions must have the same nonzero number of rows")
    if (
        isinstance(n_bootstraps, (bool, np.bool_))
        or not isinstance(n_bootstraps, (int, np.integer))
        or n_bootstraps < 1
    ):
        raise ValueError("n_bootstraps must be a positive integer")

    def paired_metric(indices: np.ndarray) -> float:
        value = float(metric_func(labels[indices], predictions[indices]))
        if not np.isfinite(value):
            raise ValueError("Bootstrap metric returned a non-finite value")
        return value

    _, lower, upper = bootstrap_ci(
        np.arange(len(labels)), paired_metric, B=n_bootstraps
    )
    return lower, upper
