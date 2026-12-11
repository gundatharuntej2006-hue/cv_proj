"""Precision-constrained upper threshold calculation with clinical bounds and clamps (Section 9.2)."""

from typing import Tuple
import numpy as np


def compute_precision_upper_threshold(
    tb_probs_calibration: np.ndarray | list,
    labels_calibration: np.ndarray | list,
    t_lower: float,
    target_precision: float = 0.80,
    grid_steps: int = 1000,
    min_count: int = 10,
) -> Tuple[float, float]:
    """
    Finds the lowest qualifying upper threshold t_upper >= t_lower achieving
    PPV / Precision >= target_precision on the calibration split.
    
    Clamps & Edge Cases:
        - If computed upper < lower, it is clamped to t_lower.
        - If target_precision is unattainable by any candidate threshold,
          t_upper is set to 1.01, leaving the TB category empty and routing
          all screen-positive cases to REFER.
          
    Args:
        tb_probs_calibration: calibrated probabilities for all calibration cases
        labels_calibration: binary ground truth labels (1 = TB, 0 = Not TB)
        t_lower: conformal lower threshold
        target_precision: desired precision for the 'TB' triage category (default 0.80)
        grid_steps: search grid granularity
        min_count: minimum number of calibration predictions supporting a TB threshold
        
    Returns:
        (t_upper, achieved_precision)
    """
    probs = np.asarray(tb_probs_calibration, dtype=float)
    y = np.asarray(labels_calibration, dtype=int)
    if min_count < 1:
        raise ValueError("min_count must be at least 1")
    if probs.shape != y.shape:
        raise ValueError("probabilities and labels must be aligned")

    # The set {p >= t} changes only at the calibration scores, so the exact candidates are
    # t_lower itself and every score above it. (A fixed grid can step over a qualifying score
    # and report a higher threshold, or none, when a lower one qualifies.) grid_steps is kept
    # for call compatibility and no longer used.
    candidates = np.unique(np.concatenate([[float(t_lower)], probs[probs >= t_lower]]))
    for t in candidates:
        mask = probs >= t
        n_pred = int(np.sum(mask))
        if n_pred >= min_count:
            prec = float(np.sum(y[mask]) / n_pred)
            if prec >= target_precision:
                # The lowest qualifying threshold maximises TB triage yield; t >= t_lower.
                return float(t), prec

    # Unattainable: TB category left empty, all screen-positive cases routed to REFER
    return 1.01, 0.0
