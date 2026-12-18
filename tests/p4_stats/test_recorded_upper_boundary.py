"""The recorded t_upper keeps a threshold supported by exactly min_upper_count cases."""

import numpy as np

from p4_stats import fit_triage as ft


def test_exactly_min_count_cases_qualify():
    probs = np.array([0.9] * 10 + [0.1] * 5)
    labels = np.array([1] * 10 + [0] * 5)
    assert ft._recorded_upper(probs, labels, 0.9, 0.8, 10) == 0.9
    assert ft._recorded_upper(probs, labels, 0.9, 0.8, 11) == ft.UNATTAINABLE_UPPER


def test_precision_exactly_at_target_qualifies():
    probs = np.array([0.95] * 8 + [0.92] * 2 + [0.1])
    labels = np.array([1] * 8 + [0] * 2 + [0])
    assert ft._recorded_upper(probs, labels, 0.92, 0.8, 1) == 0.92   # 8/10 = 0.8 exactly
