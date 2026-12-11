"""Operating-point and t_upper searches checked against an exhaustive reference on small data."""

import numpy as np
import pytest

from p4_stats.metrics import compute_sensitivity_at_specificity, compute_specificity_at_sensitivity
from p4_stats.thresholds import compute_precision_upper_threshold


def _thresholds(scores):
    return list(np.unique(scores)) + [np.inf]


def _ref_sens_at_spec(y, s, target):
    """Best sensitivity over every threshold whose specificity meets the target."""
    neg, pos = s[y == 0], s[y == 1]
    best = None
    for t in _thresholds(s):
        if np.sum(neg < t) >= target * len(neg) - 1e-9:
            sens = np.sum(pos >= t) / len(pos)
            if best is None or sens > best[0]:
                best = (sens, t)
    return best


def _ref_spec_at_sens(y, s, target):
    neg, pos = s[y == 0], s[y == 1]
    best = None
    for t in _thresholds(s):
        if np.sum(pos >= t) >= target * len(pos) - 1e-9:
            spec = np.sum(neg < t) / len(neg)
            if best is None or spec > best[0]:
                best = (spec, t)
    return best


def _random_case(rng):
    n = int(rng.integers(2, 25))
    y = rng.integers(0, 2, size=n)
    y[0], y[1] = 0, 1
    # Few distinct values so ties are common.
    s = rng.integers(0, 6, size=n) / 5.0 if rng.random() < 0.5 else rng.random(n)
    return y, s


@pytest.mark.parametrize("target", [0.0, 0.3, 0.7, 0.9, 1.0])
def test_sensitivity_at_specificity_matches_exhaustive_search(target):
    rng = np.random.default_rng(1101)
    for _ in range(300):
        y, s = _random_case(rng)
        sens, thr = compute_sensitivity_at_specificity(y, s, target_spec=target)
        ref = _ref_sens_at_spec(y, s, target)
        assert sens == pytest.approx(ref[0])
        neg = s[y == 0]
        assert np.sum(neg < thr) >= target * len(neg) - 1e-9   # the target is really met


@pytest.mark.parametrize("target", [0.1, 0.5, 0.9, 1.0])
def test_specificity_at_sensitivity_matches_exhaustive_search(target):
    rng = np.random.default_rng(1102)
    for _ in range(300):
        y, s = _random_case(rng)
        spec, thr = compute_specificity_at_sensitivity(y, s, target_sens=target)
        ref = _ref_spec_at_sens(y, s, target)
        assert spec == pytest.approx(ref[0])
        pos = s[y == 1]
        assert np.sum(pos >= thr) >= target * len(pos) - 1e-9


def test_specificity_target_is_met_when_the_index_product_is_not_an_integer():
    # 0.7 * 5 = 3.5: the old floor index gave thr = third-lowest negative, specificity 0.4.
    y = np.array([0, 0, 0, 0, 0, 1, 1])
    s = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.45, 0.9])
    sens, thr = compute_sensitivity_at_specificity(y, s, target_spec=0.70)
    assert np.mean(s[y == 0] < thr) >= 0.7
    assert (sens, thr) == (1.0, 0.45)


def test_sensitivity_target_is_met_despite_float_rounding_and_ties():
    # (1 - 0.9) * 10 is 0.999..., so the old floor index took the lowest positive (0.1) and called
    # the 0.15 negative positive; 9 of 10 positives are still caught at 0.2.
    y = np.array([1] * 10 + [0])
    s = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 0.15])
    spec, thr = compute_specificity_at_sensitivity(y, s, target_sens=0.90)
    assert np.mean(s[y == 1] >= thr) >= 0.9
    assert (spec, thr) == (1.0, 0.2)


def test_specificity_at_sensitivity_counts_ties_at_the_cut():
    y = np.array([1, 1, 1, 1, 0])
    s = np.array([0.3, 0.3, 0.3, 0.9, 0.3])
    spec, thr = compute_specificity_at_sensitivity(y, s, target_sens=0.5)
    assert (spec, thr) == (0.0, 0.3)   # 0.9 alone catches 1 of 4; the tie at 0.3 must be taken


def test_all_negative_or_all_positive_inputs():
    assert compute_sensitivity_at_specificity([0, 0, 0], [0.1, 0.2, 0.3]) == (0.0, np.inf)
    assert compute_sensitivity_at_specificity([1, 1], [0.1, 0.2]) == (0.0, 0.5)
    assert compute_specificity_at_sensitivity([1, 1, 1], [0.1, 0.2, 0.3], 0.9) == (0.0, 0.1)
    assert compute_specificity_at_sensitivity([0, 0], [0.1, 0.2]) == (0.0, 0.5)


def _ref_upper(p, y, t_lower, target, min_count):
    for t in sorted(set([t_lower] + [v for v in p if v >= t_lower])):
        m = p >= t
        if m.sum() >= min_count and y[m].sum() / m.sum() >= target:
            return float(t), float(y[m].sum() / m.sum())
    return 1.01, 0.0


def test_precision_upper_threshold_matches_exhaustive_search():
    rng = np.random.default_rng(1103)
    for _ in range(400):
        n = int(rng.integers(1, 30))
        p = rng.integers(0, 21, size=n) / 20.0 if rng.random() < 0.5 else rng.random(n)
        y = rng.integers(0, 2, size=n)
        t_lower = float(rng.random())
        target = float(rng.choice([0.5, 0.8, 1.0]))
        k = int(rng.integers(1, 5))
        got = compute_precision_upper_threshold(p, y, t_lower, target_precision=target, min_count=k)
        assert got == pytest.approx(_ref_upper(p, y, t_lower, target, k))
        assert got[0] == 1.01 or got[0] >= t_lower


def test_precision_upper_threshold_finds_a_score_between_grid_points():
    # Only p >= 0.9999 is pure, and 0.9999 sits between the 1000-step grid points 0.998999 and 1.0,
    # so a grid search reports unattainable.
    p = np.array([0.5] * 10 + [0.9999] * 10)
    y = np.array([0] * 10 + [1] * 10)
    assert compute_precision_upper_threshold(p, y, 0.0, target_precision=1.0) == (0.9999, 1.0)


def test_precision_upper_threshold_refuses_misaligned_labels():
    with pytest.raises(ValueError, match="aligned"):
        compute_precision_upper_threshold([0.9, 0.8], [1], 0.1)
