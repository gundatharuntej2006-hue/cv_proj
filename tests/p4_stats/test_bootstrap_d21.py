"""p4_stats.ci.bootstrap_ci against the D21 protocol (PCG64, TB then non-TB, non-finite policy)."""

import itertools

import numpy as np
import pytest

from p4_stats.ci import bootstrap_ci

D21_DERIVED_SEED = 380664076   # uint32_be(SHA256('D21:v1|42|p3_detector_preprocessing_v1')[0:4])


def _reference(data, stat, B, seed, y=None, confidence=0.95):
    """Straight transcription of the D21 text, written independently of the implementation."""
    rng = np.random.Generator(np.random.PCG64(seed))
    data = np.asarray(data)
    reps = []
    for _ in range(B):
        if y is None:
            idx = rng.choice(len(data), size=len(data), replace=True)
        else:
            tb = np.flatnonzero(np.asarray(y) == 1)
            non_tb = np.flatnonzero(np.asarray(y) == 0)
            idx = np.concatenate([rng.choice(tb, size=len(tb), replace=True),
                                  rng.choice(non_tb, size=len(non_tb), replace=True)])
        reps.append(stat(data[idx]))
    a = 1.0 - confidence
    return float(stat(data)), float(np.percentile(reps, 100 * a / 2)), float(np.percentile(reps, 100 * (1 - a / 2)))


def test_matches_the_d21_reference_on_seeded_random_data():
    rng = np.random.default_rng(2101)
    for _ in range(20):
        n = int(rng.integers(2, 30))
        x = rng.random(n)
        y = rng.integers(0, 2, size=n)
        seed = int(rng.integers(0, 2**32))
        assert bootstrap_ci(x, np.mean, B=200, seed=seed) == _reference(x, np.mean, 200, seed)
        assert bootstrap_ci(x, np.mean, B=200, seed=seed, stratified=True, y=y) == \
            _reference(x, np.mean, 200, seed, y=y)


def test_stratified_draws_follow_the_p3_d21_plan():
    # P3's comparison draws TB then non-TB per replicate from Generator(PCG64(derived seed)) with
    # rng.choice; with the same seed the P4 bootstrap must see the very same index multisets.
    y = np.array([0, 1, 1, 0, 0, 1, 0])
    seen = []
    bootstrap_ci(np.arange(len(y)), lambda idx: seen.append(idx.copy()) or 0.0,
                 B=50, seed=D21_DERIVED_SEED, stratified=True, y=y)
    rng = np.random.Generator(np.random.PCG64(D21_DERIVED_SEED))
    tb, non_tb = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    for idx in seen[1:]:   # seen[0] is the point estimate on the full data
        expected = np.concatenate([rng.choice(tb, size=3, replace=True), rng.choice(non_tb, size=4, replace=True)])
        assert np.array_equal(idx, expected)


def test_percentile_interval_converges_to_the_exact_bootstrap_distribution():
    # n = 4: all 4**4 equally likely resamples enumerate the exact bootstrap distribution.
    x = np.array([0.0, 1.0, 3.0, 10.0])
    exact = np.array([x[list(c)].mean() for c in itertools.product(range(4), repeat=4)])
    lo_exact, hi_exact = np.quantile(exact, [0.025, 0.975])
    _, lo, hi = bootstrap_ci(x, np.mean, B=40000, seed=7)
    assert lo == pytest.approx(lo_exact, abs=0.3)
    assert hi == pytest.approx(hi_exact, abs=0.3)


def test_non_finite_replicate_fails_the_whole_interval():
    y = np.array([1, 1, 0, 0, 0])

    def stat(idx):   # finite on the full data, NaN for any resample that drops index 0
        return 1.0 if 0 in idx else float("nan")

    with pytest.raises(ValueError, match="non-finite"):
        bootstrap_ci(np.arange(5), stat, B=200, seed=1, stratified=True, y=y)


@pytest.mark.parametrize("bad", [float("nan"), float("inf")])
def test_non_finite_point_estimate_is_refused(bad):
    with pytest.raises(ValueError, match="point estimate"):
        bootstrap_ci(np.arange(5), lambda idx: bad, B=10)


def test_stratified_refuses_missing_or_misaligned_labels():
    x = np.arange(4)
    with pytest.raises(ValueError, match="labels"):
        bootstrap_ci(x, np.mean, B=10, stratified=True)
    with pytest.raises(ValueError, match="aligned"):
        bootstrap_ci(x, np.mean, B=10, stratified=True, y=[0, 1, 1])
    with pytest.raises(ValueError, match="aligned"):
        bootstrap_ci(x, np.mean, B=10, stratified=True, y=[0, 1, 2, 1])


def test_single_class_stratified_data_still_resamples_that_class():
    x = np.array([0.1, 0.4, 0.9])
    pt, lo, hi = bootstrap_ci(x, np.mean, B=500, seed=3, stratified=True, y=[1, 1, 1])
    assert lo < pt < hi
    assert (pt, lo, hi) == _reference(x, np.mean, 500, 3, y=[1, 1, 1])


def test_derived_seed_matches_d21_and_the_p3_comparison():
    from p3_det.compare_preprocessing import ANALYSIS_ID, _derived_seed
    from p4_stats.ci import d21_derived_seed
    assert d21_derived_seed("p3_detector_preprocessing_v1") == D21_DERIVED_SEED
    assert d21_derived_seed(ANALYSIS_ID, 42) == _derived_seed(42)
    assert d21_derived_seed("p4_t12_1_internal_test_v1") != D21_DERIVED_SEED   # one seed per analysis ID
    assert 0 <= d21_derived_seed("x", 7) < 2**32
    with pytest.raises(ValueError, match="analysis_id"):
        d21_derived_seed(" ")
