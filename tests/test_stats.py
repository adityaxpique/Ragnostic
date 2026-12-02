import numpy as np
import pytest

from ragnostic.stats.bootstrap import bootstrap_ci, paired_bootstrap_ci, paired_permutation_test
from ragnostic.stats.multiple import holm
from ragnostic.stats.power import mde, mde_from_baseline

A = np.random.default_rng(1).integers(0, 2, 60).astype(float)


def test_bootstrap_deterministic_with_seed() -> None:
    assert bootstrap_ci(A, seed=3) == bootstrap_ci(A, seed=3)
    ci = bootstrap_ci(A, seed=3)
    assert ci.low <= ci.mean <= ci.high and ci.n == 60


def test_bootstrap_ci_close_to_normal_theory() -> None:
    x = np.random.default_rng(2).normal(0, 1, 400)
    ci = bootstrap_ci(x, n_resamples=4000, seed=0)
    se = x.std(ddof=1) / np.sqrt(len(x))
    assert ci.high - ci.low == pytest.approx(2 * 1.96 * se, rel=0.1)


def test_identical_runs() -> None:
    ci = paired_bootstrap_ci(A, A)
    assert ci.mean == 0 and ci.low <= 0 <= ci.high
    assert paired_permutation_test(A, A) == pytest.approx(1.0)


def test_big_constant_shift_is_significant() -> None:
    b = A + 0.5
    assert paired_permutation_test(A, b, 2000) < 0.001
    ci = paired_bootstrap_ci(A, b)
    assert ci.low == pytest.approx(0.5) and ci.high == pytest.approx(0.5)


def test_noise_is_not_significant() -> None:
    b = A.copy()
    b[:2] = 1 - b[:2]  # flip two questions
    assert paired_permutation_test(A, b) > 0.2


def test_permutation_deterministic() -> None:
    b = A.copy()
    b[:8] = 1
    assert paired_permutation_test(A, b, seed=5) == paired_permutation_test(A, b, seed=5)


def test_holm_known_vector() -> None:
    # sorted p: 0.01*4=0.04, 0.02*3=0.06, 0.03*2=0.06, 0.04*1 -> running max 0.06
    assert holm([0.01, 0.04, 0.03, 0.02]) == pytest.approx([0.04, 0.06, 0.06, 0.06])
    assert holm([0.5, 0.9]) == pytest.approx([1.0, 1.0])  # monotone step-down
    assert holm([]) == []


def test_mde_shrinks_with_n() -> None:
    assert mde(0.5, 400) < mde(0.5, 100) < mde(0.5, 25)
    assert mde(0.5, 100) == pytest.approx((1.959964 + 0.841621) * 0.05, rel=1e-4)
    assert mde_from_baseline(A) > 0
