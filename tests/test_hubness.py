"""Tests for edm.metrics.hubness."""

import numpy as np
import pytest

from edm.core.knn import KNNResult, compute_knn
from edm.metrics.hubness import HubnessMetrics, _compute_nk, compute_hubness_shift


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_knn(n: int = 50, dim: int = 8, k: int = 5, seed: int = 0) -> KNNResult:
    rng = np.random.default_rng(seed)
    emb = rng.standard_normal((n, dim)).astype(np.float32)
    return compute_knn(emb, k=k)


# ---------------------------------------------------------------------------
# _compute_nk
# ---------------------------------------------------------------------------


def test_nk_length_equals_n_items() -> None:
    """N_k array has length equal to the number of items."""
    knn = _make_knn(n=30, k=3)
    nk = _compute_nk(knn)
    assert nk.shape == (30,)


def test_nk_sum_equals_n_times_k() -> None:
    """Sum of N_k counts equals n_items * k (every point is a neighbour k times)."""
    knn = _make_knn(n=30, k=5)
    nk = _compute_nk(knn)
    assert int(nk.sum()) == 30 * 5


def test_nk_all_nonnegative() -> None:
    """N_k values are non-negative integers."""
    knn = _make_knn(n=30, k=5)
    nk = _compute_nk(knn)
    assert (nk >= 0).all()


def test_nk_deterministic() -> None:
    """Same KNNResult produces identical N_k on repeated calls."""
    knn = _make_knn(n=30, k=5)
    assert np.array_equal(_compute_nk(knn), _compute_nk(knn))


# ---------------------------------------------------------------------------
# compute_hubness_shift — identical embeddings
# ---------------------------------------------------------------------------


def test_hubness_shift_identical_high_correlation() -> None:
    """Identical embedding spaces produce hubness_correlation ≈ 1.0."""
    knn = _make_knn(n=60, k=5)
    result = compute_hubness_shift(knn, knn)
    assert isinstance(result, HubnessMetrics)
    assert result.hubness_correlation == pytest.approx(1.0, abs=1e-9)


def test_hubness_shift_identical_pvalue_one() -> None:
    """Identical N_k → p-value = 0 (perfectly correlated)."""
    knn = _make_knn(n=60, k=5)
    result = compute_hubness_shift(knn, knn)
    assert result.hubness_pvalue == pytest.approx(0.0, abs=1e-6)


def test_hubness_shift_stores_k() -> None:
    """k is recorded correctly in the result."""
    knn = _make_knn(n=60, k=7)
    result = compute_hubness_shift(knn, knn)
    assert result.k == 7


def test_hubness_shift_stores_nk_arrays() -> None:
    """nk_a and nk_b arrays have correct shape."""
    knn = _make_knn(n=60, k=5)
    result = compute_hubness_shift(knn, knn)
    assert result.nk_a.shape == (60,)
    assert result.nk_b.shape == (60,)


def test_hubness_shift_skewness_stored() -> None:
    """skewness_a and skewness_b are finite floats."""
    knn = _make_knn(n=60, k=5)
    result = compute_hubness_shift(knn, knn)
    assert np.isfinite(result.skewness_a)
    assert np.isfinite(result.skewness_b)


# ---------------------------------------------------------------------------
# compute_hubness_shift — different embeddings
# ---------------------------------------------------------------------------


def test_hubness_shift_different_low_correlation() -> None:
    """Independently random embedding spaces yield low hubness correlation."""
    rng = np.random.default_rng(0)
    emb_a = rng.standard_normal((80, 8)).astype(np.float32)
    emb_b = rng.standard_normal((80, 8)).astype(np.float32)
    knn_a = compute_knn(emb_a, k=5)
    knn_b = compute_knn(emb_b, k=5)
    result = compute_hubness_shift(knn_a, knn_b)
    assert result.hubness_correlation < 0.9


# ---------------------------------------------------------------------------
# Error handling
# ---------------------------------------------------------------------------


def test_mismatched_k_raises() -> None:
    """Different k values raise ValueError."""
    knn_a = _make_knn(n=40, k=5)
    knn_b = _make_knn(n=40, k=10)
    with pytest.raises(ValueError, match="k"):
        compute_hubness_shift(knn_a, knn_b)


def test_mismatched_n_items_raises() -> None:
    """Different item counts raise ValueError."""
    knn_a = _make_knn(n=40, k=5)
    knn_b = _make_knn(n=50, k=5)
    with pytest.raises(ValueError, match="items"):
        compute_hubness_shift(knn_a, knn_b)


# ---------------------------------------------------------------------------
# Degenerate: fewer than 3 items → NaN
# ---------------------------------------------------------------------------


def test_hubness_correlation_nan_for_two_items() -> None:
    """With only 2 items (n < 3), correlation and pvalue are NaN."""
    rng = np.random.default_rng(0)
    emb = rng.standard_normal((2, 4)).astype(np.float32)
    knn_a = compute_knn(emb, k=1)
    knn_b = compute_knn(emb, k=1)
    result = compute_hubness_shift(knn_a, knn_b)
    assert result.hubness_correlation != result.hubness_correlation  # NaN check
    assert result.hubness_pvalue != result.hubness_pvalue  # NaN check


# ---------------------------------------------------------------------------
# Determinism
# ---------------------------------------------------------------------------


def test_hubness_shift_deterministic() -> None:
    """Same inputs produce identical results on repeated calls."""
    knn_a = _make_knn(n=60, k=5, seed=1)
    knn_b = _make_knn(n=60, k=5, seed=2)
    r1 = compute_hubness_shift(knn_a, knn_b)
    r2 = compute_hubness_shift(knn_a, knn_b)
    assert r1.hubness_correlation == r2.hubness_correlation
    assert r1.hubness_pvalue == r2.hubness_pvalue


# ---------------------------------------------------------------------------
# Frozen dataclass
# ---------------------------------------------------------------------------


def test_hubness_metrics_frozen() -> None:
    """HubnessMetrics is a frozen dataclass."""
    from dataclasses import FrozenInstanceError

    knn = _make_knn(n=60, k=5)
    result = compute_hubness_shift(knn, knn)
    with pytest.raises(FrozenInstanceError):
        result.hubness_correlation = 0.5  # type: ignore[misc]
