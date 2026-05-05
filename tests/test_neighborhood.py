"""Tests for edm.metrics.neighborhood."""

import numpy as np
import pytest

from edm.core.knn import compute_knn
from edm.metrics.neighborhood import NeighborhoodMetrics, compute_neighborhood_metrics


def _knn(arr: np.ndarray, k: int) -> object:
    return compute_knn(arr, k=k)


@pytest.fixture
def base_embeddings() -> np.ndarray:
    return np.random.default_rng(42).standard_normal((100, 16))


# ---------------------------------------------------------------------------
# Identity test
# ---------------------------------------------------------------------------


def test_identity_jaccard_one(base_embeddings: np.ndarray) -> None:
    """Identical matrices → Jaccard mean = 1.0 exactly."""
    knn = compute_knn(base_embeddings, k=10)
    m = compute_neighborhood_metrics(knn, knn)
    assert m.jaccard_mean == 1.0
    np.testing.assert_array_equal(m.jaccard_per_point, np.ones(100))


def test_identity_rank_correlation_one(base_embeddings: np.ndarray) -> None:
    """Identical matrices → rank correlation mean = 1.0 (within float tolerance)."""
    knn = compute_knn(base_embeddings, k=10)
    m = compute_neighborhood_metrics(knn, knn)
    assert abs(m.rank_correlation_mean - 1.0) < 1e-10


# ---------------------------------------------------------------------------
# Uniform scaling test
# ---------------------------------------------------------------------------


def test_uniform_scaling_jaccard_one(base_embeddings: np.ndarray) -> None:
    """Scaling all vectors by a constant preserves neighbourhood membership."""
    scaled = base_embeddings * 3.7
    knn_a = compute_knn(base_embeddings, k=10)
    knn_b = compute_knn(scaled, k=10)
    m = compute_neighborhood_metrics(knn_a, knn_b)
    assert m.jaccard_mean == 1.0


def test_uniform_scaling_rank_correlation_one(base_embeddings: np.ndarray) -> None:
    """Scaling all vectors by a constant preserves rank order of distances."""
    scaled = base_embeddings * 3.7
    knn_a = compute_knn(base_embeddings, k=10)
    knn_b = compute_knn(scaled, k=10)
    m = compute_neighborhood_metrics(knn_a, knn_b)
    assert abs(m.rank_correlation_mean - 1.0) < 1e-10


# ---------------------------------------------------------------------------
# Light perturbation
# ---------------------------------------------------------------------------


def test_light_perturbation_high_jaccard(base_embeddings: np.ndarray) -> None:
    """Small Gaussian noise → most neighbours are preserved (Jaccard > 0.7 at k=10)."""
    rng = np.random.default_rng(99)
    perturbed = base_embeddings + rng.standard_normal(base_embeddings.shape) * 0.01
    knn_a = compute_knn(base_embeddings, k=10)
    knn_b = compute_knn(perturbed, k=10)
    m = compute_neighborhood_metrics(knn_a, knn_b)
    assert m.jaccard_mean > 0.7


def test_light_perturbation_high_rank_correlation(base_embeddings: np.ndarray) -> None:
    """Small Gaussian noise → rank correlation remains high (> 0.8)."""
    rng = np.random.default_rng(99)
    perturbed = base_embeddings + rng.standard_normal(base_embeddings.shape) * 0.01
    knn_a = compute_knn(base_embeddings, k=10)
    knn_b = compute_knn(perturbed, k=10)
    m = compute_neighborhood_metrics(knn_a, knn_b)
    assert m.rank_correlation_mean > 0.8


# ---------------------------------------------------------------------------
# Permutation test (scrambled)
# ---------------------------------------------------------------------------


def test_scrambled_low_jaccard(base_embeddings: np.ndarray) -> None:
    """Row-permuted matrix → Jaccard near zero (random overlap only)."""
    perm = np.random.default_rng(7).permutation(100)
    scrambled = base_embeddings[perm]
    knn_a = compute_knn(base_embeddings, k=10)
    knn_b = compute_knn(scrambled, k=10)
    m = compute_neighborhood_metrics(knn_a, knn_b)
    # With 100 points and k=10, expected overlap ≈ 10/99 ≈ 0.10
    assert m.jaccard_mean < 0.3


# ---------------------------------------------------------------------------
# Determinism
# ---------------------------------------------------------------------------


def test_determinism(base_embeddings: np.ndarray) -> None:
    """Two calls produce bit-identical outputs."""
    rng = np.random.default_rng(0)
    b = base_embeddings + rng.standard_normal(base_embeddings.shape) * 0.1
    knn_a = compute_knn(base_embeddings, k=10)
    knn_b = compute_knn(b, k=10)
    m1 = compute_neighborhood_metrics(knn_a, knn_b)
    m2 = compute_neighborhood_metrics(knn_a, knn_b)
    assert m1.jaccard_mean == m2.jaccard_mean
    assert m1.rank_correlation_mean == m2.rank_correlation_mean
    np.testing.assert_array_equal(m1.jaccard_per_point, m2.jaccard_per_point)
    np.testing.assert_array_equal(
        m1.rank_correlation_per_point, m2.rank_correlation_per_point
    )


# ---------------------------------------------------------------------------
# Edge cases
# ---------------------------------------------------------------------------


def test_zero_variance_neighbours_nan() -> None:
    """A point whose common neighbours have identical distances gets NaN rank corr."""
    # All points identical except one — neighbours all at distance 0
    arr = np.zeros((10, 4))
    arr[0] = [1.0, 0.0, 0.0, 0.0]
    knn = compute_knn(arr, k=5)
    m = compute_neighborhood_metrics(knn, knn)
    # Points 1-9 all have zero-variance distance vectors → NaN
    assert np.isnan(m.rank_correlation_per_point[1:]).all()


def test_nanmean_excludes_nan(base_embeddings: np.ndarray) -> None:
    """rank_correlation_mean uses nanmean — NaN points are excluded, not zeroed."""
    knn = compute_knn(base_embeddings, k=10)
    m = compute_neighborhood_metrics(knn, knn)
    assert m.rank_correlation_n_defined > 0
    assert not np.isnan(m.rank_correlation_mean)


def test_k_mismatch_raises(base_embeddings: np.ndarray) -> None:
    """Mismatched k values raise ValueError."""
    knn5 = compute_knn(base_embeddings, k=5)
    knn10 = compute_knn(base_embeddings, k=10)
    with pytest.raises(ValueError, match="k mismatch"):
        compute_neighborhood_metrics(knn5, knn10)


def test_n_items_mismatch_raises() -> None:
    """Mismatched n_items raise ValueError."""
    a = np.random.default_rng(0).standard_normal((50, 8))
    b = np.random.default_rng(1).standard_normal((60, 8))
    knn_a = compute_knn(a, k=5)
    knn_b = compute_knn(b, k=5)
    with pytest.raises(ValueError, match="n_items mismatch"):
        compute_neighborhood_metrics(knn_a, knn_b)


def test_std_fields_present(base_embeddings: np.ndarray) -> None:
    """jaccard_std and rank_correlation_std are finite floats."""
    knn = compute_knn(base_embeddings, k=5)
    m = compute_neighborhood_metrics(knn, knn)
    assert isinstance(m.jaccard_std, float)
    assert isinstance(m.rank_correlation_std, float)
    assert np.isfinite(m.jaccard_std)


def test_result_is_dataclass(base_embeddings: np.ndarray) -> None:
    """Return value is a NeighborhoodMetrics dataclass."""
    knn = compute_knn(base_embeddings, k=5)
    m = compute_neighborhood_metrics(knn, knn)
    assert isinstance(m, NeighborhoodMetrics)
    assert m.k == 5
