"""Tests for edm.metrics.distance."""

import numpy as np
import pytest

from edm.core.sampling import sample_indices
from edm.metrics.distance import (
    DistanceDistributionMetrics,
    GlobalGeometryMetrics,
    _pairwise_distances,
    compute_distance_distribution_shift,
    compute_distance_metrics,
    compute_global_geometry,
)


@pytest.fixture
def base_embeddings() -> np.ndarray:
    return np.random.default_rng(42).standard_normal((100, 16))


# ---------------------------------------------------------------------------
# _pairwise_distances
# ---------------------------------------------------------------------------


def test_pairwise_distances_shape(base_embeddings: np.ndarray) -> None:
    """Output is 1D with length == n_sampled."""
    sampling = sample_indices(100, max_pairs=50)
    dists = _pairwise_distances(base_embeddings, sampling)
    assert dists.shape == (50,)


def test_pairwise_distances_non_negative(base_embeddings: np.ndarray) -> None:
    """Euclidean distances are >= 0."""
    sampling = sample_indices(100, max_pairs=200)
    dists = _pairwise_distances(base_embeddings, sampling)
    assert (dists >= 0).all()


def test_pairwise_distances_known_value() -> None:
    """Known two-point distance is computed correctly."""
    arr = np.array([[0.0, 0.0], [3.0, 4.0]])
    sampling = sample_indices(2, max_pairs=1)
    dists = _pairwise_distances(arr, sampling)
    assert abs(dists[0] - 5.0) < 1e-10


# ---------------------------------------------------------------------------
# compute_distance_distribution_shift (KS)
# ---------------------------------------------------------------------------


def test_identical_embeddings_ks_near_zero(base_embeddings: np.ndarray) -> None:
    """Identical matrices → KS statistic near zero."""
    sampling = sample_indices(100, max_pairs=500, seed=0)
    result = compute_distance_distribution_shift(base_embeddings, base_embeddings, sampling)
    assert result.ks_statistic < 1e-10


def test_identical_embeddings_ks_pvalue_one(base_embeddings: np.ndarray) -> None:
    """Identical matrices → KS p-value = 1.0."""
    sampling = sample_indices(100, max_pairs=500, seed=0)
    result = compute_distance_distribution_shift(base_embeddings, base_embeddings, sampling)
    assert abs(result.ks_pvalue - 1.0) < 1e-9


def test_ks_result_is_dataclass(base_embeddings: np.ndarray) -> None:
    """Return type is DistanceDistributionMetrics."""
    sampling = sample_indices(100, max_pairs=100, seed=0)
    result = compute_distance_distribution_shift(base_embeddings, base_embeddings, sampling)
    assert isinstance(result, DistanceDistributionMetrics)


def test_ks_statistic_range(base_embeddings: np.ndarray) -> None:
    """KS statistic is in [0, 1]."""
    rng = np.random.default_rng(7)
    b = rng.standard_normal(base_embeddings.shape)
    sampling = sample_indices(100, max_pairs=300, seed=0)
    result = compute_distance_distribution_shift(base_embeddings, b, sampling)
    assert 0.0 <= result.ks_statistic <= 1.0


def test_ks_n_pairs_matches_sampling(base_embeddings: np.ndarray) -> None:
    """n_pairs_sampled matches the sampling result."""
    sampling = sample_indices(100, max_pairs=123, seed=0)
    result = compute_distance_distribution_shift(base_embeddings, base_embeddings, sampling)
    assert result.n_pairs_sampled == sampling.n_sampled


def test_ks_was_truncated_propagated(base_embeddings: np.ndarray) -> None:
    """was_truncated from the SamplingResult is forwarded."""
    sampling_trunc = sample_indices(100, max_pairs=10, seed=0)
    result_trunc = compute_distance_distribution_shift(
        base_embeddings, base_embeddings, sampling_trunc
    )
    assert result_trunc.was_truncated is True

    n_possible = 100 * 99 // 2
    sampling_full = sample_indices(100, max_pairs=n_possible, seed=0)
    result_full = compute_distance_distribution_shift(
        base_embeddings, base_embeddings, sampling_full
    )
    assert result_full.was_truncated is False


# ---------------------------------------------------------------------------
# compute_global_geometry (Mantel)
# ---------------------------------------------------------------------------


def test_identical_embeddings_mantel_one(base_embeddings: np.ndarray) -> None:
    """Identical matrices → Mantel r = 1.0."""
    sampling = sample_indices(100, max_pairs=500, seed=0)
    result = compute_global_geometry(base_embeddings, base_embeddings, sampling)
    assert abs(result.mantel_r - 1.0) < 1e-9


def test_mantel_result_is_dataclass(base_embeddings: np.ndarray) -> None:
    """Return type is GlobalGeometryMetrics."""
    sampling = sample_indices(100, max_pairs=100, seed=0)
    result = compute_global_geometry(base_embeddings, base_embeddings, sampling)
    assert isinstance(result, GlobalGeometryMetrics)


def test_scaled_embeddings_mantel_one(base_embeddings: np.ndarray) -> None:
    """Scaling all vectors preserves rank order of distances → Mantel r = 1.0."""
    scaled = base_embeddings * 5.0
    sampling = sample_indices(100, max_pairs=500, seed=0)
    result = compute_global_geometry(base_embeddings, scaled, sampling)
    assert abs(result.mantel_r - 1.0) < 1e-9


def test_scrambled_low_mantel(base_embeddings: np.ndarray) -> None:
    """Row-permuted matrix → Mantel r near zero."""
    perm = np.random.default_rng(7).permutation(100)
    scrambled = base_embeddings[perm]
    sampling = sample_indices(100, max_pairs=1000, seed=0)
    result = compute_global_geometry(base_embeddings, scrambled, sampling)
    assert abs(result.mantel_r) < 0.3


# ---------------------------------------------------------------------------
# compute_distance_metrics (shared sampling)
# ---------------------------------------------------------------------------


def test_compute_distance_metrics_returns_both(base_embeddings: np.ndarray) -> None:
    """Returns a tuple of (DistanceDistributionMetrics, GlobalGeometryMetrics)."""
    dist, geom = compute_distance_metrics(base_embeddings, base_embeddings)
    assert isinstance(dist, DistanceDistributionMetrics)
    assert isinstance(geom, GlobalGeometryMetrics)


def test_compute_distance_metrics_same_pairs(base_embeddings: np.ndarray) -> None:
    """Both metrics use the same number of pairs."""
    dist, geom = compute_distance_metrics(base_embeddings, base_embeddings, max_pairs=42)
    assert dist.n_pairs_sampled == geom.n_pairs_sampled


def test_compute_distance_metrics_deterministic(base_embeddings: np.ndarray) -> None:
    """Two calls with same seed produce identical results."""
    d1, g1 = compute_distance_metrics(base_embeddings, base_embeddings, seed=0)
    d2, g2 = compute_distance_metrics(base_embeddings, base_embeddings, seed=0)
    assert d1.ks_statistic == d2.ks_statistic
    assert g1.mantel_r == g2.mantel_r


def test_compute_distance_metrics_identical_ks_zero(base_embeddings: np.ndarray) -> None:
    """Identical embeddings → KS near zero, Mantel near 1."""
    dist, geom = compute_distance_metrics(base_embeddings, base_embeddings)
    assert dist.ks_statistic < 1e-10
    assert abs(geom.mantel_r - 1.0) < 1e-9
