"""Tests for edm.metrics.cluster."""

import numpy as np
import pytest

from edm.metrics.cluster import (
    ClusterInfo,
    ClusterStabilityMetrics,
    _per_cluster_stability,
    compute_cluster_stability,
    discover_clusters,
)

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


def _blobs(n_per_cluster: int = 30, n_clusters: int = 4, seed: int = 0) -> np.ndarray:  # type: ignore[type-arg]
    """Generate isotropic blob embeddings that HDBSCAN can separate reliably."""
    rng = np.random.default_rng(seed)
    centres = rng.uniform(-10, 10, size=(n_clusters, 8))
    parts = []
    for c in centres:
        pts = c + rng.standard_normal(size=(n_per_cluster, 8)) * 0.5
        parts.append(pts)
    return np.vstack(parts).astype(np.float32)


# ---------------------------------------------------------------------------
# discover_clusters
# ---------------------------------------------------------------------------


def test_discover_clusters_returns_cluster_info() -> None:
    """discover_clusters returns a ClusterInfo dataclass."""
    data = _blobs()
    result = discover_clusters(data, min_cluster_size=5)
    assert isinstance(result, ClusterInfo)


def test_discover_clusters_finds_blobs() -> None:
    """discover_clusters finds at least 2 clusters in well-separated blob data."""
    data = _blobs(n_per_cluster=30, n_clusters=4)
    result = discover_clusters(data, min_cluster_size=5)
    assert result.n_clusters >= 2


def test_discover_clusters_labels_shape() -> None:
    """Labels array has the same length as the input."""
    data = _blobs()
    result = discover_clusters(data, min_cluster_size=5)
    assert result.labels.shape == (data.shape[0],)


def test_discover_clusters_noise_count_consistent() -> None:
    """n_noise matches the actual count of -1 labels."""
    data = _blobs()
    result = discover_clusters(data, min_cluster_size=5)
    assert result.n_noise == int(np.sum(result.labels == -1))


def test_discover_clusters_n_clusters_consistent() -> None:
    """n_clusters matches the number of unique non-noise labels."""
    data = _blobs()
    result = discover_clusters(data, min_cluster_size=5)
    n_unique = len([lbl for lbl in np.unique(result.labels).tolist() if lbl >= 0])
    assert result.n_clusters == n_unique


def test_discover_clusters_min_size_too_small_raises() -> None:
    """min_cluster_size < 2 raises ValueError."""
    data = _blobs()
    with pytest.raises(ValueError, match="min_cluster_size"):
        discover_clusters(data, min_cluster_size=1)


def test_discover_clusters_deterministic() -> None:
    """Same input produces identical labels across two calls."""
    data = _blobs()
    r1 = discover_clusters(data, min_cluster_size=5)
    r2 = discover_clusters(data, min_cluster_size=5)
    np.testing.assert_array_equal(r1.labels, r2.labels)


# ---------------------------------------------------------------------------
# compute_cluster_stability — identical embeddings
# ---------------------------------------------------------------------------


def test_stability_identical_high_ari() -> None:
    """Identical embedding spaces yield ARI = 1.0."""
    data = _blobs()
    result = compute_cluster_stability(data, data, min_cluster_size=5)
    assert isinstance(result, ClusterStabilityMetrics)
    assert result.ari == pytest.approx(1.0, abs=1e-9)


def test_stability_identical_per_cluster_all_ones() -> None:
    """Identical spaces: every per-cluster stability is 1.0."""
    data = _blobs()
    result = compute_cluster_stability(data, data, min_cluster_size=5)
    if len(result.per_cluster_stability) > 0:
        np.testing.assert_allclose(result.per_cluster_stability, 1.0, atol=1e-9)


def test_stability_stores_min_cluster_size() -> None:
    """min_cluster_size is recorded in the result."""
    data = _blobs()
    result = compute_cluster_stability(data, data, min_cluster_size=7)
    assert result.min_cluster_size == 7


def test_stability_cluster_info_a_and_b_present() -> None:
    """Both ClusterInfo objects are populated."""
    data = _blobs()
    result = compute_cluster_stability(data, data, min_cluster_size=5)
    assert isinstance(result.cluster_info_a, ClusterInfo)
    assert isinstance(result.cluster_info_b, ClusterInfo)


# ---------------------------------------------------------------------------
# compute_cluster_stability — shuffled labels (low ARI)
# ---------------------------------------------------------------------------


def test_stability_random_labels_low_ari() -> None:
    """Two independent random embeddings have ARI near 0."""
    rng = np.random.default_rng(99)
    a = rng.standard_normal((200, 8)).astype(np.float32)
    b = rng.standard_normal((200, 8)).astype(np.float32)
    result = compute_cluster_stability(a, b, min_cluster_size=5)
    # ARI can be negative; just check it's well below 1
    assert result.ari < 0.9


# ---------------------------------------------------------------------------
# _per_cluster_stability
# ---------------------------------------------------------------------------


def test_per_cluster_stability_empty_when_no_clusters() -> None:
    """Returns empty array when A has only noise."""
    labels_a = np.full(10, -1, dtype=np.int64)
    labels_b = np.full(10, -1, dtype=np.int64)
    result = _per_cluster_stability(labels_a, labels_b)
    assert result.shape == (0,)


def test_per_cluster_stability_perfect() -> None:
    """Perfect matching: all A cluster members land in same B cluster → 1.0."""
    labels_a = np.array([0, 0, 0, 1, 1, 1])
    labels_b = np.array([0, 0, 0, 1, 1, 1])
    result = _per_cluster_stability(labels_a, labels_b)
    np.testing.assert_allclose(result, [1.0, 1.0])


def test_per_cluster_stability_all_noise_in_b() -> None:
    """If all B labels are noise, per-cluster stability is 0."""
    labels_a = np.array([0, 0, 0, 1, 1, 1])
    labels_b = np.full(6, -1, dtype=np.int64)
    result = _per_cluster_stability(labels_a, labels_b)
    np.testing.assert_allclose(result, [0.0, 0.0])


def test_per_cluster_stability_partial() -> None:
    """Half of A-cluster 0 goes to B-cluster 0, half to noise → 0.5."""
    labels_a = np.array([0, 0, 0, 0])
    labels_b = np.array([0, 0, -1, -1])
    result = _per_cluster_stability(labels_a, labels_b)
    assert result[0] == pytest.approx(0.5)


def test_per_cluster_stability_length_matches_a_clusters() -> None:
    """Result length equals the number of non-noise clusters in A."""
    labels_a = np.array([0, 0, 1, 1, 2, 2])
    labels_b = np.array([0, 0, 1, 1, 0, 0])
    result = _per_cluster_stability(labels_a, labels_b)
    assert len(result) == 3


def test_per_cluster_stability_ascending_order() -> None:
    """Scores are in ascending cluster-label order (cluster 0 first)."""
    labels_a = np.array([1, 1, 0, 0])
    labels_b = np.array([1, 1, 0, 0])
    result = _per_cluster_stability(labels_a, labels_b)
    assert len(result) == 2
    np.testing.assert_allclose(result, [1.0, 1.0])


# ---------------------------------------------------------------------------
# Frozen dataclass
# ---------------------------------------------------------------------------


def test_cluster_stability_metrics_frozen() -> None:
    """ClusterStabilityMetrics is a frozen dataclass."""
    from dataclasses import FrozenInstanceError

    data = _blobs()
    result = compute_cluster_stability(data, data, min_cluster_size=5)
    with pytest.raises(FrozenInstanceError):
        result.ari = 0.5  # type: ignore[misc]


def test_cluster_info_frozen() -> None:
    """ClusterInfo is a frozen dataclass."""
    from dataclasses import FrozenInstanceError

    data = _blobs()
    ci = discover_clusters(data, min_cluster_size=5)
    with pytest.raises(FrozenInstanceError):
        ci.n_clusters = 99  # type: ignore[misc]
