"""Tests for edm.core.knn."""

import numpy as np
import pytest

from edm.core.knn import KNNResult, compute_knn, compute_knn_multi_k


@pytest.fixture
def grid_embeddings() -> np.ndarray:
    """10 points on a 1D line, evenly spaced — known neighbours."""
    return np.arange(10, dtype=np.float64).reshape(10, 1)


@pytest.fixture
def random_embeddings() -> np.ndarray:
    """100 random 16-d embeddings, deterministic."""
    return np.random.default_rng(42).standard_normal((100, 16))


def test_output_shapes(random_embeddings: np.ndarray) -> None:
    """indices and distances are both (n_items, k)."""
    result = compute_knn(random_embeddings, k=5)
    assert result.indices.shape == (100, 5)
    assert result.distances.shape == (100, 5)
    assert result.k == 5


def test_self_excluded(random_embeddings: np.ndarray) -> None:
    """No row contains its own index."""
    result = compute_knn(random_embeddings, k=10)
    for i, row in enumerate(result.indices):
        assert i not in row


def test_distances_sorted_ascending(random_embeddings: np.ndarray) -> None:
    """Distances in each row are non-decreasing."""
    result = compute_knn(random_embeddings, k=10)
    diffs = np.diff(result.distances, axis=1)
    assert (diffs >= 0).all()


def test_determinism(random_embeddings: np.ndarray) -> None:
    """Two identical calls produce bit-identical results."""
    r1 = compute_knn(random_embeddings, k=5)
    r2 = compute_knn(random_embeddings, k=5)
    np.testing.assert_array_equal(r1.indices, r2.indices)
    np.testing.assert_array_equal(r1.distances, r2.distances)


def test_known_neighbours_on_grid(grid_embeddings: np.ndarray) -> None:
    """Points on a 1D line: each point's nearest neighbour is its adjacent point."""
    result = compute_knn(grid_embeddings, k=1)
    # Point 0 → neighbour 1, point 9 → neighbour 8, middle points → left or right
    assert result.indices[0, 0] == 1
    assert result.indices[9, 0] == 8
    for i in range(1, 9):
        assert result.indices[i, 0] in (i - 1, i + 1)


def test_k_zero_raises(random_embeddings: np.ndarray) -> None:
    """k=0 raises ValueError."""
    with pytest.raises(ValueError, match="k must be >= 1"):
        compute_knn(random_embeddings, k=0)


def test_k_equals_n_raises(random_embeddings: np.ndarray) -> None:
    """k >= n_items raises ValueError."""
    with pytest.raises(ValueError, match="n_items"):
        compute_knn(random_embeddings, k=100)


def test_k_exceeds_n_raises(random_embeddings: np.ndarray) -> None:
    """k > n_items raises ValueError."""
    with pytest.raises(ValueError, match="n_items"):
        compute_knn(random_embeddings, k=101)


# ---------------------------------------------------------------------------
# compute_knn_multi_k
# ---------------------------------------------------------------------------


def test_multi_k_matches_individual(random_embeddings: np.ndarray) -> None:
    """compute_knn_multi_k results match individual compute_knn calls."""
    k_values = [5, 10, 20]
    multi = compute_knn_multi_k(random_embeddings, k_values)
    for k in k_values:
        single = compute_knn(random_embeddings, k=k)
        np.testing.assert_array_equal(multi[k].indices, single.indices)
        np.testing.assert_array_equal(multi[k].distances, single.distances)


def test_multi_k_empty_raises(random_embeddings: np.ndarray) -> None:
    """Empty k_values raises ValueError."""
    with pytest.raises(ValueError, match="must not be empty"):
        compute_knn_multi_k(random_embeddings, [])


def test_multi_k_returns_all_keys(random_embeddings: np.ndarray) -> None:
    """All requested k values appear as keys in the result."""
    k_values = [3, 7, 15]
    result = compute_knn_multi_k(random_embeddings, k_values)
    assert set(result.keys()) == set(k_values)


def test_multi_k_single_value(random_embeddings: np.ndarray) -> None:
    """A single-element k_values list works correctly."""
    result = compute_knn_multi_k(random_embeddings, [8])
    assert result[8].k == 8
    assert result[8].indices.shape == (100, 8)
