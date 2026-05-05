"""Shared k-nearest-neighbour computation infrastructure."""

from dataclasses import dataclass
from typing import Any

import numpy.typing as npt
from sklearn.neighbors import NearestNeighbors


@dataclass
class KNNResult:
    """Result of a k-NN computation.

    Attributes:
        indices: Array of shape (n_items, k) where indices[i] contains the
            indices of the k nearest neighbours of point i, in order of
            increasing distance. The point itself is excluded.
        distances: Array of shape (n_items, k) with the corresponding distances.
        k: The number of neighbours computed.
    """

    indices: npt.NDArray[Any]
    distances: npt.NDArray[Any]
    k: int


def compute_knn(
    embeddings: npt.NDArray[Any],
    k: int,
    metric: str = "euclidean",
) -> KNNResult:
    """Compute k nearest neighbours for each point in an embedding matrix.

    The query point itself is always excluded from its own neighbour list.
    Results are deterministic — NearestNeighbors with BallTree/KDTree makes
    no random choices.

    Args:
        embeddings: Array of shape (n_items, embedding_dim).
        k: Number of neighbours to find. Must satisfy 1 <= k < n_items.
        metric: Distance metric. Defaults to "euclidean".

    Returns:
        A KNNResult containing indices and distances, both of shape (n_items, k).

    Raises:
        ValueError: If k is invalid for the input size.
    """
    n_items = embeddings.shape[0]
    if k < 1:
        raise ValueError(f"k must be >= 1, got {k}.")
    if k >= n_items:
        raise ValueError(
            f"k={k} must be < n_items={n_items}. "
            f"Reduce k or use a larger corpus."
        )

    nn = NearestNeighbors(n_neighbors=k + 1, metric=metric, algorithm="auto")
    nn.fit(embeddings)
    raw_distances, raw_indices = nn.kneighbors(embeddings)

    # First column is the point itself (distance 0); strip it.
    distances = raw_distances[:, 1:]
    indices = raw_indices[:, 1:]

    return KNNResult(indices=indices, distances=distances, k=k)


def compute_knn_multi_k(
    embeddings: npt.NDArray[Any],
    k_values: list[int],
    metric: str = "euclidean",
) -> dict[int, KNNResult]:
    """Compute k-NN for multiple k values efficiently.

    Computes once at max(k_values) and slices for smaller k values.
    This avoids redundant nearest-neighbour searches.

    Args:
        embeddings: Array of shape (n_items, embedding_dim).
        k_values: List of k values to compute. Must be non-empty, all positive,
            and all < n_items.
        metric: Distance metric. Defaults to "euclidean".

    Returns:
        A dictionary mapping each k to its KNNResult.

    Raises:
        ValueError: If k_values is empty, contains invalid values, or any
            k >= n_items.
    """
    if not k_values:
        raise ValueError("k_values must not be empty.")

    k_max = max(k_values)
    base = compute_knn(embeddings, k=k_max, metric=metric)

    result: dict[int, KNNResult] = {}
    for k in k_values:
        if k == k_max:
            result[k] = base
        else:
            result[k] = KNNResult(
                indices=base.indices[:, :k],
                distances=base.distances[:, :k],
                k=k,
            )
    return result
