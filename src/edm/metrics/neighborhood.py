"""Neighborhood stability and rank correlation metrics."""

from dataclasses import dataclass
from typing import Any

import numpy as np
import numpy.typing as npt
from scipy.stats import spearmanr

from edm.core.knn import KNNResult


@dataclass
class NeighborhoodMetrics:
    """Neighborhood-based drift metrics for a single k value.

    Attributes:
        k: The neighbourhood size used.
        jaccard_mean: Mean Jaccard similarity of k-NN sets across all points.
        jaccard_std: Standard deviation of per-point Jaccard scores.
        jaccard_per_point: Per-point Jaccard scores. Shape: (n_items,).
        rank_correlation_mean: Mean Spearman correlation of neighbour distances.
            Computed via np.nanmean — points with undefined correlation are excluded.
        rank_correlation_std: Standard deviation (nanstd) of per-point correlations.
        rank_correlation_per_point: Per-point Spearman correlations.
            Shape: (n_items,). NaN where correlation is undefined.
        rank_correlation_n_defined: Number of points with a defined rank correlation.
    """

    k: int
    jaccard_mean: float
    jaccard_std: float
    jaccard_per_point: npt.NDArray[Any]
    rank_correlation_mean: float
    rank_correlation_std: float
    rank_correlation_per_point: npt.NDArray[Any]
    rank_correlation_n_defined: int


def compute_neighborhood_metrics(
    knn_a: KNNResult,
    knn_b: KNNResult,
) -> NeighborhoodMetrics:
    """Compute neighbourhood stability and rank correlation between two k-NN results.

    Both inputs must have the same k value and the same number of points.

    Args:
        knn_a: k-NN result for the reference embeddings.
        knn_b: k-NN result for the candidate embeddings.

    Returns:
        NeighborhoodMetrics with both per-point and aggregate scores.

    Raises:
        ValueError: If k or n_items differ between inputs.
    """
    if knn_a.k != knn_b.k:
        raise ValueError(
            f"k mismatch: knn_a.k={knn_a.k}, knn_b.k={knn_b.k}. "
            f"Both results must use the same k."
        )
    if knn_a.indices.shape[0] != knn_b.indices.shape[0]:
        raise ValueError(
            f"n_items mismatch: knn_a has {knn_a.indices.shape[0]} points, "
            f"knn_b has {knn_b.indices.shape[0]}."
        )

    jaccard = _jaccard_per_point(knn_a.indices, knn_b.indices)
    rank_corr = _rank_correlation_per_point(
        knn_a.indices, knn_a.distances, knn_b.indices, knn_b.distances
    )

    n_defined = int(np.sum(~np.isnan(rank_corr)))
    rc_mean = float(np.nanmean(rank_corr)) if n_defined > 0 else float("nan")
    rc_std = float(np.nanstd(rank_corr)) if n_defined > 0 else float("nan")

    return NeighborhoodMetrics(
        k=knn_a.k,
        jaccard_mean=float(np.mean(jaccard)),
        jaccard_std=float(np.std(jaccard)),
        jaccard_per_point=jaccard,
        rank_correlation_mean=rc_mean,
        rank_correlation_std=rc_std,
        rank_correlation_per_point=rank_corr,
        rank_correlation_n_defined=n_defined,
    )


def _jaccard_per_point(
    indices_a: npt.NDArray[Any],
    indices_b: npt.NDArray[Any],
) -> npt.NDArray[Any]:
    """Compute Jaccard similarity for each row of two k-NN index arrays.

    Jaccard(A_i, B_i) = |A_i ∩ B_i| / |A_i ∪ B_i|.
    Because both sets have exactly k elements, |union| = 2k - |intersection|.

    Arrays are pre-sorted once as a vectorised numpy call, which is faster
    than sorting inside each per-row intersect1d call.  O(n × k log k).

    Args:
        indices_a: Shape (n_items, k) — reference neighbour indices.
        indices_b: Shape (n_items, k) — candidate neighbour indices.

    Returns:
        Per-point Jaccard scores, shape (n_items,).
    """
    n_items, k = indices_a.shape
    a_sorted = np.sort(indices_a, axis=1)
    b_sorted = np.sort(indices_b, axis=1)
    scores = np.empty(n_items, dtype=np.float64)
    for i in range(n_items):
        inter = np.intersect1d(a_sorted[i], b_sorted[i], assume_unique=True)
        scores[i] = len(inter) / (2 * k - len(inter))
    return scores


def _rank_correlation_per_point(
    indices_a: npt.NDArray[Any],
    distances_a: npt.NDArray[Any],
    indices_b: npt.NDArray[Any],
    distances_b: npt.NDArray[Any],
) -> npt.NDArray[Any]:
    """Compute per-point Spearman correlation of neighbour distances.

    For each point, finds the neighbours common to both A and B, then
    correlates their distances in A with their distances in B.

    Correlation is set to NaN when:
    - Fewer than 3 common neighbours exist (Spearman undefined).
    - Either distance vector has zero variance (Spearman undefined).

    Args:
        indices_a: Shape (n_items, k) — reference neighbour indices.
        distances_a: Shape (n_items, k) — reference neighbour distances.
        indices_b: Shape (n_items, k) — candidate neighbour indices.
        distances_b: Shape (n_items, k) — candidate neighbour distances.

    Returns:
        Per-point Spearman correlations, shape (n_items,). NaN where undefined.
    """
    n_items = indices_a.shape[0]
    scores = np.full(n_items, np.nan, dtype=np.float64)

    for i in range(n_items):
        _common, idx_a, idx_b = np.intersect1d(
            indices_a[i], indices_b[i], assume_unique=True, return_indices=True
        )
        if len(_common) < 3:
            continue
        dist_a = distances_a[i][idx_a]
        dist_b = distances_b[i][idx_b]
        if np.std(dist_a) == 0.0 or np.std(dist_b) == 0.0:
            continue
        corr_result = spearmanr(dist_a, dist_b)
        scores[i] = float(corr_result.statistic)

    return scores
