"""Distance distribution shift (KS statistic) and global geometry (Mantel correlation) metrics."""

from dataclasses import dataclass
from typing import Any

import numpy as np
import numpy.typing as npt
import scipy.stats

from edm.core.sampling import SamplingResult, sample_indices


@dataclass(frozen=True)
class DistanceDistributionMetrics:
    """KS-test result comparing pairwise distance distributions.

    Attributes:
        ks_statistic: KS D-statistic (0 = identical distributions, 1 = maximally different).
        ks_pvalue: Two-sample KS test p-value.
        n_pairs_sampled: Number of pairs used for computation.
        was_truncated: True if full pairwise space exceeded max_pairs.
    """

    ks_statistic: float
    ks_pvalue: float
    n_pairs_sampled: int
    was_truncated: bool


@dataclass(frozen=True)
class GlobalGeometryMetrics:
    """Spearman Mantel correlation between pairwise distance matrices.

    Attributes:
        mantel_r: Spearman rank correlation of matched pairwise distances (A vs B).
            +1 = identical geometry, 0 = uncorrelated, -1 = inverted distances.
        mantel_pvalue: Asymptotic p-value for the correlation.
        n_pairs_sampled: Number of pairs used for computation.
        was_truncated: True if full pairwise space exceeded max_pairs.
    """

    mantel_r: float
    mantel_pvalue: float
    n_pairs_sampled: int
    was_truncated: bool


def compute_distance_metrics(
    embeddings_a: npt.NDArray[Any],
    embeddings_b: npt.NDArray[Any],
    max_pairs: int = 5000,
    seed: int = 0,
) -> tuple[DistanceDistributionMetrics, GlobalGeometryMetrics]:
    """Compute KS distribution shift and Mantel geometry metrics sharing one sampling.

    More efficient than calling each function separately because pairwise distances
    are computed once and reused for both tests.

    Args:
        embeddings_a: Reference embedding matrix, shape (n_items, dim_a).
        embeddings_b: Candidate embedding matrix, shape (n_items, dim_b).
        max_pairs: Maximum number of pairs to sample for distance computation.
        seed: RNG seed for pair sampling.

    Returns:
        Tuple of (DistanceDistributionMetrics, GlobalGeometryMetrics).
    """
    sampling = sample_indices(embeddings_a.shape[0], max_pairs=max_pairs, seed=seed)
    dists_a = _pairwise_distances(embeddings_a, sampling)
    dists_b = _pairwise_distances(embeddings_b, sampling)

    ks_result = scipy.stats.ks_2samp(dists_a, dists_b)
    mantel_result = scipy.stats.spearmanr(dists_a, dists_b)

    dist_metrics = DistanceDistributionMetrics(
        ks_statistic=float(ks_result.statistic),
        ks_pvalue=float(ks_result.pvalue),
        n_pairs_sampled=sampling.n_sampled,
        was_truncated=sampling.was_truncated,
    )
    geom_metrics = GlobalGeometryMetrics(
        mantel_r=float(mantel_result.statistic),
        mantel_pvalue=float(mantel_result.pvalue),
        n_pairs_sampled=sampling.n_sampled,
        was_truncated=sampling.was_truncated,
    )
    return dist_metrics, geom_metrics


def compute_distance_distribution_shift(
    embeddings_a: npt.NDArray[Any],
    embeddings_b: npt.NDArray[Any],
    sampling: SamplingResult,
) -> DistanceDistributionMetrics:
    """Compute KS distance distribution shift using pre-sampled pair indices.

    Args:
        embeddings_a: Reference embedding matrix, shape (n_items, dim_a).
        embeddings_b: Candidate embedding matrix, shape (n_items, dim_b).
        sampling: Pre-computed pair sampling from sample_indices().

    Returns:
        DistanceDistributionMetrics with KS statistic and p-value.
    """
    dists_a = _pairwise_distances(embeddings_a, sampling)
    dists_b = _pairwise_distances(embeddings_b, sampling)
    result = scipy.stats.ks_2samp(dists_a, dists_b)
    return DistanceDistributionMetrics(
        ks_statistic=float(result.statistic),
        ks_pvalue=float(result.pvalue),
        n_pairs_sampled=sampling.n_sampled,
        was_truncated=sampling.was_truncated,
    )


def compute_global_geometry(
    embeddings_a: npt.NDArray[Any],
    embeddings_b: npt.NDArray[Any],
    sampling: SamplingResult,
) -> GlobalGeometryMetrics:
    """Compute Spearman Mantel correlation between pairwise distance matrices.

    Args:
        embeddings_a: Reference embedding matrix, shape (n_items, dim_a).
        embeddings_b: Candidate embedding matrix, shape (n_items, dim_b).
        sampling: Pre-computed pair sampling from sample_indices().

    Returns:
        GlobalGeometryMetrics with Spearman r and p-value.
    """
    dists_a = _pairwise_distances(embeddings_a, sampling)
    dists_b = _pairwise_distances(embeddings_b, sampling)
    result = scipy.stats.spearmanr(dists_a, dists_b)
    return GlobalGeometryMetrics(
        mantel_r=float(result.statistic),
        mantel_pvalue=float(result.pvalue),
        n_pairs_sampled=sampling.n_sampled,
        was_truncated=sampling.was_truncated,
    )


def _pairwise_distances(embeddings: npt.NDArray[Any], sampling: SamplingResult) -> npt.NDArray[Any]:
    """Compute Euclidean distances between sampled pairs.

    Args:
        embeddings: Embedding matrix, shape (n_items, dim).
        sampling: Pair indices from sample_indices().

    Returns:
        1D array of Euclidean distances, shape (n_sampled,).
    """
    diff = embeddings[sampling.idx_i] - embeddings[sampling.idx_j]
    return np.sqrt(np.sum(diff**2, axis=1))  # type: ignore[no-any-return]
