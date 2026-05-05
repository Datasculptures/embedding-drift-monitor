"""Cluster membership stability metrics using HDBSCAN and Adjusted Rand Index."""

from dataclasses import dataclass
from typing import Any

import numpy as np
import numpy.typing as npt
from hdbscan import HDBSCAN
from sklearn.metrics import adjusted_rand_score


@dataclass(frozen=True)
class ClusterInfo:
    """Summary of a single HDBSCAN clustering result.

    Attributes:
        n_clusters: Number of non-noise clusters found.
        n_noise: Number of points labelled as noise (label -1).
        labels: Cluster assignment per point. Shape (n_items,).
            Values are non-negative cluster IDs or -1 for noise.
    """

    n_clusters: int
    n_noise: int
    labels: npt.NDArray[Any]


@dataclass(frozen=True)
class ClusterStabilityMetrics:
    """Cluster membership stability between two embedding spaces.

    Attributes:
        ari: Adjusted Rand Index comparing the two clusterings.
            Range −1 to 1; 1 = identical, ~0 = random agreement.
        cluster_info_a: Clustering result for the reference embeddings.
        cluster_info_b: Clustering result for the candidate embeddings.
        min_cluster_size: The HDBSCAN min_cluster_size used.
        per_cluster_stability: For each cluster in A (by label, ascending),
            the fraction of its members that share the dominant cluster in B.
            Noise cluster (−1) is excluded. Empty when A has no clusters.
    """

    ari: float
    cluster_info_a: ClusterInfo
    cluster_info_b: ClusterInfo
    min_cluster_size: int
    per_cluster_stability: npt.NDArray[Any]


def discover_clusters(
    embeddings: npt.NDArray[Any],
    min_cluster_size: int = 5,
) -> ClusterInfo:
    """Run HDBSCAN on an embedding matrix and return cluster assignments.

    Args:
        embeddings: Embedding matrix, shape (n_items, dim).
        min_cluster_size: Minimum number of points in a cluster.
            Passed directly to HDBSCAN. Must be >= 2.

    Returns:
        ClusterInfo with labels and summary statistics.

    Raises:
        ValueError: If min_cluster_size < 2.
    """
    if min_cluster_size < 2:
        raise ValueError(f"min_cluster_size must be >= 2; got {min_cluster_size}.")

    clusterer = HDBSCAN(min_cluster_size=min_cluster_size, core_dist_n_jobs=1)
    labels: npt.NDArray[Any] = clusterer.fit_predict(embeddings)

    unique = [lbl for lbl in np.unique(labels).tolist() if lbl >= 0]
    return ClusterInfo(
        n_clusters=len(unique),
        n_noise=int(np.sum(labels == -1)),
        labels=labels,
    )


def compute_cluster_stability(
    embeddings_a: npt.NDArray[Any],
    embeddings_b: npt.NDArray[Any],
    min_cluster_size: int = 5,
) -> ClusterStabilityMetrics:
    """Compute HDBSCAN cluster membership stability between two embedding spaces.

    Runs HDBSCAN independently on each embedding matrix, then computes the
    Adjusted Rand Index (ARI) to measure how similar the two clusterings are.
    The ARI is computed on all points including noise labels (−1).

    Args:
        embeddings_a: Reference embedding matrix, shape (n_items, dim_a).
        embeddings_b: Candidate embedding matrix, shape (n_items, dim_b).
        min_cluster_size: Minimum cluster size for HDBSCAN. Must be >= 2.

    Returns:
        ClusterStabilityMetrics with ARI and per-cluster stability breakdown.
    """
    info_a = discover_clusters(embeddings_a, min_cluster_size=min_cluster_size)
    info_b = discover_clusters(embeddings_b, min_cluster_size=min_cluster_size)

    ari = float(adjusted_rand_score(info_a.labels, info_b.labels))
    per_cluster = _per_cluster_stability(info_a.labels, info_b.labels)

    return ClusterStabilityMetrics(
        ari=ari,
        cluster_info_a=info_a,
        cluster_info_b=info_b,
        min_cluster_size=min_cluster_size,
        per_cluster_stability=per_cluster,
    )


def _per_cluster_stability(
    labels_a: npt.NDArray[Any],
    labels_b: npt.NDArray[Any],
) -> npt.NDArray[Any]:
    """For each non-noise cluster in A, compute the fraction of its members that
    share the plurality cluster in B.

    This measures how well each cluster in A is reproduced in B. If all members
    of cluster C_i in A land in the same cluster in B, the stability is 1.0.
    Points whose B-label is noise (−1) are not counted as matching.

    Args:
        labels_a: Cluster labels from HDBSCAN on embeddings A. Shape (n_items,).
        labels_b: Cluster labels from HDBSCAN on embeddings B. Shape (n_items,).

    Returns:
        Float array of per-cluster stability scores in ascending cluster-label order.
        Empty (length-0) array when A has no non-noise clusters.
    """
    cluster_ids_a = sorted(lbl for lbl in np.unique(labels_a).tolist() if lbl >= 0)
    if not cluster_ids_a:
        return np.empty(0, dtype=np.float64)

    scores = np.empty(len(cluster_ids_a), dtype=np.float64)
    for idx, cid in enumerate(cluster_ids_a):
        mask = labels_a == cid
        b_labels_for_cluster = labels_b[mask]
        n_total = int(np.sum(mask))
        # Count non-noise B-labels using bincount on non-noise only
        non_noise = b_labels_for_cluster[b_labels_for_cluster >= 0]
        if len(non_noise) == 0:
            scores[idx] = 0.0
        else:
            dominant_count = int(np.bincount(non_noise).max())
            scores[idx] = dominant_count / n_total
    return scores
